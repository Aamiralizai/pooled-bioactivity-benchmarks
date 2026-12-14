#!/usr/bin/env python3
"""Per-target uncertainty, estimated by resampling publications.

An earlier version tested each target's gap with a one-sample t test over its
six repeated splits. That test is not valid here. The six splits are different
random partitions of the same compounds and the same publications, so they are
not six independent observations of the gap. The spread between them measures
how much the answer moves with the partition, which is worth reporting, but it
is not a sampling distribution and a p value computed from it does not mean
what a p value usually means.

What is resampled here instead is the publication. For each target and each
held-out fold, the held-out publications are drawn with replacement, the test
set is rebuilt from the drawn publications, and AUC_W, AUC_B and the gap are
recomputed on the stored predictions. Percentile intervals come from the
pooled draws across that target's folds. This is the same cluster bootstrap
the CN-MIC per-study intervals use.

These are study-resampling intervals, not confidence intervals, and
three caveats go with them. Intervals from folds that share compounds are not
independent of each other, so the pooling across folds is a convenience and
the interval is read per target. A compound measured in two held-out
publications is counted once per draw of each, which is the standard
behaviour of a cluster bootstrap on overlapping clusters. And the whole thing
conditions on the stored fold predictions, so it describes how far the
estimate moves when the held-out publications change and not uncertainty over
refitting the model on an independent sample of the literature.
"""
import os, sys, json, hashlib, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
M10 = os.path.join(HERE, ".."); ROOT = os.path.join(M10, "..")
RES = os.path.join(M10, "results")
sys.path.insert(0, os.path.join(ROOT, "src"))
from pairauc import decompose_pairwise

NBOOT = int(os.environ.get("NBOOT", "600"))

def seed(*parts):
    # python's str hash is salted per process, so the seed is taken from a
    # stable digest instead and the run reproduces across machines
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:8], 16)

def main():
    pr = pd.read_parquet(os.path.join(RES, "bindingdb_predictions.parquet"))
    pr["S"] = pr.pmids.map(lambda s: set(s.split("|")))
    rows = []
    for tgt, tg in pr.groupby("uniprot"):
        draws = []
        for rep, fold in tg.groupby("rep"):
            pubs = sorted({x for S in fold.S for x in S})
            by = {q: fold.index[[q in S for S in fold.S]].values for q in pubs}
            y, p, S = fold.y.values, fold.p.values, list(fold.S)
            pos = {i: k for k, i in enumerate(fold.index)}
            rng = np.random.default_rng(seed(tgt, rep, "pubboot"))
            for b in range(NBOOT):
                pick = rng.choice(len(pubs), len(pubs), replace=True)
                sel = np.concatenate([by[pubs[j]] for j in pick])
                loc = np.array([pos[i] for i in sel])
                yy = y[loc]
                if len(set(yy)) < 2:
                    continue
                r = decompose_pairwise(yy, p[loc], [S[i] for i in loc])
                if r and not np.isnan(r["auc_within"]) and not np.isnan(r["auc_between"]):
                    draws.append(r["auc_between"] - r["auc_within"])
        if len(draws) < 50:
            continue
        d = np.array(draws)
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append(dict(uniprot=tgt, n_folds=int(tg.rep.nunique()),
                         n_draws=len(d), gap_boot_mean=float(d.mean()),
                         gap_lo=float(lo), gap_hi=float(hi),
                         excludes_zero=bool(lo > 0 or hi < 0)))
        print(f"  {tgt}  gap {d.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]"
              f"{'  excludes zero' if (lo > 0 or hi < 0) else ''}", flush=True)

    t = pd.DataFrame(rows).sort_values("gap_boot_mean")
    # the fold-to-fold spread, reported descriptively alongside
    dec = pd.read_csv(os.path.join(RES, "bindingdb_decomposition.csv"))
    dec["gap"] = dec.auc_between - dec.auc_within
    sp = dec.groupby("uniprot").gap.agg(
        gap_fold_mean="mean", gap_fold_min="min", gap_fold_max="max",
        folds_positive=lambda s: int((s > 0).sum()), n_folds_dec="size")
    t = t.merge(sp, on="uniprot", how="left")
    t.round(4).to_csv(os.path.join(RES, "bindingdb_gap_bootstrap.csv"), index=False)

    nex = int(t.excludes_zero.sum())
    npos = int((t.gap_boot_mean > 0).sum())
    print(f"\n{nex} of {len(t)} targets have a 95% publication-bootstrap interval "
          f"excluding zero; {npos} have a positive bootstrap mean")
    print(f"all intervals above zero: {int(((t.gap_lo > 0)).sum())}; "
          f"all below zero: {int((t.gap_hi < 0).sum())}")
    json.dump(dict(n_targets=int(len(t)), n_excludes_zero=nex,
                   n_interval_above_zero=int((t.gap_lo > 0).sum()),
                   n_interval_below_zero=int((t.gap_hi < 0).sum()),
                   n_positive_mean=npos, nboot=NBOOT,
                   median_ci_width=float((t.gap_hi - t.gap_lo).median())),
              open(os.path.join(RES, "bindingdb_bootstrap.json"), "w"), indent=1)
    print("wrote bindingdb_gap_bootstrap.csv, bindingdb_bootstrap.json")

if __name__ == "__main__":
    main()
