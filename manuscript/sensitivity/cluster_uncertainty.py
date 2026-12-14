#!/usr/bin/env python3
"""Cluster-level resampling intervals for the quantities the paper concludes from.

The Wilcoxon statistics elsewhere run over organisms and targets that share
compounds and literature, so a single number with no spread around it is not
enough. This computes an interval for each primary quantity by resampling the
coarsest unit that is plausibly exchangeable for it, and states in every row
what that unit is and what the interval does not cover.

None of these is a confidence interval in the sampling sense. No corpus here
is a random sample of published science, and none of the units is independent
of the others. Each interval describes how far the estimate moves when the
resampling unit is redrawn, and nothing more. The dependence between units can
inflate or deflate a resampling variance depending on the sign of the
covariance and on the design, so no claim is made about the direction of the
error either.

Three estimands and their units.

  Panel drop and gap. The unit is the organism. Organisms share compounds and
  studies, so the draws are not independent.

  CN-MIC AUC_W, AUC_B and the gap. The unit is the source study, and only
  those studies every one of whose compounds falls in the held-out side of
  the split. Studies reached through a bridge compound are excluded from the
  frame, because part of such a study sits in training. Study identifiers are
  drawn with replacement and the union of the drawn studies' compounds is
  taken, so a repeated draw adds no multiplicity. That makes this a subset
  resampling over unique studies rather than a cluster bootstrap, which is
  the honest name for it, and the retained fractions are reported alongside.
  A multiplicity-weighted bootstrap is not well defined here, because a
  compound can belong to several studies at once and would inherit several
  conflicting weights.

  BindingDB gap. The unit is the target, and separately the connected
  component of targets joined by shared compounds, which is the coarser unit
  the overlap in Table S14 argues for. Within a component draw the estimand is
  held fixed as the equal-target mean, so the interval is about the same
  quantity the point estimate reports. The equal-component mean is a different
  statistic and is reported separately under its own name.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pairauc import decompose_pairwise                      # noqa: E402

B = 2000
rng = np.random.default_rng(20261021)
rows = []
NOTE_DEP = ("resampling interval over {u}, which are not independent of one "
            "another, so it does not account for cross-unit dependence and is "
            "not a confidence interval")


def ci(v):
    return round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)


# ------------------------------------------------- panel, unit = organism
pf = pd.read_csv(HERE / "panel_protocol_invariance_folds.csv")
per = (pf.groupby(["organism", "mode"]).mean(numeric_only=True).reset_index()
         .pivot(index="organism", columns="mode",
                values=["pooled", "auc_w", "auc_b"]))
drop = (per[("pooled", "scaffold")] - per[("pooled", "document")]).values
gap = (per[("auc_b", "document")] - per[("auc_w", "document")]).values
for name, v in (("panel scaffold-to-study drop", drop),
                ("panel AUC_B minus AUC_W, study-disjoint", gap)):
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)]
    lo, hi = ci(bs)
    rows.append(dict(quantity=name, estimate=round(float(v.mean()), 4),
                     ci_low=lo, ci_high=hi, resampling_unit="organism",
                     n_units=len(v), retained_frac="",
                     caveat=NOTE_DEP.format(u="organisms that share compounds "
                                              "and source studies")))

# ----------------------------------- CN-MIC, unit = genuinely held-out study
PRED = pd.read_parquet(ROOT / "m9_crypto" / "results" / "cn_predictions.parquet")
CN = pd.read_parquet(ROOT / "m9_crypto" / "data" / "cn_mic.parquet")
DOCS = {s: set(d.split("|")) for s, d in zip(CN.std_smiles, CN.documents)}
CORPUS = {}
for s, ds in DOCS.items():
    for d in ds:
        CORPUS.setdefault(d, set()).add(s)

folds, frame_stats = [], []
for rep, g in PRED[PRED["mode"] == "document"].groupby("rep"):
    test = set(g.std_smiles)
    grp = [DOCS[s] for s in g.std_smiles]
    linked = sorted({d for s in grp for d in s})
    # a study is genuinely held out only if none of its compounds is in training
    held = [d for d in linked if CORPUS[d] <= test]
    pos = {s: i for i, s in enumerate(g.std_smiles)}
    members = {d: sorted(pos[s] for s in CORPUS[d]) for d in held}
    folds.append((g.y.values, g.p.values, grp, held, members))
    frame_stats.append((len(linked), len(held)))
n_linked = float(np.mean([a for a, _ in frame_stats]))
n_held = float(np.mean([b for _, b in frame_stats]))

DRAWS = 400
draws = {"auc_w": [], "auc_b": [], "gap": []}
kept_studies, kept_cpds = [], []
for _ in range(DRAWS):
    w, b = [], []
    for y, p, grp, held, members in folds:
        pick = rng.integers(0, len(held), len(held))
        uniq = {held[j] for j in pick}
        keep = set()
        for d in uniq:
            keep.update(members[d])
        idx = sorted(keep)
        kept_studies.append(len(uniq) / len(held))
        kept_cpds.append(len(idx) / len(y))
        if len(idx) < 25 or len(set(y[idx])) < 2:
            continue
        r = decompose_pairwise(y[idx], p[idx], [grp[i] for i in idx])
        w.append(r["auc_within"])
        b.append(r["auc_between"])
    if w:
        draws["auc_w"].append(np.mean(w))
        draws["auc_b"].append(np.mean(b))
        draws["gap"].append(np.mean(b) - np.mean(w))

base = np.array([[(r := decompose_pairwise(y, p, grp))["auc_within"],
                  r["auc_between"]] for y, p, grp, _, _ in folds]).mean(axis=0)
ret = (f"{np.mean(kept_studies):.2f} of studies and "
       f"{np.mean(kept_cpds):.2f} of test compounds retained per draw")
for name, key, est in (("CN-MIC AUC_W, study-disjoint", "auc_w", base[0]),
                       ("CN-MIC AUC_B, study-disjoint", "auc_b", base[1]),
                       ("CN-MIC AUC_B minus AUC_W", "gap", base[1] - base[0])):
    lo, hi = ci(draws[key])
    rows.append(dict(quantity=name, estimate=round(float(est), 4),
                     ci_low=lo, ci_high=hi,
                     resampling_unit="genuinely held-out source study",
                     n_units=round(n_held, 1), retained_frac=ret,
                     caveat="subset resampling over unique studies, not a cluster "
                            "bootstrap, computed on the stored fold predictions, "
                            "so it excludes variation from refitting the model"))

# ------------------------------- BindingDB, unit = target, then component
bd = pd.read_csv(ROOT / "manuscript" / "supplementary" / "tables"
                 / "table_S13_bindingdb.csv")
ov = pd.read_csv(ROOT / "manuscript" / "supplementary" / "tables"
                 / "table_S14_bindingdb_overlap.csv")
g_ = bd["gap"].values
bs = [g_[rng.integers(0, len(g_), len(g_))].mean() for _ in range(B)]
lo, hi = ci(bs)
rows.append(dict(quantity="BindingDB AUC_B minus AUC_W",
                 estimate=round(float(g_.mean()), 4), ci_low=lo, ci_high=hi,
                 resampling_unit="target", n_units=len(g_), retained_frac="",
                 caveat=NOTE_DEP.format(u="targets that share compounds and "
                                          "source studies")))


def components(thresh):
    parent = {t: t for t in bd.uniprot_target}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in ov.itertuples():
        if (r.frac_of_smaller_set >= thresh and r.uniprot_a in parent
                and r.uniprot_b in parent):
            a, b2 = find(r.uniprot_a), find(r.uniprot_b)
            if a != b2:
                parent[a] = b2
    out = {}
    for t in bd.uniprot_target:
        out.setdefault(find(t), []).append(t)
    return list(out.values())


gap_of = dict(zip(bd.uniprot_target, bd["gap"]))
for thresh in (0.05, 0.10, 0.20):
    comp = components(thresh)
    # the estimand stays the equal-target mean: resample components, then take
    # the target-weighted mean of the drawn components' targets
    member_gaps = [np.array([gap_of[t] for t in v]) for v in comp]
    bs = []
    for _ in range(B):
        pick = rng.integers(0, len(comp), len(comp))
        bs.append(np.concatenate([member_gaps[j] for j in pick]).mean())
    lo, hi = ci(bs)
    rows.append(dict(
        quantity=f"BindingDB AUC_B minus AUC_W, components at {thresh:.0%} overlap",
        estimate=round(float(g_.mean()), 4), ci_low=lo, ci_high=hi,
        resampling_unit=f"component of targets sharing >={thresh:.0%} of the "
                        f"smaller compound set",
        n_units=len(comp),
        retained_frac="component sizes " + ",".join(str(len(v)) for v in
                                                    sorted(comp, key=len,
                                                           reverse=True)),
        caveat="components are drawn, then the equal-target mean is recomputed, "
               "so the interval is about the same statistic as the estimate"))

comp10 = components(0.10)
cg = np.array([np.mean([gap_of[t] for t in v]) for v in comp10])
bs = [cg[rng.integers(0, len(cg), len(cg))].mean() for _ in range(B)]
lo, hi = ci(bs)
rows.append(dict(quantity="BindingDB gap, equal-component mean (a different statistic)",
                 estimate=round(float(cg.mean()), 4), ci_low=lo, ci_high=hi,
                 resampling_unit="component of targets sharing >=10% of the "
                                 "smaller compound set",
                 n_units=len(cg), retained_frac="",
                 caveat="each component weighs the same regardless of how many "
                        "targets it holds, so this is not the equal-target mean "
                        "reported above"))

t = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(t[["quantity", "estimate", "ci_low", "ci_high", "resampling_unit",
         "n_units"]].to_string(index=False))
print(f"\nCN-MIC frame: {n_linked:.0f} studies linked to held-out compounds "
      f"per fold, of which {n_held:.0f} ({100*n_held/n_linked:.0f}%) are "
      f"genuinely held out")
(HERE / "tables").mkdir(exist_ok=True)
t.to_csv(HERE / "tables" / "table_S29_cluster_uncertainty.csv", index=False)
json.dump(dict(rows=t.to_dict("records"), n_linked=round(n_linked, 1),
               n_held=round(n_held, 1),
               frac_true_holdout=round(n_held / n_linked, 4),
               retained_studies=round(float(np.mean(kept_studies)), 4),
               retained_compounds=round(float(np.mean(kept_cpds)), 4)),
          open(HERE / "cluster_uncertainty.json", "w"), indent=1)
print("wrote tables/table_S29_cluster_uncertainty.csv")
