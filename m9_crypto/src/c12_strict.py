#!/usr/bin/env python3
"""A split in which no publication can appear on both sides.

The document protocol used elsewhere holds out a set of publications and sends
every compound touching one of them to test. That keeps the held-out
publications out of training, but it does not keep every publication whole. A
compound measured in both a held-out paper A and a retained paper B goes to
test because of A, while B's other compounds stay in training. Paper B is then
represented on both sides. On CN-MIC this reaches 1.8 to 3.1 percent of test
compounds per fold, from the 152 compounds that carry more than one
publication.

The fraction is small, but the paper's premise is provenance separation, so it
should be closed rather than argued about. Restricting the corpus to compounds
with exactly one publication makes the bridge impossible by construction, and
the whole comparison is then rerun from scratch on that corpus, training
included. This is the test, not a recomputation of the decomposition on the
existing predictions.

The cost is that single-publication compounds are not a random sample. They
are the ones no second paper re-measured. That cuts both ways and is reported
rather than argued away.
"""
import os, sys, json, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
M9 = os.path.join(HERE, ".."); ROOT = os.path.join(M9, "..")
M5 = os.path.join(ROOT, "m5_crosskingdom", "data")
RES = os.path.join(M9, "results")
sys.path.insert(0, os.path.join(ROOT, "src"))
from pairauc import decompose_pairwise, verify_direct

REPS = int(os.environ.get("REPS", "10")); FRAC = 0.30
P = dict(objective="binary", learning_rate=.05, num_leaves=63, min_child_samples=20,
         subsample=.8, subsample_freq=1, colsample_bytree=.6, reg_lambda=1.,
         n_estimators=300, verbose=-1, n_jobs=-1)

def split_groups(groups, frac, seed):
    g = {}
    for i, s in enumerate(groups): g.setdefault(s, []).append(i)
    k = list(g); np.random.default_rng(seed).shuffle(k)
    tgt = int(round(len(groups) * frac)); te = []
    for kk in k:
        if len(te) >= tgt: break
        te.extend(g[kk])
    te = set(te)
    return np.array([i for i in range(len(groups)) if i not in te]), np.array(sorted(te))

def bridged(train_docs, test_docs):
    """test compounds sharing a publication with something left in training."""
    tr = {d for D in train_docs for d in D}
    return sum(1 for D in test_docs if D & tr)

def run(g, X, label, strict):
    """strict=True means every compound has exactly one publication."""
    rows, dec = [], []
    docs_all = sorted({d for D in g.docs for d in D})
    for mode in ("scaffold", "document"):
        for rep in range(REPS):
            if mode == "scaffold":
                tri, tei = split_groups(g.scaffold.tolist(), FRAC, 1000 + rep)
                tr, te = g.iloc[tri], g.iloc[tei]
            else:
                rng = np.random.default_rng(2000 + rep)
                D = list(docs_all); rng.shuffle(D)
                strip = set(D[:max(3, int(round(len(D) * FRAC)))])
                m = g.docs.map(lambda S: bool(S & strip)).values
                tr, te = g[~m], g[m]
            if len(te) < 100 or te.active.nunique() < 2 or tr.active.nunique() < 2:
                continue
            mdl = lgb.LGBMClassifier(**{**P, "random_state": rep})
            mdl.fit(X[tr.fi.values], tr.active.values)
            p = mdl.predict_proba(X[te.fi.values])[:, 1]
            auc = roc_auc_score(te.active.values, p)
            nb = bridged(tr.docs, list(te.docs)) if mode == "document" else 0
            rows.append(dict(corpus=label, mode=mode, rep=rep, n_train=len(tr),
                             n_test=len(te), pos=float(te.active.mean()),
                             roc_auc=auc, n_bridged=nb,
                             frac_bridged=nb / len(te)))
            if mode == "document":
                r = decompose_pairwise(te.active.values, p, list(te.docs))
                if r:
                    ok, _ = verify_direct(te.active.values, p, list(te.docs))
                    dec.append(dict(corpus=label, rep=rep, pooled=r["pooled"],
                                    auc_within=r["auc_within"],
                                    auc_between=r["auc_between"],
                                    f_between=r["f_between"],
                                    n_within=r["n_within"],
                                    direct_ok=bool(ok)))
    return pd.DataFrame(rows), pd.DataFrame(dec)

def main():
    cn = pd.read_parquet(os.path.join(M9, "data", "cn_mic.parquet"))
    cn["docs"] = cn.documents.map(lambda s: set(s.split("|")))
    z = np.load(os.path.join(M5, "features.npz"), allow_pickle=True)
    X = z["F"].astype(np.float32)
    idx = {s: i for i, s in enumerate(z["smiles"])}
    scaf = {s: c for s, c in zip(z["smiles"], z["scaffold"])}
    cn = cn[cn.std_smiles.isin(idx)].copy()
    cn["fi"] = cn.std_smiles.map(idx); cn["scaffold"] = cn.std_smiles.map(scaf)
    nmulti = int((cn.docs.map(len) > 1).sum())
    print(f"CN-MIC: {len(cn):,} compounds with features, {nmulti} of them in "
          f"more than one publication", flush=True)

    one = cn[cn.docs.map(len) == 1].reset_index(drop=True)
    print(f"strict corpus: {len(one):,} compounds, "
          f"{len({d for D in one.docs for d in D})} publications, "
          f"{one.active.mean():.1%} active (full corpus {cn.active.mean():.1%})",
          flush=True)

    r_full, d_full = run(cn, X, "full corpus", strict=False)
    r_one, d_one = run(one, X, "single-publication compounds only", strict=True)
    rows = pd.concat([r_full, r_one], ignore_index=True)
    dec = pd.concat([d_full, d_one], ignore_index=True)
    rows.to_csv(os.path.join(RES, "strict_splits.csv"), index=False)
    dec.to_csv(os.path.join(RES, "strict_decomposition.csv"), index=False)

    out = {}
    print(f"\n{'corpus':38s}{'scaffold':>10}{'document':>10}{'drop':>9}"
          f"{'AUC_W':>9}{'AUC_B':>9}{'gap':>9}{'bridged':>10}")
    print("-" * 104)
    for lab, sub in rows.groupby("corpus", sort=False):
        sc = sub[sub["mode"] == "scaffold"].roc_auc.mean()
        dc = sub[sub["mode"] == "document"]
        de = dec[dec.corpus == lab]
        br = sub[sub["mode"] == "document"].frac_bridged
        w, b = de.auc_within.mean(), de.auc_between.mean()
        print(f"{lab:38s}{sc:10.4f}{dc.roc_auc.mean():10.4f}"
              f"{sc - dc.roc_auc.mean():9.4f}{w:9.4f}{b:9.4f}{b - w:9.4f}"
              f"{br.mean():10.4f}")
        out[lab] = dict(
            n_compounds=int(sub.n_train.iloc[0] + sub.n_test.iloc[0]),
            scaffold=float(sc), document=float(dc.roc_auc.mean()),
            drop=float(sc - dc.roc_auc.mean()),
            auc_within=float(w), auc_between=float(b), gap=float(b - w),
            f_between=float(de.f_between.mean()),
            frac_bridged_mean=float(br.mean()),
            frac_bridged_min=float(br.min()), frac_bridged_max=float(br.max()),
            n_folds=int(len(dc)), direct_all_ok=bool(de.direct_ok.all()),
            # the two arms are paired by seed and drawn from the same corpus,
            # so this counts how often scaffold beats publication rather than
            # testing independent samples
            folds_scaffold_higher=int(sum(
                a > b for a, b in zip(
                    sub[sub["mode"] == "scaffold"].sort_values("rep").roc_auc,
                    dc.sort_values("rep").roc_auc))),
            scaffold_min=float(sub[sub["mode"] == "scaffold"].roc_auc.min()),
            document_max=float(dc.roc_auc.max()))
    json.dump(out, open(os.path.join(RES, "strict.json"), "w"), indent=1)
    print("\nwrote strict_splits.csv, strict_decomposition.csv, strict.json")

if __name__ == "__main__":
    main()
