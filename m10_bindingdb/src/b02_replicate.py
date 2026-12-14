#!/usr/bin/env python3
"""The panel comparison and the exact decomposition, run on BindingDB.

Same protocol as the 26-organism ChEMBL panel. Same structure standardization,
same fixed LightGBM, same 30% of the grouping unit held out, same minimum test
size, scaffold-disjoint against study-disjoint, then the exact pairwise
decomposition of the study-disjoint metric.

Three things differ, deliberately. The database is BindingDB rather than
ChEMBL, with ChEMBL-sourced rows excluded. The endpoint is protein-target
potency rather than whole-cell growth inhibition. The grouping unit is the
PubMed identifier rather than the ChEMBL document identifier.

The representation is the panel's. Compounds are described by the 2,048-bit
ECFP4 fingerprint plus the same 11 RDKit descriptors the ChEMBL panel uses,
giving 2,059 features, built here through src/panel_features.py so that the
two sides of the paper cannot drift apart. The standardizer here also discards
carbon-free structures, which the panel does not. That is a property of the
corpus rather than of the contrast, because both protocols within this module
see the same compounds and the same features.
"""
import os, sys, json, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from collections import defaultdict
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
M10  = os.path.join(HERE, ".."); ROOT = os.path.join(M10, "..")
DATA = os.path.join(M10, "data"); RES = os.path.join(M10, "results")
sys.path.insert(0, os.path.join(ROOT, "src"))
from pairauc import decompose_pairwise, verify_direct
import importlib.util
from panel_features import panel_matrix
spec = importlib.util.spec_from_file_location("feat", os.path.join(ROOT, "src", "03_features.py"))
feat = importlib.util.module_from_spec(spec); spec.loader.exec_module(feat)

REPS = int(os.environ.get("REPS", "6")); FRAC = 0.30
# Minimum test-fold size. 25 is the value the 26-organism ChEMBL panel uses. A
# larger value is not neutral here: it removes study-disjoint folds and no
# scaffold-disjoint ones, because publication splitting produces the smaller
# test sets, so it would prune the two arms of the contrast unequally.
MIN_TEST = int(os.environ.get("MIN_TEST", "25"))
P = dict(objective="binary", learning_rate=.05, num_leaves=63, min_child_samples=20,
         subsample=.8, subsample_freq=1, colsample_bytree=.6, reg_lambda=1.,
         n_estimators=300, verbose=-1, n_jobs=-1)

def split_groups(groups, frac, seed):
    g = defaultdict(list)
    for i, s in enumerate(groups): g[s].append(i)
    k = list(g.keys()); np.random.default_rng(seed).shuffle(k)
    tgt = int(round(len(groups) * frac)); te = []
    for kk in k:
        if len(te) >= tgt: break
        te.extend(g[kk])
    te = set(te)
    return (np.array([i for i in range(len(groups)) if i not in te]),
            np.array(sorted(te)))

def main():
    g = pd.read_parquet(os.path.join(DATA, "bindingdb_panel.parquet"))
    g["pmids"] = g.pmids.map(lambda s: set(s.split("|")))
    print(f"BindingDB panel: {len(g):,} compound-target pairs, "
          f"{g.std_smiles.nunique():,} compounds, {g.uniprot.nunique()} targets", flush=True)

    smi = sorted(g.std_smiles.unique())
    print(f"featurizing {len(smi):,} compounds ...", flush=True)
    fps, desc, ok = feat.featurize(smi)
    # the panel's 11 descriptors, not the 15 of src/03_features.py, so that
    # the replication changes the database and the endpoint but not the
    # representation
    X = panel_matrix(fps, desc, list(feat._dfun.keys()))
    idx = {s: i for i, s in enumerate(smi)}
    scaf = {s: feat.scaffold(s) for s in smi}
    g = g[g.std_smiles.map(lambda s: ok[idx[s]])].copy()
    g["fi"] = g.std_smiles.map(idx); g["scaffold"] = g.std_smiles.map(scaf)
    print(f"  {X.shape[1]} features, {len(g):,} pairs retained", flush=True)

    rows, dec, preds = [], [], []
    for tgt in g.uniprot.unique():
        t = g[g.uniprot == tgt].drop_duplicates("std_smiles").reset_index(drop=True)
        docs = sorted({p for P in t.pmids for p in P})
        if len(t) < 400 or len(docs) < 30: continue
        for mode in ("scaffold", "document"):
            for rep in range(REPS):
                if mode == "scaffold":
                    tri, tei = split_groups(t.scaffold.tolist(), FRAC, 700 + rep)
                    tr, te = t.iloc[tri], t.iloc[tei]
                else:
                    rng = np.random.default_rng(900 + rep)
                    D = list(docs); rng.shuffle(D)
                    strip = set(D[:max(3, int(round(len(D) * FRAC)))])
                    m = t.pmids.map(lambda S: bool(S & strip)).values
                    tr, te = t[~m], t[m]
                if len(te) < MIN_TEST or te.active.nunique() < 2 or tr.active.nunique() < 2:
                    continue
                mdl = lgb.LGBMClassifier(**{**P, "random_state": rep})
                mdl.fit(X[tr.fi.values], tr.active.values)
                p = mdl.predict_proba(X[te.fi.values])[:, 1]
                auc = roc_auc_score(te.active.values, p)
                rows.append(dict(uniprot=tgt, mode=mode, rep=rep,
                                 n_train=len(tr), n_test=len(te),
                                 pos=round(float(te.active.mean()), 4),
                                 roc_auc=auc))
                if mode == "document":
                    preds.append(pd.DataFrame(dict(
                        uniprot=tgt, rep=rep, y=te.active.values, p=p,
                        pmids=["|".join(sorted(S)) for S in te.pmids])))
                    r = decompose_pairwise(te.active.values, p, list(te.pmids))
                    if r:
                        dec.append(dict(uniprot=tgt, rep=rep, pooled=r["pooled"],
                                        auc_within=r["auc_within"],
                                        auc_between=r["auc_between"],
                                        f_within=r["f_within"], f_between=r["f_between"],
                                        n_within=r["n_within"], n_between=r["n_between"],
                                        residual=r["residual"]))
                        if rep == 0:
                            okv, det = verify_direct(te.active.values, p, list(te.pmids))
                            dec[-1]["direct_ok"] = bool(okv)
                            dec[-1]["direct_maxdiff"] = float(det["max_abs_diff"])
        q = pd.DataFrame([x for x in rows if x["uniprot"] == tgt])
        if len(q):
            sc = q[q["mode"] == "scaffold"].roc_auc.mean()
            dc = q[q["mode"] == "document"].roc_auc.mean()
            dq = pd.DataFrame([x for x in dec if x["uniprot"] == tgt])
            print(f"  {tgt}  scaffold {sc:.3f}  document {dc:.3f}  drop {sc-dc:+.3f}"
                  f"   AUC_W {dq.auc_within.mean():.3f}  AUC_B {dq.auc_between.mean():.3f}"
                  f"  f_B {dq.f_between.mean():.4f}", flush=True)

    r = pd.DataFrame(rows); d = pd.DataFrame(dec)
    r.to_csv(os.path.join(RES, "bindingdb_splits.csv"), index=False)
    d.to_csv(os.path.join(RES, "bindingdb_decomposition.csv"), index=False)
    # held-out predictions, kept so uncertainty can be estimated by resampling
    # publications rather than by treating the overlapping folds as independent
    pd.concat(preds, ignore_index=True).to_parquet(
        os.path.join(RES, "bindingdb_predictions.parquet"), index=False)

    s = r.pivot_table(index="uniprot", columns="mode", values="roc_auc", aggfunc="mean")
    s["drop"] = s["scaffold"] - s["document"]
    ds = d.groupby("uniprot")[["pooled", "auc_within", "auc_between", "f_between"]].mean()
    s = s.join(ds).sort_values("drop", ascending=False)
    s.round(4).to_csv(os.path.join(RES, "bindingdb_summary.csv"))
    print("\n" + "=" * 96); print(s.round(4).to_string())

    # No test across targets. Some target pairs share nearly all of their
    # compounds, so the twenty are not twenty independent observations. The
    # counts below are descriptive. Interval estimates come from resampling
    # held-out publications within a target, in b04_uncertainty.py.
    out = dict(
        database="BindingDB (ChEMBL-sourced rows excluded)",
        endpoint="protein-target Ki/IC50/Kd", group_unit="PMID",
        n_targets=int(len(s)),
        scaffold=float(s["scaffold"].mean()), document=float(s["document"].mean()),
        drop=float(s["drop"].mean()), drop_min=float(s["drop"].min()),
        drop_max=float(s["drop"].max()), drop_wins=int((s["drop"] > 0).sum()),
        auc_within=float(s.auc_within.mean()), auc_between=float(s.auc_between.mean()),
        f_between=float(s.f_between.mean()),
        f_between_min=float(s.f_between.min()), f_between_max=float(s.f_between.max()),
        gap=float((s.auc_between - s.auc_within).mean()),
        gap_wins=int((s.auc_between > s.auc_within).sum()),
        within_min=float(s.auc_within.min()), within_max=float(s.auc_within.max()),
        within_min_target=str(s.auc_within.idxmin()), within_max_target=str(s.auc_within.idxmax()),
        pooled_vs_between_r=float(np.corrcoef(s.pooled, s.auc_between)[0, 1]),
        max_residual=float(d.residual.max()),
        direct_checks=int(d.get("direct_ok", pd.Series(dtype=bool)).sum()),
        direct_all_ok=bool(d.get("direct_ok", pd.Series([True])).all()),
    )
    json.dump(out, open(os.path.join(RES, "bindingdb.json"), "w"), indent=1)
    print()
    for k, v in out.items():
        print(f"  {k:24s} {round(v, 5) if isinstance(v, float) else v}")

if __name__ == "__main__":
    main()
