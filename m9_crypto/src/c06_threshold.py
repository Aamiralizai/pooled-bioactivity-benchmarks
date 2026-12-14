#!/usr/bin/env python3
"""Does the scaffold-vs-document penalty survive a change of activity threshold?

The main CN-MIC result labels a compound active at <= 10 uM. That choice moves
the class balance a long way (16% active at 1 uM, 60% at 50 uM) and could in
principle be what produces the protocol gap rather than the split unit.

This rebuilds the labels from the raw records at five cutoffs -- re-running the
censoring logic each time, because a ">64 uM" record resolves differently
against different thresholds -- and re-runs both splitting protocols on each.
Model is held fixed (ExtraTrees, the configuration the nested selection chose
in most folds) so that only the threshold and the split unit vary.
"""
import os, json, importlib.util, time, warnings
import numpy as np, pandas as pd
from collections import defaultdict
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
M9   = os.path.join(HERE, ".."); ROOT = os.path.join(M9, "..")
OUT  = os.path.join(M9, "results"); M5 = os.path.join(ROOT, "m5_crosskingdom", "data")
ORG  = "Cryptococcus neoformans"
MIC_LIKE = {"MIC", "MIC50", "MIC80", "MIC90", "MIC=>50"}
CUTS = [float(x) for x in os.environ.get("CUTS", "1,5,10,20,50").split(",")]
REPS = int(os.environ.get("REPS", "5"))
NTREE = int(os.environ.get("NTREE", "200"))
FRAC = 0.3

spec = importlib.util.spec_from_file_location("prep", os.path.join(ROOT, "src", "02_prepare.py"))
prep = importlib.util.module_from_spec(spec); spec.loader.exec_module(prep)

def records():
    d = pd.DataFrame([json.loads(l) for l in
        open(os.path.join(ROOT, "data", "raw", "Cryptococcus_neoformans.jsonl")) if l.strip()])
    d["standard_value"] = pd.to_numeric(d["standard_value"], errors="coerce")
    d = d[d.target_organism == ORG]
    d = d[d.standard_type.isin(MIC_LIKE)]
    d = d[d.data_validity_comment.isna()]
    d = d[d.potential_duplicate.isin([0, False, None, np.nan]) | d.potential_duplicate.isna()]
    d = d.dropna(subset=["canonical_smiles", "standard_value"])
    cache = {s: prep.standardize(s) for s in d.canonical_smiles.unique()}
    d["std_smiles"] = d.canonical_smiles.map(lambda s: cache[s][0])
    d["mw"] = d.canonical_smiles.map(lambda s: cache[s][1])
    d = d.dropna(subset=["std_smiles"])
    d["value_um"] = [prep.to_um(v, u, m) for v, u, m in zip(d.standard_value, d.standard_units, d.mw)]
    d = d.dropna(subset=["value_um"]); d = d[(d.value_um > 0) & (d.value_um < 1e7)]
    d["relation"] = d.standard_relation.fillna("=")
    return d[["std_smiles", "value_um", "relation", "document_chembl_id"]].reset_index(drop=True)

def label_at(d, cut):
    def lab(v, r):
        if r in ("=", "~"):  return 1.0 if v <= cut else 0.0
        if r == ">":  return 0.0 if v >= cut else np.nan
        # ">= c" admits a true value of exactly c, which is active,
        # so unlike "> c" it decides nothing at the cutoff itself
        if r == ">=": return 0.0 if v > cut else np.nan
        if r in ("<", "<="): return 1.0 if v <= cut else np.nan
        return np.nan
    e = d.copy()
    e["y"] = [lab(v, r) for v, r in zip(e.value_um, e.relation)]
    e = e.dropna(subset=["y"])
    g = (e.groupby("std_smiles").agg(
            frac=("y", "mean"),
            documents=("document_chembl_id", lambda s: set(s.dropna()))).reset_index())
    g = g[(g.frac <= 0.3) | (g.frac >= 0.7)].copy()
    g["active"] = (g.frac >= 0.7).astype(int)
    g = g[g.documents.map(len) > 0].reset_index(drop=True)
    return g

def split_scaffold(sc, seed):
    gg = defaultdict(list)
    for i, s in enumerate(sc): gg[s].append(i)
    k = list(gg.keys()); np.random.default_rng(seed).shuffle(k)
    tgt = int(round(len(sc) * FRAC)); te = []
    for kk in k:
        if len(te) >= tgt: break
        te.extend(gg[kk])
    te = set(te)
    return np.array([i for i in range(len(sc)) if i not in te]), np.array(sorted(te))

def main():
    t0 = time.time()
    d = records()
    z = np.load(os.path.join(M5, "features.npz"), allow_pickle=True)
    X = z["F"].astype(np.float32)
    idx = {s: i for i, s in enumerate(z["smiles"])}
    scaf = {s: c for s, c in zip(z["smiles"], z["scaffold"])}

    rows = []
    for cut in CUTS:
        g = label_at(d, cut)
        g = g[g.std_smiles.isin(idx)].reset_index(drop=True)
        g["fi"] = g.std_smiles.map(idx); g["scaffold"] = g.std_smiles.map(scaf)
        docs_all = sorted({x for D in g.documents for x in D})
        pos = float(g.active.mean())
        print(f"\ncut {cut:g} uM: {len(g)} compounds, {len(docs_all)} documents, "
              f"{pos:.1%} active", flush=True)
        if pos < 0.02 or pos > 0.98:
            print("  degenerate class balance, skipped", flush=True); continue
        for mode in ("scaffold", "document"):
            for rep in range(REPS):
                if mode == "scaffold":
                    tri, tei = split_scaffold(g.scaffold.tolist(), 1000 + rep)
                    tr, te = g.iloc[tri], g.iloc[tei]
                else:
                    rng = np.random.default_rng(2000 + rep)
                    D = list(docs_all); rng.shuffle(D)
                    strip = set(D[:max(3, int(round(len(D) * FRAC)))])
                    m = g.documents.map(lambda S: bool(S & strip)).values
                    tr, te = g[~m], g[m]
                if te.active.nunique() < 2 or len(te) < 50 or tr.active.nunique() < 2:
                    continue
                mdl = ExtraTreesClassifier(n_estimators=NTREE, min_samples_leaf=1,
                                           n_jobs=-1, random_state=rep)
                mdl.fit(X[tr.fi.values], tr.active.values)
                p = mdl.predict_proba(X[te.fi.values])[:, 1]
                auc = roc_auc_score(te.active.values, p)
                rows.append(dict(cutoff_uM=cut, protocol=mode, rep=rep,
                                 n_compounds=len(g), n_documents=len(docs_all),
                                 active_frac=round(pos, 4), n_test=len(te),
                                 roc_auc=round(auc, 4)))
                print(f"  {mode:9s} rep {rep}  n_test {len(te):5d}  AUC {auc:.4f}",
                      flush=True)

    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, "threshold_protocol.csv"), index=False)
    s = (r.groupby(["cutoff_uM", "protocol"])
           .agg(n_compounds=("n_compounds", "first"), active_frac=("active_frac", "first"),
                roc_auc=("roc_auc", "mean"), sd=("roc_auc", "std"), n_splits=("roc_auc", "size"))
           .reset_index())
    w = s.pivot(index="cutoff_uM", columns="protocol", values="roc_auc")
    w["drop"] = (w["scaffold"] - w["document"]).round(4)
    w = w.round(4).reset_index()
    meta = s.drop_duplicates("cutoff_uM")[["cutoff_uM", "n_compounds", "active_frac"]]
    w = meta.merge(w, on="cutoff_uM")
    w.to_csv(os.path.join(OUT, "threshold_protocol_summary.csv"), index=False)
    print("\n" + "=" * 70)
    print(w.to_string(index=False))
    print(f"\ndrop positive at {(w['drop'] > 0).sum()}/{len(w)} thresholds; "
          f"range {w['drop'].min():+.4f} to {w['drop'].max():+.4f}")
    print(f"\nwrote threshold_protocol_summary.csv  ({time.time()-t0:.0f}s)")

if __name__ == "__main__":
    main()
