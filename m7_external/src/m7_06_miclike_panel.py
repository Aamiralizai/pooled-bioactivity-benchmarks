#!/usr/bin/env python3
"""The scaffold-vs-publication comparison on a homogeneous endpoint subset.

The 26-organism panel keeps every reported endpoint, because imposing one
endpoint vocabulary across bacteria, fungi and protozoa removes organisms
rather than harmonising them. That leaves a confound worth closing: a source
publication also carries an endpoint type and a reporting convention, so
document identity might partly be identifying the endpoint rather than the
provenance.

This rebuilds the panel restricted to MIC-like endpoints only (MIC, MIC50,
MIC80, MIC90, MIC=>50) and re-runs the identical scaffold-vs-document
comparison on whichever organisms still clear the eligibility bar. If the
penalty survives on homogeneous data, endpoint heterogeneity is not what
produces it, and the full panel stands as broad external replication.

Standardised structures are cached to disk, because the expensive step is
re-standardising ~125k structures rather than the models.
"""
import os, sys, json, glob, time, pickle, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from collections import defaultdict
from scipy import stats
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
M7   = os.path.join(HERE, ".."); ROOT = os.path.join(M7, "..")
RES  = os.path.join(M7, "results"); M5 = os.path.join(ROOT, "m5_crosskingdom", "data")
sys.path.insert(0, os.path.join(ROOT, "src"))
from pairauc import decompose_pairwise

MIC_LIKE = {"MIC", "MIC50", "MIC80", "MIC90", "MIC=>50"}
ACTIVE_UM = 10.0
REPS = int(os.environ.get("REPS", "4")); FRAC = 0.30
MIN_CPD = int(os.environ.get("MIN_CPD", "400")); MIN_DOC = int(os.environ.get("MIN_DOC", "30"))
CACHE = os.path.join(RES, "std_cache.pkl")
P = dict(objective="binary", learning_rate=.05, num_leaves=63, min_child_samples=20,
         subsample=.8, subsample_freq=1, colsample_bytree=.6, reg_lambda=1.,
         n_estimators=300, verbose=-1, n_jobs=-1)

import importlib.util
spec = importlib.util.spec_from_file_location("prep", os.path.join(ROOT, "src", "02_prepare.py"))
prep = importlib.util.module_from_spec(spec); spec.loader.exec_module(prep)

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
    t0 = time.time()
    files = (glob.glob(os.path.join(ROOT, "data", "raw", "*.jsonl")) +
             glob.glob(os.path.join(ROOT, "m4_bacteria", "data", "*.jsonl")))
    print(f"reading {len(files)} raw files ...", flush=True)
    recs = []
    for f in files:
        for line in open(f):
            line = line.strip()
            if not line: continue
            try: r = json.loads(line)
            except Exception: continue
            if r.get("standard_type") in MIC_LIKE:
                recs.append(r)
    d = pd.DataFrame(recs)
    print(f"  MIC-like records: {len(d)}", flush=True)
    d["standard_value"] = pd.to_numeric(d["standard_value"], errors="coerce")
    d = d[d.data_validity_comment.isna()]
    d = d.dropna(subset=["canonical_smiles", "standard_value"])

    cache = pickle.load(open(CACHE, "rb")) if os.path.exists(CACHE) else {}
    todo = [s for s in d.canonical_smiles.unique() if s not in cache]
    print(f"  standardizing {len(todo)} new structures "
          f"({len(cache)} cached) ...", flush=True)
    for i, s in enumerate(todo):
        cache[s] = prep.standardize(s)
        if i and i % 20000 == 0:
            print(f"    {i}/{len(todo)}", flush=True)
            pickle.dump(cache, open(CACHE, "wb"))
    pickle.dump(cache, open(CACHE, "wb"))

    d["std_smiles"] = d.canonical_smiles.map(lambda s: cache[s][0])
    d["mw"] = d.canonical_smiles.map(lambda s: cache[s][1])
    d = d.dropna(subset=["std_smiles"])
    d["um"] = [prep.to_um(v, u, m) for v, u, m in zip(d.standard_value, d.standard_units, d.mw)]
    d = d.dropna(subset=["um"]); d = d[(d.um > 0) & (d.um < 1e7)]
    rel = d.standard_relation.fillna("=")
    def lab(v, r):
        if r in ("=", "~"):  return 1.0 if v <= ACTIVE_UM else 0.0
        if r == ">":  return 0.0 if v >= ACTIVE_UM else np.nan
        # ">= c" admits a true value of exactly c, which is active,
        # so unlike "> c" it decides nothing at the cutoff itself
        if r == ">=": return 0.0 if v > ACTIVE_UM else np.nan
        if r in ("<", "<="): return 1.0 if v <= ACTIVE_UM else np.nan
        return np.nan
    d["a"] = [lab(v, r) for v, r in zip(d.um, rel)]
    d = d.dropna(subset=["a"])

    agg = (d.groupby(["std_smiles", "target_organism"])
             .agg(frac=("a", "mean"),
                  docs=("document_chembl_id", lambda s: set(s.dropna()))).reset_index())
    agg = agg[(agg.frac <= 0.3) | (agg.frac >= 0.7)].copy()
    agg["active"] = (agg.frac >= 0.7).astype(int)
    agg = agg[agg.docs.map(len) > 0]
    print(f"  MIC-like panel: {len(agg)} compound-organism pairs, "
          f"{agg.std_smiles.nunique()} compounds, "
          f"{agg.target_organism.nunique()} organisms", flush=True)

    z = np.load(os.path.join(M5, "features.npz"), allow_pickle=True)
    X = z["F"].astype(np.float32); idx = {s: i for i, s in enumerate(z["smiles"])}
    scaf = {s: c for s, c in zip(z["smiles"], z["scaffold"])}
    agg = agg[agg.std_smiles.isin(idx)].copy()
    agg["fi"] = agg.std_smiles.map(idx); agg["scaffold"] = agg.std_smiles.map(scaf)
    print(f"  with features: {len(agg)} pairs", flush=True)

    cnt = agg.groupby("target_organism").agg(
        n=("std_smiles", "nunique"),
        ndoc=("docs", lambda S: len({x for D in S for x in D})),
        pos=("active", "mean"))
    elig = cnt[(cnt.n >= MIN_CPD) & (cnt.ndoc >= MIN_DOC) & (cnt.pos > .05) & (cnt.pos < .95)]
    elig = elig.sort_values("n", ascending=False)
    print(f"\neligible on MIC-like only: {len(elig)} organisms\n{elig.round(3).to_string()}\n",
          flush=True)

    rows = []
    for org in elig.index:
        g = agg[agg.target_organism == org].drop_duplicates("std_smiles").reset_index(drop=True)
        docs = sorted({x for D in g.docs for x in D})
        for mode in ("scaffold", "document"):
            for rep in range(REPS):
                if mode == "scaffold":
                    tri, tei = split_groups(g.scaffold.tolist(), FRAC, 700 + rep)
                    tr, te = g.iloc[tri], g.iloc[tei]
                else:
                    rng = np.random.default_rng(900 + rep)
                    D = list(docs); rng.shuffle(D)
                    strip = set(D[:max(3, int(round(len(D) * FRAC)))])
                    m = g.docs.map(lambda S: bool(S & strip)).values
                    tr, te = g[~m], g[m]
                if len(te) < 100 or te.active.nunique() < 2 or tr.active.nunique() < 2:
                    continue
                mdl = lgb.LGBMClassifier(**{**P, "random_state": rep})
                mdl.fit(X[tr.fi.values], tr.active.values)
                p = mdl.predict_proba(X[te.fi.values])[:, 1]
                rec = dict(organism=org, mode=mode, rep=rep, n_test=len(te),
                           roc_auc=roc_auc_score(te.active.values, p))
                if mode == "document":
                    r = decompose_pairwise(te.active.values, p, list(te.docs))
                    if r:
                        rec.update(auc_within=r["auc_within"], auc_between=r["auc_between"],
                                   f_between=r["f_between"], residual=r["residual"])
                rows.append(rec)
        q = pd.DataFrame([x for x in rows if x["organism"] == org])
        sc = q[q["mode"] == "scaffold"].roc_auc.mean(); dc = q[q["mode"] == "document"].roc_auc.mean()
        print(f"  {org[:30]:30s} scaffold {sc:.3f}  document {dc:.3f}  drop {sc-dc:+.3f}",
              flush=True)

    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(RES, "miclike_panel.csv"), index=False)
    s = (r.pivot_table(index="organism", columns="mode", values="roc_auc", aggfunc="mean"))
    s["drop"] = s["scaffold"] - s["document"]
    dw = r[r["mode"] == "document"].groupby("organism")[["auc_within", "auc_between", "f_between"]].mean()
    s = s.join(dw).sort_values("drop", ascending=False)
    s.round(4).to_csv(os.path.join(RES, "miclike_panel_summary.csv"))
    print("\n" + "=" * 92)
    print(s.round(4).to_string())
    w = stats.wilcoxon(s["scaffold"] - s["document"])
    out = dict(n_organisms=int(len(s)),
               scaffold=float(s["scaffold"].mean()), document=float(s["document"].mean()),
               drop=float(s["drop"].mean()), drop_min=float(s["drop"].min()),
               drop_max=float(s["drop"].max()), drop_wins=int((s["drop"] > 0).sum()),
               drop_p=float(w.pvalue),
               auc_within=float(s.auc_within.mean()), auc_between=float(s.auc_between.mean()),
               f_between=float(s.f_between.mean()),
               gap=float((s.auc_between - s.auc_within).mean()),
               gap_wins=int((s.auc_between > s.auc_within).sum()),
               organisms=list(s.index))
    json.dump(out, open(os.path.join(RES, "miclike_panel.json"), "w"), indent=1)
    print()
    for k, v in out.items():
        print(f"  {k:16s} {v if not isinstance(v, float) else round(v, 5)}")
    print(f"\nwrote miclike_panel_summary.csv  ({time.time()-t0:.0f}s)")

if __name__ == "__main__":
    main()
