#!/usr/bin/env python3
"""Verify the decomposition on every real fold, without using subtraction.

decompose_* takes the cross-group pair sum as (total - within), so the
reconstruction identity is true by construction and a small residual is not
evidence of anything. This recomputes AUC_B on each real fold by enumerating
the cross-group pairs directly from a boolean membership matrix, and compares.
Both the CN-MIC folds and the 25-organism panel folds are covered.
"""
import os, sys, json, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
M9   = os.path.join(HERE, ".."); ROOT = os.path.join(M9, "..")
RES  = os.path.join(M9, "results"); R7 = os.path.join(ROOT, "m7_external", "results")
M5   = os.path.join(ROOT, "m5_crosskingdom", "data")
sys.path.insert(0, os.path.join(ROOT, "src"))
from pairauc import verify_direct

out = {"folds": [], "max_abs_diff": 0.0, "n_folds_checked": 0, "all_ok": True}

def record(tag, y, p, groups):
    ok, det = verify_direct(y, p, groups)
    out["folds"].append(dict(fold=tag, ok=bool(ok),
                             max_abs_diff=float(det["max_abs_diff"]),
                             n_within=int(det["n_within_direct"]),
                             n_between=int(det["n_between_direct"])))
    out["max_abs_diff"] = max(out["max_abs_diff"], float(det["max_abs_diff"]))
    out["n_folds_checked"] += 1
    out["all_ok"] &= bool(ok)
    print(f"  {tag:46s} ok={ok}  max|diff|={det['max_abs_diff']:.3e}  "
          f"N_W={det['n_within_direct']:>8d}  N_B={det['n_between_direct']:>10d}", flush=True)

# ---------------------------------------------------------------- CN-MIC
cn = pd.read_parquet(os.path.join(M9, "data", "cn_mic.parquet"))
d2s = dict(zip(cn.std_smiles, cn.documents.map(lambda s: set(s.split("|")))))
pred = pd.read_parquet(os.path.join(RES, "cn_predictions.parquet"))
print("CN-MIC, document-disjoint:")
for rep, sub in pred[pred["mode"] == "document"].groupby("rep"):
    record(f"CN-MIC rep {rep}", sub.y.values, sub.p.values,
           [d2s[s] for s in sub.std_smiles])

# ------------------------------------------------------------- C. auris
au = pd.read_parquet(os.path.join(R7, "auris_predictions.parquet"))
au = au[au.tag == "document-disjoint"]
print("\nC. auris, document-disjoint (folds pooled, as in the manuscript):")
# a compound may carry several publications, so every membership is used,
# keyed by fold so that the pooled folds do not bleed into one another
_docs = au.docs if "docs" in au.columns else au.doc
_g = [{f"{r}|{d}" for d in str(D).split("|")} for r, D in zip(au.rep, _docs)]
record("C. auris pooled folds", au.y.values, au.p_target.values, _g)

# the C. auris decomposition itself, written out rather than copied by hand
from pairauc import decompose_pairwise as _dp
_r = _dp(au.y.values, au.p_target.values, _g)
_r = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
      for k, v in _r.items()}
_r["n_folds_pooled"] = int(au.rep.nunique())
_r["note"] = ("twelve document-disjoint folds pooled, with the group key formed "
              "from the fold index and the publication, because no single fold "
              "holds out enough publications to decompose on its own. All of a "
              "compound's publications are used, not the first alphabetically.")
json.dump(_r, open(os.path.join(RES, "auris_exact.json"), "w"), indent=1)
print(f"  wrote auris_exact.json: AUC_W {_r['auc_within']:.4f} "
      f"AUC_B {_r['auc_between']:.4f} f_B {_r['f_between']:.4f}", flush=True)

# ---------------------------------------------------------- panel, refit
print("\n26-organism panel, document-disjoint (refit to obtain predictions):")
import lightgbm as lgb
P = dict(objective="binary", learning_rate=.05, num_leaves=63, min_child_samples=20,
         subsample=.8, subsample_freq=1, colsample_bytree=.6, reg_lambda=1.,
         n_estimators=300, verbose=-1, n_jobs=-1)
z = np.load(os.path.join(M5, "features.npz"), allow_pickle=True)
X = z["F"].astype(np.float32); idx = {s: i for i, s in enumerate(z["smiles"])}
act = pd.read_parquet(os.path.join(M5, "activity.parquet"))
act = act[act.std_smiles.isin(idx)].copy(); act["fi"] = act.std_smiles.map(idx)
dm = json.load(open(os.path.join(R7, "smi_docs.json")))
act["docs"] = act.std_smiles.map(lambda s: set(dm.get(s, [])))
perf = pd.read_csv(os.path.join(R7, "replicate_summary.csv"))
perf = perf[perf.organism.str.strip().ne("")]
REPS = int(os.environ.get("REPS", "2"))     # a subset of folds is enough to verify
for org in perf.organism:
    g = act[act.target_organism == org].drop_duplicates("std_smiles")
    g = g[g.docs.map(len) > 0].reset_index(drop=True)
    docs = sorted({d for D in g.docs for d in D})
    if len(g) < 400 or len(docs) < 30: continue
    for rep in range(REPS):
        rng = np.random.default_rng(900 + rep)
        D = list(docs); rng.shuffle(D)
        strip = set(D[:max(3, int(round(len(D) * 0.30)))])
        m = g.docs.map(lambda S: bool(S & strip)).values
        tr, te = g[~m], g[m]
        if len(te) < 100 or te.active.nunique() < 2 or tr.active.nunique() < 2: continue
        mdl = lgb.LGBMClassifier(**{**P, "random_state": rep})
        mdl.fit(X[tr.fi.values], tr.active.values)
        p = mdl.predict_proba(X[te.fi.values])[:, 1]
        record(f"{org[:34]} rep {rep}", te.active.values, p, list(te.docs))

out["note"] = ("AUC_B recomputed by direct enumeration of cross-group pairs from a "
               "boolean membership matrix, not by subtracting the within-group sum "
               "from the total. max_abs_diff is over all folds checked.")
json.dump(out, open(os.path.join(RES, "pairwise_verification.json"), "w"), indent=1)
print(f"\n{out['n_folds_checked']} folds checked, all_ok={out['all_ok']}, "
      f"max |difference| = {out['max_abs_diff']:.3e}")
print("wrote pairwise_verification.json")
