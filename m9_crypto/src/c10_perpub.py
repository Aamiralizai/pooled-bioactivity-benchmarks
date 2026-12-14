#!/usr/bin/env python3
"""Per-publication AUCs, with the uncertainty that makes them readable.

The manuscript reported "64 of 189 held-out publications below chance". A raw
count treats a publication with 4 positives and 80 negatives as equal evidence
to one with 60 and 60, and the first is nearly uninformative. This writes the
full per-publication table -- compounds, positives, negatives, AUC and a
bootstrap interval -- so the distribution can be read instead of the count,
and recomputes the below-chance figure restricted to publications whose
interval excludes 0.5.
"""
import os, json, sys, hashlib, warnings
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
M9   = os.path.join(HERE, ".."); RES = os.path.join(M9, "results")
NBOOT = int(os.environ.get("NBOOT", "600"))
MINN = 20

def boot_ci(y, p, n=NBOOT, seed=0):
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1); neg = np.flatnonzero(y == 0)
    if len(pos) == 0 or len(neg) == 0: return (np.nan, np.nan)
    out = np.empty(n)
    for b in range(n):
        i = np.concatenate([rng.choice(pos, len(pos), True), rng.choice(neg, len(neg), True)])
        yy = y[i]
        out[b] = roc_auc_score(yy, p[i]) if len(np.unique(yy)) > 1 else np.nan
    out = out[np.isfinite(out)]
    return (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)))

cn = pd.read_parquet(os.path.join(M9, "data", "cn_mic.parquet"))
cn["docs"] = cn.documents.map(lambda s: s.split("|"))
d2s = dict(zip(cn.std_smiles, cn.docs))
pred = pd.read_parquet(os.path.join(RES, "cn_predictions.parquet"))
pred = pred[pred["mode"] == "document"]

rows = []
for rep, sub in pred.groupby("rep"):
    e = sub.assign(doc=[d2s[s] for s in sub.std_smiles]).explode("doc")
    for doc, s in e.groupby("doc"):
        npos = int(s.y.sum()); nneg = int((1 - s.y).sum())
        if len(s) < MINN or npos == 0 or nneg == 0: continue
        auc = roc_auc_score(s.y.values, s.p.values)
        # a stable seed: Python's str hash is salted per process, so hash() here
        # would make the intervals irreproducible between runs
        seed = int(hashlib.sha256(f"{doc}|{rep}".encode()).hexdigest()[:8], 16)
        lo, hi = boot_ci(s.y.values, s.p.values, seed=seed)
        rows.append(dict(publication=doc, fold=int(rep), n=len(s), n_positive=npos,
                         n_negative=nneg, active_frac=round(npos / len(s), 3),
                         roc_auc=round(auc, 4), ci_low=round(lo, 4), ci_high=round(hi, 4),
                         ci_width=round(hi - lo, 4),
                         below_chance=bool(auc < 0.5),
                         below_chance_significant=bool(hi < 0.5),
                         above_chance_significant=bool(lo > 0.5)))

t = pd.DataFrame(rows).sort_values(["fold", "roc_auc"])
t.to_csv(os.path.join(RES, "cn_per_paper_ci.csv"), index=False)

n = len(t)
out = dict(
    n_bootstrap=NBOOT,
    n_evaluable=n,
    median_auc=round(float(t.roc_auc.median()), 4),
    iqr=[round(float(t.roc_auc.quantile(.25)), 4), round(float(t.roc_auc.quantile(.75)), 4)],
    median_ci_width=round(float(t.ci_width.median()), 4),
    n_below_chance=int(t.below_chance.sum()),
    frac_below_chance=round(float(t.below_chance.mean()), 4),
    n_below_chance_significant=int(t.below_chance_significant.sum()),
    frac_below_chance_significant=round(float(t.below_chance_significant.mean()), 4),
    n_above_chance_significant=int(t.above_chance_significant.sum()),
    frac_above_chance_significant=round(float(t.above_chance_significant.mean()), 4),
    n_indeterminate=int((~t.below_chance_significant & ~t.above_chance_significant).sum()),
    median_n=int(t.n.median()), median_positives=int(t.n_positive.median()),
)
# does a publication's AUC depend on how many compounds it contributes?
from scipy import stats
r = stats.spearmanr(t.n, t.roc_auc)
out["spearman_n_vs_auc"] = round(float(r.statistic), 4)
out["spearman_n_vs_auc_p"] = float(r.pvalue)
json.dump(out, open(os.path.join(RES, "cn_per_paper_ci.json"), "w"), indent=1)

print(f"{n} evaluable held-out publications (>= {MINN} compounds, both classes)")
for k, v in out.items(): print(f"  {k:32s} {v}")
print(f"\nmedian 95% CI width is {out['median_ci_width']:.2f} AUC units, so most")
print("individual publication AUCs are individually uninformative; the")
print("distribution is the readable quantity, not the count below 0.5.")
print("\nwrote cn_per_paper_ci.csv")
