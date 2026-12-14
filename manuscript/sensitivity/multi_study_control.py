#!/usr/bin/env python3
"Is the strict split's wider gap a selection effect?"
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pairauc import decompose_pairwise                      # noqa: E402

PRED = pd.read_parquet(os.path.join(ROOT, "m9_crypto", "results",
                                    "cn_predictions.parquet"))
CN = pd.read_parquet(os.path.join(ROOT, "m9_crypto", "data", "cn_mic.parquet"))
DOCS = dict(zip(CN.std_smiles, CN.documents))
NDOC = dict(zip(CN.std_smiles, CN.n_documents))
MW = dict(zip(CN.std_smiles, CN.mw))

rows = []
for rep, g in PRED[PRED["mode"] == "document"].groupby("rep"):
    g = g.copy()
    g["n_doc"] = g.std_smiles.map(NDOC)
    for label, sub in (("all test compounds", g),
                       ("single-study compounds", g[g.n_doc == 1]),
                       ("multi-study compounds", g[g.n_doc > 1])):
        if sub.y.nunique() < 2 or len(sub) < 25:
            continue
        r = decompose_pairwise(sub.y.values, sub.p.values,
                               [set(DOCS[s].split("|")) for s in sub.std_smiles])
        rows.append(dict(subset=label, rep=int(rep), n=len(sub),
                         active_frac=float(sub.y.mean()),
                         pooled=r["pooled"], auc_w=r["auc_within"],
                         auc_b=r["auc_between"], f_b=r["f_between"],
                         n_w=r["n_within"]))

d = pd.DataFrame(rows)
s = d.groupby("subset").agg(
    folds=("rep", "size"), compounds=("n", "mean"),
    active_frac=("active_frac", "mean"), pooled=("pooled", "mean"),
    AUC_W=("auc_w", "mean"), AUC_B=("auc_b", "mean"),
    f_B=("f_b", "mean"), within_pairs=("n_w", "mean"))
s["gap"] = s.AUC_B - s.AUC_W
order = ["all test compounds", "single-study compounds", "multi-study compounds"]
s = s.loc[[o for o in order if o in s.index]].round(4)
print(s.to_string())

# The workbook reports a fold count for the gap alongside the mean AUCs.
table = s.drop(columns="within_pairs").copy()
positive = d.auc_b.gt(d.auc_w).groupby(d.subset).sum()
table["gap_positive_folds"] = [f"{positive[subset]} of {count}"
                               for subset, count in table.folds.items()]
(HERE / "tables").mkdir(exist_ok=True)
table.to_csv(HERE / "tables/table_S23_multi_study_control.csv")

print("\nis the gap present in both halves?")
for lab in ("single-study compounds", "multi-study compounds"):
    sub = d[d.subset == lab]
    gap = sub.auc_b - sub.auc_w
    w = stats.wilcoxon(gap) if len(gap) > 5 else None
    print(f"  {lab:24s} gap {gap.mean():+.3f}  positive in "
          f"{(gap > 0).sum()} of {len(gap)} folds"
          + (f", Wilcoxon p = {w.pvalue:.4f}" if w else ""))

print("\nare single-study compounds the harder chemistry?")
cn = CN.copy()
cn["multi"] = cn.n_documents > 1
for col, name in (("mw", "molecular weight"), ("n_records", "records per compound"),
                  ("active", "active fraction"), ("n_assays", "assays per compound")):
    a = cn.loc[~cn.multi, col].astype(float)
    b = cn.loc[cn.multi, col].astype(float)
    u = stats.mannwhitneyu(a, b)
    print(f"  {name:22s} single {a.mean():8.3f}   multi {b.mean():8.3f}   "
          f"Mann-Whitney p = {u.pvalue:.2e}")

d.to_csv(HERE / "multi_study_control_folds.csv", index=False)
out = {k: {c: float(v) for c, v in s.loc[k].items()} for k in s.index}
out["n_single"] = int((~cn.multi).sum())
out["n_multi"] = int(cn.multi.sum())
json.dump(out, open(HERE / "multi_study_control.json", "w"), indent=1)
print(f"\ncorpus: {out['n_single']:,} single-study and {out['n_multi']:,} "
      f"multi-study compounds")
print("wrote multi_study_control.json")
