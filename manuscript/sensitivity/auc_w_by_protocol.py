#!/usr/bin/env python3
'What is the within-study AUC when the model HAS seen the study?'
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pairauc import decompose_pairwise                      # noqa: E402

PRED = pd.read_parquet(os.path.join(ROOT, "m9_crypto", "results",
                                    "cn_predictions.parquet"))
CN = pd.read_parquet(os.path.join(ROOT, "m9_crypto", "data", "cn_mic.parquet"))
DOCS = dict(zip(CN.std_smiles, CN.documents))


def groups_for(smis):
    return [set(DOCS[s].split("|")) for s in smis]


rows = []
for mode in ("scaffold", "document"):
    sub = PRED[PRED["mode"] == mode]
    for rep, g in sub.groupby("rep"):
        if g.y.nunique() < 2:
            continue
        r = decompose_pairwise(g.y.values, g.p.values, groups_for(g.std_smiles))
        rows.append(dict(mode=mode, rep=int(rep), n=len(g),
                         pooled=r["pooled"], auc_w=r["auc_within"],
                         auc_b=r["auc_between"], f_w=r["f_within"],
                         f_b=r["f_between"], n_w=r["n_within"]))

d = pd.DataFrame(rows)
summ = d.groupby("mode").agg(
    folds=("rep", "size"), pooled=("pooled", "mean"),
    AUC_W=("auc_w", "mean"), AUC_B=("auc_b", "mean"),
    f_B=("f_b", "mean"), within_pairs=("n_w", "mean")).round(4)
print(summ.to_string())
print()

sc, dc = summ.loc["scaffold"], summ.loc["document"]
print(f"  within-study AUC, study held out      {dc.AUC_W:.3f}")
print(f"  within-study AUC, study seen in train {sc.AUC_W:.3f}")
print(f"  difference                            {sc.AUC_W - dc.AUC_W:+.3f}")
print()
print(f"  cross-study AUC, study held out       {dc.AUC_B:.3f}")
print(f"  cross-study AUC, study seen in train  {sc.AUC_B:.3f}")
print(f"  difference                            {sc.AUC_B - dc.AUC_B:+.3f}")
print()
print("  gap AUC_B - AUC_W")
print(f"    study-disjoint    {dc.AUC_B - dc.AUC_W:+.3f}")
print(f"    scaffold-disjoint {sc.AUC_B - sc.AUC_W:+.3f}")

# paired by fold, since the folds are different partitions
piv = d.pivot(index="rep", columns="mode", values="auc_w")
from scipy import stats
w = stats.wilcoxon(piv["scaffold"], piv["document"])
print(f"\n  paired over 10 folds, Wilcoxon p = {w.pvalue:.4f}, "
      f"scaffold higher in {(piv['scaffold'] > piv['document']).sum()} of {len(piv)}")

d.to_csv(HERE / "auc_w_by_protocol.csv", index=False)
json.dump({m: {k: float(v) for k, v in summ.loc[m].items()} for m in summ.index},
          open(HERE / "auc_w_by_protocol.json", "w"), indent=1)
print("\nwrote auc_w_by_protocol.csv and .json")
