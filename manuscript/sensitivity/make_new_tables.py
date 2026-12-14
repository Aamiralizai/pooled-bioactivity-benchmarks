#!/usr/bin/env python3
"""Build Table S20 from the JSON its analysis script wrote.

S21 is now written directly by descriptor_baseline.py, which had to own
it once all three arms were refitted under one model regime, and S22 to
S28 are written by their own scripts. Only S20 is assembled here.
"""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "tables"
OUT.mkdir(exist_ok=True)

a = json.load(open(HERE / "auc_w_by_protocol.json"))
folds = pd.read_csv(HERE / "auc_w_by_protocol.csv")
rows = []
for mode, label in (("document", "study-disjoint"),
                    ("scaffold", "scaffold-disjoint")):
    v, f = a[mode], folds[folds["mode"] == mode]
    rows.append(dict(protocol=label, folds=int(v["folds"]),
                     pooled=round(v["pooled"], 4),
                     AUC_W=round(v["AUC_W"], 4),
                     AUC_W_sd=round(f.auc_w.std(), 4),
                     AUC_B=round(v["AUC_B"], 4),
                     f_B=round(v["f_B"], 4),
                     within_pairs_per_fold=int(round(v["within_pairs"]))))
s20 = pd.DataFrame(rows)
s20.to_csv(OUT / "table_S20_within_by_protocol.csv", index=False)
print(f"Table S20  ({len(s20)} rows, {len(s20.columns)} columns)")
print(s20.to_string(index=False))
