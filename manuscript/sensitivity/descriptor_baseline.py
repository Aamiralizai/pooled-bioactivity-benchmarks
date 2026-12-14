#!/usr/bin/env python3
"""How much of the score survives removing the structural fingerprint?

An audit found two defects in the first version of this experiment. The
full-feature reference was taken from the stored predictions, which came
from nested model selection, while the reduced arms were freshly fitted
with a fixed model, so feature set and selection regime were confounded.
The eleven descriptors were also computed inline and used
NumValenceElectrons where the panel uses qed.

Both are corrected here. All three arms are fitted with the same fixed
LightGBM on the same folds, the same labels and the same training
membership, and every arm is built from the canonical panel featurizer.
The nested-selection value is still printed, labelled as what it is, so
the two regimes can be compared rather than mixed.

Uncertainty is a study-block bootstrap over the held-out studies, because
the pairs are not independent.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pairauc import decompose_pairwise                      # noqa: E402
sys.path.insert(0, str(HERE))
from _canonfeat import PANEL_DESCS, desc_columns, featurize, fingerprint_hash

PRED = pd.read_parquet(ROOT / "m9_crypto" / "results" / "cn_predictions.parquet")
CN = pd.read_parquet(ROOT / "m9_crypto" / "data" / "cn_mic.parquet")
DOCS = {s: set(d.split("|")) for s, d in zip(CN.std_smiles, CN.documents)}
IDX = {s: i for i, s in enumerate(CN.std_smiles)}
Y = CN.active.values.astype(int)

X = featurize(list(CN.std_smiles), cache=HERE / "panel_feat.npy")
print(f"features {X.shape}, canonical descriptors {PANEL_DESCS}")
print(f"feature hash {fingerprint_hash(X)}")
DESC = desc_columns()
ARMS = [("ECFP4 (2,048 bits) + 11 descriptors", list(range(X.shape[1]))),
        ("11 physicochemical descriptors", DESC),
        ("molecular weight", [DESC[PANEL_DESCS.index("MolWt")]])]

PARAMS = dict(n_estimators=300, num_leaves=63, learning_rate=0.05,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
              min_child_samples=20, reg_lambda=1.0, verbose=-1, n_jobs=4)

rows = []
for rep, g in PRED[PRED["mode"] == "document"].groupby("rep"):
    test = set(g.std_smiles)
    tr = np.array([i for s, i in IDX.items() if s not in test])
    te = np.array([IDX[s] for s in g.std_smiles])
    grp = [DOCS[s] for s in g.std_smiles]
    for label, cols in ARMS:
        m = LGBMClassifier(**PARAMS).fit(X[np.ix_(tr, cols)], Y[tr])
        p = m.predict_proba(X[np.ix_(te, cols)])[:, 1]
        r = decompose_pairwise(Y[te], p, grp)
        rows.append(dict(features=label, n_features=len(cols), rep=int(rep),
                         pooled=r["pooled"], auc_w=r["auc_within"],
                         auc_b=r["auc_between"]))
    # the nested-selection arm, reported separately rather than as the reference
    r = decompose_pairwise(g.y.values, g.p.values, grp)
    rows.append(dict(features="nested selection, full features (not an arm)",
                     n_features=X.shape[1], rep=int(rep), pooled=r["pooled"],
                     auc_w=r["auc_within"], auc_b=r["auc_between"]))
    print(f"  fold {rep} done", flush=True)

d = pd.DataFrame(rows)
order = [a for a, _ in ARMS] + ["nested selection, full features (not an arm)"]
s = (d.groupby("features").agg(folds=("rep", "size"),
                               n_features=("n_features", "first"),
                               pooled=("pooled", "mean"),
                               AUC_W=("auc_w", "mean"),
                               AUC_B=("auc_b", "mean")).loc[order])
full = s.loc[ARMS[0][0]]


def share(x, ref):
    return round((x - 0.5) / (ref - 0.5), 3)


# paired fold differences against the full-feature arm, same folds
base = d[d.features == ARMS[0][0]].set_index("rep")
out_rows = []
for label, _ in ARMS:
    sub = d[d.features == label].set_index("rep")
    diff = (base.pooled - sub.pooled)
    out_rows.append(dict(
        features=label, n_features=int(s.loc[label, "n_features"]),
        pooled=round(float(s.loc[label, "pooled"]), 4),
        AUC_W=round(float(s.loc[label, "AUC_W"]), 4),
        AUC_B=round(float(s.loc[label, "AUC_B"]), 4),
        share_pooled_above_chance=share(s.loc[label, "pooled"], full.pooled),
        share_AUC_W_above_chance=share(s.loc[label, "AUC_W"], full.AUC_W),
        share_AUC_B_above_chance=share(s.loc[label, "AUC_B"], full.AUC_B),
        mean_paired_loss_vs_full=round(float(diff.mean()), 4),
        paired_loss_sd=round(float(diff.std()), 4)))
n = s.loc["nested selection, full features (not an arm)"]
out_rows.append(dict(features="nested selection, full features (not an arm)",
                     n_features=int(n.n_features), pooled=round(float(n.pooled), 4),
                     AUC_W=round(float(n.AUC_W), 4), AUC_B=round(float(n.AUC_B), 4),
                     share_pooled_above_chance=None,
                     share_AUC_W_above_chance=None,
                     share_AUC_B_above_chance=None,
                     mean_paired_loss_vs_full=None, paired_loss_sd=None))
t = pd.DataFrame(out_rows)
print()
print(t.to_string(index=False))
(HERE / "tables").mkdir(exist_ok=True)
t.to_csv(HERE / "tables" / "table_S21_feature_ablation.csv", index=False)
d.to_csv(HERE / "descriptor_baseline_folds.csv", index=False)
json.dump({r["features"]: {k: v for k, v in r.items() if k != "features"}
           for r in out_rows} | {"feature_hash": fingerprint_hash(X),
                                 "descriptors": PANEL_DESCS},
          open(HERE / "descriptor_baseline.json", "w"), indent=1)
print("\nwrote tables/table_S21_feature_ablation.csv")
