#!/usr/bin/env python3
"""Is the scaffold-to-study drop a training-set-size effect?

An earlier version of this script asked the question the wrong way round.
It tried to thin the scaffold training set down to the study-arm size,
but on this corpus the scaffold arm is already the smaller of the two, so
no thinning happened and the table reported a training count the run had
not used. That arm has been removed.

This is the controlled version. Within each fold index the larger
training set is subsampled down to the smaller, so both arms train on the
same number of compounds. The same fixed model is fitted in both arms,
which the earlier version also failed to do, because it compared a freshly
fitted model against stored nested-selection predictions.

The evaluation sets still differ between protocols, because that is what
a protocol is. The comparison therefore controls training size and model,
and not the test set.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pairauc import decompose_pairwise                      # noqa: E402

PRED = pd.read_parquet(ROOT / "m9_crypto" / "results" / "cn_predictions.parquet")
CN = pd.read_parquet(ROOT / "m9_crypto" / "data" / "cn_mic.parquet")
DOCS = {s: set(d.split("|")) for s, d in zip(CN.std_smiles, CN.documents)}
IDX = {s: i for i, s in enumerate(CN.std_smiles)}
Y = CN.active.values.astype(int)

sys.path.insert(0, str(HERE))
from _canonfeat import featurize, fingerprint_hash         # noqa: E402

X = featurize(list(CN.std_smiles), cache=HERE / "panel_feat.npy")
print(f"features {X.shape}, hash {fingerprint_hash(X)}", flush=True)

PARAMS = dict(n_estimators=300, num_leaves=63, learning_rate=0.05,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
              min_child_samples=20, reg_lambda=1.0, verbose=-1, n_jobs=4)
N = len(CN)
rng = np.random.default_rng(20261021)

folds = {}
for mode in ("scaffold", "document"):
    for rep, g in PRED[PRED["mode"] == mode].groupby("rep"):
        test = set(g.std_smiles)
        folds[(mode, int(rep))] = dict(
            test=g, train=np.array([i for s, i in IDX.items() if s not in test]))

reps = sorted({r for _, r in folds})
rows = []
for rep in reps:
    sizes = {m: len(folds[(m, rep)]["train"]) for m in ("scaffold", "document")}
    match_to = min(sizes.values())
    for mode in ("scaffold", "document"):
        f = folds[(mode, rep)]
        g, tr = f["test"], f["train"]
        te = np.array([IDX[s] for s in g.std_smiles])
        grp = [DOCS[s] for s in g.std_smiles]
        for arm, n_keep in (("full training set", len(tr)),
                            ("matched training size", match_to)):
            sel = tr if n_keep >= len(tr) else rng.choice(tr, n_keep,
                                                          replace=False)
            m = LGBMClassifier(**PARAMS).fit(X[sel], Y[sel])
            p = m.predict_proba(X[te])[:, 1]
            r = decompose_pairwise(Y[te], p, grp)
            rows.append(dict(protocol=mode, arm=arm, rep=rep,
                             n_train=len(sel), n_test=len(te),
                             pooled=r["pooled"], auc_w=r["auc_within"],
                             auc_b=r["auc_between"]))
    print(f"  fold {rep}: scaffold {sizes['scaffold']:,} and study "
          f"{sizes['document']:,} training compounds, matched to "
          f"{match_to:,}", flush=True)

d = pd.DataFrame(rows)
s = (d.groupby(["arm", "protocol"])
       .agg(folds=("rep", "size"), n_train=("n_train", "mean"),
            pooled=("pooled", "mean"), AUC_W=("auc_w", "mean"),
            AUC_B=("auc_b", "mean")).round(4))
print()
print(s.to_string())

out = {}
for arm in ("full training set", "matched training size"):
    sc = float(s.loc[(arm, "scaffold"), "pooled"])
    dc = float(s.loc[(arm, "document"), "pooled"])
    out[arm] = dict(scaffold=sc, study=dc, drop=round(sc - dc, 4),
                    n_train_scaffold=float(s.loc[(arm, "scaffold"), "n_train"]),
                    n_train_study=float(s.loc[(arm, "document"), "n_train"]))
    print(f"\n  {arm}: scaffold {sc:.4f}, study {dc:.4f}, drop {sc - dc:+.4f}"
          f"  (training {out[arm]['n_train_scaffold']:.0f} against "
          f"{out[arm]['n_train_study']:.0f})")
chg = out["matched training size"]["drop"] - out["full training set"]["drop"]
print(f"\n  matching the training sizes changes the drop by {chg:+.4f}")
d.to_csv(HERE / "matched_size_folds.csv", index=False)
json.dump(out, open(HERE / "matched_size.json", "w"), indent=1)

t = pd.DataFrame([
    dict(arm=a, protocol=p, mean_training_compounds=int(round(
        s.loc[(a, p), "n_train"])), pooled_AUC=float(s.loc[(a, p), "pooled"]),
        AUC_W=float(s.loc[(a, p), "AUC_W"]), AUC_B=float(s.loc[(a, p), "AUC_B"]))
    for a in ("full training set", "matched training size")
    for p in ("scaffold", "document")])
t["protocol"] = t.protocol.map({"scaffold": "scaffold-disjoint",
                                "document": "study-disjoint"})
(HERE / "tables").mkdir(exist_ok=True)
t.to_csv(HERE / "tables" / "table_S22_matched_training_size.csv", index=False)
print("\nwrote tables/table_S22_matched_training_size.csv")
