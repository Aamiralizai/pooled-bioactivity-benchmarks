#!/usr/bin/env python3
'How unstable is the cross-study term when few studies are held out?'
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
DOCS = {s: set(d.split("|")) for s, d in zip(CN.std_smiles, CN.documents)}

KS = (3, 5, 10, 20, 40, 80, 160)
DRAWS = 400
rng = np.random.default_rng(20261021)
rows = []
attempts, too_small, one_class = {}, {}, {}
frame_sizes = []

for rep, g in PRED[PRED["mode"] == "document"].groupby("rep"):
    smis = list(g.std_smiles)
    y = g.y.values
    p = g.p.values
    grp = [DOCS[s] for s in smis]
    # Only studies every one of whose compounds sits on the held-out side
    # count as held out. A study reached through a bridge compound still has
    # the rest of itself in training, so resampling it would not emulate
    # holding out an unseen study.
    test = set(smis)
    corpus = {}
    for sm, ds in DOCS.items():
        for d in ds:
            corpus.setdefault(d, set()).add(sm)
    linked = sorted({d for s in grp for d in s})
    studies = [d for d in linked if corpus[d] <= test]
    frame_sizes.append((len(linked), len(studies)))
    by_study = {d: [i for i, s in enumerate(grp) if d in s] for d in studies}
    for k in KS:
        if k > len(studies):
            continue
        for _ in range(DRAWS):
            attempts[k] = attempts.get(k, 0) + 1
            pick = rng.choice(len(studies), k, replace=False)
            idx = sorted({i for j in pick for i in by_study[studies[j]]})
            if len(idx) < 25:
                too_small[k] = too_small.get(k, 0) + 1
                continue
            yy = y[idx]
            if len(set(yy)) < 2:
                one_class[k] = one_class.get(k, 0) + 1
                continue
            r = decompose_pairwise(yy, p[idx], [grp[i] for i in idx])
            rows.append(dict(rep=int(rep), k=k, n=len(idx),
                             pooled=r["pooled"], auc_b=r["auc_between"],
                             auc_w=r["auc_within"]))

d = pd.DataFrame(rows)
s = d.groupby("k").agg(
    evaluable_draws=("auc_b", "size"), compounds=("n", "mean"),
    AUC_B_mean=("auc_b", "mean"), AUC_B_sd=("auc_b", "std"),
    AUC_B_p05=("auc_b", lambda x: x.quantile(0.05)),
    AUC_B_min=("auc_b", "min"),
    below_chance=("auc_b", lambda x: (x < 0.5).mean()),
    pooled_below_chance=("pooled", lambda x: (x < 0.5).mean())).round(4)
s["studies_held_out"] = s.index
s["attempted_draws"] = [attempts.get(k, 0) for k in s.index]
s["discarded_under_25_compounds"] = [too_small.get(k, 0) for k in s.index]
s["discarded_single_class"] = [one_class.get(k, 0) for k in s.index]
s["evaluable_fraction"] = (s.evaluable_draws / s.attempted_draws).round(4)
s = s[["studies_held_out", "attempted_draws", "evaluable_draws",
       "discarded_under_25_compounds", "discarded_single_class",
       "evaluable_fraction", "compounds", "AUC_B_mean", "AUC_B_sd",
       "AUC_B_p05", "AUC_B_min", "below_chance", "pooled_below_chance"]]
print(s.to_string())

full = d[d.k == max(KS)]
print(f"\n  with {max(KS)} studies held out, the cross-study term has an sd of "
      f"{full.auc_b.std():.3f}")
small = d[d.k == 10]
print(f"  with 10, the sd is {small.auc_b.std():.3f}, "
      f"{small.auc_b.std() / full.auc_b.std():.1f} times wider")
print(f"  and {(small.auc_b < 0.5).mean():.1%} of draws at 10 studies fall "
      f"below chance, against {(full.auc_b < 0.5).mean():.1%} at {max(KS)}")
worst = d[d.k == 3]
print(f"  at 3 studies, {(worst.auc_b < 0.5).mean():.1%} fall below chance "
      f"and the worst draw reaches {worst.auc_b.min():.3f}")

s.reset_index(drop=True).to_csv("tables/table_S25_holdout_stability.csv",
                                index=False)
import numpy as _np
_nl = float(_np.mean([a for a, _ in frame_sizes]))
_nh = float(_np.mean([b for _, b in frame_sizes]))
print(f"\n  frame: {_nl:.0f} studies linked to held-out compounds per fold, "
      f"of which {_nh:.0f} ({100*_nh/_nl:.0f}%) are genuinely held out and "
      f"form the sampling frame")
json.dump({str(k): dict(sd=float(d[d.k == k].auc_b.std()),
                        below_chance=float((d[d.k == k].auc_b < 0.5).mean()),
                        mean=float(d[d.k == k].auc_b.mean()))
           for k in sorted(d.k.unique())}
          | {"frame": dict(linked=round(_nl, 1), held_out=round(_nh, 1),
                           frac=round(_nh / _nl, 4))},
          open(HERE / "holdout_stability.json", "w"), indent=1)
print("\nwrote tables/table_S25_holdout_stability.csv")
