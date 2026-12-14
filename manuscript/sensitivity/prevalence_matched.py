#!/usr/bin/env python3
"""Is the cross-study advantage just prevalence differing between studies?

This is the one live mechanistic hypothesis left. Studies vary enormously
in how often they report an active, at a within-organism standard
deviation of 0.42, and the paper cites that as consistent with its reading.
If it were the driver, a cross-study pair drawn from two studies with the
same active fraction should be no easier to order than a within-study pair.

Cross-study pairs are therefore binned by how far apart the two studies
sit in active fraction, and AUC_B is recomputed within each bin on the
stored predictions. No retraining, so the model is held fixed and only the
set of pairs being scored changes.
"""
import json
import os
from pathlib import Path
import sys
from itertools import combinations

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRED = pd.read_parquet(os.path.join(ROOT, "m9_crypto", "results",
                                    "cn_predictions.parquet"))
CN = pd.read_parquet(os.path.join(ROOT, "m9_crypto", "data", "cn_mic.parquet"))
DOCS = {s: set(d.split("|")) for s, d in zip(CN.std_smiles, CN.documents)}

BINS = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.01)]
rows = []
drop_tot = []
for rep, g in PRED[PRED["mode"] == "document"].groupby("rep"):
    smis = list(g.std_smiles)
    y, p = g.y.values, g.p.values
    grp = [DOCS[s] for s in smis]
    # active fraction of each held-out study, from the test compounds it holds
    members = {}
    for i, s in enumerate(grp):
        for d in s:
            members.setdefault(d, []).append(i)
    frac = {d: float(np.mean(y[ix])) for d, ix in members.items()}
    # Each compound's own label is excluded from its study's active fraction,
    # so the bin a pair falls into is never computed from that pair's labels.
    # Binning on a label-derived quantity that included the compound would
    # stratify on the very outcome being scored.
    tot_y = {d: float(np.sum(y[ix])) for d, ix in members.items()}

    # A study holding one test compound has no leave-one-out estimate, since
    # dropping that compound leaves nothing. Such a pair is excluded rather
    # than scored against the compound's own label, which is the circularity
    # this estimate exists to avoid.
    lone = {d for d, ix in members.items() if len(ix) < 2}

    def frac_loo(d, i):
        return (tot_y[d] - y[i]) / (len(members[d]) - 1)

    pos = [i for i in range(len(y)) if y[i] == 1]
    neg = [i for i in range(len(y)) if y[i] == 0]
    # one representative study per compound, chosen as the one with most
    # members, so a pair has a defined prevalence distance
    # sorted() first, so a tie between equally sized studies resolves the same
    # way on every run. Iterating a set of strings does not, because Python
    # randomises string hashing per process.
    main = {i: max(sorted(grp[i]), key=lambda d: len(members[d]))
            for i in range(len(y))}

    acc = {b: [0.0, 0] for b in BINS}
    dropped = 0
    within = [0.0, 0]
    for i in pos:
        pi = p[i]
        for j in neg:
            s = 1.0 if pi > p[j] else (0.5 if pi == p[j] else 0.0)
            if grp[i] & grp[j]:
                within[0] += s
                within[1] += 1
                continue
            if main[i] in lone or main[j] in lone:
                dropped += 1
                continue
            dd = abs(frac_loo(main[i], i) - frac_loo(main[j], j))
            for b in BINS:
                if b[0] <= dd < b[1]:
                    acc[b][0] += s
                    acc[b][1] += 1
                    break
    drop_tot.append(dropped)
    for b in BINS:
        tot, n = acc[b]
        if n:
            rows.append(dict(rep=int(rep), bin=f"{b[0]:.1f} to {b[1]:.1f}",
                             auc=tot / n, pairs=n))
    rows.append(dict(rep=int(rep), bin="within-study", auc=within[0] / within[1],
                     pairs=within[1]))

d = pd.DataFrame(rows)
order = [f"{b[0]:.1f} to {b[1]:.1f}" for b in BINS] + ["within-study"]
s = (d.groupby("bin").agg(folds=("rep", "size"), AUC=("auc", "mean"),
                          AUC_sd=("auc", "std"), mean_pairs=("pairs", "mean"))
       .reindex([o for o in order if o in d.bin.values]).round(4))
s.index.name = "prevalence gap between the two studies"
print(s.to_string())

closest = s.loc["0.0 to 0.1", "AUC"]
widest = s.loc["0.6 to 1.0" if "0.6 to 1.0" in s.index else "0.6 to 1.0", "AUC"] \
    if "0.6 to 1.0" in s.index else s.iloc[-2]["AUC"]
wi = s.loc["within-study", "AUC"]
print(f"\n  cross-study pairs from studies of near-identical prevalence: "
      f"{closest:.3f}")
print(f"  within-study pairs:                                          {wi:.3f}")
print(f"  difference                                                   "
      f"{closest - wi:+.3f}")
print("\n  if prevalence were the driver, the first row would sit at the "
      "within-study level.")
s.reset_index().to_csv(HERE / "tables" / "table_S27_prevalence_matched.csv", index=False)
json.dump({str(k): {c: float(v) for c, v in s.loc[k].items()} for k in s.index},
          open(HERE / "prevalence_matched.json", "w"), indent=1)
print(f"\n  pairs dropped for want of a leave-one-out estimate: {sum(drop_tot):,}")
print("\nwrote tables/table_S27_prevalence_matched.csv")
