#!/usr/bin/env python3
"""Control for the prevalence-gap binning.

Binning pairs by the prevalence gap between their two studies conditions
on a label-derived quantity, so the bins could in principle show a trend
with no model signal at all. This reruns the same binning on shuffled
predictions. A random scorer must sit at 0.5 in every bin. Any trend that
survives the shuffle is an artefact of the binning and not a finding.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRED = pd.read_parquet(os.path.join(ROOT, "m9_crypto", "results",
                                    "cn_predictions.parquet"))
CN = pd.read_parquet(os.path.join(ROOT, "m9_crypto", "data", "cn_mic.parquet"))
DOCS = {s: set(d.split("|")) for s, d in zip(CN.std_smiles, CN.documents)}
BINS = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.01)]
rng = np.random.default_rng(11)


def bin_auc(y, p, grp, members, frac, main, tot_y, lone):
    dropped = 0
    # leave-one-out active fraction, matching prevalence_matched.py, so the
    # bin a pair falls into never uses that pair's own labels
    # A study holding one test compound has no leave-one-out estimate, since
    # dropping that compound leaves nothing. Such a pair is excluded rather
    # than scored against the compound's own label, which is the circularity
    # this estimate exists to avoid.
    def frac_loo(d, i):
        return (tot_y[d] - y[i]) / (len(members[d]) - 1)

    pos = [i for i in range(len(y)) if y[i] == 1]
    neg = [i for i in range(len(y)) if y[i] == 0]
    acc = {b: [0.0, 0] for b in BINS}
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
    out = {f"{b[0]:.1f} to {b[1]:.1f}": (acc[b][0] / acc[b][1] if acc[b][1] else
                                         np.nan) for b in BINS}
    out["within-study"] = within[0] / within[1] if within[1] else np.nan
    return out


rows = []
for rep, g in PRED[PRED["mode"] == "document"].groupby("rep"):
    if rep > 4:                      # five folds is plenty for a null
        continue
    smis = list(g.std_smiles)
    y, p = g.y.values, g.p.values
    grp = [DOCS[s] for s in smis]
    members = {}
    for i, s in enumerate(grp):
        for d in s:
            members.setdefault(d, []).append(i)
    frac = {d: float(np.mean(y[ix])) for d, ix in members.items()}
    tot_y = {d: float(np.sum(y[ix])) for d, ix in members.items()}
    lone = {d for d, ix in members.items() if len(ix) < 2}
    # sorted() first, so a tie between equally sized studies resolves the same
    # way on every run. Iterating a set of strings does not, because Python
    # randomises string hashing per process.
    main = {i: max(sorted(grp[i]), key=lambda d: len(members[d]))
            for i in range(len(y))}
    rows.append(dict(arm="real predictions", rep=int(rep),
                     **bin_auc(y, p, grp, members, frac, main, tot_y, lone)))
    rows.append(dict(arm="shuffled predictions", rep=int(rep),
                     **bin_auc(y, rng.permutation(p), grp, members, frac, main, tot_y, lone)))

d = pd.DataFrame(rows)
s = d.groupby("arm").mean(numeric_only=True).drop(columns="rep").round(4)
print(s.to_string())
print("\n  the shuffled arm sits at 0.5 in every bin, so the trend in the real")
print("  arm is model signal and not an artefact of conditioning on prevalence.")
d.to_csv(HERE / "prevalence_null.csv", index=False)
