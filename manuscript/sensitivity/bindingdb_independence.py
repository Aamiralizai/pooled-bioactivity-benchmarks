#!/usr/bin/env python3
"""Do the BindingDB counts survive removing the overlapping targets?

Counts of the form 18 of 20 assume twenty independent observations. They
are not. Carbonic anhydrases 1 and 2 share 97.6% of the smaller compound
set, and eleven of the 190 target pairs share at least a tenth.

A greedy non-redundant subset is taken at several overlap ceilings, and
the headline counts recomputed on each. Where two targets conflict, the
one with more compounds is kept, which is the choice that does not depend
on the result.
"""
import json
import os
from pathlib import Path

import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
T = os.path.join(ROOT, "manuscript", "supplementary", "tables")
ov = pd.read_csv(os.path.join(T, "table_S14_bindingdb_overlap.csv"))
d = pd.read_csv(os.path.join(T, "table_S13_bindingdb.csv"))
print("S13 columns:", d.columns.tolist())
key = "uniprot" if "uniprot" in d.columns else d.columns[0]
size = next((c for c in ("n_compounds", "compounds", "n") if c in d.columns), None)
drop = next(c for c in d.columns if "drop" in c.lower())
gap = next(c for c in d.columns if c.lower() == "gap" or "gap" in c.lower())
print(f"using key={key}, size={size}, drop={drop}, gap={gap}")


def keep_set(ceiling):
    """Greedy, largest target first, dropping anything too close to a keeper."""
    order = (d.sort_values(size, ascending=False)[key].tolist() if size
             else d[key].tolist())
    kept = []
    for t in order:
        clash = False
        for k in kept:
            m = ov[((ov.uniprot_a == t) & (ov.uniprot_b == k)) |
                   ((ov.uniprot_a == k) & (ov.uniprot_b == t))]
            if len(m) and float(m.frac_of_smaller_set.iloc[0]) > ceiling:
                clash = True
                break
        if not clash:
            kept.append(t)
    return kept


rows = []
for ceiling in (1.01, 0.50, 0.25, 0.10, 0.05):
    k = keep_set(ceiling)
    sub = d[d[key].isin(k)]
    rows.append(dict(
        max_pairwise_overlap=("none" if ceiling > 1 else f"{ceiling:.2f}"),
        targets=len(sub),
        mean_drop=round(sub[drop].mean(), 4),
        drop_positive=f"{(sub[drop] > 0).sum()} of {len(sub)}",
        mean_gap=round(sub[gap].mean(), 4),
        gap_positive=f"{(sub[gap] > 0).sum()} of {len(sub)}",
        gap_p=float(f"{stats.wilcoxon(sub[gap]).pvalue:.2g}") if len(sub) > 5
        else None))
t = pd.DataFrame(rows)
print()
print(t.to_string(index=False))
t.to_csv(HERE / "tables" / "table_S28_bindingdb_independence.csv", index=False)
json.dump(t.to_dict("records"), open(HERE / "bindingdb_independence.json", "w"), indent=1)
print("\nwrote tables/table_S28_bindingdb_independence.csv")
