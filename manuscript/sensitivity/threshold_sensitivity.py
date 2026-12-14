#!/usr/bin/env python3
"""Do the unanimity counts depend on who was let into the panel?

Organisms enter at 400 compounds, 30 studies and an active fraction
between 5% and 95%. Nothing justifies those cut-offs, and every count of
the form 25 of 25 is conditional on them. This re-applies a range of
stricter settings to the stored per-organism results and reports how the
headline quantities move.

Only tightening can be tested. The organism excluded under the published
rule was never modelled, so loosening would need a run that does not
exist.
"""
import json
import os
from pathlib import Path

import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
S1 = pd.read_csv(os.path.join(ROOT, "manuscript", "supplementary", "tables",
                              "table_S1_panel_composition.csv"))
REP = pd.read_csv(os.path.join(ROOT, "m7_external", "results",
                               "replicate_summary.csv"))
PAIR = pd.read_csv(os.path.join(ROOT, "m9_crypto", "results",
                                "pairwise_panel_per_organism.csv"))
PAIR = PAIR.rename(columns={"dataset": "organism"})

print("organisms in the composition table:", len(S1))
print("ineligible under the published rule:",
      S1.loc[S1.eligible != "yes", ["organism", "compounds", "linked_studies",
                                    "active_frac"]].to_dict("records"))

d = (REP.merge(S1[["organism", "compounds", "linked_studies", "active_frac"]],
               on="organism")
        .merge(PAIR[["organism", "auc_within", "auc_between"]], on="organism"))
d["gap"] = d.auc_between - d.auc_within
print(f"\n{len(d)} organisms carry both a protocol result and a decomposition")

rows = []
for cmin in (400, 1000, 2000, 5000):
    for smin in (30, 100, 300):
        sub = d[(d.compounds >= cmin) & (d.linked_studies >= smin)]
        if len(sub) < 3:
            continue
        drop, gap = sub.drop_target, sub.gap
        rows.append(dict(
            min_compounds=cmin, min_studies=smin, organisms=len(sub),
            mean_drop=round(drop.mean(), 4),
            drop_positive=f"{(drop > 0).sum()} of {len(sub)}",
            drop_p=float(f"{stats.wilcoxon(drop).pvalue:.2g}"),
            mean_gap=round(gap.mean(), 4),
            gap_positive=f"{(gap > 0).sum()} of {len(sub)}",
            gap_p=float(f"{stats.wilcoxon(gap).pvalue:.2g}"),
            mean_AUC_W=round(sub.auc_within.mean(), 4)))
t = pd.DataFrame(rows)
print()
print(t.to_string(index=False))

base = t[(t.min_compounds == 400) & (t.min_studies == 30)].iloc[0]
print(f"\npublished setting: {base.organisms} organisms, "
      f"drop {base.mean_drop}, gap {base.mean_gap}, AUC_W {base.mean_AUC_W}")
print(f"across all {len(t)} settings tested:")
print(f"  mean drop   {t.mean_drop.min():.3f} to {t.mean_drop.max():.3f}")
print(f"  mean gap    {t.mean_gap.min():.3f} to {t.mean_gap.max():.3f}")
print(f"  mean AUC_W  {t.mean_AUC_W.min():.3f} to {t.mean_AUC_W.max():.3f}")
uni = all(r.split(" of ")[0] == r.split(" of ")[1]
          for r in list(t.drop_positive) + list(t.gap_positive))
print(f"  both quantities unanimous in every setting: {uni}")

t.to_csv(HERE / "tables" / "table_S24_threshold_sensitivity.csv", index=False)
json.dump(dict(settings=len(t), unanimous_everywhere=bool(uni),
               drop_range=[float(t.mean_drop.min()), float(t.mean_drop.max())],
               gap_range=[float(t.mean_gap.min()), float(t.mean_gap.max())],
               auc_w_range=[float(t.mean_AUC_W.min()), float(t.mean_AUC_W.max())]),
          open(HERE / "threshold_sensitivity.json", "w"), indent=1)
print("\nwrote tables/table_S24_threshold_sensitivity.csv")
