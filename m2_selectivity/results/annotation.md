# Manual validation of the human-cytotoxicity endpoint filter

200 **assays** (not records) sampled at random, 50 per stratum, seed 42.
Annotated by reading `assay_description`, `standard_type`, `assay_type` and
`target_pref_name`. Single annotator (the author); no second rater, so no
inter-rater agreement is reported.

Decision rule applied: an assay counts as human cytotoxicity if its readout is
viability, death, growth or proliferation of a human cell population. Enzyme,
receptor, channel and microsome assays do not, even when run in a cell.

## Stratum: EXCLUDED (n = 50)

**43 correctly excluded, 7 wrongly excluded (14%).** All seven are genuine
cell-viability assays. Three distinct causes:

| cause | n | examples |
|---|---|---|
| `EC50` excluded wholesale | 3 | "Cytotoxicity against human HT-29 cells … reduction in cell viability … AlamarBlue"; "reduce 50% of the number of CEM/O cells"; "inhibit the growth of human SNB-78 cells" |
| `assay_type == 'A'` gate rejects cell viability | 3 | "Cytotoxicity against HUVEC after 5 days by MTT"; "Cytotoxicity against human HK-2 cells … cell-titer"; "Cytotoxicity against human NFF cells" |
| text pattern miss | 1 | "Antitumor activity against human HT-29 cells by SRB method" |

**This is not a random error.** The three `assay_type == 'A'` cases are HUVEC,
HK-2 and NFF — endothelium, renal proximal tubule and foreskin fibroblast.
They are precisely the non-cancer human cells the primary selectivity endpoint
depends on, so the filter was depleting its most important stratum.

## Stratum: KEPT, IC50 admitted on assay text (n = 50)

**50/50 correct.** Every one is a cell-based viability, cytotoxicity or
antiproliferative readout (MTT, SRB, XTT, MTS, alamarBlue, trypan blue,
methylene blue, ViaLight). No pharmacological assay slipped through.

## Stratum: KEPT, direct cytotoxicity CC50/LC50/TD50 (n = 50)

**49/50 correct.** The one error — a CC50 whose description reads "Compound was
tested for bacterial DNA gyrase activity" — is removed downstream by the
`cell_class == "non_cell"` filter, so it does not reach the analysis.

Two **cell-class** (not endpoint) misassignments, 4%:
- `HepG2 2.2.15` → cancer_panel; should be hepatic (regex anchored too tightly)
- `HEL` described as "human embryonic lung cells" → cancer_panel; should be
  non_cancer (the name collides with human erythroleukaemia)

## Summary

| quantity | value |
|---|---|
| precision of the retained cytotoxicity set | **99/100 (99%)**, 100% after the non-cell filter |
| assays wrongly excluded | **7/50 (14%)** |
| cell-class error rate | **2/50 (4%)** |

The filter is **conservative, not permissive**: it admits almost nothing it
should not, and rejects a meaningful minority of genuine cytotoxicity — with a
bias against non-cancer cells. `m2_05_selectivity_v3.py` corrects all three
causes and re-runs; the effect on the headline is reported there.
