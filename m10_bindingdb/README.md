# Module 19. Replication on a second database and a second modality

Every other result in this repository comes from ChEMBL, and every grouping
unit is a whole-cell antimicrobial susceptibility assay. This module repeats
the panel comparison and the exact pairwise decomposition on BindingDB, which
is curated by a different group and records potency against isolated protein
targets. Rows whose `Curation/DataSource` field names ChEMBL are dropped, so
the curation is not curation this work has already used.

## Input

One file, not carried in git because it is about 9 GB uncompressed.

    m10_bindingdb/data/BindingDB_All.tsv

Run `bash run_all.sh fetch-bindingdb` from the project root. This downloads the September 2026 archive and checks SHA-256 for the ZIP and TSV before installing the data. Allow 9.58 GB for extraction. Later releases can change which measurements and targets enter the analysis.

## Running

    bash run_all.sh m18

or the three scripts in order.

| script | what it does | runtime |
|---|---|---|
| `src/b01_dataset.py` | streams the TSV, drops ChEMBL-sourced rows, standardises structures with the project standardizer, applies the consensus label, selects eligible targets | ~25 min |
| `src/b02_replicate.py` | scaffold-disjoint against study-disjoint, six splits each, then the exact decomposition, with direct re-enumeration as a check | ~4 min |
| `src/b03_audit.py` | curation sources that actually survive, endpoint mix per target, per-target gap direction, pairwise target overlap | ~20 min |
| `src/b04_uncertainty.py` | per-target study-resampling intervals on AUC_W, AUC_B and the gap | ~2 min |
| `src/b05_endpoint.py` | the panel rebuilt from Ki alone and from IC50 alone | ~6 min |

## Parameters

Defaults match the manuscript. `MIN_CPD=400`, `MIN_DOC=30`, `CUT_NM=100` in
`b01`, and `REPS=6`, `MIN_TEST=25`, `FRAC=0.30` in `b02`. `MIN_TEST` is worth
leaving alone. Raising it removes study-disjoint folds and no
scaffold-disjoint ones, because publication splitting produces the smaller
test sets, so it prunes the two arms of the contrast unequally.

## What differs from the 26-organism panel

Deliberately, the database, the curator, the endpoint and the grouping
identifier. Nothing else. The representation is the panel's: 2,048-bit ECFP4
plus the same 11 RDKit descriptors used in the ChEMBL panel, 2,059 features in
all, assembled by `src/panel_features.py` so the two sides of the paper share
one definition. The standardizer here additionally discards carbon-free
structures, where the panel does not. That changes which compounds enter, not
how the two protocols compare, because both protocols within this module see
the same compounds and the same features.

## Outputs

    results/bindingdb.json                  headline figures
    results/bindingdb_summary.csv           per target, both protocols
    results/bindingdb_splits.csv            per fold
    results/bindingdb_decomposition.csv     per fold, the exact decomposition
    results/bindingdb_targets.csv           eligible targets and their counts
    results/bindingdb_dataset.json          corpus counts
    results/bindingdb_audit.json            sources, per-target gap direction, overlap summary
    results/bindingdb_gap_per_target.csv    per-target gap and fold range
    results/bindingdb_target_overlap.csv    all 190 target pairs
    results/bindingdb_bootstrap.json        study-resampling intervals
    results/bindingdb_endpoint.json         Ki-only and IC50-only replications
    results/bindingdb_endpoint_splits.csv   per fold, per endpoint panel
    results/bindingdb_endpoint_per_target.csv  per target, per endpoint panel
    results/bindingdb_predictions.parquet   held-out predictions, for resampling
    data/bindingdb_panel.parquet            the analysed panel
    data/bindingdb_measurements.parquet     the retained measurements and relations

## How uncertainty is reported

Per target there are six repeated splits, and they are not six independent
observations. They are six random partitions of the same compounds and the
same publications, so a test over them does not estimate what a test usually
estimates. The module therefore reports the fold range as a descriptive
spread, and estimates uncertainty by resampling the held-out publications
with replacement in `b04_uncertainty.py`. Those are study-resampling
intervals, not confidence intervals, and `b04`'s docstring states the three
caveats. Counts of targets agreeing in direction are reported alongside, and
across targets they are descriptive too, because some target pairs share
nearly all of their compounds.
