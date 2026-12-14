#!/usr/bin/env bash
# Full pipeline. ~45 min on 2 cores; the ChEMBL download dominates.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 src/01_download.py                 # ChEMBL -> data/raw/*.jsonl   (cached)
python3 src/02_prepare.py                  # clean/standardize -> activity.parquet
python3 src/03_features.py                 # ECFP4 + descriptors -> features.npz
python3 src/05_concordance.py              # cross-species concordance
N_REPEATS=20 python3 src/04_train.py       # three-arm transfer experiment
SWEEP_REPEATS=8 python3 src/07_weight_sweep.py   # auris weighting / fine-tuning
ABL_REPEATS=10 python3 src/06_ablation.py  # transfer-pool composition
SM_REPEATS=10 N_POOL=7000 python3 src/09_size_matched.py   # size-matched pool control
python3 src/08_figures.py                  # figures/
