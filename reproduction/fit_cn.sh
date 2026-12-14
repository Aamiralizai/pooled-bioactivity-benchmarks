#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
source_run="$root"
dest=$(mktemp -d)
trap 'rm -rf -- "$dest"' EXIT
cd "$dest"
mkdir -p src results data m4_bacteria m5_crosskingdom m7_external/results m9_crypto/data m9_crypto/results
cp "$root"/src/{02_prepare,17_headroom_splithalf,pairauc}.py src/
cp -r "$root/m7_external/src" m7_external/
cp -r "$root/m9_crypto/src" m9_crypto/
ln -s "$source_run/data/proc" data/proc
ln -s "$source_run/data/raw" data/raw
ln -s "$source_run/m4_bacteria/data" m4_bacteria/data
ln -s "$source_run/m7_external/data" m7_external/data
cp "$source_run/m7_external/results/smi_docs.json" m7_external/results/
ln -s "$source_run/m5_crosskingdom/data" m5_crosskingdom/data
export SERIAL_FOREST_PREDICTION=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=2 PYTHONHASHSEED=0
cpus=$(python3 -c 'import os; a=sorted(os.sched_getaffinity(0)); assert len(a)>=2; print(",".join(map(str,a[:2])))')
fit() { taskset -c "$cpus" python3 -u "$@"; }
    cp "$source_run"/m9_crypto/data/{cn_mic.parquet,doc_types.json} m9_crypto/data/
    cp "$source_run/m7_external/results/replicate_summary.csv" m7_external/results/
    OUTER=10 INNER=2 NPOOL=8000 fit m9_crypto/src/c02_model.py
    fit m9_crypto/src/c03_applicability.py
    NBOOT=600 fit m9_crypto/src/c10_perpub.py
    REPS=4 fit m9_crypto/src/c07_pairwise.py
    REPS=4 fit m9_crypto/src/c13_doctype.py
while IFS= read -r output; do
    cp -- "m9_crypto/results/$output" "$root/m9_crypto/results/$output"
done < "$root/reproduction/cn_outputs.txt"
