# Pooled bioactivity benchmarks overstate within-study discrimination

This repository evaluates how scaffold-disjoint and study-disjoint tests measure bioactivity prediction across 25 eligible ChEMBL organisms and 20 BindingDB protein targets. Across the ChEMBL panel, mean within-study ROC-AUC was 0.656 and mean cross-study ROC-AUC was 0.800. Cross-study pairs accounted for an average of 98.5% of positive–negative pairs.

## Run the benchmark

Use Bash, x86-64 Linux, Python 3.11.15 and the GNU OpenMP runtime. From the repository root, install the pinned environment and run the checks.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r reproduction/requirements-linux-x86_64.txt
bash run_all.sh verify
```

The verification command tests the pairwise decomposition, regenerates the numerical summary, supplementary tables, workbook and results figures using the stored analysis outputs, and calculates the exact paired bootstrap interval for the model rankings. The 42 CSV tables and numerical summary have reference checksums. The interval for the pooled versus within-study rank correlation of 0.697 rounds to 0.12–0.95.

For the full source-data analysis, use a fresh copy of the repository. Place the source-input ZIP alongside the checkout or supply its absolute path. The command checks the input manifest, retrieves or verifies the dated BindingDB TSV, and runs curation, model fitting, sensitivity analyses and figure generation. For the reference configuration, limit the process to six available logical CPUs.

```bash
cpus=$(python -c 'import os; print(",".join(map(str, sorted(os.sched_getaffinity(0))[:6])))')
taskset -c "$cpus" bash run_all.sh from-snapshot ../release-assets/pooled-bioactivity-source-inputs.zip
```

The source snapshot includes recovered ChEMBL downloads and cached study annotations. The original six fungal download files were unavailable for independent byte comparison. Model fits can vary with the numerical environment. The S11 pooled-versus-series correlation is 0.481 (two-sided *p* = 0.081). The released analysis uses the compound labels and fitting settings in the scripts and pinned environment.

## Code and outputs

- [Pairwise ROC-AUC](src/pairauc.py) implements the decomposition. [Tests](tests/test_pairauc.py) compare it with direct enumeration.
- [CN-MIC](m9_crypto/data/cn_mic.csv) contains compound-level activity labels and study and assay identifiers.
- [BindingDB input and assays](m10_bindingdb/README.md) describes the independent protein-target panel.
- [Figures](manuscript/figures/) and [supplementary figures](manuscript/supplementary/figures/) accompany the numerical results.
- [Tables S1–S19](manuscript/supplementary/tables/) and [Tables S20–S29](manuscript/sensitivity/tables/) are supplied as CSV. The build writes the combined workbook to `manuscript/supplementary_tables.xlsx`.
- [Figure 1](manuscript/figures/figure1.png) can be generated from a completed source run with `python manuscript/make_figure1.py /path/to/source-run figure1.png`. Font and image rendering libraries can change the raster across platforms.
- [Code licence](LICENSE), [data terms](LICENSE-DATA) and [citation](CITATION.cff).
