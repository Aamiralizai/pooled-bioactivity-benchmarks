#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
STAGE="${1:-verify}"
SNAPSHOT=0
export PYTHONHASHSEED="${PYTHONHASHSEED:-0}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg

m1 () {
  echo "=== MODULE 1: compound activity + cross-species transfer ==="
  python3 src/01_download.py                              # ChEMBL, 6 fungal species
  python3 src/02_prepare.py                               # curation, units, labels
  python3 src/12_records.py                               # record-level table (endpoint/censoring)
  python3 src/03_features.py                              # ECFP4 + descriptors
  python3 src/05_concordance.py                           # cross-species concordance
  N_REPEATS=20    python3 src/04_train.py                 # 3-arm transfer experiment
  SWEEP_REPEATS=20 WEIGHTS=100,400 python3 src/07_weight_sweep.py
  python3 reproduction/early_fungal.py                      # early five-weight sweep and ablation
  SM_REPEATS=10 N_POOL=7000 python3 src/09_size_matched.py # size-matched control
}

m2 () {
  echo "=== MODULE 2: human cytotoxicity + selectivity ==="
  if [[ "$SNAPSHOT" == 0 ]]; then
    python3 m2_selectivity/src/m2_01_download.py            # ChEMBL human endpoints
  fi
  python3 m2_selectivity/src/m2_02_selectivity.py         # v1: matched pairs, SI (superseded)
  M2_REPEATS=15 python3 m2_selectivity/src/m2_03_model.py # activity vs selectivity
  python3 m2_selectivity/src/m2_04_selectivity_v2.py      # v2: endpoint-stratified, censor-aware
  python3 m2_selectivity/src/m2_05_filter_v3.py           # blind filter audit, dev/held-out
  python3 m2_selectivity/src/m2_06_selectivity_v3.py      # v3: narrow primary endpoint, per species
}

m3 () {
  echo "=== MODULE 3: transcriptome compendium ==="
  if [[ "$SNAPSHOT" == 0 ]]; then
    python3 m3_transcriptome/src/m3_01_download.py          # GEO series + matrices
  fi
  python3 m3_transcriptome/src/m3_02_harmonise.py         # one compendium
  python3 m3_transcriptome/src/m3_03_analysis.py          # QC, batch, power
  NPERM=299 python3 m3_transcriptome/src/m3_04_variance.py # PERMANOVA + linkage audit
}

m4 () {
  echo "=== MODULE 4: bacterial replication ==="
  if [[ "$SNAPSHOT" == 0 ]]; then
    python3 m4_bacteria/src/m4_01_download.py
  fi
  if [[ "$SNAPSHOT" == 0 ]]; then
    python3 m4_bacteria/src/m4_01b_extend.py
  fi
  python3 m4_bacteria/src/m4_02_prepare.py
  M4_REPEATS=10 python3 m4_bacteria/src/m4_03_transfer.py
}

m5 () {
  echo "=== MODULE 5/7/9: cross-kingdom panel, provenance, sensitivity ==="
  python3 m5_crosskingdom/src/m5_01_unify.py
  python3 reproduction/early_panel.py                       # early and expanded transfer configurations
}

m6 () {
  echo "=== MODULE 10: model families + SHAP ==="
  REPS=10 N_POOL=5000 python3 m6_models/src/m6_03_models_v2.py   # corrected run
  python3 m6_models/src/m6_02_shap.py
}

m11 () {
  echo "=== MODULE 11: nested weight, endpoint sensitivity, decisive test ==="
  REPS=10 INNER=3 python3 src/13_nested_weight.py         # weight chosen inside train folds
  REPS=8          python3 src/14_endpoint_sensitivity.py  # endpoint + cutoff grid
                  python3 src/15_decisive.py              # four arms, identical folds
}

m12 () {
  echo "=== MODULE 12: headroom via three independent levers ==="
  REPS=10          python3 src/16_headroom.py            # lever 2, naive
  REPS=10 NHALF=200 python3 src/17_headroom_splithalf.py # levers 1+2, split-half
  REPS=10 NHALF=200 python3 src/18_lever3_splithalf.py   # lever 3, split-half
                    python3 src/20_threshold_ci.py       # bootstrap CI on the crossing
}

m14 () {
  echo "=== MODULE 14: study-disjoint validation and why it matters ==="
  REPS=12 python3 m7_external/src/m7_01_external.py    # C. auris: doc-disjoint + temporal
  REPS=6  python3 m7_external/src/m7_02_replicate.py   # 25 organisms
  REPS=10 python3 m7_external/src/m7_03_scale.py       # size ladder
  NSUB=10 python3 m7_external/src/m7_04_diversity.py   # the mechanism
}

m13 () {
  echo "=== MODULE 13: fully nested selection, and the organism-conditioned test ==="
  REPS=10 INNER=2 INNER_POOL=6000 python3 src/20_fully_nested.py   # ~2.5 h on 2 cores
  REPS=10 RHO=0.5            python3 src/21_organism_conditioned.py
}

m15 () {
  echo "=== MODULE 15 (scoping): which fungus next, and is the protocol novel ==="
  if [[ "$SNAPSHOT" == 0 ]]; then
    python3 m8_scoping/src/m8_01_counts.py                  # species-level ChEMBL counts
  fi
  python3 m8_scoping/src/m8_02_download.py                # candidate species records
  python3 m8_scoping/src/m8_03_pubchem_sources.py     # PubChem assay sources
  python3 m8_scoping/src/m8_03_validate.py                # kappa-corrected scorecard
}

m16 () {
  echo "=== MODULES 16-17: CN-MIC, and what a pooled AUC measures ==="
  python3 m9_crypto/src/c01_dataset.py                    # build CN-MIC
  python3 m9_crypto/src/c00_features.py                   # extend features to all CN-MIC compounds
  REPS=10 python3 m9_crypto/src/c02_model.py              # nested selection, 2 protocols
  python3 m9_crypto/src/c03_applicability.py              # similarity bands, calibration
  python3 m9_crypto/src/c04_decompose.py                  # pooled / between / within
  NSUB=10 python3 m7_external/src/m7_05_diversity_v2.py   # neighbourhood, with denominators
  python3 m9_crypto/src/c05_audit.py                      # corpus-level CN-MIC counts
  CUTS=1,5,10,20,50 python3 m9_crypto/src/c06_threshold.py # threshold x protocol
}

m17 () {
  echo "=== MODULE 18: exact pairwise decomposition and what follows ==="
  python3 tests/test_pairauc.py                           # brute-force check first
  REPS=4 python3 m9_crypto/src/c07_pairwise.py            # the exact decomposition
  REPS=8 python3 m9_crypto/src/c08_assay.py               # assay vs publication
  REPS=6 python3 m9_crypto/src/c09_model_ranking.py       # does the metric pick a model
  NBOOT=600 python3 m9_crypto/src/c10_perpub.py           # per-study intervals
  REPS=2 python3 m9_crypto/src/c11_verify.py              # direct-enumeration check
  REPS=4 python3 m7_external/src/m7_06_miclike_panel.py   # homogeneous-endpoint panel
  REPS=10 python3 m9_crypto/src/c12_strict.py             # strict rerun, CN-MIC
  REPS=4  python3 m9_crypto/src/c13_doctype.py            # within-study AUC by study type
  REPS=6 python3 m7_external/src/m7_07_strict_panel.py    # strict rerun, 25-organism panel
  python3 m7_external/src/m7_08_test_fraction.py          # test-set fraction sensitivity
}

m18 () {
  echo "=== MODULE 19: replication on a second database and a second modality ==="
  # Requires BindingDB_All.tsv in m10_bindingdb/data/ (see m10_bindingdb/README.md).
  python3 m10_bindingdb/src/b01_dataset.py                # build the target panel
  REPS=6 python3 m10_bindingdb/src/b02_replicate.py       # panel comparison + decomposition
  python3 m10_bindingdb/src/b03_audit.py                  # sources, endpoint mix, target overlap
  NBOOT=600 python3 m10_bindingdb/src/b04_uncertainty.py  # publication-cluster bootstrap
  REPS=6 python3 m10_bindingdb/src/b05_endpoint.py        # Ki-only and IC50-only panels
}


tables_figures () {
  python3 manuscript/make_numbers.py
  python3 manuscript/make_supp_tables.py
  python3 manuscript/sensitivity/make_new_tables.py
  python3 manuscript/make_figures.py
  python3 manuscript/make_supp_figures.py
  python3 manuscript/make_graphical_abstract.py
  python3 manuscript/make_graphical_abstract_920.py
  python3 manuscript/make_supp_xlsx.py
  python3 manuscript/sensitivity/extend_xlsx.py
}
sensitivity () (
  cd manuscript/sensitivity
  python3 auc_w_by_protocol.py        # S20
  python3 descriptor_baseline.py      # S21
  python3 matched_size.py             # S22
  python3 multi_study_control.py      # S23
  python3 threshold_sensitivity.py    # S24
  python3 holdout_stability.py        # S25
  python3 prevalence_matched.py       # S27
  python3 prevalence_null.py          # the shuffled control for S27
  python3 bindingdb_independence.py   # S28
  python3 panel_protocol_invariance.py  # S26 supplies fold scores for S29
  python3 cluster_uncertainty.py      # S29
)
case "$STAGE" in
  verify)
    python3 tests/test_pairauc.py
    tables_figures
    python3 reproduction/check_outputs.py
    python3 manuscript/check_rank_interval.py m9_crypto/results/model_ranking_summary.csv ;;
  paper|figures) tables_figures ;;
  sensitivity) sensitivity ;;
  fetch-bindingdb) python3 reproduction/fetch_bindingdb.py ;;
  m1|m2|m3|m4|m5|m6|m11|m12|m13|m14|m15|m16|m17|m18) "$STAGE" ;;
  all|from-snapshot)
    if [[ "$STAGE" == from-snapshot ]]; then
      [[ $# == 2 ]] || { echo "Usage: bash run_all.sh from-snapshot INPUTS.zip" >&2; exit 2; }
      python3 reproduction/install_inputs.py "$2"
      SNAPSHOT=1
    fi
    python3 reproduction/fetch_bindingdb.py
    m1; m2; m3; m4; m5; m6; m11; m12; m13; m14; m15; m16; m17; m18
    bash reproduction/fit_cn.sh
    python3 manuscript/make_numbers.py
    python3 manuscript/make_supp_tables.py
    sensitivity
    tables_figures
    python3 manuscript/make_figure1.py . manuscript/figures/figure1.png ;;
  *) echo "Choose verify, paper, sensitivity, from-snapshot, all, fetch-bindingdb or an analysis module." >&2; exit 2 ;;
esac
