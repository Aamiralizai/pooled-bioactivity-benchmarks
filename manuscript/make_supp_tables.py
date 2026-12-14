#!/usr/bin/env python3
"""Build every supplementary table as a CSV from the analysis outputs.

Each table is derived from a results file, so the supplementary and the
manuscript cannot drift apart from the analyses or from each other. The only
inputs are files that `run_all.sh` writes.
"""
import os, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
OUT  = os.path.join(HERE, "supplementary", "tables")
os.makedirs(OUT, exist_ok=True)
R    = lambda *p: os.path.join(ROOT, *p)

def w(df, name):
    p = os.path.join(OUT, name)
    df.to_csv(p, index=False)
    print(f"  {name:28s} {df.shape[0]:>4d} rows x {df.shape[1]} cols")
    return df

print("building supplementary tables")

# ---------------------------------------------------------------- S1 panel
act = pd.read_parquet(R("m5_crosskingdom", "data", "activity.parquet"))
comp = (act.groupby(["target_organism", "kingdom", "clade"])
           .agg(compounds=("std_smiles", "nunique"), active_frac=("active", "mean"))
           .reset_index())
# Linked studies: the union of ChEMBL documents over each organism's
# compounds. Computed from the same smiles-to-studies map m7_02 builds,
# rather than scraped out of its console log, which no script in run_all.sh
# writes and which therefore does not exist in a clean checkout.
_sd = json.load(open(R("m7_external", "results", "smi_docs.json")))
_act = pd.read_parquet(R("m5_crosskingdom", "data", "activity.parquet"))
ndoc = (_act.groupby("target_organism").std_smiles
            .agg(lambda S: len({d for x in set(S) for d in _sd.get(x, ())}))
            .to_dict())
comp["linked_studies"] = comp.target_organism.map(ndoc)
_elig = (comp.compounds >= 400)
comp["eligible"] = np.where(_elig, "yes", "no (<400 compounds)")
comp = comp.sort_values("compounds", ascending=False)
s1 = comp.rename(columns={"target_organism": "organism"})[
    ["organism", "kingdom", "clade", "compounds", "linked_studies", "active_frac", "eligible"]]
s1["linked_studies"] = s1.linked_studies.astype("Int64")
s1["active_frac"] = s1.active_frac.round(3)
w(s1, "table_S1_panel_composition.csv")

# ------------------------------------------------- S2 protocol per organism
rep = pd.read_csv(R("m7_external", "results", "replicate_summary.csv"))
rep = rep[rep.organism.str.strip().ne("")].copy()
s2 = rep.rename(columns={
    "organism": "organism",
    "target_only_scaffold": "auc_scaffold",
    "target_only_document": "auc_study",
    "drop_target": "auc_drop",
    "pooled_scaffold": "auc_scaffold_pooled",
    "pooled_document": "auc_study_pooled",
    "pool_gain_scaffold": "pool_gain_scaffold",
    "pool_gain_document": "pool_gain_study"})
s2 = s2[["organism", "auc_scaffold", "auc_study", "auc_drop",
         "auc_scaffold_pooled", "auc_study_pooled",
         "pool_gain_scaffold", "pool_gain_study"]].sort_values("auc_drop", ascending=False)
w(s2.round(4), "table_S2_protocol_per_organism.csv")

# ------------------------------------------------ S3 decomposition per org
dec = pd.read_csv(R("m9_crypto", "results", "decomposition_summary.csv"))
dec = dec[dec.organism.str.strip().ne("")].copy()
dec["pooled_minus_within"] = dec.pooled - dec.within
dec["pooled_minus_between"] = dec.pooled - dec.between
s3 = dec[["organism", "pooled", "between", "within", "median_paper",
          "pooled_minus_within", "pooled_minus_between", "hit_rate_sd"]]
s3 = s3.sort_values("pooled_minus_within", ascending=False)
w(s3.round(4), "table_S3_decomposition_per_organism.csv")

# ------------------------------------------- S3b exact vs transformed-score
pw_p = pd.read_csv(R("m9_crypto", "results", "pairwise_panel_summary.csv"), index_col=0)
pw_c = pd.read_csv(R("m9_crypto", "results", "pairwise_cn_summary.csv"), index_col=0)
# The analysis modules wrote these grouping labels before the unit was
# renamed, and relabelling them here avoids refitting every model to change
# a string. GROUPING is the only place the old word survives.
GROUPING = {
    "publication (pair-level sharing)": "study (pair-level sharing)",
    "publication (single-publication compounds only)":
        "study (single-study compounds only)",
    "publication (arbitrary first document, as in c04)":
        "study (arbitrary first document, as in c04)",
    "publication x Murcko scaffold (series proxy)":
        "study x Murcko scaffold (series proxy)",
}
PW_MAIN = "publication (pair-level sharing)"


def _blk(df, ds):
    d = df.reset_index().rename(columns={"grouping": "grouping",
        "within": "AUC_W", "between": "AUC_B"})
    d["grouping"] = d.grouping.map(lambda g: GROUPING.get(g, g))
    d.insert(0, "dataset", ds)
    return d[["dataset", "grouping", "pooled", "AUC_W", "AUC_B",
              "f_within", "f_between", "resid"]]
s3b = pd.concat([_blk(pw_p, "26-organism panel"), _blk(pw_c, "CN-MIC")],
                ignore_index=True)
s3b = s3b.rename(columns={"resid": "max_reconstruction_residual"})
# the transformed-score diagnostics, reported for comparison
old = pd.read_csv(R("m9_crypto", "results", "decomposition_summary.csv"))
old = old[old.organism.str.strip().ne("")]
s3b = pd.concat([s3b, pd.DataFrame([dict(
    dataset="26-organism panel",
    grouping="transformed-score diagnostic: AUC on group-mean / group-centred scores",
    pooled=round(float(pw_p.loc[PW_MAIN, "pooled"]), 5),
    AUC_W=round(float(old.within.mean()), 5),
    AUC_B=round(float(old["between"].mean()), 5),
    f_within=None, f_between=None, max_reconstruction_residual=None)])],
    ignore_index=True)
for _c in ("pooled", "AUC_W", "AUC_B", "f_within", "f_between"):
    s3b[_c] = s3b[_c].astype(float).round(5)
s3b["max_reconstruction_residual"] = s3b["max_reconstruction_residual"].map(
    lambda v: "" if pd.isna(v) else f"{v:.2e}")
w(s3b, "table_S3b_exact_vs_transformed.csv")

# ------------------------------------------------- S3c per-organism, exact
pex = pd.read_csv(R("m9_crypto", "results", "pairwise_panel_per_organism.csv"))
pex = pex.rename(columns={"dataset": "organism", "auc_within": "AUC_W",
                          "auc_between": "AUC_B"})
pex["AUC_B_minus_AUC_W"] = pex.AUC_B - pex.AUC_W
# held-out active-fraction spread, carried over so the main text can cite a
# the exact decomposition, which S3 reports with the transformed estimator
pex = pex.merge(dec[["organism", "hit_rate_sd"]], on="organism", how="left")
assert pex.hit_rate_sd.notna().all(), "hit_rate_sd missing for some organism"
pex = pex[["organism", "pooled", "AUC_W", "AUC_B", "AUC_B_minus_AUC_W",
           "f_within", "f_between", "hit_rate_sd"]].sort_values("AUC_W")
w(pex.round(5), "table_S3c_exact_per_organism.csv")

# --------------------------------------------------- S10 assay vs study
av = pd.read_csv(R("m9_crypto", "results", "assay_vs_publication_summary.csv"))
av = av.rename(columns={"split_unit": "split_unit", "n_units": "n_units",
                        "roc_auc": "roc_auc", "sd": "sd"})
w(av.round(4), "table_S10a_split_unit.csv")

# ------------------------------------------------------- S10b MIC-like panel
ml = pd.read_csv(R("m9_crypto", "..", "m7_external", "results",
                   "miclike_panel_summary.csv"))
ml = ml.rename(columns={"scaffold": "auc_scaffold", "document": "auc_study",
                        "drop": "auc_drop", "auc_within": "AUC_W",
                        "auc_between": "AUC_B"})
ml = ml[["organism", "auc_scaffold", "auc_study", "auc_drop",
         "AUC_W", "AUC_B", "f_between"]]
w(ml.round(4), "table_S10b_miclike_panel.csv")

# ------------------------------------------------------- S11 model ranking
mr = pd.read_csv(R("m9_crypto", "results", "model_ranking_summary.csv"))
mr = mr.rename(columns={"within_publication": "within_study",
                        "between_publication": "between_study"})
mr = mr[["model", "pooled", "rank_pooled", "within_study", "rank_within",
         "rank_shift", "within_series", "between_study"]]
w(mr.round(5), "table_S11_model_ranking.csv")

# ------------------------------------------ S12 per-study with intervals
pp = pd.read_csv(R("m9_crypto", "results", "cn_per_paper_ci.csv"))
w(pp, "table_S12_per_study_ci.csv")

# -------------------------------------------- S6d CN-MIC headline + calibration
_cm = json.load(open(R("m9_crypto", "results", "cn_model.json")))
_ca = json.load(open(R("m9_crypto", "results", "cn_applicability.json")))
s6d = pd.DataFrame([
    dict(protocol="scaffold-disjoint", roc_auc=_cm["scaffold"]["auc"],
         roc_auc_sd=_cm["scaffold"]["auc_sd"], pr_auc=_cm["scaffold"]["pr"],
         brier=_ca["scaffold_brier"], n_folds=_cm["scaffold"]["n"]),
    dict(protocol="study-disjoint", roc_auc=_cm["document"]["auc"],
         roc_auc_sd=_cm["document"]["auc_sd"], pr_auc=_cm["document"]["pr"],
         brier=_ca["document_brier"], n_folds=_cm["document"]["n"])])
w(s6d.round(4), "table_S6d_cnmic_headline.csv")

# ------------------------------------------------- S13 BindingDB replication
bdb = pd.read_csv(R("m10_bindingdb", "results", "bindingdb_summary.csv"))
_gp = pd.read_csv(R("m10_bindingdb", "results", "bindingdb_gap_per_target.csv"))
_bs = pd.read_csv(R("m10_bindingdb", "results", "bindingdb_gap_bootstrap.csv"))
_sp = pd.read_csv(R("m10_bindingdb", "results", "bindingdb_splits.csv"))
_nf = (_sp[_sp["mode"] == "document"].groupby("uniprot").size()
       .rename("n_folds_study").reset_index())
bdb = (bdb.merge(_gp[["uniprot", "target", "organism", "gap", "folds_positive"]],
                 on="uniprot", how="left")
          .merge(_bs[["uniprot", "gap_lo", "gap_hi", "gap_fold_min", "gap_fold_max"]],
                 on="uniprot", how="left")
          .merge(_nf, on="uniprot", how="left"))
bdb["target"] = bdb.target.str.replace(r"\s+", " ", regex=True).str.strip()
bdb = bdb.rename(columns={"uniprot": "uniprot_target", "scaffold": "auc_scaffold",
                          "document": "auc_study", "drop": "auc_drop",
                          "auc_within": "AUC_W", "auc_between": "AUC_B",
                          "folds_positive": "folds_gap_positive",
                          "gap_lo": "gap_ci_low", "gap_hi": "gap_ci_high"})
bdb = bdb[["uniprot_target", "target", "organism", "auc_scaffold", "auc_study",
           "auc_drop", "pooled", "AUC_W", "AUC_B", "gap", "gap_ci_low", "gap_ci_high",
           "gap_fold_min", "gap_fold_max", "f_between",
           "n_folds_study", "folds_gap_positive"]
          ].sort_values("auc_drop", ascending=False)
w(bdb.round(4), "table_S13_bindingdb.csv")

# --------------------------- S17 test-set fraction, scaffold against study
tf = pd.read_csv(R("m7_external", "results", "test_fraction_check.csv"))
tf = tf.rename(columns={"excess": "excess_study_test_fraction",
                        "loss": "scaffold_minus_study_auc"})
w(tf.round(4), "table_S17_test_fraction.csv")


# ------------------------------- S16 strictly study-disjoint protocol
sp = json.load(open(R("m7_external", "results", "strict_panel.json")))
s16p = pd.DataFrame([
    dict(corpus=f"26-organism panel, {k}", n_organisms=v["n_organisms"],
         auc_scaffold=v["scaffold"], auc_study=v["document"],
         auc_drop=v["drop"], drop_wins=f"{v['drop_wins']}/{v['n_organisms']}",
         AUC_W=v["auc_within"], AUC_B=v["auc_between"], gap=v["gap"],
         gap_wins=f"{v['gap_wins']}/{v['n_organisms']}", f_between=v["f_between"],
         frac_test_bridged=v["frac_bridged_mean"], bridged_max=v["frac_bridged_max"])
    for k, v in sp.items() if isinstance(v, dict)])
w(s16p.round(4), "table_S16a_strict_panel.csv")
w(pd.read_csv(R("m7_external", "results", "strict_panel_per_organism.csv")).round(4),
  "table_S16b_strict_panel_per_organism.csv")
w(pd.read_csv(R("m7_external", "results", "strict_panel_corpora.csv")).round(4),
  "table_S16c_strict_panel_corpora.csv")

st = json.load(open(R("m9_crypto", "results", "strict.json")))
s16 = pd.DataFrame([
    dict(corpus=k, n_compounds=v["n_compounds"], n_folds=v["n_folds"],
         auc_scaffold=v["scaffold"], auc_study=v["document"],
         auc_drop=v["drop"], AUC_W=v["auc_within"], AUC_B=v["auc_between"],
         gap=v["gap"], f_between=v["f_between"],
         frac_test_bridged=v["frac_bridged_mean"],
         bridged_min=v["frac_bridged_min"], bridged_max=v["frac_bridged_max"],
         folds_scaffold_higher=v["folds_scaffold_higher"],
         scaffold_min=v["scaffold_min"], study_max=v["document_max"])
    for k, v in st.items()])
w(s16.round(4), "table_S16d_strict_cnmic.csv")

# ------------------------------------- S15 BindingDB, one endpoint at a time
ep = pd.read_csv(R("m10_bindingdb", "results", "bindingdb_endpoint_per_target.csv"))
ep = ep.rename(columns={"panel": "endpoint_panel", "uniprot": "uniprot_target",
                        "scaffold": "auc_scaffold", "document": "auc_study",
                        "drop": "auc_drop", "auc_within": "AUC_W",
                        "auc_between": "AUC_B"})
ep = ep[["endpoint_panel", "uniprot_target", "auc_scaffold", "auc_study",
         "auc_drop", "AUC_W", "AUC_B", "gap"]].sort_values(
    ["endpoint_panel", "auc_drop"], ascending=[True, False])
w(ep.round(4), "table_S15_bindingdb_endpoint.csv")

# ------------------------------------------- S14 BindingDB target overlap
ov = pd.read_csv(R("m10_bindingdb", "results", "bindingdb_target_overlap.csv"))
ov = ov.rename(columns={"a": "uniprot_a", "b": "uniprot_b",
                        "shared": "shared_compounds",
                        "frac_of_smaller": "frac_of_smaller_set",
                        "shared_pmids": "shared_studies"})
ov = ov.sort_values("frac_of_smaller_set", ascending=False)
w(ov.round(4), "table_S14_bindingdb_overlap.csv")

# ----------------------------------------------------------- S4 model grid
grid_cn = [
    ("L2 logistic regression", "C = 0.01"), ("L2 logistic regression", "C = 0.05"),
    ("L2 logistic regression", "C = 0.5"),
    ("LightGBM", "num_leaves = 31, lr = 0.05"), ("LightGBM", "num_leaves = 63, lr = 0.05"),
    ("LightGBM", "num_leaves = 15, lr = 0.02, reg_lambda = 10"),
    ("XGBoost", "max_depth = 4, lr = 0.05"), ("XGBoost", "max_depth = 6, lr = 0.05"),
    ("XGBoost", "max_depth = 3, lr = 0.02, reg_lambda = 10"),
    ("ExtraTrees", "min_samples_leaf = 1, n = 250"),
    ("ExtraTrees", "min_samples_leaf = 4, n = 250"),
    ("RandomForest", "min_samples_leaf = 2, n = 250"),
    ("MLP", "hidden = (256, 64), alpha = 1e-4"),
    ("MLP", "hidden = (512,), alpha = 1e-3"),
]
# The C. auris arms are prespecified rather than selected (Table S7a), so the
# nested-selection grid used in development (src/20_fully_nested.py) studies
# an analysis the manuscript does not report and is not tabulated here.
s4a = pd.DataFrame([("CN-MIC case study", f, h) for f, h in grid_cn],
                   columns=["grid", "family", "hyperparameters"])
w(s4a, "table_S4a_model_grid.csv")

cn = pd.read_csv(R("m9_crypto", "results", "cn_model.csv"))
s4b = cn[["mode", "rep", "n_train", "n_test", "pos", "best", "auc", "pr_auc", "pooled_auc"]].copy()
s4b.columns = ["protocol", "fold", "n_train", "n_test", "test_active_frac",
               "selected_model", "roc_auc", "pr_auc", "pooled_roc_auc"]
w(s4b.round(4), "table_S4b_cn_fold_selection.csv")

# --------------------------------------------------- S5 endpoint / cutoff
es = json.load(open(R("results", "endpoint_sensitivity.json")))
rows = []
for k, v in es.items():
    kind, label = k.split(":", 1)
    rows.append(dict(analysis=kind.strip(), setting=label.strip(),
                     n_compounds=v["n_auris"], active_frac=round(v["pos_rate"], 3),
                     auc_target_only=round(v["target_only"], 4),
                     auc_pooled=round(v["pooled"], 4),
                     delta=round(v["delta"], 4),
                     wins=f"{v['wins']}/{v['n']}", p_wilcoxon=round(v["p"], 4),
                     auc_zero_shot=round(v["zero_shot"], 4)))
w(pd.DataFrame(rows), "table_S5_endpoint_threshold_sensitivity.csv")

# ---------------------------------------------- S5b threshold x protocol
tp = pd.read_csv(R("m9_crypto", "results", "threshold_protocol_summary.csv"))
s5b = tp.rename(columns={"cutoff_uM": "activity_cutoff_uM", "n_compounds": "compounds",
                         "active_frac": "active_frac",
                         "scaffold": "auc_scaffold", "document": "auc_study",
                         "drop": "auc_drop"})
s5b = s5b[["activity_cutoff_uM", "compounds", "active_frac",
           "auc_scaffold", "auc_study", "auc_drop"]]
w(s5b.round(4), "table_S5b_threshold_protocol.csv")

# ------------------------------------------------ S6 CN-MIC + applicability
meta = json.load(open(R("m9_crypto", "data", "cn_mic_meta.json")))
app = json.load(open(R("m9_crypto", "results", "cn_applicability.json")))
cm = pd.read_parquet(R("m9_crypto", "data", "cn_mic.parquet"))
pred = pd.read_parquet(R("m9_crypto", "results", "cn_applicability.parquet"))
from sklearn.metrics import roc_auc_score
cens_rows = []
for mode in ("scaffold", "document"):
    sub = pred[pred["mode"] == mode]
    for lab, m in (("censored measurements only", sub.censored),
                   ("at least one exact value", ~sub.censored)):
        s = sub[m]
        cens_rows.append(dict(protocol=mode, stratum=lab, n=len(s),
                              active_frac=round(s.y.mean(), 3),
                              roc_auc=round(roc_auc_score(s.y, s.p), 4)))
s6c = pd.DataFrame(cens_rows)

aud = json.load(open(R("m9_crypto", "results", "cn_audit.json")))
s6a = pd.DataFrame([
    ("Records labelled before consensus filter", aud["labelled_records"]),
    ("Compounds dropped as ambiguous (30-70% disagreement)", meta["ambiguous_dropped"]),
    ("Compounds retained", meta["compounds"]),
    ("Records carried by retained compounds", aud["retained_records"]),
    ("Distinct assays", aud["distinct_assays_retained"]),
    ("Source studies", aud["distinct_documents_retained"]),
    ("Active at 10 uM (fraction)", round(meta["pos_rate"], 4)),
    ("Records censored (fraction, retained)", aud["censored_record_frac_retained"]),
    ("Compounds in >1 study", int((cm.n_documents > 1).sum())),
    ("Median records per compound", float(cm.n_records.median())),
    ("Max records per compound", int(cm.n_records.max())),
    ("Compounds with only censored records", int(cm.all_censored.sum())),
], columns=["property", "value"])
_per_doc = cm.assign(_d=cm.documents.astype(str).str.split("|")).explode("_d").groupby("_d").size()
s6a = pd.concat([s6a, pd.DataFrame([
    ("Median compounds per study", int(_per_doc.median())),
    ("Max compounds per study", int(_per_doc.max())),
], columns=["property", "value"])], ignore_index=True)
s6a["value"] = s6a["value"].map(lambda v: f"{v:g}" if isinstance(v, float) and v != int(v) else f"{int(v)}" if float(v).is_integer() else str(v))

band_rows = []
for k, v in app.items():
    if not isinstance(v, dict) or "auc" not in v:
        continue
    mode, band = k.split("_", 1)
    lo, hi = band.split("-")
    band_rows.append(dict(protocol=mode,
                          tanimoto_band=f"{float(lo):.1f}-{min(float(hi),1.0):.1f}",
                          n_test_compounds=v["n"], roc_auc=round(v["auc"], 4),
                          pr_auc=round(v["pr"], 4)))
s6b = pd.DataFrame(band_rows).sort_values(["protocol", "tanimoto_band"])

w(s6a, "table_S6a_cnmic_composition.csv")
w(s6b, "table_S6b_applicability_domain.csv")
w(s6c, "table_S6c_censoring_strata.csv")

# ------------------------------------------------------------- S7 C. auris
nums = json.load(open(os.path.join(HERE, "numbers.json")))
s7a = pd.DataFrame([dict(arm=k, mean_roc_auc=round(v["mean"], 4), sd=round(v["sd"], 4))
                    for k, v in nums["auris"].items()])
s7b = pd.DataFrame([dict(contrast=k, mean_delta=round(v["delta"], 4),
                         wins=f"{v['wins']}/{v['n']}", p_wilcoxon=round(v["p"], 4))
                    for k, v in nums["auris_contrasts"].items()])
rows = []
for split, d in nums["auris_temporal"].items():
    for arm, val in d.items():
        rows.append(dict(split=split, arm=arm, roc_auc=round(val, 4)))
s7c = pd.DataFrame(rows)
w(s7a, "table_S7a_auris_arms.csv")
w(s7b, "table_S7b_auris_contrasts.csv")
w(s7c, "table_S7c_auris_temporal.csv")

# --------------------------------------------------------- S8 corpus ladder
sc = pd.read_csv(R("m7_external", "results", "scale_summary.csv"))
s8 = sc.rename(columns={"host": "donor_organism", "ndoc_target": "n_studies_sampled",
                        "target_only_document": "auc_study",
                        "target_only_scaffold": "auc_scaffold",
                        "pooled_document": "auc_study_pooled",
                        "pooled_scaffold": "auc_scaffold_pooled",
                        "drop": "auc_drop", "pool_gain_document": "pool_gain_study"})
w(s8.round(4), "table_S8_corpus_size_ladder.csv")

# ------------------------------------------------------ S9 NN neighbourhood
dv = pd.read_csv(R("m7_external", "results", "diversity_v2.csv"))
s9 = dv.rename(columns={
    "n": "compounds", "n_docs": "linked_studies", "pos_rate": "active_frac",
    "scaf_per_cpd": "scaffolds_per_compound",
    "mean_nn_tanimoto": "nn_tanimoto",
    "frac_nn_same_doc": "nn_in_same_study",
    "n_same_doc": "n_same_pub", "agree_same_doc": "agree_same_pub",
    "kappa_same_doc": "kappa_same_pub",
    "n_diff_doc": "n_diff_pub", "agree_diff_doc": "agree_diff_pub",
    "kappa_diff_doc": "kappa_diff_pub",
    "n_forced_x": "n_forced_cross", "mean_forced_x_tanimoto": "forced_cross_tanimoto",
    "agree_forced_x": "agree_forced_cross", "kappa_forced_x": "kappa_forced_cross"})
s9 = s9[["corpus", "compounds", "active_frac", "nn_tanimoto", "nn_in_same_study",
         "n_same_pub", "agree_same_pub", "kappa_same_pub",
         "n_diff_pub", "agree_diff_pub", "kappa_diff_pub",
         "n_forced_cross", "forced_cross_tanimoto", "agree_forced_cross",
         "kappa_forced_cross"]]
w(s9.round(3), "table_S9_nearest_neighbour_structure.csv")

# ------------------------------------- S18 within-study by study type
dt = pd.read_csv(R("m9_crypto", "results", "doctype_within.csv"))
g = dt.groupby("corpus").agg(
    AUC_W_all=("auc_w_all", "mean"), AUC_W_articles=("auc_w_article", "mean"),
    AUC_W_deposits=("auc_w_deposit", "mean"),
    within_pairs=("n_w_all", "sum"), nonarticle_pairs=("n_w_deposit", "sum"),
    folds=("rep", "size")).reset_index()
g["nonarticle_pair_frac"] = g.nonarticle_pairs / g.within_pairs
g["shift"] = g.AUC_W_articles - g.AUC_W_all
g = g[["corpus", "folds", "AUC_W_all", "AUC_W_articles", "AUC_W_deposits",
       "shift", "nonarticle_pair_frac", "within_pairs", "nonarticle_pairs"]]
g = g.sort_values("nonarticle_pair_frac", ascending=False)
w(g.round(4), "table_S18_doctype_within.csv")

# ------------------------------------------- S19 who deposits into PubChem
ps = pd.read_csv(R("m8_scoping", "results", "pubchem_assay_sources.csv"))
ps = ps[ps.live_assays > 0].head(15)[
    ["source", "category", "live_assays", "frac_of_assays",
     "linked_substances", "substances_per_assay"]]
w(ps.round(5), "table_S19_pubchem_sources.csv")

print("done")
