#!/usr/bin/env python3
"""Rebuild numbers.json from the current result files.

Every entry is read from a file that run_all.sh writes, or from the source
line that sets a parameter. A missing input is an error rather than a stale
default, so a hand-edited or out-of-date copy cannot survive a rebuild.

numbers.json feeds the figure annotations and the C. auris supplementary
tables. It was previously maintained by hand, and after a re-run of the
analyses it silently kept the old values, so figures printed numbers the text
had moved past.
"""
import json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
def R(*p): return os.path.join(ROOT, *p)
def J(*p):
    f = R(*p)
    if not os.path.exists(f): sys.exit(f"missing result file: {f}")
    return json.load(open(f))
def C(*p):
    f = R(*p)
    if not os.path.exists(f): sys.exit(f"missing result file: {f}")
    return pd.read_csv(f)

n = {}

# ---- 26-organism protocol comparison -----------------------------------
rs = C("m7_external", "results", "replicate_summary.csv")
d = rs.target_only_scaffold - rs.target_only_document
from scipy import stats
n.update(n_org=int(len(rs)),
         scaf_mean=round(float(rs.target_only_scaffold.mean()), 4),
         doc_mean=round(float(rs.target_only_document.mean()), 4),
         drop_mean=round(float(d.mean()), 4),
         drop_min=round(float(d.min()), 4), drop_max=round(float(d.max()), 4),
         drop_p=float(stats.wilcoxon(d).pvalue), drop_wins=int((d > 0).sum()),
         pool_scaf=round(float(rs.pool_gain_scaffold.mean()), 4),
         pool_doc=round(float(rs.pool_gain_document.mean()), 4))
# the summary table is rounded to 4 dp, which creates ties and shifts a
# Wilcoxon, so the pool p-values are taken from the unrounded per-fold splits
_sp = C("m7_external", "results", "replicate_splits.csv")
_g = (_sp.assign(gain=_sp.pooled - _sp.target_only)
         .pivot_table(index="organism", columns="mode", values="gain", aggfunc="mean"))
n.update(pool_scaf_p=float(stats.wilcoxon(_g["scaffold"]).pvalue),
         pool_doc_p=float(stats.wilcoxon(_g["document"]).pvalue),
         pool_scaf_wins=int((_g["scaffold"] > 0).sum()),
         pool_doc_wins=int((_g["document"] > 0).sum()))

ds = C("m9_crypto", "results", "decomposition_summary.csv")
n["hitrate_sd"] = round(float(ds[ds.organism.str.strip().ne("")].hit_rate_sd.mean()), 4)

# ---- CN-MIC case study ---------------------------------------------------
meta = J("m9_crypto", "data", "cn_mic_meta.json")
cm = J("m9_crypto", "results", "cn_model.json")
au = J("m9_crypto", "results", "cn_audit.json")
cn = dict(meta)
cn.update(scaffold=cm["scaffold"], document=cm["document"],
          overstatement=cm["overstatement"], pool_gain=cm["pool_gain"],
          records_labelled=au["labelled_records"], records_retained=au["retained_records"],
          assays_retained=au["distinct_assays_retained"],
          censored_record_frac_retained=au["censored_record_frac_retained"],
          records_note="`records` and `censored_record_frac` are the pre-consensus "
                       "labelled stage; `records_retained` is after consensus")
n["cn"] = cn
mdl = C("m9_crypto", "results", "cn_model.csv")
sc, dc = mdl[mdl["mode"] == "scaffold"], mdl[mdl["mode"] == "document"]
n.update(cn_scaf=round(cm["scaffold"]["auc"], 4), cn_scaf_sd=round(cm["scaffold"]["auc_sd"], 4),
         cn_doc=round(cm["document"]["auc"], 4), cn_doc_sd=round(cm["document"]["auc_sd"], 4),
         cn_mw_p=float(stats.mannwhitneyu(sc.auc, dc.auc, alternative="greater").pvalue),
         cn_families=sorted(set(mdl.family)))

# ---- C. auris (unchanged by the CN-MIC re-run, read from its own results) --
ev = J("m7_external", "results", "external_validation.json")
n["auris"] = ev["doc_disjoint"]
n["auris_contrasts"] = ev["contrasts"]
n["auris_temporal"] = ev["temporal"]

# ---- parameters, read from the code that sets them ----------------------
import re
def const(path, pattern):
    m = re.search(pattern, open(R(*path)).read())
    if not m: sys.exit(f"could not read {pattern} from {os.path.join(*path)}")
    return int(m.group(1))

# the panel's donor-pool cap is set in the panel script, not the case study's
n["panel_pool_cap"] = const(("m7_external", "src", "m7_02_replicate.py"),
                            r'NPOOL\s*=\s*int\(os\.environ\.get\("NPOOL"\s*,\s*"(\d+)"\)\)')
n["cn_pool_cap"] = const(("m9_crypto", "src", "c02_model.py"),
                         r'NPOOL=int\(os\.environ\.get\("NPOOL","(\d+)"\)\)')
# The donor set the case study draws from. c02_model.py takes the compounds
# of the other organisms that have a feature row, and c00_features.py
# guarantees every compound in the activity table has one, so counting the
# activity table is exact and the 500 MB feature matrix is not needed to
# rebuild the manuscript from the shipped results.
_act = pd.read_parquet(R("m5_crosskingdom", "data", "activity.parquet"))
# what c02_model.py actually draws from: other organisms' compounds that have
# a feature row and a document membership, which it prints as it starts
import re as _re
_m = _re.search(r"pool (\d+) \|", open(R("m9_crypto", "results", "model.log")).read()) \
    if os.path.exists(R("m9_crypto", "results", "model.log")) else None
n["cn_pool_candidates"] = int(_act[_act.target_organism != "Cryptococcus neoformans"]
                              .std_smiles.nunique())
_sd_all = json.load(open(R("m7_external", "results", "smi_docs.json")))
n["cn_pool_size"] = int(_act[(_act.target_organism != "Cryptococcus neoformans")
                             & _act.std_smiles.isin(_sd_all)].std_smiles.nunique())
n["reps"] = dict(panel_protocol=int(C("m7_external", "results", "replicate_splits.csv")
                                    .groupby(["organism", "mode"]).size().max()),
                 decomposition=int(C("m9_crypto", "results", "pairwise_panel.csv").rep.nunique()),
                 cn_case_study=int(cm["scaffold"]["n"]),
                 auris=int(C("m7_external", "results", "external_validation.csv")
                           .query("split == 'document-disjoint'").shape[0]))

th = C("m9_crypto", "results", "threshold_protocol_summary.csv")
key = "cut_uM" if "cut_uM" in th.columns else th.columns[0]
dcol = "drop" if "drop" in th.columns else [c for c in th.columns if "drop" in c][0]
n["cn_threshold"] = {str(float(r[key])): {c: (round(float(r[c]), 4) if isinstance(r[c], (int, float, np.floating)) else r[c])
                                          for c in th.columns if c != key}
                     for _, r in th.iterrows()}
n["cn_threshold_drop_range"] = [round(float(th[dcol].min()), 4), round(float(th[dcol].max()), 4)]

# C. auris compound counts under the three endpoint definitions, each read
# from the file that produced it
_ev = C("m7_external", "results", "external_validation.csv")
_r0 = _ev[_ev.split == "document-disjoint"].iloc[0]
n["auris_cpds_arms"] = int(_r0.n_train + _r0.n_test)
n["auris_cpds_panel"] = int(_act[_act.target_organism == "Candidozyma auris"].std_smiles.nunique())
_es = J("results", "endpoint_sensitivity.json")
n["auris_cpds_miclike"] = int(_es["endpoint: MIC-like only"]["n_auris"])
n["auris_cpds_arms_check"] = int(_es["endpoint: all (as published)"]["n_auris"])

# ---- exact decomposition -------------------------------------------------
pw = J("m9_crypto", "results", "pairwise.json")
pex = C("m9_crypto", "results", "pairwise_panel_per_organism.csv")
pan = C("m9_crypto", "results", "pairwise_panel_summary.csv")
cns = C("m9_crypto", "results", "pairwise_cn_summary.csv")
def grp(df, name):
    # bracket access, not attribute access: `r.between` resolves to
    # pandas.Series.between, which has bitten this project three times
    r = df[df.grouping == name].iloc[0]
    return dict(pooled=round(float(r["pooled"]), 5), auc_within=round(float(r["within"]), 5),
                auc_between=round(float(r["between"]), 5),
                f_within=round(float(r["f_within"]), 5),
                f_between=round(float(r["f_between"]), 5))
n["exact"] = dict(
    panel={k: grp(pan, k) for k in pan.grouping},
    cn={k: grp(cns, k) for k in cns.grouping},
    panel_n_org=pw["n_organisms"], panel_gap=round(pw["gap_between_minus_within"], 5),
    panel_gap_wins=pw["gap_wins"], panel_gap_p=pw["gap_p"],
    panel_within_min=round(pw["within_min"], 5), panel_within_max=round(pw["within_max"], 5),
    panel_within_min_org=pw["within_min_org"], panel_within_max_org=pw["within_max_org"],
    panel_within_below_070=int((pex.auc_within < 0.70).sum()),
    panel_within_below_065=int((pex.auc_within < 0.65).sum()),
    panel_fb_min=round(pw["panel_f_between_min"], 5), panel_fb_max=round(pw["panel_f_between_max"], 5),
    panel_fb_min_org=str(pex.loc[pex.f_between.idxmin(), pex.columns[0]]),
    pooled_vs_between_r=round(float(pex.pooled.corr(pex.auc_between)), 5),
    pooled_vs_between_absdiff=round(float((pex.pooled - pex.auc_between).abs().mean()), 5),
    pooled_vs_within_r=round(float(pex.pooled.corr(pex.auc_within)), 5),
    max_residual=max(pw["max_residual_panel"], pw["max_residual_cn"]))

n["assay"] = J("m9_crypto", "results", "assay_vs_publication.json")
n["model_ranking"] = J("m9_crypto", "results", "model_ranking.json")
n["per_pub_ci"] = J("m9_crypto", "results", "cn_per_paper_ci.json")
n["miclike"] = J("m7_external", "results", "miclike_panel.json")
n["strict"] = J("m9_crypto", "results", "strict.json")
# the panel-wide strict rerun, distinct from the CN-MIC one above; the
# manuscript quotes this one for the 25-organism claim
n["strict_panel"] = J("m7_external", "results", "strict_panel.json")
n["bindingdb"] = J("m10_bindingdb", "results", "bindingdb.json")
n["bindingdb_bootstrap"] = J("m10_bindingdb", "results", "bindingdb_bootstrap.json")
n["bindingdb_endpoint"] = J("m10_bindingdb", "results", "bindingdb_endpoint.json")

n["auris_exact"] = J("m9_crypto", "results", "auris_exact.json")

n["_note"] = ("generated by make_numbers.py from the result files. Do not edit "
              "by hand: a hand-edited copy silently went stale once already.")

json.dump(n, open(os.path.join(HERE, "numbers.json"), "w"), indent=1)
print(f"numbers.json rebuilt: {len(n)} top-level keys")
for k in ("drop_mean", "cn_scaf", "cn_doc"):
    print(f"  {k}: {n[k]}")
print(f"  model_ranking.spearman: {n['model_ranking']['spearman']:.4f}, "
      f"max_rank_shift: {n['model_ranking']['max_rank_shift']}")
print(f"  per_pub_ci.n_evaluable: {n['per_pub_ci']['n_evaluable']}")
