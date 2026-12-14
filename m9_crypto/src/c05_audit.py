#!/usr/bin/env python3
"""Corpus-level counts for CN-MIC that the per-compound table cannot give.

cn_mic.csv carries an `assays` column that is the number of DISTINCT assays
per compound. Summing that column counts an assay once per compound that
appears in it, so it is not the number of assays in the benchmark. This
replays c01's filters on the raw records and reports corpus-level counts:
distinct assays, distinct documents, and how many records the retained
compounds actually carry.
"""
import os, json, importlib.util, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
M9   = os.path.join(HERE, ".."); ROOT = os.path.join(M9, "..")
OUT  = os.path.join(M9, "results")
ORG, CUT = "Cryptococcus neoformans", 10.0
MIC_LIKE = {"MIC", "MIC50", "MIC80", "MIC90", "MIC=>50"}

spec = importlib.util.spec_from_file_location("prep", os.path.join(ROOT, "src", "02_prepare.py"))
prep = importlib.util.module_from_spec(spec); spec.loader.exec_module(prep)

d = pd.DataFrame([json.loads(l) for l in
                  open(os.path.join(ROOT, "data", "raw", "Cryptococcus_neoformans.jsonl")) if l.strip()])
d["standard_value"] = pd.to_numeric(d["standard_value"], errors="coerce")
d = d[d.target_organism == ORG]
d = d[d.standard_type.isin(MIC_LIKE)]
d = d[d.data_validity_comment.isna()]
d = d[d.potential_duplicate.isin([0, False, None, np.nan]) | d.potential_duplicate.isna()]
d = d.dropna(subset=["canonical_smiles", "standard_value"])

cache = {s: prep.standardize(s) for s in d.canonical_smiles.unique()}
d["std_smiles"] = d.canonical_smiles.map(lambda s: cache[s][0])
d["mw"] = d.canonical_smiles.map(lambda s: cache[s][1])
d = d.dropna(subset=["std_smiles"])
d["value_um"] = [prep.to_um(v, u, m) for v, u, m in zip(d.standard_value, d.standard_units, d.mw)]
d = d.dropna(subset=["value_um"]); d = d[(d.value_um > 0) & (d.value_um < 1e7)]
rel = d.standard_relation.fillna("=")
d["censored"] = ~rel.isin(["=", "~"])
def lab(v, r):
    if r in ("=", "~"):  return 1.0 if v <= CUT else 0.0
    if r == ">":  return 0.0 if v >= CUT else np.nan
    # ">= c" admits a true value of exactly c, which is active,
    # so unlike "> c" it decides nothing at the cutoff itself
    if r == ">=": return 0.0 if v > CUT else np.nan
    if r in ("<", "<="): return 1.0 if v <= CUT else np.nan
    return np.nan
d["active_rec"] = [lab(v, r) for v, r in zip(d.value_um, rel)]
d = d.dropna(subset=["active_rec"])
labelled = len(d)

keep = set(pd.read_csv(os.path.join(M9, "data", "cn_mic.csv")).std_smiles)
r = d[d.std_smiles.isin(keep)]

a = dict(labelled_records=int(labelled),
         retained_compounds=int(r.std_smiles.nunique()),
         retained_records=int(len(r)),
         distinct_assays_labelled=int(d.assay_chembl_id.nunique()),
         distinct_assays_retained=int(r.assay_chembl_id.nunique()),
         distinct_documents_labelled=int(d.document_chembl_id.nunique()),
         distinct_documents_retained=int(r.document_chembl_id.nunique()),
         censored_record_frac_labelled=round(float(d.censored.mean()), 4),
         censored_record_frac_retained=round(float(r.censored.mean()), 4))
json.dump(a, open(os.path.join(OUT, "cn_audit.json"), "w"), indent=1)
for k, v in a.items():
    print(f"  {k:32s} {v}")
print("\nwrote cn_audit.json")
