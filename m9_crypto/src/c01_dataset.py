#!/usr/bin/env python3
"""CN-MIC: a document-annotated Cryptococcus neoformans activity benchmark.

C. neoformans is a WHO CRITICAL priority fungal pathogen and cryptococcal
meningitis kills on the order of 100,000 people a year, yet the survey behind
Module 15 found one published QSAR/ML activity-prediction paper for it and no
public benchmark dataset for any fungal species.

This builds one. Design choices are the ones Modules 1-14 forced:

  - MIC-like endpoints only (MIC, MIC50, MIC80, MIC90, MIC=>50). Mixing MFC
    and IC50 into one label was a real curation flaw in Module 1.
  - Censored records ('>64 ug/mL') kept for classification, where they are
    reliable inactives, and flagged so they can be excluded or treated as
    intervals downstream.
  - Every compound carries its SOURCE DOCUMENTS, because Module 14 showed a
    benchmark without publication provenance cannot be evaluated honestly.
  - Consensus labelling: compounds with 30-70% disagreement across records are
    dropped rather than forced to a majority vote.
"""
import os, json, glob, importlib.util, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

HERE=os.path.dirname(os.path.abspath(__file__))
M9=os.path.join(HERE,".."); ROOT=os.path.join(M9,"..")
OUT=os.path.join(M9,"data"); os.makedirs(OUT,exist_ok=True)
ORG="Cryptococcus neoformans"
MIC_LIKE={"MIC","MIC50","MIC80","MIC90","MIC=>50"}
CUT=float(os.environ.get("CUT","10"))

def main():
    spec=importlib.util.spec_from_file_location("prep",os.path.join(ROOT,"src","02_prepare.py"))
    prep=importlib.util.module_from_spec(spec); spec.loader.exec_module(prep)
    src=os.path.join(ROOT,"data","raw","Cryptococcus_neoformans.jsonl")
    recs=[json.loads(l) for l in open(src) if l.strip()]
    d=pd.DataFrame(recs)
    print(f"raw records: {len(d)}")
    d["standard_value"]=pd.to_numeric(d["standard_value"],errors="coerce")
    d=d[d.target_organism==ORG]
    print(f"  organism match: {len(d)}")
    print("  endpoint types present:",dict(d.standard_type.value_counts().head(10)))
    d=d[d.standard_type.isin(MIC_LIKE)]
    d=d[d.data_validity_comment.isna()]
    d=d[d.potential_duplicate.isin([0,False,None,np.nan])|d.potential_duplicate.isna()]
    d=d.dropna(subset=["canonical_smiles","standard_value"])
    print(f"  MIC-like, valid, non-duplicate: {len(d)}")

    uq=d.canonical_smiles.unique(); print(f"  standardizing {len(uq)} structures ...",flush=True)
    cache={s:prep.standardize(s) for s in uq}
    d["std_smiles"]=d.canonical_smiles.map(lambda s:cache[s][0])
    d["mw"]=d.canonical_smiles.map(lambda s:cache[s][1])
    d=d.dropna(subset=["std_smiles"])
    d["value_um"]=[prep.to_um(v,u,m) for v,u,m in zip(d.standard_value,d.standard_units,d.mw)]
    d=d.dropna(subset=["value_um"]); d=d[(d.value_um>0)&(d.value_um<1e7)]
    rel=d.standard_relation.fillna("=")
    d["relation"]=rel; d["censored"]=~rel.isin(["=","~"])
    d["pmic"]=-np.log10(d.value_um*1e-6)
    def lab(v,r):
        if r in ("=","~"):  return 1.0 if v<=CUT else 0.0
        if r == ">":  return 0.0 if v >= CUT else np.nan
        # ">= c" admits a true value of exactly c, which is active,
        # so unlike "> c" it decides nothing at the cutoff itself
        if r == ">=": return 0.0 if v > CUT else np.nan
        if r in ("<","<="): return 1.0 if v<=CUT else np.nan
        return np.nan
    d["active_rec"]=[lab(v,r) for v,r in zip(d.value_um,d.relation)]
    d=d.dropna(subset=["active_rec"])
    print(f"  labelled records: {len(d)}  ({d.censored.mean():.1%} censored)")

    g=(d.groupby("std_smiles").agg(
        frac_active=("active_rec","mean"), n_records=("active_rec","size"),
        pmic_median=("pmic","median"), any_censored=("censored","any"),
        all_censored=("censored","all"), mw=("mw","first"),
        documents=("document_chembl_id",lambda s:sorted(set(s.dropna()))),
        assays=("assay_chembl_id",lambda s:sorted(set(s.dropna())))).reset_index())
    amb=((g.frac_active>0.3)&(g.frac_active<0.7)).sum()
    g=g[(g.frac_active<=0.3)|(g.frac_active>=0.7)].copy()
    g["active"]=(g.frac_active>=0.7).astype(int)
    g["n_documents"]=g.documents.map(len)
    g["n_assays"]=g.assays.map(len)
    g=g[g.n_documents>0].reset_index(drop=True)
    ndoc=len({x for D in g.documents for x in D})
    print(f"\n  dropped {amb} compounds with 30-70% cross-record disagreement")
    print(f"  FINAL: {len(g)} compounds, {ndoc} source documents, "
          f"{g.active.mean():.1%} active at {CUT:g} uM")
    print(f"  median records/compound {g.n_records.median():.0f}, "
          f"compounds/document {len(g)/ndoc:.1f}")
    print(f"  {g.all_censored.mean():.1%} of compounds have only censored measurements")

    nassay=len({x for A in g.assays for x in A})
    print(f"  {nassay} source assays, {nassay/ndoc:.1f} per document")
    g["documents"]=g.documents.map(lambda L:"|".join(L))
    g["assays"]=g.assays.map(lambda L:"|".join(L))
    g.to_parquet(os.path.join(OUT,"cn_mic.parquet"),index=False)
    g.to_csv(os.path.join(OUT,"cn_mic.csv"),index=False)
    meta=dict(name="CN-MIC",organism=ORG,endpoint="MIC-like (MIC/MIC50/MIC80/MIC90)",
              activity_cutoff_uM=CUT,compounds=int(len(g)),documents=int(ndoc),
              records=int(len(d)),assays=int(nassay),pos_rate=float(g.active.mean()),
              censored_record_frac=float(d.censored.mean()),
              ambiguous_dropped=int(amb),source="ChEMBL via target_organism",
              note="每 compound carries its source ChEMBL document IDs so that "
                   "publication-disjoint evaluation is possible.")
    meta["note"]=("each compound carries its source ChEMBL document and assay "
                  "IDs, pipe-separated, so that publication-disjoint and "
                  "assay-disjoint evaluation are both possible without "
                  "re-querying ChEMBL")
    json.dump(meta,open(os.path.join(OUT,"cn_mic_meta.json"),"w"),indent=2)
    print(f"\nwrote data/cn_mic.{{parquet,csv}} and cn_mic_meta.json")

if __name__=="__main__":
    main()
