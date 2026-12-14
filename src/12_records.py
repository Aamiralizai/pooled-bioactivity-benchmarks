#!/usr/bin/env python3
'Build the record-level table with endpoint and censoring annotations.'
import os, sys
import numpy as np, pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import importlib.util
spec=importlib.util.spec_from_file_location("prep",os.path.join(HERE,"02_prepare.py"))
prep=importlib.util.module_from_spec(spec); spec.loader.exec_module(prep)

PROC=os.path.join(HERE,"..","data","proc")
ACTIVE_UM=prep.ACTIVE_UM; INACTIVE_UM=prep.INACTIVE_UM

MIC_LIKE={"MIC","MIC50","MIC80","MIC90","MIC=>50"}
CIDAL={"MFC","MBC"}
GROWTH={"IC50","EC50"}
def endpoint_class(t):
    if t in MIC_LIKE: return "MIC-like"
    if t in CIDAL:    return "cidal"
    if t in GROWTH:   return "growth-inhibition"
    return "other"

def main():
    df=prep.load()
    print(f"raw records: {len(df)}")
    df["standard_value"]=pd.to_numeric(df["standard_value"],errors="coerce")
    keep_types={"MIC","MIC50","MIC90","MIC80","MIC=>50","MFC","MBC","IC50","EC50"}
    df=df[df["standard_type"].isin(keep_types)]
    df=df[df["data_validity_comment"].isna()]
    df=df[df["potential_duplicate"].isin([0,False,None,np.nan]) | df["potential_duplicate"].isna()]
    df=df.dropna(subset=["canonical_smiles","standard_value"])
    uniq=df["canonical_smiles"].unique()
    print(f"standardizing {len(uniq)} unique SMILES ...",flush=True)
    cache={s:prep.standardize(s) for s in uniq}
    df["std_smiles"]=df["canonical_smiles"].map(lambda s: cache[s][0])
    df["mw"]=df["canonical_smiles"].map(lambda s: cache[s][1])
    df=df.dropna(subset=["std_smiles"])
    df["value_um"]=[prep.to_um(v,u,mw) for v,u,mw in
                    zip(df["standard_value"],df["standard_units"],df["mw"])]
    df=df.dropna(subset=["value_um"])
    df=df[(df["value_um"]>0)&(df["value_um"]<1e7)]
    df["pmic"]=-np.log10(df["value_um"]*1e-6)
    rel=df["standard_relation"].fillna("=")
    df["relation"]=rel
    df["censored"]=~rel.isin(["=","~"])
    df["cens_dir"]=np.where(rel.isin([">",">="]),"right",
                    np.where(rel.isin(["<","<="]),"left","none"))
    df["endpoint_class"]=df["standard_type"].map(endpoint_class)

    def label(v,r):
        if r in ("=","~"): return 1 if v<=ACTIVE_UM else 0
        if r == ">":  return 0 if v >= INACTIVE_UM else np.nan
        # ">= c" admits a true value of exactly c, which is active,
        # so unlike "> c" it decides nothing at the cutoff itself
        if r == ">=": return 0 if v > INACTIVE_UM else np.nan
        if r in ("<","<="): return 1 if v<=ACTIVE_UM else np.nan
        return np.nan
    df["active"]=[label(v,r) for v,r in zip(df["value_um"],df["relation"])]

    cols=["std_smiles","target_organism","standard_type","endpoint_class",
          "relation","censored","cens_dir","value_um","pmic","active","mw",
          "document_chembl_id","molecule_chembl_id","assay_chembl_id"]
    cols=[c for c in cols if c in df.columns]
    out=df[cols].copy()
    out.to_parquet(os.path.join(PROC,"records.parquet"),index=False)
    print(f"wrote records.parquet: {len(out)} records, "
          f"{out['std_smiles'].nunique()} compounds")
    print("\n=== endpoint class x organism (records) ===")
    print(pd.crosstab(out["target_organism"],out["endpoint_class"]))
    print("\n=== C. auris detail ===")
    au=out[out["target_organism"]=="Candidozyma auris"]
    print(au.groupby(["endpoint_class","standard_type"]).agg(
        records=("pmic","size"),compounds=("std_smiles","nunique"),
        pct_censored=("censored","mean")).round(3))
    print("\n=== censoring by organism ===")
    print(out.groupby("target_organism").agg(
        records=("pmic","size"),pct_censored=("censored","mean"),
        pct_right=("cens_dir",lambda s:(s=="right").mean()),
        pct_left=("cens_dir",lambda s:(s=="left").mean())).round(3))

if __name__=="__main__":
    main()
