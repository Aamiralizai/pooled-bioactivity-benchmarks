#!/usr/bin/env python3
'Standardise structures, convert activity units and assign consensus labels.'
import glob, json, os, sys
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog("rdApp.*")

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "data", "raw")
PROC = os.path.join(HERE, "..", "data", "proc")
os.makedirs(PROC, exist_ok=True)

ACTIVE_UM = 10.0            # <=10 uM  => active   (standard antifungal hit cutoff)
INACTIVE_UM = 10.0
_lfc = rdMolStandardize.LargestFragmentChooser()
_un = rdMolStandardize.Uncharger()

def standardize(smi):
    if not smi: return None, None
    m = Chem.MolFromSmiles(smi)
    if m is None: return None, None
    try:
        m = _lfc.choose(m); m = _un.uncharge(m)
        m = rdMolStandardize.Normalize(m)
    except Exception:
        return None, None
    if m is None or m.GetNumHeavyAtoms() < 5: return None, None
    if not any(a.GetSymbol()=="C" for a in m.GetAtoms()): return None, None
    try:
        return Chem.MolToSmiles(m), Descriptors.MolWt(m)
    except Exception:
        return None, None

def load():
    rows=[]
    for f in sorted(glob.glob(os.path.join(RAW,"*.jsonl"))):
        with open(f) as fh:
            for line in fh:
                line=line.strip()
                if line: rows.append(json.loads(line))
    return pd.DataFrame(rows)

def to_um(v, units, mw):
    """Convert a standard_value+units to micromolar. Returns NaN if not a
    concentration (e.g. percent inhibition, CFU counts, mg/kg in-vivo doses)."""
    if v is None or (isinstance(v,float) and np.isnan(v)): return np.nan
    if not isinstance(units,str): return np.nan
    u = units.strip().lower().replace(" ", "").replace("-1","")
    # molar
    if u in ("nm","nmol/l"):            return v/1000.0
    if u in ("um","umol/l","microm"):   return v
    if u in ("mm","mmol/l"):            return v*1000.0
    if u in ("m","mol/l"):              return v*1e6
    # mass/volume -> needs MW
    mass_per_ml = None
    if u in ("ug.ml","ugml","ug/ml","mg.l","mg/l","microg/cm3","ug/cm3","ppm"):
        mass_per_ml = v*1e-6                      # grams per mL
    elif u in ("mg.ml","mg/ml","g.l","g/l"):
        mass_per_ml = v*1e-3
    elif u in ("ng.ml","ng/ml","ug.l","ug/l"):
        mass_per_ml = v*1e-9
    if mass_per_ml is not None:
        if not mw or mw<=0 or (isinstance(mw,float) and np.isnan(mw)): return np.nan
        return (mass_per_ml/mw)*1e6*1000.0        # mol/mL -> mol/L -> uM
    # amount/volume oddities seen in ChEMBL
    if u in ("umol/ml",):  return v*1000.0
    return np.nan

def main(early_endpoints=False):
    df = load()
    print(f"raw records: {len(df)}")
    df["standard_value"]=pd.to_numeric(df["standard_value"], errors="coerce")

    # keep potency-like endpoints only
    keep_types={"MIC","MIC50","MIC90","MIC80","MIC=>50","MFC","MBC","IC50","EC50"}
    if early_endpoints:
        keep_types.remove("MIC=>50")
    df=df[df["standard_type"].isin(keep_types)]
    print(f"after endpoint filter: {len(df)}")

    # drop flagged / duplicate records
    before=len(df)
    df=df[df["data_validity_comment"].isna()]
    df=df[df["potential_duplicate"].isin([0,False,None,np.nan]) | df["potential_duplicate"].isna()]
    print(f"after validity/dup filter: {len(df)} (dropped {before-len(df)})")

    df=df.dropna(subset=["canonical_smiles","standard_value"])
    print(f"with smiles+value: {len(df)}")

    # standardize unique structures once
    uniq=df["canonical_smiles"].unique()
    print(f"standardizing {len(uniq)} unique SMILES ...")
    cache={s:standardize(s) for s in uniq}
    df["std_smiles"]=df["canonical_smiles"].map(lambda s: cache[s][0])
    df["mw"]=df["canonical_smiles"].map(lambda s: cache[s][1])
    df=df.dropna(subset=["std_smiles"])
    print(f"after standardization: {len(df)}  unique cpds {df['std_smiles'].nunique()}")

    df["value_um"]=[to_um(v,u,mw) for v,u,mw in zip(df["standard_value"],df["standard_units"],df["mw"])]
    df=df.dropna(subset=["value_um"])
    df=df[(df["value_um"]>0)&(df["value_um"]<1e7)]
    print(f"with molar value: {len(df)}")

    df["pmic"]=-np.log10(df["value_um"]*1e-6)
    rel=df["standard_relation"].fillna("=")
    df["censored"]=~rel.isin(["=","~"])

    # binary label; censored handled conservatively
    def label(row):
        v,r=row["value_um"],(row["standard_relation"] or "=")
        if r in ("=","~"): return 1 if v<=ACTIVE_UM else 0
        if r == ">":  return 0 if v >= INACTIVE_UM else np.nan   # ">100" -> inactive
        # ">= c" admits a true value of exactly c, which is active,
        # so unlike "> c" it decides nothing at the cutoff itself
        if r == ">=": return 0 if v > INACTIVE_UM else np.nan
        if r in ("<","<="): return 1 if v<=ACTIVE_UM else np.nan     # "<1"   -> active
        return np.nan
    df["active"]=df.apply(label,axis=1)
    df=df.dropna(subset=["active"]); df["active"]=df["active"].astype(int)
    print(f"labelled: {len(df)}")

    # aggregate per (compound, organism)
    g=df.groupby(["std_smiles","target_organism"])
    agg=g.agg(pmic_median=("pmic","median"),
              n_meas=("pmic","size"),
              frac_active=("active","mean"),
              any_censored=("censored","any"),
              mw=("mw","first"),
              n_docs=("document_chembl_id","nunique")).reset_index()
    # consensus label: require agreement; drop ambiguous 0.3-0.7
    agg=agg[(agg["frac_active"]<=0.3)|(agg["frac_active"]>=0.7)]
    agg["active"]=(agg["frac_active"]>=0.7).astype(int)
    print(f"compound-organism pairs: {len(agg)}")
    print(agg.groupby("target_organism").agg(n=("active","size"),pos=("active","mean")).round(3))
    agg.to_parquet(os.path.join(PROC,"activity.parquet"), index=False)
    print("wrote", os.path.join(PROC,"activity.parquet"))

if __name__=="__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--early-endpoints", action="store_true",
                     help="Use the endpoint set from the early fungal experiments")
    main(early_endpoints=cli.parse_args().early_endpoints)
