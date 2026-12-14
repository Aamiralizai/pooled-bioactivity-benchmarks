#!/usr/bin/env python3
"""M4 step 2 - curate bacterial data and featurize (same rules as Module 1)."""
import json, os, sys, warnings
from m4_01_download import CLADE
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog("rdApp.*")

HERE=os.path.dirname(os.path.abspath(__file__)); M4=os.path.join(HERE,"..")
RAW=os.path.join(M4,"data"); PROC=os.path.join(M4,"data","proc"); os.makedirs(PROC,exist_ok=True)
ACTIVE_UM=10.0; NBITS=2048
_lfc=rdMolStandardize.LargestFragmentChooser(); _un=rdMolStandardize.Uncharger()
_gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=NBITS)
DESCS=["MolWt","MolLogP","TPSA","NumHDonors","NumHAcceptors","NumRotatableBonds",
       "RingCount","NumAromaticRings","FractionCSP3","HeavyAtomCount","qed"]
_d={n:getattr(Descriptors,n) for n in DESCS if hasattr(Descriptors,n)}

def standardize(smi):
    if not smi: return None,None
    m=Chem.MolFromSmiles(smi)
    if m is None: return None,None
    try: m=_lfc.choose(m); m=_un.uncharge(m); m=rdMolStandardize.Normalize(m)
    except Exception: return None,None
    if m is None or m.GetNumHeavyAtoms()<5: return None,None
    try: return Chem.MolToSmiles(m),Descriptors.MolWt(m)
    except Exception: return None,None

def to_um(v,u,mw):
    if v is None or (isinstance(v,float) and np.isnan(v)): return np.nan
    if not isinstance(u,str): return np.nan
    u=u.strip().lower().replace(" ","").replace("-1","")
    if u in ("nm","nmol/l"): return v/1000.0
    if u in ("um","umol/l","microm"): return v
    if u in ("mm","mmol/l"): return v*1000.0
    if u in ("m","mol/l"): return v*1e6
    g=None
    if u in ("ug.ml","ugml","ug/ml","mg.l","mg/l","microg/cm3","ppm"): g=v*1e-6
    elif u in ("mg.ml","mg/ml","g.l","g/l"): g=v*1e-3
    elif u in ("ng.ml","ng/ml","ug.l","ug/l"): g=v*1e-9
    if g is not None:
        if not mw or mw<=0 or (isinstance(mw,float) and np.isnan(mw)): return np.nan
        return (g/mw)*1e6*1000.0
    return np.nan

def main():
    rows=[]
    # M4 used the seven bacterial species from its download manifest.
    # The cross-kingdom module reads the additional raw files separately.
    for organism in sorted(CLADE):
        f = os.path.join(RAW, organism.replace(" ", "_") + ".jsonl")
        for line in open(f):
            line=line.strip()
            if line: rows.append(json.loads(line))
    df=pd.DataFrame(rows); print(f"raw records: {len(df)}")
    df["standard_value"]=pd.to_numeric(df["standard_value"],errors="coerce")
    df=df[df["data_validity_comment"].isna()]
    df=df.dropna(subset=["canonical_smiles","standard_value"])
    uniq=df["canonical_smiles"].unique(); print(f"standardizing {len(uniq)} structures ...")
    cache={s:standardize(s) for s in uniq}
    df["std_smiles"]=df["canonical_smiles"].map(lambda s:cache[s][0])
    df["mw"]=df["canonical_smiles"].map(lambda s:cache[s][1])
    df=df.dropna(subset=["std_smiles"])
    df["um"]=[to_um(v,u,m) for v,u,m in zip(df["standard_value"],df["standard_units"],df["mw"])]
    df=df.dropna(subset=["um"]); df=df[(df["um"]>0)&(df["um"]<1e7)]
    rel=df["standard_relation"].fillna("=")
    def lab(v,r):
        if r in ("=","~"): return 1 if v<=ACTIVE_UM else 0
        if r == ">":  return 0 if v>ACTIVE_UM or v==ACTIVE_UM else np.nan
        # ">= c" admits a true value of exactly c, which is active,
        # so unlike "> c" it decides nothing at the cutoff itself
        if r == ">=": return 0 if v>ACTIVE_UM else np.nan
        if r in ("<","<="): return 1 if v<=ACTIVE_UM else np.nan
        return np.nan
    df["active"]=[lab(v,r) for v,r in zip(df["um"],rel)]
    df=df.dropna(subset=["active"]); df["active"]=df["active"].astype(int)
    agg=(df.groupby(["std_smiles","target_organism","clade"])
           .agg(frac=("active","mean"),n=("active","size")).reset_index())
    agg=agg[(agg["frac"]<=0.3)|(agg["frac"]>=0.7)]
    agg["active"]=(agg["frac"]>=0.7).astype(int)
    print(f"\ncompound-organism pairs: {len(agg)}")
    print(agg.groupby(["clade","target_organism"]).agg(n=("active","size"),
          pos=("active","mean")).round(3).to_string())
    agg.to_parquet(os.path.join(PROC,"activity.parquet"),index=False)

    smis=agg["std_smiles"].unique().tolist()
    print(f"\nfeaturizing {len(smis)} compounds ...")
    F=np.zeros((len(smis),NBITS+len(_d)),dtype=np.float32); ok=np.zeros(len(smis),bool); sc=[]
    for i,s in enumerate(smis):
        m=Chem.MolFromSmiles(s)
        if m is None: sc.append(""); continue
        try:
            F[i,:NBITS]=_gen.GetFingerprintAsNumPy(m)
            F[i,NBITS:]=[f(m) for f in _d.values()]; ok[i]=True
            sc.append(Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m)) or "ACYCLIC")
        except Exception: sc.append("")
    F=np.nan_to_num(F,nan=0.,posinf=0.,neginf=0.)
    np.savez_compressed(os.path.join(PROC,"features.npz"),F=F[ok],
                        smiles=np.array(smis,dtype=object)[ok],
                        scaffold=np.array(sc,dtype=object)[ok])
    print(f"features: {F[ok].shape}  scaffolds {len(set(np.array(sc,dtype=object)[ok]))}")

if __name__=="__main__":
    main()
