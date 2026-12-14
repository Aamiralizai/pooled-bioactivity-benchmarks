#!/usr/bin/env python3
"""M5 step 1 - unify fungi + bacteria + protozoa into one cross-organism table.

Taxonomy is assigned explicitly (not parsed from names) so the clade contrasts
the experiment rests on are auditable. Clades with >=3 members can supply a
target plus >=2 same-clade donors; clades with fewer can only ever be donors or
under-powered targets, and are marked as such rather than quietly dropped.
"""
import glob, json, os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog("rdApp.*")

HERE=os.path.dirname(os.path.abspath(__file__)); M5=os.path.join(HERE,"..")
ROOT=os.path.join(M5,"..")
SRC_FUNGI=os.path.join(ROOT,"data","raw")
SRC_OTHER=os.path.join(ROOT,"m4_bacteria","data")
PROC=os.path.join(M5,"data"); os.makedirs(PROC,exist_ok=True)
ACTIVE_UM=10.0; NBITS=2048

TAX={
 # Fungi
 "Candidozyma auris":("Saccharomycetes","Fungi"),
 "Candida albicans":("Saccharomycetes","Fungi"),
 "Candida tropicalis":("Saccharomycetes","Fungi"),
 "Candida parapsilosis":("Saccharomycetes","Fungi"),
 "Cryptococcus neoformans":("Tremellomycetes","Fungi"),
 "Aspergillus fumigatus":("Eurotiomycetes","Fungi"),
 # Bacteria
 "Staphylococcus aureus":("Firmicutes","Bacteria"),
 "Enterococcus faecalis":("Firmicutes","Bacteria"),
 "Enterococcus faecium":("Firmicutes","Bacteria"),
 "Streptococcus pneumoniae":("Firmicutes","Bacteria"),
 "Streptococcus pyogenes":("Firmicutes","Bacteria"),
 "Bacillus subtilis":("Firmicutes","Bacteria"),
 "Escherichia coli":("Gammaproteobacteria","Bacteria"),
 "Klebsiella pneumoniae":("Gammaproteobacteria","Bacteria"),
 "Acinetobacter baumannii":("Gammaproteobacteria","Bacteria"),
 "Pseudomonas aeruginosa":("Gammaproteobacteria","Bacteria"),
 "Enterobacter cloacae":("Gammaproteobacteria","Bacteria"),
 "Haemophilus influenzae":("Gammaproteobacteria","Bacteria"),
 "Mycobacterium tuberculosis":("Actinobacteria","Bacteria"),
 "Mycobacterium avium":("Actinobacteria","Bacteria"),
 # Protozoa
 "Plasmodium falciparum":("Apicomplexa","Protozoa"),
 "Toxoplasma gondii":("Apicomplexa","Protozoa"),
 "Trypanosoma cruzi":("Kinetoplastida","Protozoa"),
 "Trypanosoma brucei":("Kinetoplastida","Protozoa"),
 "Leishmania donovani":("Kinetoplastida","Protozoa"),
 "Leishmania infantum":("Kinetoplastida","Protozoa"),
}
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
    if g is None: return np.nan
    if not mw or mw<=0 or (isinstance(mw,float) and np.isnan(mw)): return np.nan
    return (g/mw)*1e6*1000.0

def load():
    rows=[]
    for d in (SRC_FUNGI,SRC_OTHER):
        for f in sorted(glob.glob(os.path.join(d,"*.jsonl"))):
            if os.path.basename(f).startswith("human_"): continue
            for line in open(f):
                line=line.strip()
                if line:
                    try: rows.append(json.loads(line))
                    except Exception: pass
    return pd.DataFrame(rows)

def main(early_panel=False):
    df=load(); print(f"raw records: {len(df)}")
    df=df[df["target_organism"].isin(TAX)]
    df["clade"]=df["target_organism"].map(lambda o:TAX[o][0])
    df["kingdom"]=df["target_organism"].map(lambda o:TAX[o][1])
    print(f"records in taxonomy: {len(df)}  organisms {df.target_organism.nunique()}")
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
        if r == ">":  return 0 if v >= ACTIVE_UM else np.nan
        # ">= c" admits a true value of exactly c, which is active,
        # so unlike "> c" it decides nothing at the cutoff itself
        if r == ">=": return 0 if v > ACTIVE_UM else np.nan
        if r in ("<","<="): return 1 if v<=ACTIVE_UM else np.nan
        return np.nan
    df["active"]=[lab(v,r) for v,r in zip(df["um"],rel)]
    if early_panel:
        # The earlier P. falciparum donor panel included censored values at the cutoff.
        earlier = df["target_organism"].eq("Plasmodium falciparum") & rel.eq(">=") & df["um"].eq(ACTIVE_UM)
        df.loc[earlier, "active"] = 0
    df=df.dropna(subset=["active"]); df["active"]=df["active"].astype(int)
    agg=(df.groupby(["std_smiles","target_organism","clade","kingdom"])
           .agg(frac=("active","mean"),n=("active","size")).reset_index())
    agg=agg[(agg["frac"]<=0.3)|(agg["frac"]>=0.7)]
    agg["active"]=(agg["frac"]>=0.7).astype(int)
    agg.to_parquet(os.path.join(PROC,"activity.parquet"),index=False)

    t=(agg.groupby(["kingdom","clade","target_organism"])
         .agg(compounds=("active","size"),active=("active","mean")).round(3))
    print("\n=== unified cross-kingdom table ===")
    print(t.to_string())
    cl=agg.groupby(["kingdom","clade"])["target_organism"].nunique()
    print("\nspecies per clade (>=3 can host a target with >=2 same-clade donors):")
    for (k,c),n in cl.items():
        print(f"  {k:10s} {c:22s} {n}  {'OK' if n>=3 else 'under-powered'}")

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
    print(f"features {F[ok].shape}, scaffolds {len(set(np.array(sc,dtype=object)[ok]))}")

if __name__=="__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--early-panel", action="store_true",
                     help="Rebuild the historical P. falciparum donor curation")
    main(early_panel=cli.parse_args().early_panel)
