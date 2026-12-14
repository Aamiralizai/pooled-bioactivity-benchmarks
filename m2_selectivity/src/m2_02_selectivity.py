#!/usr/bin/env python3
"""M2 step 2 - matched antifungal / human-cytotoxicity pairs and a selectivity model.

Selectivity index SI = human cytotoxicity / antifungal potency (both molar).
A compound is only useful if it kills the fungus well below the dose that kills
human cells, so SI - not raw potency - is the medicinal-chemistry endpoint.
"""
import json, os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog("rdApp.*")

HERE=os.path.dirname(os.path.abspath(__file__))
M2=os.path.join(HERE,".."); ROOT=os.path.join(M2,"..")
RES=os.path.join(M2,"results"); os.makedirs(RES,exist_ok=True)
sys.path.insert(0,os.path.join(ROOT,"src"))

_lfc=rdMolStandardize.LargestFragmentChooser(); _un=rdMolStandardize.Uncharger()
def standardize(smi):
    if not smi: return None,None
    m=Chem.MolFromSmiles(smi)
    if m is None: return None,None
    try:
        m=_lfc.choose(m); m=_un.uncharge(m); m=rdMolStandardize.Normalize(m)
    except Exception: return None,None
    if m is None or m.GetNumHeavyAtoms()<5: return None,None
    try: return Chem.MolToSmiles(m),Descriptors.MolWt(m)
    except Exception: return None,None

def to_um(v,units,mw):
    if v is None or (isinstance(v,float) and np.isnan(v)): return np.nan
    if not isinstance(units,str): return np.nan
    u=units.strip().lower().replace(" ","").replace("-1","")
    if u in ("nm","nmol/l"): return v/1000.0
    if u in ("um","umol/l","microm"): return v
    if u in ("mm","mmol/l"): return v*1000.0
    if u in ("m","mol/l"): return v*1e6
    gpm=None
    if u in ("ug.ml","ugml","ug/ml","mg.l","mg/l","microg/cm3","ug/cm3","ppm"): gpm=v*1e-6
    elif u in ("mg.ml","mg/ml","g.l","g/l"): gpm=v*1e-3
    elif u in ("ng.ml","ng/ml","ug.l","ug/l"): gpm=v*1e-9
    if gpm is not None:
        if not mw or mw<=0 or (isinstance(mw,float) and np.isnan(mw)): return np.nan
        return (gpm/mw)*1e6*1000.0
    return np.nan

def main():
    p=os.path.join(M2,"data","human_tox.jsonl")
    rows=[]
    with open(p) as fh:
        for line in fh:
            line=line.strip()
            if line:
                try: rows.append(json.loads(line))
                except Exception: pass
    tox=pd.DataFrame(rows)
    print(f"human activity records downloaded: {len(tox)}")
    tox["standard_value"]=pd.to_numeric(tox["standard_value"],errors="coerce")
    tox=tox[tox["data_validity_comment"].isna()]
    tox=tox.dropna(subset=["canonical_smiles","standard_value"])
    print(f"  after validity filter: {len(tox)}")

    uniq=tox["canonical_smiles"].unique()
    print(f"  standardizing {len(uniq)} structures ...")
    cache={s:standardize(s) for s in uniq}
    tox["std_smiles"]=tox["canonical_smiles"].map(lambda s:cache[s][0])
    tox["mw"]=tox["canonical_smiles"].map(lambda s:cache[s][1])
    tox=tox.dropna(subset=["std_smiles"])
    tox["um"]=[to_um(v,u,m) for v,u,m in zip(tox["standard_value"],tox["standard_units"],tox["mw"])]
    tox=tox.dropna(subset=["um"]); tox=tox[(tox["um"]>0)&(tox["um"]<1e7)]
    print(f"  usable human measurements: {len(tox)}  compounds {tox['std_smiles'].nunique()}")

    # per-compound human cytotoxicity (median across assays/cell lines)
    hum=(tox.groupby("std_smiles")
           .agg(human_um=("um","median"),n_human=("um","size"),
                n_human_targets=("target_chembl_id","nunique")).reset_index())

    act=pd.read_parquet(os.path.join(ROOT,"data","proc","activity.parquet"))
    act["fung_um"]=10**(-act["pmic_median"])*1e6
    piv=(act.pivot_table(index="std_smiles",columns="target_organism",
                         values="fung_um",aggfunc="median"))
    piv["best_fungal_um"]=piv.min(axis=1)
    piv=piv.reset_index()

    m=piv.merge(hum,on="std_smiles",how="inner")
    m["SI"]=m["human_um"]/m["best_fungal_um"]
    m["log_SI"]=np.log10(m["SI"].replace([np.inf,-np.inf],np.nan))
    m=m.dropna(subset=["log_SI"])
    print(f"\nmatched antifungal + human-cytotoxicity compounds: {len(m)}")
    AU="Candidozyma auris"
    if AU in m.columns:
        print(f"  of which have C. auris data: {m[AU].notna().sum()}")

    m["selective"]=(m["SI"]>=10).astype(int)
    m["fungal_active"]=(m["best_fungal_um"]<=10).astype(int)
    print(f"  antifungal-active (<=10 uM): {m['fungal_active'].sum()} "
          f"({m['fungal_active'].mean():.0%})")
    sub=m[m["fungal_active"]==1]
    print(f"  of the actives, selective (SI>=10): {sub['selective'].sum()} "
          f"({sub['selective'].mean():.0%})")
    print(f"  median SI among actives: {sub['SI'].median():.1f}")
    m.to_parquet(os.path.join(RES,"selectivity.parquet"),index=False)
    summary=dict(human_records=int(len(tox)),
                 matched_compounds=int(len(m)),
                 auris_matched=int(m[AU].notna().sum()) if AU in m.columns else 0,
                 frac_active=float(m["fungal_active"].mean()),
                 frac_selective_of_active=float(sub["selective"].mean()) if len(sub) else None,
                 median_SI_active=float(sub["SI"].median()) if len(sub) else None)
    json.dump(summary,open(os.path.join(RES,"summary.json"),"w"),indent=2)
    print("\nwrote results/selectivity.parquet, results/summary.json")

if __name__=="__main__":
    main()
