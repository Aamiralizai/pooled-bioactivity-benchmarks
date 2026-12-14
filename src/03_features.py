#!/usr/bin/env python3
"""ECFP4 + physicochemical descriptors, and Bemis-Murcko scaffolds."""
import os
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog("rdApp.*")

HERE=os.path.dirname(os.path.abspath(__file__))
PROC=os.path.join(HERE,"..","data","proc")
NBITS=2048
_gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=NBITS)

DESCS=["MolWt","MolLogP","TPSA","NumHDonors","NumHAcceptors","NumRotatableBonds",
       "RingCount","NumAromaticRings","FractionCSP3","HeavyAtomCount",
       "NHOHCount","NOCount","NumHeteroatoms","qed","BertzCT"]
_dfun={n:getattr(Descriptors,n) for n in DESCS if hasattr(Descriptors,n)}

def scaffold(smi):
    m=Chem.MolFromSmiles(smi)
    if m is None: return ""
    try:
        s=MurckoScaffold.GetScaffoldForMol(m)
        sm=Chem.MolToSmiles(s)
        return sm if sm else "ACYCLIC"
    except Exception:
        return ""

def featurize(smiles):
    fps=np.zeros((len(smiles),NBITS),dtype=np.uint8)
    desc=np.full((len(smiles),len(_dfun)),np.nan,dtype=np.float32)
    ok=np.zeros(len(smiles),dtype=bool)
    for i,s in enumerate(smiles):
        m=Chem.MolFromSmiles(s)
        if m is None: continue
        try:
            fps[i]=np.frombuffer(_gen.GetFingerprintAsNumPy(m).astype(np.uint8),dtype=np.uint8)
            desc[i]=[f(m) for f in _dfun.values()]
            ok[i]=True
        except Exception:
            continue
    return fps,desc,ok

def main():
    df=pd.read_parquet(os.path.join(PROC,"activity.parquet"))
    smis=df["std_smiles"].unique().tolist()
    print(f"featurizing {len(smis)} unique compounds ...")
    fps,desc,ok=featurize(smis)
    print(f"  ok={ok.sum()} failed={(~ok).sum()}")
    scafs=[scaffold(s) for s in smis]
    np.savez_compressed(os.path.join(PROC,"features.npz"),
                        fps=fps[ok],desc=desc[ok],
                        smiles=np.array(smis,dtype=object)[ok],
                        scaffold=np.array(scafs,dtype=object)[ok],
                        desc_names=np.array(list(_dfun.keys()),dtype=object))
    print("wrote features.npz  shape",fps[ok].shape)
    sc=pd.Series(np.array(scafs,dtype=object)[ok])
    print(f"unique scaffolds: {sc.nunique()}  singleton: {(sc.value_counts()==1).sum()}")

if __name__=="__main__":
    main()
