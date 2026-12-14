#!/usr/bin/env python3
"""M5 step 6 - is the coverage metric an artefact of its similarity threshold?

Coverage was defined as the fraction of target compounds with a donor neighbour
at Tanimoto >= 0.35. That cut-off was a judgement call. Here the whole analysis
is repeated across thresholds to check no conclusion depends on it.
"""
import os, warnings
import numpy as np, pandas as pd, statsmodels.api as sm
warnings.filterwarnings("ignore")
from scipy.stats import spearmanr

HERE=os.path.dirname(os.path.abspath(__file__)); M5=os.path.join(HERE,"..")
PROC=os.path.join(M5,"data"); RES=os.path.join(M5,"results")
NBITS=2048; MAXN=2000
THRESH=[0.20,0.30,0.35,0.45,0.55,0.70]

def tan(A,B):
    inter=A@B.T; a=A.sum(1)[:,None]; b=B.sum(1)[None,:]
    return inter/np.maximum(a+b-inter,1e-9)

def main():
    act=pd.read_parquet(os.path.join(PROC,"activity.parquet"))
    z=np.load(os.path.join(PROC,"features.npz"),allow_pickle=True)
    X=z["F"]; idx={s:i for i,s in enumerate(z["smiles"])}
    act=act[act["std_smiles"].isin(idx)].copy(); act["fi"]=act["std_smiles"].map(idx)
    fp=(X[:,:NBITS]>0).astype(np.float32)
    tr=pd.read_csv(os.path.join(RES,"transfer.csv"))
    pairs=(tr.groupby(["target","donor","distance"])
             .agg(delta=("delta","mean"),base=("base","mean")).reset_index())
    oi={}
    for o,g in act.groupby("target_organism"):
        ii=g.drop_duplicates("std_smiles")["fi"].values
        if len(ii)>MAXN: ii=np.random.default_rng(0).choice(ii,MAXN,replace=False)
        oi[o]=ii
    rows=[]
    for _,r in pairs.iterrows():
        t,d=r["target"],r["donor"]
        if t not in oi or d not in oi: continue
        S=tan(fp[oi[t]],fp[oi[d]]); mx=S.max(axis=1)
        rec=dict(**r.to_dict())
        for th in THRESH: rec[f"cov_{th}"]=float((mx>=th).mean())
        rows.append(rec)
    df=pd.DataFrame(rows); df["same_clade"]=(df["distance"]==0).astype(float)
    df.to_csv(os.path.join(RES,"sensitivity.csv"),index=False)
    print(f"pairs: {len(df)}\n")
    print("=== coverage threshold sensitivity ===")
    print(f"{'Tanimoto':>9}{'mean cov':>10}{'rho(cov,delta)':>17}{'p':>9}"
          f"{'cov coef | +clade,base':>26}{'p':>9}{'clade coef':>12}{'p':>9}")
    print("-"*101)
    for th in THRESH:
        c=f"cov_{th}"
        r=spearmanr(df[c],df["delta"])
        Xm=sm.add_constant(df[[c,"same_clade","base"]].astype(float))
        m=sm.OLS(df["delta"].astype(float),Xm).fit()
        print(f"{th:>9.2f}{df[c].mean():>10.3f}{r.statistic:>17.3f}{r.pvalue:>9.3f}"
              f"{m.params[c]:>26.4f}{m.pvalues[c]:>9.3f}"
              f"{m.params['same_clade']:>12.4f}{m.pvalues['same_clade']:>9.4f}")
    print("\nwrote results/sensitivity.csv")

if __name__=="__main__":
    main()
