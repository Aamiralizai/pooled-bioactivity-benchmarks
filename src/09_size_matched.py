#!/usr/bin/env python3
"""Disentangle pool IDENTITY from pool SIZE.

The raw ablation suggested C. albicans-only beats an all-species pool, and that
A. fumigatus-only (concordance rho=0.00) still works well. But pools differ in
size, and with auris upweighted 400x a smaller pool is diluted less. Here every
pool is subsampled to the SAME number of compounds, so only identity varies.
"""
import os, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from collections import defaultdict
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

HERE=os.path.dirname(os.path.abspath(__file__))
PROC=os.path.join(HERE,"..","data","proc"); RES=os.path.join(HERE,"..","results")
AURIS="Candidozyma auris"; FRAC_TEST=0.3
REPS=int(os.environ.get("SM_REPEATS","10"))
N_POOL=int(os.environ.get("N_POOL","7000"))
W=400.0
P=dict(objective="binary",learning_rate=0.05,num_leaves=63,min_child_samples=20,
       subsample=0.8,subsample_freq=1,colsample_bytree=0.6,reg_lambda=1.0,
       n_estimators=400,verbose=-1,n_jobs=-1)
POOLS={"C. albicans":["Candida albicans"],
       "Cr. neoformans":["Cryptococcus neoformans"],
       "A. fumigatus":["Aspergillus fumigatus"],
       "Candida spp.":["Candida albicans","Candida tropicalis","Candida parapsilosis"],
       "all 5 spp":None}

def scaffold_split(sc,frac,seed):
    g=defaultdict(list)
    for i,s in enumerate(sc): g[s].append(i)
    k=list(g.keys()); np.random.default_rng(seed).shuffle(k)
    tgt=int(round(len(sc)*frac)); te=[]
    for kk in k:
        if len(te)>=tgt: break
        te.extend(g[kk])
    te=set(te)
    return np.array([i for i in range(len(sc)) if i not in te]), np.array(sorted(te))

def main():
    act=pd.read_parquet(os.path.join(PROC,"activity.parquet"))
    z=np.load(os.path.join(PROC,"features.npz"),allow_pickle=True)
    X=np.hstack([z["fps"].astype(np.float32),np.nan_to_num(z["desc"],nan=0.,posinf=0.,neginf=0.)])
    idx={s:i for i,s in enumerate(z["smiles"])}; scaf=z["scaffold"]
    act=act[act["std_smiles"].isin(idx)].copy()
    act["fi"]=act["std_smiles"].map(idx); act["scaffold"]=act["fi"].map(lambda i: scaf[i])
    au=act[act["target_organism"]==AURIS].drop_duplicates("std_smiles").reset_index(drop=True)
    ot=act[act["target_organism"]!=AURIS]
    rows=[]
    for rep in range(REPS):
        tri,tei=scaffold_split(au["scaffold"].tolist(),FRAC_TEST,1000+rep)
        atr,ate=au.iloc[tri],au.iloc[tei]
        if len(set(ate["active"]))<2: continue
        tsc=set(ate["scaffold"])
        Xte=X[ate["fi"].values]; yte=ate["active"].values
        Xa=X[atr["fi"].values]; ya=atr["active"].values
        m0=lgb.LGBMClassifier(**{**P,"random_state":rep}); m0.fit(Xa,ya)
        rows.append(dict(rep=rep,pool="(auris only)",n=0,
                         roc=roc_auc_score(yte,m0.predict_proba(Xte)[:,1])))
        for name,spp in POOLS.items():
            sub=ot if spp is None else ot[ot["target_organism"].isin(spp)]
            pc=(sub.groupby("std_smiles").agg(active=("active","max"),fi=("fi","first"),
                                              scaffold=("scaffold","first")).reset_index())
            pc=pc[~pc["scaffold"].isin(tsc)]
            if len(pc)<N_POOL: continue
            pc=pc.sample(n=N_POOL,random_state=rep)      # SIZE-MATCHED
            Xb=X[pc["fi"].values]; yb=pc["active"].values
            Xc=np.vstack([Xb,Xa]); yc=np.concatenate([yb,ya])
            w=np.concatenate([np.ones(len(yb)),np.full(len(ya),W)])
            m=lgb.LGBMClassifier(**{**P,"random_state":rep}); m.fit(Xc,yc,sample_weight=w)
            rows.append(dict(rep=rep,pool=name,n=len(pc),
                             roc=roc_auc_score(yte,m.predict_proba(Xte)[:,1])))
        print(f"  rep {rep} done",flush=True)
    df=pd.DataFrame(rows); df.to_csv(os.path.join(RES,"size_matched.csv"),index=False)
    piv=df.pivot_table(index="rep",columns="pool",values="roc")
    base=piv["(auris only)"]
    s=df.groupby("pool")["roc"].agg(["mean","std","size"]).sort_values("mean",ascending=False)
    print(f"\n=== size-matched pools (n={N_POOL} cpds each, auris {int(W)}x) ===")
    print(f"{'pool':18s}{'ROC-AUC':>18}{'delta':>9}{'wins':>8}")
    print("-"*54)
    for k,r in s.iterrows():
        if k=="(auris only)":
            print(f"{k:18s}{r['mean']:>10.3f} +/-{r['std']:>5.3f}{'-':>9}{'-':>8}"); continue
        d=(piv[k]-base).dropna()
        print(f"{k:18s}{r['mean']:>10.3f} +/-{r['std']:>5.3f}{d.mean():>+9.3f}"
              f"{int((d>0).sum()):>5}/{len(d):<3}")
    s.to_csv(os.path.join(RES,"size_matched_summary.csv"))
    print("\nwrote results/size_matched.csv")

if __name__=="__main__":
    main()
