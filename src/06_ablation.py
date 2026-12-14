#!/usr/bin/env python3
"""Does transfer-pool composition matter, as the concordance analysis predicts?

Concordance (05) says C. albicans tracks C. auris closely (rho~0.85) while
A. fumigatus does not (rho~0.00). If that is real, dropping Aspergillus from
the transfer pool should not hurt - and an Aspergillus-only pool should be
near-useless. This tests that directly.
"""
import json, os, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from collections import defaultdict
from sklearn.metrics import roc_auc_score, average_precision_score
warnings.filterwarnings("ignore")

HERE=os.path.dirname(os.path.abspath(__file__))
PROC=os.path.join(HERE,"..","data","proc"); RES=os.path.join(HERE,"..","results")
AURIS="Candidozyma auris"
N_REPEATS=int(os.environ.get("ABL_REPEATS","10"))
FRAC_TEST=0.3
P=dict(objective="binary",learning_rate=0.05,num_leaves=63,min_child_samples=20,
       subsample=0.8,subsample_freq=1,colsample_bytree=0.6,reg_lambda=1.0,
       n_estimators=400,verbose=-1,n_jobs=-1)

POOLS={
 "all non-auris (5 spp)": None,
 "Candida spp. only":     ["Candida albicans","Candida tropicalis","Candida parapsilosis"],
 "C. albicans only":      ["Candida albicans"],
 "no Aspergillus":        ["Candida albicans","Candida tropicalis","Candida parapsilosis","Cryptococcus neoformans"],
 "A. fumigatus only":     ["Aspergillus fumigatus"],
}

def scaffold_split(scaffolds,frac_test,seed):
    g=defaultdict(list)
    for i,s in enumerate(scaffolds): g[s].append(i)
    keys=list(g.keys()); np.random.default_rng(seed).shuffle(keys)
    tgt=int(round(len(scaffolds)*frac_test)); test=[]
    for k in keys:
        if len(test)>=tgt: break
        test.extend(g[k])
    test=set(test)
    return np.array([i for i in range(len(scaffolds)) if i not in test]), np.array(sorted(test))

def main():
    act=pd.read_parquet(os.path.join(PROC,"activity.parquet"))
    z=np.load(os.path.join(PROC,"features.npz"),allow_pickle=True)
    X_all=np.hstack([z["fps"].astype(np.float32),
                     np.nan_to_num(z["desc"],nan=0.0,posinf=0.0,neginf=0.0)])
    idx={s:i for i,s in enumerate(z["smiles"])}; scaf=z["scaffold"]
    act=act[act["std_smiles"].isin(idx)].copy()
    act["fi"]=act["std_smiles"].map(idx); act["scaffold"]=act["fi"].map(lambda i: scaf[i])
    au=act[act["target_organism"]==AURIS].drop_duplicates("std_smiles").reset_index(drop=True)
    ot=act[act["target_organism"]!=AURIS]

    rows=[]
    for rep in range(N_REPEATS):
        tr_i,te_i=scaffold_split(au["scaffold"].tolist(),FRAC_TEST,seed=1000+rep)
        au_tr,au_te=au.iloc[tr_i],au.iloc[te_i]
        if len(set(au_te["active"]))<2: continue
        tsc=set(au_te["scaffold"])
        Xte=X_all[au_te["fi"].values]; yte=au_te["active"].values
        Xa=X_all[au_tr["fi"].values]; ya=au_tr["active"].values
        for name,spp in POOLS.items():
            sub=ot if spp is None else ot[ot["target_organism"].isin(spp)]
            pc=(sub.groupby("std_smiles").agg(active=("active","max"),fi=("fi","first"),
                                              scaffold=("scaffold","first")).reset_index())
            pc=pc[~pc["scaffold"].isin(tsc)]
            if len(pc)<50: continue
            Xb=X_all[pc["fi"].values]; yb=pc["active"].values
            Xc=np.vstack([Xb,Xa]); yc=np.concatenate([yb,ya])
            w=np.concatenate([np.ones(len(yb)),np.full(len(ya),400.0)])
            m=lgb.LGBMClassifier(**{**P,"random_state":rep}); m.fit(Xc,yc,sample_weight=w)
            p=m.predict_proba(Xte)[:,1]
            rows.append(dict(rep=rep,pool=name,n_pool=len(pc),
                             roc_auc=roc_auc_score(yte,p),
                             pr_auc=average_precision_score(yte,p)))
        print(f"  rep {rep} done",flush=True)

    df=pd.DataFrame(rows); df.to_csv(os.path.join(RES,"ablation_pools.csv"),index=False)
    s=(df.groupby("pool").agg(n_pool=("n_pool","median"),
                              roc_mean=("roc_auc","mean"),roc_sd=("roc_auc","std"),
                              pr_mean=("pr_auc","mean"),splits=("roc_auc","size"))
         .sort_values("roc_mean",ascending=False))
    print("\n=== transfer-pool ablation (combined arm, C. auris scaffold test) ===")
    print(f"{'pool':26s}{'cpds':>8}{'ROC-AUC':>18}{'PR-AUC':>9}")
    print("-"*61)
    for pool,r in s.iterrows():
        print(f"{pool:26s}{int(r.n_pool):>8}{r.roc_mean:>10.3f} +/-{r.roc_sd:>5.3f}{r.pr_mean:>9.3f}")
    s.to_csv(os.path.join(RES,"ablation_summary.csv"))
    print("\nwrote results/ablation_pools.csv, results/ablation_summary.csv")

if __name__=="__main__":
    main()
