#!/usr/bin/env python3
"""Is the null transfer result an artifact of how auris data is weighted?

28,141 pool compounds vs ~145 auris compounds: at weight 5 the auris signal
contributes ~725 effective rows and is swamped. Before claiming transfer does
not help, we sweep the auris sample weight and also test proper two-stage
fine-tuning (pretrain on pool, continue boosting on auris only).
"""
import os, json, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from collections import defaultdict
from sklearn.metrics import roc_auc_score, average_precision_score
warnings.filterwarnings("ignore")

HERE=os.path.dirname(os.path.abspath(__file__))
PROC=os.path.join(HERE,"..","data","proc"); RES=os.path.join(HERE,"..","results")
AURIS="Candidozyma auris"; FRAC_TEST=0.3
REPS=int(os.environ.get("SWEEP_REPEATS","8"))
WEIGHTS=[int(x) for x in os.environ.get("WEIGHTS","1,5,25,100,400").split(",")]
P=dict(objective="binary",learning_rate=0.05,num_leaves=63,min_child_samples=20,
       subsample=0.8,subsample_freq=1,colsample_bytree=0.6,reg_lambda=1.0,
       n_estimators=400,verbose=-1,n_jobs=-1)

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
        Xa=X[atr["fi"].values];  ya=atr["active"].values
        pc=(ot.groupby("std_smiles").agg(active=("active","max"),fi=("fi","first"),
                                         scaffold=("scaffold","first")).reset_index())
        pc=pc[~pc["scaffold"].isin(tsc)]
        Xb=X[pc["fi"].values]; yb=pc["active"].values

        # auris-only reference
        m=lgb.LGBMClassifier(**{**P,"random_state":rep}); m.fit(Xa,ya)
        rows.append(dict(rep=rep,method="auris-only",w=None,
                         roc=roc_auc_score(yte,m.predict_proba(Xte)[:,1])))
        # weight sweep on pooled training
        for w in WEIGHTS:
            Xc=np.vstack([Xb,Xa]); yc=np.concatenate([yb,ya])
            sw=np.concatenate([np.ones(len(yb)),np.full(len(ya),float(w))])
            mm=lgb.LGBMClassifier(**{**P,"random_state":rep}); mm.fit(Xc,yc,sample_weight=sw)
            rows.append(dict(rep=rep,method="pooled+weight",w=w,
                             roc=roc_auc_score(yte,mm.predict_proba(Xte)[:,1])))
        # two-stage fine-tune: pretrain on pool, continue boosting on auris
        pre=lgb.LGBMClassifier(**{**P,"random_state":rep}); pre.fit(Xb,yb)
        ft=lgb.LGBMClassifier(**{**P,"random_state":rep,"n_estimators":150,
                                 "learning_rate":0.03})
        ft.fit(Xa,ya,init_model=pre.booster_)
        rows.append(dict(rep=rep,method="finetune",w=None,
                         roc=roc_auc_score(yte,ft.predict_proba(Xte)[:,1])))
        print(f"  rep {rep} done",flush=True)

    df=pd.DataFrame(rows); df.to_csv(os.path.join(RES,"weight_sweep.csv"),index=False)
    df["label"]=df.apply(lambda r: r["method"] if pd.isna(r["w"])
                         else f"pooled w={int(r['w'])}",axis=1)
    s=df.groupby("label")["roc"].agg(["mean","std","size"]).sort_values("mean",ascending=False)
    print("\n=== auris weighting / fine-tuning sweep (C. auris scaffold test) ===")
    print(f"{'method':22s}{'ROC-AUC':>20}{'splits':>8}")
    print("-"*50)
    for k,r in s.iterrows():
        print(f"{k:22s}{r['mean']:>12.3f} +/-{r['std']:>5.3f}{int(r['size']):>8}")
    s.to_csv(os.path.join(RES,"weight_sweep_summary.csv"))
    print("\nwrote results/weight_sweep.csv")

if __name__=="__main__":
    main()
