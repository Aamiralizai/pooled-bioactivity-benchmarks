#!/usr/bin/env python3
"""The one comparison the whole project turns on.

Module 10 found L2 logistic regression on the C. auris compounds alone scores
~0.85, while LightGBM on the same compounds scores ~0.77. Module 1/5/9 built
the entire transfer narrative on the LightGBM baseline, and 13_nested_weight
showed the pooled LightGBM reaches ~0.78 with an honestly-selected weight.

Those numbers came from different scripts with different pool sizes and
different preprocessing, so they cannot be compared directly. This script puts
all four arms on the SAME scaffold-disjoint folds, the SAME full 28k pool and
the SAME feature matrix:

  1. LightGBM, C. auris only                 (the baseline the paper used)
  2. LightGBM, pooled at the nested weight   (the paper's headline model)
  3. L2 logistic, C. auris only              (no transfer at all)
  4. L2 logistic, pooled at the nested weight

If (3) >= (2), the transfer result is an artefact of a weak baseline.
"""
import os, json, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from collections import defaultdict
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

HERE=os.path.dirname(os.path.abspath(__file__))
PROC=os.path.join(HERE,"..","data","proc"); RES=os.path.join(HERE,"..","results")
AURIS="Candidozyma auris"; FRAC=0.3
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
    ws=pd.read_csv(os.path.join(RES,"nested_weight.csv")).set_index("rep")["w_star"].to_dict()
    act=pd.read_parquet(os.path.join(PROC,"activity.parquet"))
    z=np.load(os.path.join(PROC,"features.npz"),allow_pickle=True)
    X=np.hstack([z["fps"].astype(np.float32),
                 np.nan_to_num(z["desc"],nan=0.,posinf=0.,neginf=0.)])
    idx={s:i for i,s in enumerate(z["smiles"])}; scaf=z["scaffold"]
    act=act[act["std_smiles"].isin(idx)].copy()
    act["fi"]=act["std_smiles"].map(idx); act["scaffold"]=act["fi"].map(lambda i: scaf[i])
    au=act[act["target_organism"]==AURIS].drop_duplicates("std_smiles").reset_index(drop=True)
    ot=act[act["target_organism"]!=AURIS]
    pool_all=(ot.groupby("std_smiles").agg(active=("active","max"),fi=("fi","first"),
              scaffold=("scaffold","first")).reset_index())
    print(f"auris {len(au)} | pool {len(pool_all)} | weights from nested selection: "
          f"{sorted(set(ws.values()))}\n",flush=True)

    rows=[]
    for rep in sorted(ws):
        w=float(ws[rep])
        tri,tei=scaffold_split(au["scaffold"].tolist(),FRAC,1000+rep)
        atr,ate=au.iloc[tri],au.iloc[tei]
        if len(set(ate["active"]))<2: continue
        tsc=set(ate["scaffold"])
        pool=pool_all[~pool_all["scaffold"].isin(tsc)]
        Xte=X[ate["fi"].values]; yte=ate["active"].values
        Xt=X[atr["fi"].values]; yt=atr["active"].values
        Xp=X[pool["fi"].values]; yp=pool["active"].values
        Xc=np.vstack([Xp,Xt]); yc=np.concatenate([yp,yt])
        swc=np.concatenate([np.ones(len(yp)),np.full(len(yt),w)])
        r={"rep":rep,"w_star":w,"n_test":int(len(yte))}

        m=lgb.LGBMClassifier(**{**P,"random_state":rep}); m.fit(Xt,yt)
        r["lgb_target"]=roc_auc_score(yte,m.predict_proba(Xte)[:,1])
        m=lgb.LGBMClassifier(**{**P,"random_state":rep}); m.fit(Xc,yc,sample_weight=swc)
        r["lgb_pooled"]=roc_auc_score(yte,m.predict_proba(Xte)[:,1])

        s1=StandardScaler().fit(Xt)
        lr=LogisticRegression(C=0.05,max_iter=3000,random_state=rep)
        lr.fit(s1.transform(Xt),yt)
        r["logit_target"]=roc_auc_score(yte,lr.predict_proba(s1.transform(Xte))[:,1])
        s2=StandardScaler().fit(Xc)
        lr=LogisticRegression(C=0.05,max_iter=3000,random_state=rep)
        lr.fit(s2.transform(Xc),yc,sample_weight=swc)
        r["logit_pooled"]=roc_auc_score(yte,lr.predict_proba(s2.transform(Xte))[:,1])

        rows.append(r)
        print(f"  rep {rep} (w*={int(w)}): lgb_t={r['lgb_target']:.3f} "
              f"lgb_p={r['lgb_pooled']:.3f} log_t={r['logit_target']:.3f} "
              f"log_p={r['logit_pooled']:.3f}",flush=True)

    df=pd.DataFrame(rows); df.to_csv(os.path.join(RES,"decisive.csv"),index=False)
    arms=["lgb_target","lgb_pooled","logit_target","logit_pooled"]
    lbl={"lgb_target":"LightGBM, auris only","lgb_pooled":"LightGBM, pooled (nested w)",
         "logit_target":"L2 logistic, auris only","logit_pooled":"L2 logistic, pooled (nested w)"}
    print(f"\n=== identical folds, identical features, full 28k pool ({len(df)} splits) ===")
    print(f"{'arm':34s}{'ROC-AUC':>18}")
    print("-"*52)
    for a in sorted(arms,key=lambda a:-df[a].mean()):
        print(f"{lbl[a]:34s}{df[a].mean():>10.3f} +/-{df[a].std():>5.3f}")
    print("\n=== paired contrasts ===")
    out={"means":{a:{"mean":float(df[a].mean()),"sd":float(df[a].std())} for a in arms}}
    for x,y in [("logit_target","lgb_pooled"),("logit_target","lgb_target"),
                ("lgb_pooled","lgb_target"),("logit_target","logit_pooled"),
                ("logit_pooled","lgb_pooled")]:
        d=df[x]-df[y]; p=stats.wilcoxon(df[x],df[y]).pvalue
        print(f"  {lbl[x]:32s} - {lbl[y]:32s}: {d.mean():+.3f}  p={p:.4f}  "
              f"{int((d>0).sum())}/{len(d)}")
        out[f"{x}_minus_{y}"]={"delta":float(d.mean()),"p":float(p),
                               "wins":int((d>0).sum()),"n":int(len(d))}
    json.dump(out,open(os.path.join(RES,"decisive.json"),"w"),indent=2)
    print("\nwrote results/decisive.csv, decisive.json")

if __name__=="__main__":
    main()
