#!/usr/bin/env python3
"""M6 v2 - model comparison, with two defects from external review corrected.

FIX 1 (mislabelled condition). In v1 the MLP branch fell through to an unweighted
fit, so its "pooled (w=400)" arm was bit-identical to "pooled (w=1)" and the
reported -0.089 was the effect of pooling, not of upweighting. MLPClassifier has
no sample_weight, so weighting is now emulated by resampling the training set
with replacement with probability proportional to the weights.

FIX 2 (pool-informed feature selection in a "target-only" arm). In v1 the bit
frequency filter was computed on the DONOR POOL and then applied to the
target-only model, so "logistic regression on the 149 C. auris compounds" used a
representation informed by external chemistry. The filter is now computed on the
TARGET TRAINING FOLD only. A no-filter variant is also run for the models fast
enough to take all 2,063 features, to show the filter is not doing the work.
"""
import json, os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from collections import defaultdict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import BernoulliNB
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb, xgboost as xgb

HERE=os.path.dirname(os.path.abspath(__file__)); M6=os.path.join(HERE,"..")
ROOT=os.path.join(M6,".."); RES=os.path.join(M6,"results"); os.makedirs(RES,exist_ok=True)
PROC=os.path.join(ROOT,"data","proc")
AURIS="Candidozyma auris"; REPS=int(os.environ.get("REPS","10")); FRAC=0.3
N_POOL=int(os.environ.get("N_POOL","5000")); W=400.0; NB=2048

def scaffold_split(sc,frac,seed):
    g=defaultdict(list)
    for i,s in enumerate(sc): g[s].append(i)
    k=list(g.keys()); np.random.default_rng(seed).shuffle(k)
    tgt=int(round(len(sc)*frac)); te=[]
    for kk in k:
        if len(te)>=tgt: break
        te.extend(g[kk])
    te=set(te)
    return np.array([i for i in range(len(sc)) if i not in te]),np.array(sorted(te))

def weighted_resample(X,y,w,seed):
    """Emulate sample weights for estimators that do not accept them."""
    rng=np.random.default_rng(seed); p=w/w.sum()
    idx=rng.choice(len(y),size=len(y),replace=True,p=p)
    return X[idx],y[idx]

MODELS={
 "Logistic (L2)": lambda s: LogisticRegression(C=0.05,max_iter=3000,random_state=s),
 "Bernoulli NB":  lambda s: BernoulliNB(alpha=1.0),
 "Random forest": lambda s: RandomForestClassifier(n_estimators=300,min_samples_leaf=2,n_jobs=-1,random_state=s),
 "Extra trees":   lambda s: ExtraTreesClassifier(n_estimators=300,min_samples_leaf=2,n_jobs=-1,random_state=s),
 "SVM (RBF)":     lambda s: SVC(C=3.0,gamma="scale",random_state=s),
 "MLP":           lambda s: MLPClassifier(hidden_layer_sizes=(128,32),alpha=1e-3,max_iter=150,
                                          early_stopping=True,random_state=s),
 "LightGBM":      lambda s: lgb.LGBMClassifier(objective="binary",learning_rate=0.05,num_leaves=48,
                              min_child_samples=15,subsample=0.8,subsample_freq=1,
                              colsample_bytree=0.6,n_estimators=400,verbose=-1,random_state=s,n_jobs=-1),
 "XGBoost":       lambda s: xgb.XGBClassifier(n_estimators=400,max_depth=6,learning_rate=0.05,
                              subsample=0.8,colsample_bytree=0.6,eval_metric="logloss",
                              random_state=s,n_jobs=-1,tree_method="hist"),
}
NEEDS_SCALE={"Logistic (L2)","SVM (RBF)","MLP"}
NO_WEIGHT={"MLP"}                    # emulated by resampling instead
FAST={"Logistic (L2)","Bernoulli NB","LightGBM","XGBoost","Random forest"}

def fit_score(mname,mk,Xt,yt,w,Xte,seed):
    if mname in NEEDS_SCALE:
        sc=StandardScaler().fit(Xt); Xt,Xte=sc.transform(Xt),sc.transform(Xte)
    m=mk(seed)
    if w is None:
        m.fit(Xt,yt)
    elif mname in NO_WEIGHT:
        Xr,yr=weighted_resample(Xt,yt,w,seed); m.fit(Xr,yr)
    else:
        m.fit(Xt,yt,sample_weight=w)
    return (m.predict_proba(Xte)[:,1] if hasattr(m,"predict_proba") else m.decision_function(Xte))

def main():
    act=pd.read_parquet(os.path.join(PROC,"activity.parquet"))
    z=np.load(os.path.join(PROC,"features.npz"),allow_pickle=True)
    X=np.hstack([z["fps"].astype(np.float32),np.nan_to_num(z["desc"],nan=0.,posinf=0.,neginf=0.)])
    idx={s:i for i,s in enumerate(z["smiles"])}; scaf=z["scaffold"]
    act=act[act["std_smiles"].isin(idx)].copy()
    act["fi"]=act["std_smiles"].map(idx); act["scaffold"]=act["fi"].map(lambda i: scaf[i])
    au=act[act["target_organism"]==AURIS].drop_duplicates("std_smiles").reset_index(drop=True)
    ot=(act[act["target_organism"]!=AURIS].groupby("std_smiles")
          .agg(active=("active","max"),fi=("fi","first"),scaffold=("scaffold","first")).reset_index())
    print(f"C. auris {len(au)} | pool -> {N_POOL} | {REPS} splits | filter from TARGET TRAIN only")

    rows=[]
    for rep in range(REPS):
        tri,tei=scaffold_split(au["scaffold"].tolist(),FRAC,1000+rep)
        tr,te=au.iloc[tri],au.iloc[tei]
        if len(set(te["active"]))<2: continue
        tsc=set(te["scaffold"])
        pool=ot[~ot["scaffold"].isin(tsc)]
        if len(pool)>N_POOL: pool=pool.sample(n=N_POOL,random_state=rep)
        # FIX 2: filter derived from the target training fold only
        _freq=(X[tr["fi"].values][:,:NB]>0).mean(axis=0)
        keep=np.concatenate([np.where(_freq>=0.02)[0],np.arange(NB,X.shape[1])])
        for rep_name,cols in [("filtered (target-derived)",keep),
                              ("no filter (all 2063)",np.arange(X.shape[1]))]:
            Xte=X[te["fi"].values][:,cols]; yte=te["active"].values
            Xa=X[tr["fi"].values][:,cols];  ya=tr["active"].values
            Xb=X[pool["fi"].values][:,cols]; yb=pool["active"].values
            Xc=np.vstack([Xb,Xa]); yc=np.concatenate([yb,ya])
            wgt=np.concatenate([np.ones(len(yb)),np.full(len(ya),W)])
            arms={"target only":(Xa,ya,None),
                  "pooled (w=1)":(Xc,yc,np.ones(len(yc))),
                  "pooled (w=400)":(Xc,yc,wgt)}
            models=MODELS if rep_name.startswith("filtered") else {k:v for k,v in MODELS.items() if k in FAST}
            for mname,mk in models.items():
                for aname,(Xt,yt,w_) in arms.items():
                    try:
                        p=fit_score(mname,mk,Xt,yt,w_,Xte,rep)
                        rows.append(dict(rep_set=rep_name,model=mname,arm=aname,rep=rep,
                                         roc=roc_auc_score(yte,p),n_feat=len(cols)))
                    except Exception as ex:
                        rows.append(dict(rep_set=rep_name,model=mname,arm=aname,rep=rep,
                                         roc=np.nan,n_feat=len(cols)))
        print(f"  rep {rep} done ({len(keep)} filtered features)",flush=True)

    df=pd.DataFrame(rows); df.to_csv(os.path.join(RES,"model_comparison_v2.csv"),index=False)
    for rs,g in df.groupby("rep_set"):
        piv=g.pivot_table(index="model",columns="arm",values="roc")
        piv=piv[[c for c in ["target only","pooled (w=1)","pooled (w=400)"] if c in piv.columns]]
        piv["Δ w400−target"]=piv["pooled (w=400)"]-piv["target only"]
        print(f"\n=== {rs} ===")
        print(piv.sort_values("target only",ascending=False).round(3).to_string())
    # the key check
    a=df[(df.rep_set=="filtered (target-derived)")]
    b=df[(df.rep_set=="no filter (all 2063)")]
    for lab,g in [("target-derived filter",a),("no filter",b)]:
        lr=g[(g.model=="Logistic (L2)")&(g.arm=="target only")]["roc"].mean()
        print(f"\n  Logistic target-only, {lab:24s}: {lr:.3f}")
    print("\nwrote results/model_comparison_v2.csv")

if __name__=="__main__":
    main()
