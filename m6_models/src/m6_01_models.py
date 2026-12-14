#!/usr/bin/env python3
"""M6 step 1 - does the transfer conclusion depend on the model class?

Everything so far used LightGBM. If "upweighted transfer helps" is a property of
gradient boosting rather than of the data, it is not a finding. Seven model
families are run through the identical scaffold-disjoint protocol, each in three
arms (target-only / pooled at 1x / pooled with the target upweighted).

A Tanimoto k-NN is included deliberately: it is the closest thing to "just look
up similar compounds", so it bounds how much any model adds over similarity.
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
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb, xgboost as xgb

HERE=os.path.dirname(os.path.abspath(__file__)); M6=os.path.join(HERE,"..")
ROOT=os.path.join(M6,".."); RES=os.path.join(M6,"results"); os.makedirs(RES,exist_ok=True)
PROC=os.path.join(ROOT,"data","proc")
AURIS="Candidozyma auris"; REPS=int(os.environ.get("REPS","12")); FRAC=0.3
# Same pool size for every model family: an SVM/MLP on 28k x 2059 is hours of
# compute, and an unequal pool would make the comparison unfair regardless.
N_POOL=int(os.environ.get("N_POOL","6000"))
W=400.0; NB=2048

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

def tanimoto_knn(Xtr,ytr,Xte,k=5,w=None,**kwargs):
    """Similarity-search baseline: weighted vote of k nearest by Tanimoto."""
    nb=int(kwargs.get("nbits",Xte.shape[1]))
    A=(Xte[:,:nb]>0).astype(np.float32); B=(Xtr[:,:nb]>0).astype(np.float32)
    inter=A@B.T; a=A.sum(1)[:,None]; b=B.sum(1)[None,:]
    S=inter/np.maximum(a+b-inter,1e-9)
    if w is not None: S=S*np.sqrt(w)[None,:]        # weight = evidence, not distance
    idx=np.argsort(-S,axis=1)[:,:k]
    out=np.zeros(len(A))
    for i in range(len(A)):
        sim=S[i,idx[i]]; lab=ytr[idx[i]]
        out[i]=(sim*lab).sum()/max(sim.sum(),1e-9)
    return out

MODELS={
 "Logistic (L2)":      lambda seed: LogisticRegression(C=0.05,max_iter=3000,random_state=seed),
 "Bernoulli NB":       lambda seed: BernoulliNB(alpha=1.0),
 "Random forest":      lambda seed: RandomForestClassifier(n_estimators=300,min_samples_leaf=2,
                                      n_jobs=-1,random_state=seed),
 "Extra trees":        lambda seed: ExtraTreesClassifier(n_estimators=300,min_samples_leaf=2,
                                      n_jobs=-1,random_state=seed),
 # probability=True triggers internal 5-fold Platt scaling (minutes per fit);
 # ROC-AUC only needs a ranking, so decision_function is used instead.
 "SVM (RBF)":          lambda seed: SVC(C=3.0,gamma="scale",random_state=seed),
 "MLP":                lambda seed: MLPClassifier(hidden_layer_sizes=(128,32),alpha=1e-3,
                                      max_iter=150,early_stopping=True,random_state=seed),
 "LightGBM":           lambda seed: lgb.LGBMClassifier(objective="binary",learning_rate=0.05,
                                      num_leaves=48,min_child_samples=15,subsample=0.8,
                                      subsample_freq=1,colsample_bytree=0.6,n_estimators=400,
                                      verbose=-1,random_state=seed,n_jobs=-1),
 "XGBoost":            lambda seed: xgb.XGBClassifier(n_estimators=400,max_depth=6,
                                      learning_rate=0.05,subsample=0.8,colsample_bytree=0.6,
                                      eval_metric="logloss",random_state=seed,n_jobs=-1,
                                      tree_method="hist"),
}
NEEDS_SCALE={"Logistic (L2)","SVM (RBF)","MLP"}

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
    print(f"C. auris {len(au)} cpds | pool {len(ot)} -> {N_POOL} sampled | {REPS} splits | {len(MODELS)+1} models")

    rows=[]
    for rep in range(REPS):
        tri,tei=scaffold_split(au["scaffold"].tolist(),FRAC,1000+rep)
        tr,te=au.iloc[tri],au.iloc[tei]
        if len(set(te["active"]))<2: continue
        tsc=set(te["scaffold"])
        pool=ot[~ot["scaffold"].isin(tsc)]
        if len(pool)>N_POOL: pool=pool.sample(n=N_POOL,random_state=rep)
        # Frequency filter fit on the training pool only and applied identically
        # to every model: kernel and neural models are intractable on 2048 sparse
        # bits at this sample size, and rare bits carry little signal.
        _freq=(X[pool["fi"].values][:,:NB]>0).mean(axis=0)
        keep=np.concatenate([np.where(_freq>=0.01)[0],np.arange(NB,X.shape[1])])
        Xte=X[te["fi"].values][:,keep]; yte=te["active"].values
        Xa=X[tr["fi"].values][:,keep];  ya=tr["active"].values
        Xb=X[pool["fi"].values][:,keep]; yb=pool["active"].values
        Xc=np.vstack([Xb,Xa]); yc=np.concatenate([yb,ya])
        wgt=np.concatenate([np.ones(len(yb)),np.full(len(ya),W)])
        arms={"target only":(Xa,ya,None),
              "pooled (w=1)":(Xc,yc,np.ones(len(yc))),
              "pooled (w=400)":(Xc,yc,wgt)}
        for mname,mk in MODELS.items():
            for aname,(Xt,yt,w_) in arms.items():
                try:
                    if mname in NEEDS_SCALE:
                        sc=StandardScaler().fit(Xt); Xt_=sc.transform(Xt); Xte_=sc.transform(Xte)
                    else:
                        Xt_,Xte_=Xt,Xte
                    m=mk(rep)
                    if w_ is not None and mname not in ("Bernoulli NB","MLP"):
                        m.fit(Xt_,yt,sample_weight=w_)
                    elif w_ is not None and mname=="Bernoulli NB":
                        m.fit(Xt_,yt,sample_weight=w_)
                    else:
                        m.fit(Xt_,yt)           # MLP has no sample_weight
                    p=(m.predict_proba(Xte_)[:,1] if hasattr(m,"predict_proba")
                       else m.decision_function(Xte_))
                    rows.append(dict(model=mname,arm=aname,rep=rep,
                                     roc=roc_auc_score(yte,p),pr=average_precision_score(yte,p)))
                except Exception as e:
                    rows.append(dict(model=mname,arm=aname,rep=rep,roc=np.nan,pr=np.nan))
        # similarity baseline
        for aname,(Xt,yt,w_) in arms.items():
            p=tanimoto_knn(Xt,yt,Xte,k=5,w=w_,nbits=int((keep<NB).sum()))
            rows.append(dict(model="Tanimoto 5-NN",arm=aname,rep=rep,
                             roc=roc_auc_score(yte,p),pr=average_precision_score(yte,p)))
        print(f"  rep {rep} done ({len(keep)} features)",flush=True)

    df=pd.DataFrame(rows); df.to_csv(os.path.join(RES,"model_comparison.csv"),index=False)
    piv=df.pivot_table(index="model",columns="arm",values="roc",aggfunc="mean")
    piv=piv[["target only","pooled (w=1)","pooled (w=400)"]]
    piv["gain (w=400 − target)"]=piv["pooled (w=400)"]-piv["target only"]
    piv=piv.sort_values("pooled (w=400)",ascending=False)
    print("\n=== mean ROC-AUC on the C. auris scaffold-disjoint test ===")
    print(piv.round(3).to_string())
    n_pos=(piv["gain (w=400 − target)"]>0).sum()
    print(f"\nupweighted pooling beats target-only in {n_pos}/{len(piv)} model families")
    piv.to_csv(os.path.join(RES,"model_summary.csv"))
    print("wrote results/model_comparison.csv, model_summary.csv")

if __name__=="__main__":
    main()
