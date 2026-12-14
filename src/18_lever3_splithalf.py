#!/usr/bin/env python3
"""Lever 3 (estimator family) with an independent baseline estimate.

Same regression-to-the-mean concern as levers 1 and 2: in Module 10 the
per-model baseline AUC and the per-model transfer delta are measured on the
same test folds. Here each model's predictions are saved and the baseline is
measured on half A of the test fold while the delta is measured on half B.

Pool capped at 5,000 (as in Module 10) so the kernel and neural models are
tractable; the comparison is within-fold so the cap is common to all arms.
"""
import os, json, warnings, importlib.util
import numpy as np, pandas as pd, lightgbm as lgb
from collections import defaultdict
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")

HERE=os.path.dirname(os.path.abspath(__file__))
PROC=os.path.join(HERE,"..","data","proc"); RES=os.path.join(HERE,"..","results")
spec=importlib.util.spec_from_file_location("sh",os.path.join(HERE,"17_headroom_splithalf.py"))
AURIS="Candidozyma auris"; FRAC=0.3
REPS=int(os.environ.get("REPS","10")); W=float(os.environ.get("W","400"))
NPOOL=int(os.environ.get("N_POOL","5000")); NHALF=int(os.environ.get("NHALF","200"))

MODELS={
 "Logistic (L2)": lambda s: LogisticRegression(C=0.05,max_iter=3000,random_state=s),
 "Bernoulli NB":  lambda s: BernoulliNB(alpha=1.0),
 "Random forest": lambda s: RandomForestClassifier(n_estimators=500,min_samples_leaf=2,
                               n_jobs=-1,random_state=s),
 "Extra trees":   lambda s: ExtraTreesClassifier(n_estimators=500,min_samples_leaf=2,
                               n_jobs=-1,random_state=s),
 "MLP":           lambda s: MLPClassifier(hidden_layer_sizes=(256,64),max_iter=400,
                               early_stopping=True,random_state=s),
 "XGBoost":       lambda s: XGBClassifier(n_estimators=400,learning_rate=.05,max_depth=6,
                               subsample=.8,colsample_bytree=.6,reg_lambda=1.,
                               eval_metric="logloss",n_jobs=-1,random_state=s),
 "LightGBM":      lambda s: lgb.LGBMClassifier(objective="binary",learning_rate=.05,
                               num_leaves=63,min_child_samples=20,subsample=.8,
                               subsample_freq=1,colsample_bytree=.6,reg_lambda=1.,
                               n_estimators=400,verbose=-1,n_jobs=-1,random_state=s),
}
NEEDS_SCALE={"Logistic (L2)","MLP"}
NO_WEIGHT={"MLP","Bernoulli NB"}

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

def wresample(X,y,w,seed):
    rng=np.random.default_rng(seed); p=w/w.sum()
    i=rng.choice(len(y),size=len(y),replace=True,p=p)
    return X[i],y[i]

def splithalf(y,pa,pb,n,seed):
    rng=np.random.default_rng(seed); out=[]
    i0,i1=np.where(y==0)[0],np.where(y==1)[0]
    if len(i0)<4 or len(i1)<4: return out
    for _ in range(n):
        A=np.concatenate([rng.choice(i0,len(i0)//2,replace=False),
                          rng.choice(i1,len(i1)//2,replace=False)])
        B=np.setdiff1d(np.arange(len(y)),A)
        if len(set(y[A]))<2 or len(set(y[B]))<2: continue
        out.append((roc_auc_score(y[A],pa[A]),
                    roc_auc_score(y[B],pb[B])-roc_auc_score(y[B],pa[B])))
    return out

def main():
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
    print(f"auris {len(au)} | pool cap {NPOOL} | {len(MODELS)} models x {REPS} splits\n",flush=True)

    naive=[]; sh=[]
    for rep in range(REPS):
        tri,tei=scaffold_split(au["scaffold"].tolist(),FRAC,1000+rep)
        atr,ate=au.iloc[tri],au.iloc[tei]
        if len(set(ate["active"]))<2: continue
        tsc=set(ate["scaffold"]); pool=pool_all[~pool_all["scaffold"].isin(tsc)]
        if len(pool)>NPOOL: pool=pool.sample(NPOOL,random_state=rep)
        Xte=X[ate["fi"].values]; yte=ate["active"].values
        Xt=X[atr["fi"].values]; yt=atr["active"].values
        Xp=X[pool["fi"].values]; yp=pool["active"].values
        Xc=np.vstack([Xp,Xt]); yc=np.concatenate([yp,yt])
        sw=np.concatenate([np.ones(len(yp)),np.full(len(yt),W)])
        for name,mk in MODELS.items():
            if name in NEEDS_SCALE:
                s1=StandardScaler().fit(Xt); A,Ate=s1.transform(Xt),s1.transform(Xte)
                s2=StandardScaler().fit(Xc); C,Cte=s2.transform(Xc),s2.transform(Xte)
            else:
                A,Ate,C,Cte=Xt,Xte,Xc,Xte
            m=mk(rep); m.fit(A,yt); pa=m.predict_proba(Ate)[:,1]
            m=mk(rep)
            if name in NO_WEIGHT:
                Cr,ycr=wresample(C,yc,sw,rep); m.fit(Cr,ycr)
            else:
                m.fit(C,yc,sample_weight=sw)
            pb=m.predict_proba(Cte)[:,1]
            a=roc_auc_score(yte,pa); b=roc_auc_score(yte,pb)
            naive.append((name,a,b-a))
            for base,dl in splithalf(yte,pa,pb,NHALF,rep*31+len(name)):
                sh.append((name,base,dl))
        print(f"  rep {rep} done",flush=True)

    nd=pd.DataFrame(naive,columns=["model","base","delta"])
    sd=pd.DataFrame(sh,columns=["model","base","delta"])
    nd.to_csv(os.path.join(RES,"lever3_naive.csv"),index=False)
    g=nd.groupby("model").agg(base=("base","mean"),delta=("delta","mean")).reset_index()
    gs=sd.groupby("model").agg(base=("base","mean"),delta=("delta","mean")).reset_index()
    t=g.merge(gs,on="model",suffixes=("_naive","_sh")).sort_values("base_naive",ascending=False)
    print("\n=== LEVER 3 - estimator family (labels, data and prevalence held) ===")
    print(f"{'model':16s}{'base (same fold)':>18}{'Δ (same fold)':>15}"
          f"{'base (half A)':>15}{'Δ (half B)':>13}")
    print("-"*77)
    for _,r in t.iterrows():
        print(f"{r['model']:16s}{r['base_naive']:>18.3f}{r['delta_naive']:>+15.3f}"
              f"{r['base_sh']:>15.3f}{r['delta_sh']:>+13.3f}")
    out={}
    for nm,(xb,yb) in [("naive (shared fold)",("base_naive","delta_naive")),
                       ("split-half (independent)",("base_sh","delta_sh"))]:
        pr,pp=stats.pearsonr(t[xb],t[yb]); sr,sp=stats.spearmanr(t[xb],t[yb])
        sl,ic=np.polyfit(t[xb],t[yb],1)
        print(f"  {nm:26s} r = {pr:+.3f}  p = {pp:.4f}  rho = {sr:+.3f}  "
              f"slope = {sl:+.3f}  zero at {-ic/sl:.3f}")
        out[nm]=dict(r=float(pr),p=float(pp),rho=float(sr),slope=float(sl),
                     zero=float(-ic/sl))
    sd["bc"]=sd["base"]-sd.groupby("model")["base"].transform("mean")
    sd["dc"]=sd["delta"]-sd.groupby("model")["delta"].transform("mean")
    r2,p2=stats.pearsonr(sd["bc"],sd["dc"])
    print(f"  {'within-model, split-half':26s} r = {r2:+.3f}  p = {p2:.2e}  "
          f"(n = {len(sd)})")
    out["within_model_splithalf"]=dict(r=float(r2),p=float(p2),n=int(len(sd)))
    json.dump(out,open(os.path.join(RES,"lever3_splithalf.json"),"w"),indent=2)
    print("\nwrote results/lever3_splithalf.json")

if __name__=="__main__":
    main()
