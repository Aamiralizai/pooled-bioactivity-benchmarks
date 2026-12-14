#!/usr/bin/env python3
'Fully nested model-family + hyperparameter + weight selection.'
import os, json, time, warnings, itertools
import numpy as np, pandas as pd, lightgbm as lgb
from collections import defaultdict
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")

HERE=os.path.dirname(os.path.abspath(__file__))
PROC=os.path.join(HERE,"..","data","proc"); RES=os.path.join(HERE,"..","results")
AURIS="Candidozyma auris"; FRAC_TEST=0.3; FRAC_INNER=0.3
REPS=int(os.environ.get("REPS","10"))
INNER=int(os.environ.get("INNER","2"))
INNER_POOL=int(os.environ.get("INNER_POOL","6000"))
RHOS=[float(x) for x in os.environ.get("RHOS","0.005,0.05,0.20,0.50,0.80").split(",")]

# ---- model family x hyperparameter grid ------------------------------------
def GRID():
    g=[]
    for C in (0.005,0.05,0.5,5.0):
        g.append(("Logistic", {"C":C}))
    for nl,lr in ((15,0.05),(63,0.05),(63,0.02)):
        g.append(("LightGBM", {"num_leaves":nl,"learning_rate":lr}))
    for md,lr in ((3,0.05),(6,0.05)):
        g.append(("XGBoost",  {"max_depth":md,"learning_rate":lr}))
    for msl in (1,4):
        g.append(("ExtraTrees",{"min_samples_leaf":msl}))
    for h,a in (((256,64),1e-4),):
        g.append(("MLP",     {"hidden_layer_sizes":h,"alpha":a}))
    return g

SCALE={"Logistic","MLP"}
NO_W ={"MLP"}                      # sklearn MLP takes no sample_weight

def make(fam,hp,seed):
    if fam=="Logistic":     return LogisticRegression(max_iter=4000,random_state=seed,**hp)
    if fam=="LightGBM":     return lgb.LGBMClassifier(objective="binary",n_estimators=400,
                                min_child_samples=20,subsample=.8,subsample_freq=1,
                                colsample_bytree=.6,reg_lambda=1.,verbose=-1,n_jobs=-1,
                                random_state=seed,**hp)
    if fam=="XGBoost":      return XGBClassifier(n_estimators=400,subsample=.8,
                                colsample_bytree=.6,reg_lambda=1.,eval_metric="logloss",
                                n_jobs=-1,random_state=seed,**hp)
    if fam=="ExtraTrees":   return ExtraTreesClassifier(n_estimators=400,n_jobs=-1,
                                random_state=seed,**hp)
    if fam=="RandomForest": return RandomForestClassifier(n_estimators=400,n_jobs=-1,
                                random_state=seed,**hp)
    if fam=="MLP":          return MLPClassifier(max_iter=400,early_stopping=True,
                                random_state=seed,**hp)
    raise ValueError(fam)

def tag(fam,hp): return fam+"["+",".join(f"{k}={v}" for k,v in hp.items())+"]"

def rho_to_w(rho,n_pool,n_tgt):
    rho=min(max(rho,1e-6),1-1e-6)
    return (rho/(1.0-rho))*(n_pool/max(n_tgt,1))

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

def score(fam,hp,Xtr,ytr,Xte,yte,seed,w=None):
    if fam in SCALE:
        sc=StandardScaler().fit(Xtr); Xtr=sc.transform(Xtr); Xte=sc.transform(Xte)
    m=make(fam,hp,seed)
    if w is None:                 m.fit(Xtr,ytr)
    elif fam in NO_W:
        Xr,yr=wresample(Xtr,ytr,w,seed)
        if len(set(yr))<2: return np.nan
        m.fit(Xr,yr)
    else:                         m.fit(Xtr,ytr,sample_weight=w)
    return roc_auc_score(yte,m.predict_proba(Xte)[:,1])

def main():
    t0=time.time()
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
    grid=GRID()
    print(f"auris {len(au)} | full pool {len(pool_all)} | {len(grid)} configs x "
          f"{len(RHOS)} rho | {REPS} outer x {INNER} inner | inner pool cap {INNER_POOL}",
          flush=True)
    print(f"rho grid {RHOS}\n",flush=True)

    inner_log=[]; outer=[]
    for rep in range(REPS):
        tri,tei=scaffold_split(au["scaffold"].tolist(),FRAC_TEST,1000+rep)
        atr,ate=au.iloc[tri].reset_index(drop=True),au.iloc[tei]
        if len(set(ate["active"]))<2: continue
        otsc=set(ate["scaffold"])
        Xte=X[ate["fi"].values]; yte=ate["active"].values

        # ---------------- inner selection -------------------------------
        accT=defaultdict(list); accP=defaultdict(list)
        for j in range(INNER):
            itr,ite=scaffold_split(atr["scaffold"].tolist(),FRAC_INNER,5000+rep*37+j)
            i_tr,i_te=atr.iloc[itr],atr.iloc[ite]
            if len(set(i_te["active"]))<2 or len(i_te)<10: continue
            drop=otsc|set(i_te["scaffold"])
            ip=pool_all[~pool_all["scaffold"].isin(drop)]
            if len(ip)>INNER_POOL: ip=ip.sample(INNER_POOL,random_state=rep*7+j)
            Xip=X[ip["fi"].values]; yip=ip["active"].values
            Xit=X[i_tr["fi"].values]; yit=i_tr["active"].values
            Xiv=X[i_te["fi"].values]; yiv=i_te["active"].values
            Xic=np.vstack([Xip,Xit]); yic=np.concatenate([yip,yit])
            for fam,hp in grid:
                k=tag(fam,hp)
                v=score(fam,hp,Xit,yit,Xiv,yiv,rep*10+j)
                if not np.isnan(v): accT[k].append(v)
                for rho in RHOS:
                    w=rho_to_w(rho,len(yip),len(yit))
                    sw=np.concatenate([np.ones(len(yip)),np.full(len(yit),w)])
                    v=score(fam,hp,Xic,yic,Xiv,yiv,rep*10+j,w=sw)
                    if not np.isnan(v): accP[(k,rho)].append(v)
        if not accT or not accP: continue
        mT={k:float(np.mean(v)) for k,v in accT.items() if v}
        mP={k:float(np.mean(v)) for k,v in accP.items() if v}
        bestT=max(mT,key=mT.get); bestP=max(mP,key=mP.get)
        for k,v in mT.items(): inner_log.append(dict(rep=rep,arm="target",cfg=k,rho=None,auc=v))
        for (k,r),v in mP.items(): inner_log.append(dict(rep=rep,arm="pooled",cfg=k,rho=r,auc=v))

        # ---------------- outer refit on the FULL pool ------------------
        pool=pool_all[~pool_all["scaffold"].isin(otsc)]
        Xp=X[pool["fi"].values]; yp=pool["active"].values
        Xt=X[atr["fi"].values]; yt=atr["active"].values
        Xc=np.vstack([Xp,Xt]); yc=np.concatenate([yp,yt])

        famT,hpT=next((f,h) for f,h in grid if tag(f,h)==bestT)
        aT=score(famT,hpT,Xt,yt,Xte,yte,rep)
        kP,rhoP=bestP
        famP,hpP=next((f,h) for f,h in grid if tag(f,h)==kP)
        wP=rho_to_w(rhoP,len(yp),len(yt))
        swP=np.concatenate([np.ones(len(yp)),np.full(len(yt),wP)])
        aP=score(famP,hpP,Xc,yc,Xte,yte,rep,w=swP)

        # reference arms on the same fold: the Module 11 procedure
        ref_lt=score("LightGBM",{"num_leaves":63,"learning_rate":0.05},Xt,yt,Xte,yte,rep)
        w400=400.0
        sw4=np.concatenate([np.ones(len(yp)),np.full(len(yt),w400)])
        ref_lp=score("LightGBM",{"num_leaves":63,"learning_rate":0.05},Xc,yc,Xte,yte,rep,w=sw4)
        ref_gt=score("Logistic",{"C":0.05},Xt,yt,Xte,yte,rep)

        outer.append(dict(rep=rep,n_test=int(len(yte)),
            best_target_cfg=bestT,best_pooled_cfg=kP,best_pooled_rho=rhoP,
            best_pooled_w=float(wP),
            nested_target=aT,nested_pooled=aP,delta=aP-aT,
            ref_lgb_target=ref_lt,ref_lgb_pooled_w400=ref_lp,ref_logit_target=ref_gt))
        print(f"  rep {rep}: target={bestT} -> {aT:.3f} | "
              f"pooled={kP} rho={rhoP:g} (w={wP:.0f}) -> {aP:.3f} | "
              f"delta={aP-aT:+.3f}   [{(time.time()-t0)/60:.0f} min]",flush=True)
        # checkpoint after every outer fold: an earlier run lost 116 min of
        # completed folds when the container was reclaimed mid-run.
        pd.DataFrame(outer).to_csv(os.path.join(RES,"fully_nested.csv"),index=False)
        pd.DataFrame(inner_log).to_csv(os.path.join(RES,"fully_nested_inner.csv"),
                                       index=False)

    df=pd.DataFrame(outer); df.to_csv(os.path.join(RES,"fully_nested.csv"),index=False)
    pd.DataFrame(inner_log).to_csv(os.path.join(RES,"fully_nested_inner.csv"),index=False)
    if not len(df):
        print("no folds completed"); return

    print(f"\n{'='*82}\nFULLY NESTED COMPARISON ({len(df)} outer folds)\n{'='*82}")
    arms=[("nested_target","best target-only (family+hp nested)"),
          ("nested_pooled","best pooled (family+hp+rho nested)"),
          ("ref_logit_target","ref: L2 logistic C=0.05, target-only"),
          ("ref_lgb_target","ref: LightGBM default, target-only"),
          ("ref_lgb_pooled_w400","ref: LightGBM pooled w=400")]
    print(f"{'arm':44s}{'ROC-AUC':>18}")
    print("-"*62)
    for c,l in arms:
        print(f"{l:44s}{df[c].mean():>10.3f} +/-{df[c].std():>5.3f}")
    d=df["delta"]; p=stats.wilcoxon(df["nested_pooled"],df["nested_target"]).pvalue
    ci=np.percentile([np.mean(np.random.default_rng(s).choice(d,len(d)))
                      for s in range(4000)],[2.5,97.5])
    print(f"\n  delta_optimised = {d.mean():+.4f}  "
          f"(95% bootstrap CI {ci[0]:+.3f} to {ci[1]:+.3f})  "
          f"p = {p:.4f}  pooled better in {int((d>0).sum())}/{len(d)}")
    print("\n  families chosen as best TARGET-ONLY:")
    for k,v in df["best_target_cfg"].value_counts().items(): print(f"     {k:34s} {v}")
    print("  families chosen as best POOLED:")
    for k,v in df["best_pooled_cfg"].value_counts().items(): print(f"     {k:34s} {v}")
    print("  rho chosen for the pooled arm:",
          dict(df["best_pooled_rho"].value_counts().sort_index()))

    # does each family prefer a different weight?
    il=pd.DataFrame(inner_log)
    ip=il[il.arm=="pooled"].copy(); ip["family"]=ip["cfg"].str.split("[").str[0]
    best_rho=(ip.groupby(["family","rho"])["auc"].mean().reset_index()
                .sort_values("auc",ascending=False).groupby("family").first())
    print("\n  inner-optimal rho per family (averaged over folds and hyperparameters):")
    for f,r in best_rho.iterrows():
        print(f"     {f:14s} rho* = {r['rho']:<6g} inner AUC {r['auc']:.3f}")

    json.dump(dict(n_folds=int(len(df)),
        nested_target=float(df["nested_target"].mean()),
        nested_pooled=float(df["nested_pooled"].mean()),
        delta=float(d.mean()),ci_low=float(ci[0]),ci_high=float(ci[1]),
        p=float(p),wins=int((d>0).sum()),
        ref={c:float(df[c].mean()) for c,_ in arms},
        best_target_cfg=df["best_target_cfg"].value_counts().to_dict(),
        best_pooled_cfg=df["best_pooled_cfg"].value_counts().to_dict(),
        best_rho_per_family={f:float(r["rho"]) for f,r in best_rho.iterrows()}),
        open(os.path.join(RES,"fully_nested.json"),"w"),indent=2)
    print(f"\ntotal {(time.time()-t0)/60:.0f} min; wrote results/fully_nested.*")

if __name__=="__main__":
    main()
