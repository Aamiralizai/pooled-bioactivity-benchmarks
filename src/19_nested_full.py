#!/usr/bin/env python3
"""
SUPERSEDED by src/20_fully_nested.py. This version selects a RAW weight w on
a reduced inner pool and applies it to the full pool, but w is not pool-size
invariant: w=400 against 6,000 donor compounds is not w=400 against 28,209.
20_fully_nested.py parameterises the same search by rho, the target share of
total weight mass, which does transfer across pool sizes, and it also includes
ExtraTrees and RandomForest. Kept for provenance; not in run_all.sh.

Fully nested model-family + hyperparameter + transfer-weight selection.

This answers the central remaining objection to Module 11. There, the C. auris
upweighting was selected to maximise LightGBM performance and then imposed on
the logistic model, and the logistic baseline itself had been identified as
unusually strong during an earlier exploratory pass over the same data. Both
are selection effects working in favour of the conclusion.

Here nothing is chosen outside the outer training fold. Within each outer fold:

    inner scaffold-disjoint splits of the OUTER TRAINING FOLD only
      -> best (model, hyperparameters)              for the target-only arm
      -> best (model, hyperparameters, weight)      for the pooled arm
    refit each winner on the full outer training fold + full 28k pool
    score both exactly once on the untouched outer test fold

The reported quantity is therefore

    delta_optimised = AUC(best pooled) - AUC(best target-only)

with both sides given an equal and independent chance to be tuned. If it is
near zero the donor pool adds nothing once model selection is fair; if it is
positive, transfer is real but smaller than a weak-baseline comparison implies.

Per-model nested results are also reported, so that each estimator is compared
against a weight selected for IT rather than for LightGBM.

Compute note: inner selection uses a pool capped at INNER_POOL compounds --
it only has to RANK configurations. Every number reported comes from an outer
refit on the full pool. ExtraTrees/RandomForest are excluded: 377 s per fit at
full pool made the nested grid infeasible on the available 2 cores.
"""
import os, json, time, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from collections import defaultdict
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")

HERE=os.path.dirname(os.path.abspath(__file__))
PROC=os.path.join(HERE,"..","data","proc"); RES=os.path.join(HERE,"..","results")
os.makedirs(RES,exist_ok=True)
AURIS="Candidozyma auris"; FRAC_TEST=0.3; FRAC_INNER=0.3
OUTER=int(os.environ.get("OUTER","10")); INNER=int(os.environ.get("INNER","3"))
INNER_POOL=int(os.environ.get("INNER_POOL","8000"))
WGRID=[int(x) for x in os.environ.get("WGRID","1,25,100,400").split(",")]

# ---- model families, three hyperparameter settings each -------------------
def _lgb(**kw): return lambda s: lgb.LGBMClassifier(objective="binary",subsample=.8,
    subsample_freq=1,colsample_bytree=.6,verbose=-1,n_jobs=-1,random_state=s,**kw)
def _xgb(**kw): return lambda s: XGBClassifier(subsample=.8,colsample_bytree=.6,
    eval_metric="logloss",n_jobs=-1,random_state=s,**kw)
GRID={
 "Logistic": [("C=0.01",  lambda s: LogisticRegression(C=0.01,max_iter=3000,random_state=s)),
              ("C=0.05",  lambda s: LogisticRegression(C=0.05,max_iter=3000,random_state=s)),
              ("C=0.5",   lambda s: LogisticRegression(C=0.5, max_iter=3000,random_state=s))],
 "LightGBM": [("lv31,lr.05", _lgb(num_leaves=31,learning_rate=.05,n_estimators=400,
                                  min_child_samples=20,reg_lambda=1.)),
              ("lv63,lr.05", _lgb(num_leaves=63,learning_rate=.05,n_estimators=400,
                                  min_child_samples=20,reg_lambda=1.)),
              ("lv15,lr.02,reg", _lgb(num_leaves=15,learning_rate=.02,n_estimators=800,
                                  min_child_samples=10,reg_lambda=10.))],
 "XGBoost":  [("d4,lr.05",  _xgb(max_depth=4,learning_rate=.05,n_estimators=400,reg_lambda=1.)),
              ("d6,lr.05",  _xgb(max_depth=6,learning_rate=.05,n_estimators=400,reg_lambda=1.)),
              ("d3,lr.02,reg", _xgb(max_depth=3,learning_rate=.02,n_estimators=800,reg_lambda=10.))],
 "MLP":      [("256-64,a1e-4", lambda s: MLPClassifier((256,64),alpha=1e-4,max_iter=400,
                                  early_stopping=True,random_state=s)),
              ("512,a1e-3",    lambda s: MLPClassifier((512,), alpha=1e-3,max_iter=400,
                                  early_stopping=True,random_state=s)),
              ("128-32,a1e-2", lambda s: MLPClassifier((128,32),alpha=1e-2,max_iter=400,
                                  early_stopping=True,random_state=s))],
}
SCALE={"Logistic","MLP"}; NO_WEIGHT={"MLP"}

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

def std32(Xfit,*others):
    """float32 standardisation; a float64 copy of the 28k pool does not fit twice."""
    mu=Xfit.mean(0,dtype=np.float32); sd=Xfit.std(0,dtype=np.float32); sd[sd<1e-8]=1.0
    return [((A-mu)/sd).astype(np.float32) for A in (Xfit,)+others]

def wresample(X,y,w,seed):
    rng=np.random.default_rng(seed); p=w/w.sum()
    i=rng.choice(len(y),size=len(y),replace=True,p=p)
    return X[i],y[i]

def score(fam,mk,Xtr,ytr,Xev,yev,seed,w=None,ntgt=0):
    if fam in SCALE: Xtr,Xev=std32(Xtr,Xev)
    m=mk(seed)
    if w is None:
        m.fit(Xtr,ytr)
    else:
        sw=np.concatenate([np.ones(len(ytr)-ntgt),np.full(ntgt,float(w))]).astype(np.float64)
        if fam in NO_WEIGHT:
            Xr,yr=wresample(Xtr,ytr,sw,seed); m.fit(Xr,yr)
        else:
            m.fit(Xtr,ytr,sample_weight=sw)
    return roc_auc_score(yev,m.predict_proba(Xev)[:,1])

def main():
    t0=time.time()
    act=pd.read_parquet(os.path.join(PROC,"activity.parquet"))
    z=np.load(os.path.join(PROC,"features.npz"),allow_pickle=True)
    X=np.hstack([z["fps"].astype(np.float32),
                 np.nan_to_num(z["desc"],nan=0.,posinf=0.,neginf=0.)]).astype(np.float32)
    idx={s:i for i,s in enumerate(z["smiles"])}; scaf=z["scaffold"]
    act=act[act["std_smiles"].isin(idx)].copy()
    act["fi"]=act["std_smiles"].map(idx); act["scaffold"]=act["fi"].map(lambda i: scaf[i])
    au=act[act["target_organism"]==AURIS].drop_duplicates("std_smiles").reset_index(drop=True)
    ot=act[act["target_organism"]!=AURIS]
    pool_all=(ot.groupby("std_smiles").agg(active=("active","max"),fi=("fi","first"),
              scaffold=("scaffold","first")).reset_index())
    nconf=sum(len(v) for v in GRID.values())
    print(f"auris {len(au)} | pool {len(pool_all)} (inner cap {INNER_POOL})")
    print(f"{OUTER} outer x {INNER} inner | {len(GRID)} families, {nconf} configs, "
          f"weights {WGRID}")
    print(f"inner pooled fits: {nconf*len(WGRID)*INNER*OUTER}\n",flush=True)

    outer=[]; permodel=[]; choices=[]
    for rep in range(OUTER):
        tri,tei=scaffold_split(au["scaffold"].tolist(),FRAC_TEST,1000+rep)
        atr,ate=au.iloc[tri].reset_index(drop=True),au.iloc[tei]
        if len(set(ate["active"]))<2: continue
        outer_scaf=set(ate["scaffold"])
        Xte=X[ate["fi"].values]; yte=ate["active"].values
        pool=pool_all[~pool_all["scaffold"].isin(outer_scaf)]
        Xp=X[pool["fi"].values]; yp=pool["active"].values

        # ---------- inner selection, outer test fold never touched ----------
        inner_t=defaultdict(list)      # (fam,cfg)        -> [auc]
        inner_p=defaultdict(list)      # (fam,cfg,w)      -> [auc]
        for j in range(INNER):
            itri,itei=scaffold_split(atr["scaffold"].tolist(),FRAC_INNER,5000+rep*37+j)
            i_tr,i_te=atr.iloc[itri],atr.iloc[itei]
            if len(set(i_te["active"]))<2 or len(i_te)<10: continue
            drop=outer_scaf|set(i_te["scaffold"])
            ip=pool_all[~pool_all["scaffold"].isin(drop)]
            if len(ip)>INNER_POOL: ip=ip.sample(INNER_POOL,random_state=rep*17+j)
            Xit=X[i_tr["fi"].values]; yit=i_tr["active"].values
            Xiv=X[i_te["fi"].values]; yiv=i_te["active"].values
            Xip=X[ip["fi"].values];   yip=ip["active"].values
            Xic=np.vstack([Xip,Xit]); yic=np.concatenate([yip,yit])
            for fam,cfgs in GRID.items():
                for cname,mk in cfgs:
                    inner_t[(fam,cname)].append(
                        score(fam,mk,Xit,yit,Xiv,yiv,rep*100+j))
                    for w in WGRID:
                        inner_p[(fam,cname,w)].append(
                            score(fam,mk,Xic,yic,Xiv,yiv,rep*100+j,w=w,ntgt=len(yit)))
            print(f"    rep {rep} inner {j} done  ({time.time()-t0:.0f}s)",flush=True)

        if not inner_t: continue
        mt={k:float(np.mean(v)) for k,v in inner_t.items()}
        mp={k:float(np.mean(v)) for k,v in inner_p.items()}
        bt=max(mt,key=mt.get); bp=max(mp,key=mp.get)

        # ---------- outer refit on the FULL pool, scored once ---------------
        Xc=np.vstack([Xp,X[atr["fi"].values]])
        yc=np.concatenate([yp,atr["active"].values])
        mkt=dict(GRID[bt[0]])[bt[1]]; mkp=dict(GRID[bp[0]])[bp[1]]
        a=score(bt[0],mkt,X[atr["fi"].values],atr["active"].values,Xte,yte,rep)
        b=score(bp[0],mkp,Xc,yc,Xte,yte,rep,w=bp[2],ntgt=len(atr))
        outer.append(dict(rep=rep,n_test=int(len(yte)),
                          best_target=f"{bt[0]} [{bt[1]}]",best_target_inner=mt[bt],
                          best_pooled=f"{bp[0]} [{bp[1]}] w={bp[2]}",best_pooled_inner=mp[bp],
                          auc_target=a,auc_pooled=b,delta=b-a))
        choices.append(dict(rep=rep,t_fam=bt[0],t_cfg=bt[1],
                            p_fam=bp[0],p_cfg=bp[1],p_w=bp[2]))

        # ---------- per-model nested: each family gets ITS own w ------------
        for fam in GRID:
            ct={k:v for k,v in mt.items() if k[0]==fam}
            cp={k:v for k,v in mp.items() if k[0]==fam}
            if not ct or not cp: continue
            kt=max(ct,key=ct.get); kp=max(cp,key=cp.get)
            aa=score(fam,dict(GRID[fam])[kt[1]],X[atr["fi"].values],
                     atr["active"].values,Xte,yte,rep)
            bb=score(fam,dict(GRID[fam])[kp[1]],Xc,yc,Xte,yte,rep,w=kp[2],ntgt=len(atr))
            permodel.append(dict(rep=rep,model=fam,cfg_target=kt[1],
                                 cfg_pooled=kp[1],w=kp[2],
                                 auc_target=aa,auc_pooled=bb,delta=bb-aa))
        print(f"  rep {rep}: target={outer[-1]['best_target']} {a:.3f} | "
              f"pooled={outer[-1]['best_pooled']} {b:.3f} | "
              f"delta={b-a:+.3f}   ({time.time()-t0:.0f}s)",flush=True)

    df=pd.DataFrame(outer); pm=pd.DataFrame(permodel)
    df.to_csv(os.path.join(RES,"nested_full.csv"),index=False)
    pm.to_csv(os.path.join(RES,"nested_full_permodel.csv"),index=False)

    print(f"\n{'='*78}\nFULLY NESTED COMPARISON ({len(df)} outer folds, full 28k pool)\n{'='*78}")
    print(f"  best target-only (nested) : {df['auc_target'].mean():.3f} "
          f"+/- {df['auc_target'].std():.3f}")
    print(f"  best pooled      (nested) : {df['auc_pooled'].mean():.3f} "
          f"+/- {df['auc_pooled'].std():.3f}")
    d=df["delta"]; p=stats.wilcoxon(df["auc_pooled"],df["auc_target"]).pvalue
    ci=np.percentile([np.mean(np.random.default_rng(i).choice(d,len(d)))
                      for i in range(20000)],[2.5,97.5])
    print(f"  delta_optimised           : {d.mean():+.3f}  "
          f"95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}]  p = {p:.4f}  "
          f"({int((d>0).sum())}/{len(d)} folds positive)")
    print("\n  model chosen per fold:")
    ch=pd.DataFrame(choices)
    print("    target-only :",dict(ch["t_fam"].value_counts()))
    print("    pooled      :",dict(ch["p_fam"].value_counts()))
    print("    pooled w*   :",dict(ch["p_w"].value_counts().sort_index()))

    print(f"\n=== per-model nested (each family tuned and weighted for itself) ===")
    print(f"{'model':11s}{'target-only':>15}{'pooled (own w*)':>18}{'delta':>10}"
          f"{'p':>9}{'wins':>8}{'modal w*':>10}")
    print("-"*81)
    rows={}
    for fam,g in pm.groupby("model"):
        dd=g["auc_pooled"]-g["auc_target"]
        pv=stats.wilcoxon(g["auc_pooled"],g["auc_target"]).pvalue
        print(f"{fam:11s}{g['auc_target'].mean():>15.3f}{g['auc_pooled'].mean():>18.3f}"
              f"{dd.mean():>+10.3f}{pv:>9.4f}{int((dd>0).sum()):>5}/{len(dd)}"
              f"{int(g['w'].mode().iloc[0]):>10}")
        rows[fam]=dict(target=float(g["auc_target"].mean()),
                       pooled=float(g["auc_pooled"].mean()),delta=float(dd.mean()),
                       p=float(pv),wins=int((dd>0).sum()),n=int(len(dd)),
                       modal_w=int(g["w"].mode().iloc[0]))
    json.dump(dict(best_target=float(df["auc_target"].mean()),
                   best_pooled=float(df["auc_pooled"].mean()),
                   delta=float(d.mean()),ci=[float(ci[0]),float(ci[1])],
                   p=float(p),wins=int((d>0).sum()),n=int(len(d)),
                   target_families={k:int(v) for k,v in ch["t_fam"].value_counts().items()},
                   pooled_families={k:int(v) for k,v in ch["p_fam"].value_counts().items()},
                   pooled_weights={int(k):int(v) for k,v in ch["p_w"].value_counts().items()},
                   per_model=rows),
              open(os.path.join(RES,"nested_full.json"),"w"),indent=2)
    print(f"\nwrote results/nested_full.csv, nested_full_permodel.csv, nested_full.json"
          f"   ({time.time()-t0:.0f}s total)")

if __name__=="__main__":
    main()
