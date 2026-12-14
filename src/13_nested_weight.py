#!/usr/bin/env python3
"""Nested selection of the C. auris upweighting factor.

Problem this fixes: 07_weight_sweep.py evaluated every candidate weight on the
same outer scaffold-disjoint test folds, then the best weight (400x) was
reported as the headline transfer result. That is selection on the test set;
the reported gain is an upper bound, not an estimate.

Here the weight is chosen inside each outer training fold, using inner
scaffold-disjoint splits that the outer test fold never touches, and only the
resulting model is scored on the outer test fold. Reported alongside:
  - target-only            (no pool at all)
  - each FIXED weight      (prespecified, honest)
  - naive-best             (the old procedure: argmax over the outer test)
The gap between 'nested' and 'naive-best' is the selection optimism.
"""
import os, json, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from collections import defaultdict
from scipy import stats
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

HERE=os.path.dirname(os.path.abspath(__file__))
PROC=os.path.join(HERE,"..","data","proc"); RES=os.path.join(HERE,"..","results")
os.makedirs(RES,exist_ok=True)
AURIS="Candidozyma auris"; FRAC_TEST=0.3; FRAC_INNER=0.3
REPS=int(os.environ.get("REPS","10"))
INNER=int(os.environ.get("INNER","3"))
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

def fit_pooled(Xp,yp,Xt,yt,w,seed):
    Xc=np.vstack([Xp,Xt]); yc=np.concatenate([yp,yt])
    sw=np.concatenate([np.ones(len(yp)),np.full(len(yt),float(w))])
    m=lgb.LGBMClassifier(**{**P,"random_state":seed}); m.fit(Xc,yc,sample_weight=sw)
    return m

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
    print(f"C. auris {len(au)} cpds | pool {len(pool_all)} cpds | "
          f"{REPS} outer x {INNER} inner | weights {WEIGHTS}",flush=True)

    rows=[]; picks=[]
    for rep in range(REPS):
        tri,tei=scaffold_split(au["scaffold"].tolist(),FRAC_TEST,1000+rep)
        atr,ate=au.iloc[tri].reset_index(drop=True),au.iloc[tei]
        if len(set(ate["active"]))<2: continue
        outer_test_scaf=set(ate["scaffold"])
        Xte=X[ate["fi"].values]; yte=ate["active"].values

        # ---------- inner selection: outer test fold is never seen ----------
        inner_auc={w:[] for w in WEIGHTS}
        for j in range(INNER):
            itri,itei=scaffold_split(atr["scaffold"].tolist(),FRAC_INNER,5000+rep*37+j)
            i_tr,i_te=atr.iloc[itri],atr.iloc[itei]
            if len(set(i_te["active"]))<2 or len(i_te)<10: continue
            drop=outer_test_scaf | set(i_te["scaffold"])
            ip=pool_all[~pool_all["scaffold"].isin(drop)]
            Xip=X[ip["fi"].values]; yip=ip["active"].values
            Xit=X[i_tr["fi"].values]; yit=i_tr["active"].values
            Xiv=X[i_te["fi"].values]; yiv=i_te["active"].values
            for w in WEIGHTS:
                m=fit_pooled(Xip,yip,Xit,yit,w,seed=rep*100+j)
                inner_auc[w].append(roc_auc_score(yiv,m.predict_proba(Xiv)[:,1]))
        valid={w:np.mean(v) for w,v in inner_auc.items() if len(v)>0}
        if not valid: continue
        w_star=max(valid,key=valid.get)
        picks.append({"rep":rep,"w_star":w_star,
                      **{f"inner_auc_w{w}":float(v) for w,v in valid.items()}})

        # ---------- outer scoring ----------
        pool=pool_all[~pool_all["scaffold"].isin(outer_test_scaf)]
        Xp=X[pool["fi"].values]; yp=pool["active"].values
        Xt=X[atr["fi"].values]; yt=atr["active"].values

        r={"rep":rep,"n_test":int(len(yte)),"w_star":w_star}
        m=lgb.LGBMClassifier(**{**P,"random_state":rep}); m.fit(Xt,yt)
        r["target_only"]=roc_auc_score(yte,m.predict_proba(Xte)[:,1])
        for w in WEIGHTS:
            mm=fit_pooled(Xp,yp,Xt,yt,w,seed=rep)
            r[f"fixed_w{w}"]=roc_auc_score(yte,mm.predict_proba(Xte)[:,1])
        r["nested"]=r[f"fixed_w{w_star}"]
        r["naive_best"]=max(r[f"fixed_w{w}"] for w in WEIGHTS)
        rows.append(r); 
        print(f"  rep {rep}: w*={w_star:<4} nested={r['nested']:.3f} "
              f"naive_best={r['naive_best']:.3f} target_only={r['target_only']:.3f}",flush=True)

    df=pd.DataFrame(rows); df.to_csv(os.path.join(RES,"nested_weight.csv"),index=False)
    pd.DataFrame(picks).to_csv(os.path.join(RES,"nested_weight_inner.csv"),index=False)

    print(f"\n=== outer C. auris scaffold test, {len(df)} splits ===")
    arms=["target_only"]+[f"fixed_w{w}" for w in WEIGHTS]+["nested","naive_best"]
    print(f"{'arm':22s}{'ROC-AUC':>18}{'vs target-only':>18}{'p (paired)':>12}{'wins':>8}")
    print("-"*78)
    summ={}
    for a in arms:
        v=df[a]; d=v-df["target_only"]
        if a=="target_only":
            p=np.nan; wins=""
        else:
            p=stats.wilcoxon(v,df["target_only"]).pvalue if (d!=0).any() else 1.0
            wins=f"{int((d>0).sum())}/{len(d)}"
        print(f"{a:22s}{v.mean():>10.3f} +/-{v.std():>5.3f}"
              f"{('' if a=='target_only' else f'{d.mean():+.3f}'):>18}"
              f"{('' if a=='target_only' else f'{p:.4f}'):>12}{wins:>8}")
        summ[a]={"mean":float(v.mean()),"sd":float(v.std()),
                 "delta_vs_target":float(d.mean()),
                 "p":None if a=="target_only" else float(p)}

    opt=df["naive_best"]-df["nested"]
    print(f"\nselection optimism (naive_best - nested): {opt.mean():+.4f} "
          f"+/- {opt.std():.4f}")
    print("w* chosen per outer fold:",
          dict(pd.Series(df['w_star']).value_counts().sort_index()))
    summ["selection_optimism"]={"mean":float(opt.mean()),"sd":float(opt.std())}
    summ["w_star_counts"]={int(k):int(v) for k,v in
                           pd.Series(df['w_star']).value_counts().items()}
    json.dump(summ,open(os.path.join(RES,"nested_weight_summary.json"),"w"),indent=2)
    print("\nwrote results/nested_weight.csv, nested_weight_summary.json")

if __name__=="__main__":
    main()
