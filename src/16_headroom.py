#!/usr/bin/env python3
"""Baseline headroom, established through three independent levers.

The claim is that the apparent benefit of a cross-species donor pool is
governed by how weak the same-target baseline is, not by biological
relatedness. The obvious objection to the cutoff sweep in
14_endpoint_sensitivity.py is that raising the activity cutoff also changes
class balance (9.9% -> 69.5% positives), so the correlation could be a
prevalence effect.

Three levers weaken the baseline in three unrelated ways:

  lever 1  activity cutoff        labels change, prevalence changes
  lever 2  training-set size      labels FIXED, prevalence FIXED  <-- this file
  lever 3  estimator family       labels FIXED, data FIXED

If all three give the same negative slope and a similar zero-crossing, the
mechanism is headroom and not an artefact of any one of them.

This file runs lever 2: the C. auris training fold is subsampled to a fraction
of its compounds, stratified on the label so the positive rate is held, and
the identical pooled model is fitted on top.
"""
import os, json, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from collections import defaultdict
from scipy import stats
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

HERE=os.path.dirname(os.path.abspath(__file__))
PROC=os.path.join(HERE,"..","data","proc"); RES=os.path.join(HERE,"..","results")
AURIS="Candidozyma auris"; FRAC_TEST=0.3
REPS=int(os.environ.get("REPS","10"))
W=float(os.environ.get("W","400"))
FRACS=[float(x) for x in os.environ.get("FRACS","0.25,0.40,0.55,0.70,0.85,1.00").split(",")]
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

def strat_subsample(y,frac,rng):
    """Keep `frac` of each class, so the positive rate is unchanged."""
    keep=[]
    for c in (0,1):
        ix=np.where(y==c)[0]
        n=max(3,int(round(len(ix)*frac)))
        keep.append(rng.choice(ix,size=min(n,len(ix)),replace=False))
    return np.sort(np.concatenate(keep))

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
    print(f"auris {len(au)} | pool {len(pool_all)} | fracs {FRACS} | w={W:g}\n",flush=True)

    rows=[]
    for rep in range(REPS):
        tri,tei=scaffold_split(au["scaffold"].tolist(),FRAC_TEST,1000+rep)
        atr,ate=au.iloc[tri].reset_index(drop=True),au.iloc[tei]
        if len(set(ate["active"]))<2: continue
        tsc=set(ate["scaffold"])
        Xte=X[ate["fi"].values]; yte=ate["active"].values
        pool=pool_all[~pool_all["scaffold"].isin(tsc)]
        Xp=X[pool["fi"].values]; yp=pool["active"].values
        yfull=atr["active"].values
        rng=np.random.default_rng(700+rep)
        for f in FRACS:
            sel=np.arange(len(yfull)) if f>=1.0 else strat_subsample(yfull,f,rng)
            Xt=X[atr["fi"].values[sel]]; yt=yfull[sel]
            if len(set(yt))<2: continue
            m=lgb.LGBMClassifier(**{**P,"random_state":rep}); m.fit(Xt,yt)
            a=roc_auc_score(yte,m.predict_proba(Xte)[:,1])
            Xc=np.vstack([Xp,Xt]); yc=np.concatenate([yp,yt])
            sw=np.concatenate([np.ones(len(yp)),np.full(len(yt),W)])
            m=lgb.LGBMClassifier(**{**P,"random_state":rep}); m.fit(Xc,yc,sample_weight=sw)
            b=roc_auc_score(yte,m.predict_proba(Xte)[:,1])
            rows.append(dict(rep=rep,frac=f,n_train=len(yt),pos_rate=float(yt.mean()),
                             target_only=a,pooled=b,delta=b-a))
        print(f"  rep {rep} done",flush=True)

    df=pd.DataFrame(rows); df.to_csv(os.path.join(RES,"headroom_size.csv"),index=False)
    g=df.groupby("frac").agg(n_train=("n_train","mean"),pos=("pos_rate","mean"),
                             target_only=("target_only","mean"),
                             pooled=("pooled","mean"),delta=("delta","mean"),
                             wins=("delta",lambda s:int((s>0).sum())),
                             n=("delta","size")).reset_index()
    print("\n=== lever 2: training-set size (labels and positive rate held) ===")
    print(f"{'frac':>6}{'n_train':>9}{'pos%':>7}{'target-only':>13}{'pooled':>9}"
          f"{'delta':>9}{'wins':>8}")
    print("-"*61)
    for _,r in g.iterrows():
        print(f"{r['frac']:>6.2f}{r['n_train']:>9.0f}{r['pos']*100:>6.0f}%"
              f"{r['target_only']:>13.3f}{r['pooled']:>9.3f}{r['delta']:>+9.3f}"
              f"{int(r['wins'])}/{int(r['n'])}".rjust(0).rjust(0)+"")
    pr,pp=stats.pearsonr(g["target_only"],g["delta"])
    sr,sp=stats.spearmanr(g["target_only"],g["delta"])
    sl,ic=np.polyfit(g["target_only"],g["delta"],1)
    print(f"\n  Pearson r = {pr:+.3f} (p={pp:.4f})   Spearman rho = {sr:+.3f} (p={sp:.4f})")
    print(f"  slope = {sl:+.3f}   zero-crossing at baseline AUC {-ic/sl:.3f}")
    print(f"  positive rate range across levels: "
          f"{g['pos'].min():.3f}-{g['pos'].max():.3f}  (held by stratified subsampling)")

    # split-level regression with fold fixed effects: is it within-fold too?
    dd=df.copy()
    dd["base_c"]=dd["target_only"]-dd.groupby("rep")["target_only"].transform("mean")
    dd["del_c"]=dd["delta"]-dd.groupby("rep")["delta"].transform("mean")
    r2,p2=stats.pearsonr(dd["base_c"],dd["del_c"])
    sl2=np.polyfit(dd["base_c"],dd["del_c"],1)[0]
    print(f"\n  within-fold (fold-demeaned, n={len(dd)} observations): "
          f"r = {r2:+.3f}, p = {p2:.2e}, slope = {sl2:+.3f}")

    json.dump(dict(by_frac=g.to_dict("records"),pearson_r=float(pr),pearson_p=float(pp),
                   spearman_r=float(sr),slope=float(sl),zero_crossing=float(-ic/sl),
                   within_fold_r=float(r2),within_fold_p=float(p2),
                   within_fold_slope=float(sl2)),
              open(os.path.join(RES,"headroom_size.json"),"w"),indent=2)
    print("\nwrote results/headroom_size.csv, headroom_size.json")

if __name__=="__main__":
    main()
