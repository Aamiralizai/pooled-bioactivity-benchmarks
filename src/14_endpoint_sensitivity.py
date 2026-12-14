#!/usr/bin/env python3
"""Does the transfer result depend on the endpoint definition or the cutoff?

The primary analysis pooled MIC, MIC50/80/90, MIC=>50, MFC, MBC, IC50 and EC50
into one 'active' label. Those are not the same measurement: an MFC is a cidal
endpoint, an IC50 against a fungal culture is a growth endpoint, and the 10 uM
activity cutoff was chosen by convention rather than derived.

This runs the same four arms under
  (a) three endpoint definitions, cutoff fixed at 10 uM
  (b) five activity cutoffs, endpoint fixed at MIC-like
so the reader can see whether the transfer effect is a property of the data or
of the labelling choices.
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
REPS=int(os.environ.get("REPS","8"))
W_HI=float(os.environ.get("W_HI","400"))
P=dict(objective="binary",learning_rate=0.05,num_leaves=63,min_child_samples=20,
       subsample=0.8,subsample_freq=1,colsample_bytree=0.6,reg_lambda=1.0,
       n_estimators=400,verbose=-1,n_jobs=-1)

ENDPOINTS={"MIC-like only":["MIC-like"],
           "MIC-like + cidal":["MIC-like","cidal"],
           "all (as published)":["MIC-like","cidal","growth-inhibition"]}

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

def build_activity(rec, classes, cut_um):
    """Re-label and re-aggregate at a given endpoint set and activity cutoff."""
    d=rec[rec["endpoint_class"].isin(classes)].copy()
    def lab(v,r):
        if r in ("=","~"):   return 1.0 if v<=cut_um else 0.0
        if r == ">":  return 0.0 if v >= cut_um else np.nan
        # ">= c" admits a true value of exactly c, which is active,
        # so unlike "> c" it decides nothing at the cutoff itself
        if r == ">=": return 0.0 if v > cut_um else np.nan
        if r in ("<","<="):  return 1.0 if v<=cut_um else np.nan
        return np.nan
    d["active"]=[lab(v,r) for v,r in zip(d["value_um"],d["relation"])]
    d=d.dropna(subset=["active"])
    agg=(d.groupby(["std_smiles","target_organism"])
           .agg(frac_active=("active","mean"),n_meas=("active","size")).reset_index())
    agg=agg[(agg["frac_active"]<=0.3)|(agg["frac_active"]>=0.7)]
    agg["active"]=(agg["frac_active"]>=0.7).astype(int)
    return agg

def run_config(act, X, idx, scaf, tag):
    act=act[act["std_smiles"].isin(idx)].copy()
    act["fi"]=act["std_smiles"].map(idx); act["scaffold"]=act["fi"].map(lambda i: scaf[i])
    au=act[act["target_organism"]==AURIS].drop_duplicates("std_smiles").reset_index(drop=True)
    ot=act[act["target_organism"]!=AURIS]
    if len(au)<50 or au["active"].nunique()<2: 
        print(f"  [{tag}] skipped: only {len(au)} auris compounds"); return []
    pool_all=(ot.groupby("std_smiles").agg(active=("active","max"),fi=("fi","first"),
              scaffold=("scaffold","first")).reset_index())
    rows=[]
    for rep in range(REPS):
        tri,tei=scaffold_split(au["scaffold"].tolist(),FRAC_TEST,1000+rep)
        atr,ate=au.iloc[tri],au.iloc[tei]
        if len(set(ate["active"]))<2 or len(ate)<15: continue
        tsc=set(ate["scaffold"])
        Xte=X[ate["fi"].values]; yte=ate["active"].values
        Xt=X[atr["fi"].values]; yt=atr["active"].values
        pool=pool_all[~pool_all["scaffold"].isin(tsc)]
        Xp=X[pool["fi"].values]; yp=pool["active"].values
        r=dict(config=tag,rep=rep,n_auris=len(au),n_test=len(yte),
               pos_rate_auris=float(au["active"].mean()),n_pool=len(pool))
        m=lgb.LGBMClassifier(**{**P,"random_state":rep}); m.fit(Xt,yt)
        r["target_only"]=roc_auc_score(yte,m.predict_proba(Xte)[:,1])
        m=lgb.LGBMClassifier(**{**P,"random_state":rep}); m.fit(Xp,yp)
        r["zero_shot"]=roc_auc_score(yte,m.predict_proba(Xte)[:,1])
        Xc=np.vstack([Xp,Xt]); yc=np.concatenate([yp,yt])
        sw=np.concatenate([np.ones(len(yp)),np.full(len(yt),W_HI)])
        m=lgb.LGBMClassifier(**{**P,"random_state":rep}); m.fit(Xc,yc,sample_weight=sw)
        r[f"pooled_w{int(W_HI)}"]=roc_auc_score(yte,m.predict_proba(Xte)[:,1])
        rows.append(r)
    if rows:
        d=pd.DataFrame(rows); dd=d[f"pooled_w{int(W_HI)}"]-d["target_only"]
        print(f"  [{tag}] n_auris={len(au)} pos={au['active'].mean():.1%} "
              f"target={d['target_only'].mean():.3f} "
              f"pooled={d[f'pooled_w{int(W_HI)}'].mean():.3f} "
              f"delta={dd.mean():+.3f} ({int((dd>0).sum())}/{len(dd)})",flush=True)
    return rows

def main():
    rec=pd.read_parquet(os.path.join(PROC,"records.parquet"))
    z=np.load(os.path.join(PROC,"features.npz"),allow_pickle=True)
    X=np.hstack([z["fps"].astype(np.float32),
                 np.nan_to_num(z["desc"],nan=0.,posinf=0.,neginf=0.)])
    idx={s:i for i,s in enumerate(z["smiles"])}; scaf=z["scaffold"]
    print(f"records {len(rec)} | features {X.shape} | {REPS} splits | w_hi={W_HI:g}\n")

    allrows=[]
    print("=== (a) endpoint definition, cutoff 10 uM ===")
    for name,cls in ENDPOINTS.items():
        allrows+=run_config(build_activity(rec,cls,10.0),X,idx,scaf,f"endpoint: {name}")
    print("\n=== (b) activity cutoff, endpoint MIC-like ===")
    for cut in [1.0,5.0,10.0,20.0,50.0]:
        allrows+=run_config(build_activity(rec,["MIC-like"],cut),X,idx,scaf,
                            f"cutoff: {cut:g} uM")

    df=pd.DataFrame(allrows); df.to_csv(os.path.join(RES,"endpoint_sensitivity.csv"),index=False)
    wcol=f"pooled_w{int(W_HI)}"
    print(f"\n{'='*94}")
    print(f"{'configuration':26s}{'n_auris':>8}{'pos%':>7}{'target-only':>14}"
          f"{'pooled':>14}{'delta':>10}{'p':>9}{'wins':>7}")
    print("-"*94)
    summ={}
    for tag,g in df.groupby("config",sort=False):
        d=g[wcol]-g["target_only"]
        p=stats.wilcoxon(g[wcol],g["target_only"]).pvalue if (d!=0).any() else 1.0
        print(f"{tag:26s}{int(g['n_auris'].iloc[0]):>8}"
              f"{g['pos_rate_auris'].iloc[0]*100:>6.0f}%"
              f"{g['target_only'].mean():>9.3f}+/-{g['target_only'].std():<4.2f}"
              f"{g[wcol].mean():>9.3f}+/-{g[wcol].std():<4.2f}"
              f"{d.mean():>+10.3f}{p:>9.4f}{f'{int((d>0).sum())}/{len(d)}':>7}")
        summ[tag]=dict(n_auris=int(g["n_auris"].iloc[0]),
                       pos_rate=float(g["pos_rate_auris"].iloc[0]),
                       target_only=float(g["target_only"].mean()),
                       pooled=float(g[wcol].mean()),delta=float(d.mean()),
                       p=float(p),wins=int((d>0).sum()),n=int(len(d)),
                       zero_shot=float(g["zero_shot"].mean()))
    json.dump(summ,open(os.path.join(RES,"endpoint_sensitivity.json"),"w"),indent=2)
    print("\nwrote results/endpoint_sensitivity.csv, endpoint_sensitivity.json")

if __name__=="__main__":
    main()
