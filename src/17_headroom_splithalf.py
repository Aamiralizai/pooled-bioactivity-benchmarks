#!/usr/bin/env python3
"""Headroom with an INDEPENDENT baseline estimate.

16_headroom.py and 14_endpoint_sensitivity.py both plot
    delta = AUC(pooled) - AUC(target-only)     against     AUC(target-only)
on the same test fold. The baseline therefore appears on both axes, so any
noise in it drives the correlation negative even if no relationship exists.
This is regression to the mean, and it is the exact trap this project already
fell into once in Module 6.

Fix: hold out the estimate. For every configuration the test fold is split in
half (stratified, repeated 200x). The baseline AUC is measured on half A; the
transfer delta is measured on half B. The two estimates then share no test
compounds, so their errors are independent and the slope is unbiased.

Both levers are re-run here with per-compound predictions saved, so the
split-half analysis, the naive analysis and a bootstrap all come from the same
fitted models.

  lever 1  activity cutoff     labels change, prevalence changes
  lever 2  training-set size   labels and prevalence held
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
REPS=int(os.environ.get("REPS","10")); W=float(os.environ.get("W","400"))
NHALF=int(os.environ.get("NHALF","200"))
FRACS=[0.25,0.40,0.55,0.70,0.85,1.00]
CUTS=[1.0,5.0,10.0,20.0,50.0]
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

def strat_sub(y,frac,rng):
    keep=[]
    for c in (0,1):
        ix=np.where(y==c)[0]; n=max(3,int(round(len(ix)*frac)))
        keep.append(rng.choice(ix,size=min(n,len(ix)),replace=False))
    return np.sort(np.concatenate(keep))

def fit_pair(Xt,yt,Xp,yp,Xte,seed):
    m=lgb.LGBMClassifier(**{**P,"random_state":seed}); m.fit(Xt,yt)
    pa=m.predict_proba(Xte)[:,1]
    Xc=np.vstack([Xp,Xt]); yc=np.concatenate([yp,yt])
    sw=np.concatenate([np.ones(len(yp)),np.full(len(yt),W)])
    m=lgb.LGBMClassifier(**{**P,"random_state":seed}); m.fit(Xc,yc,sample_weight=sw)
    return pa,m.predict_proba(Xte)[:,1]

def build_activity(rec,cut):
    def lab(v,r):
        if r in ("=","~"):  return 1.0 if v<=cut else 0.0
        if r == ">":  return 0.0 if v >= cut else np.nan
        # ">= c" admits a true value of exactly c, which is active,
        # so unlike "> c" it decides nothing at the cutoff itself
        if r == ">=": return 0.0 if v > cut else np.nan
        if r in ("<","<="): return 1.0 if v<=cut else np.nan
        return np.nan
    d=rec[rec["endpoint_class"]=="MIC-like"].copy()
    d["active"]=[lab(v,r) for v,r in zip(d["value_um"],d["relation"])]
    d=d.dropna(subset=["active"])
    a=(d.groupby(["std_smiles","target_organism"])
         .agg(frac_active=("active","mean")).reset_index())
    a=a[(a["frac_active"]<=0.3)|(a["frac_active"]>=0.7)]
    a["active"]=(a["frac_active"]>=0.7).astype(int)
    return a

def splithalf(y,pa,pb,n,seed):
    """Baseline on half A, delta on half B. Returns (base, delta) pairs."""
    rng=np.random.default_rng(seed); out=[]
    ix0,ix1=np.where(y==0)[0],np.where(y==1)[0]
    if len(ix0)<4 or len(ix1)<4: return out
    for _ in range(n):
        A=np.concatenate([rng.choice(ix0,len(ix0)//2,replace=False),
                          rng.choice(ix1,len(ix1)//2,replace=False)])
        B=np.setdiff1d(np.arange(len(y)),A)
        if len(set(y[A]))<2 or len(set(y[B]))<2: continue
        out.append((roc_auc_score(y[A],pa[A]),
                    roc_auc_score(y[B],pb[B])-roc_auc_score(y[B],pa[B])))
    return out

def analyse(preds,label,offset=None):
    """preds: list of dicts with y, pa, pb, group."""
    naive=[]; sh=[]
    if offset is None:
        offset = hash(label) % 9999
    for r in preds:
        y,pa,pb=r["y"],r["pa"],r["pb"]
        if len(set(y))<2: continue
        a=roc_auc_score(y,pa); b=roc_auc_score(y,pb)
        naive.append((r["group"],a,b-a))
        for base,dl in splithalf(y,pa,pb,NHALF,offset+r["rep"]):
            sh.append((r["group"],base,dl))
    nd=pd.DataFrame(naive,columns=["group","base","delta"])
    sd=pd.DataFrame(sh,columns=["group","base","delta"])
    print(f"\n{'='*74}\n{label}\n{'='*74}")
    g=nd.groupby("group").agg(base=("base","mean"),delta=("delta","mean"),
                              n=("delta","size")).reset_index()
    gs=sd.groupby("group").agg(base=("base","mean"),delta=("delta","mean")).reset_index()
    print(f"{'group':>8}{'base (same fold)':>19}{'Δ (same fold)':>16}"
          f"{'base (half A)':>16}{'Δ (half B)':>13}")
    print("-"*74)
    for (_,r),(_,s) in zip(g.iterrows(),gs.iterrows()):
        print(f"{r['group']:>8.2f}{r['base']:>19.3f}{r['delta']:>+16.3f}"
              f"{s['base']:>16.3f}{s['delta']:>+13.3f}")
    out={}
    for nm,tab in [("naive (shared fold)",g),("split-half (independent)",gs)]:
        pr,pp=stats.pearsonr(tab["base"],tab["delta"])
        sl,ic=np.polyfit(tab["base"],tab["delta"],1)
        zc=-ic/sl if sl!=0 else np.nan
        print(f"  {nm:26s} r = {pr:+.3f}  p = {pp:.4f}  slope = {sl:+.3f}  "
              f"zero at {zc:.3f}")
        out[nm]=dict(r=float(pr),p=float(pp),slope=float(sl),zero=float(zc))
    # observation-level split-half regression, group fixed effects removed
    if len(sd)>10:
        sd["bc"]=sd["base"]-sd.groupby("group")["base"].transform("mean")
        sd["dc"]=sd["delta"]-sd.groupby("group")["delta"].transform("mean")
        r2,p2=stats.pearsonr(sd["bc"],sd["dc"])
        print(f"  {'within-group, split-half':26s} r = {r2:+.3f}  p = {p2:.2e}  "
              f"(n = {len(sd)} half-splits)")
        out["within_group_splithalf"]=dict(r=float(r2),p=float(p2),n=int(len(sd)))
    return out

def main(archived_output=None):
    act=pd.read_parquet(os.path.join(PROC,"activity.parquet"))
    rec=pd.read_parquet(os.path.join(PROC,"records.parquet"))
    z=np.load(os.path.join(PROC,"features.npz"),allow_pickle=True)
    X=np.hstack([z["fps"].astype(np.float32),
                 np.nan_to_num(z["desc"],nan=0.,posinf=0.,neginf=0.)])
    idx={s:i for i,s in enumerate(z["smiles"])}; scaf=z["scaffold"]
    summ={}

    # ---------------- lever 2: training-set size -------------------------
    a=act[act["std_smiles"].isin(idx)].copy()
    a["fi"]=a["std_smiles"].map(idx); a["scaffold"]=a["fi"].map(lambda i: scaf[i])
    au=a[a["target_organism"]==AURIS].drop_duplicates("std_smiles").reset_index(drop=True)
    ot=a[a["target_organism"]!=AURIS]
    pool_all=(ot.groupby("std_smiles").agg(active=("active","max"),fi=("fi","first"),
              scaffold=("scaffold","first")).reset_index())
    preds=[]
    for rep in range(REPS):
        tri,tei=scaffold_split(au["scaffold"].tolist(),FRAC_TEST,1000+rep)
        atr,ate=au.iloc[tri].reset_index(drop=True),au.iloc[tei]
        if len(set(ate["active"]))<2: continue
        tsc=set(ate["scaffold"]); pool=pool_all[~pool_all["scaffold"].isin(tsc)]
        Xte=X[ate["fi"].values]; yte=ate["active"].values
        Xp=X[pool["fi"].values]; yp=pool["active"].values
        yf=atr["active"].values; rng=np.random.default_rng(700+rep)
        for f in FRACS:
            sel=np.arange(len(yf)) if f>=1.0 else strat_sub(yf,f,rng)
            if len(set(yf[sel]))<2: continue
            pa,pb=fit_pair(X[atr["fi"].values[sel]],yf[sel],Xp,yp,Xte,rep)
            preds.append(dict(group=f,rep=rep,y=yte,pa=pa,pb=pb))
        print(f"  lever2 rep {rep} done",flush=True)
    summ["lever2_training_size"]=analyse(preds,
        "LEVER 2 - training-set size (labels and prevalence held)",
        802 if archived_output else None)

    # ---------------- lever 1: activity cutoff ---------------------------
    preds=[]
    for cut in CUTS:
        ac=build_activity(rec,cut)
        ac=ac[ac["std_smiles"].isin(idx)].copy()
        ac["fi"]=ac["std_smiles"].map(idx); ac["scaffold"]=ac["fi"].map(lambda i: scaf[i])
        auc_=ac[ac["target_organism"]==AURIS].drop_duplicates("std_smiles").reset_index(drop=True)
        otc=ac[ac["target_organism"]!=AURIS]
        pc=(otc.groupby("std_smiles").agg(active=("active","max"),fi=("fi","first"),
            scaffold=("scaffold","first")).reset_index())
        for rep in range(REPS):
            tri,tei=scaffold_split(auc_["scaffold"].tolist(),FRAC_TEST,1000+rep)
            atr,ate=auc_.iloc[tri],auc_.iloc[tei]
            if len(set(ate["active"]))<2 or len(ate)<15: continue
            tsc=set(ate["scaffold"]); pool=pc[~pc["scaffold"].isin(tsc)]
            pa,pb=fit_pair(X[atr["fi"].values],atr["active"].values,
                           X[pool["fi"].values],pool["active"].values,
                           X[ate["fi"].values],rep)
            preds.append(dict(group=cut,rep=rep,y=ate["active"].values,pa=pa,pb=pb))
        print(f"  lever1 cutoff {cut:g} done",flush=True)
    summ["lever1_cutoff"]=analyse(preds,
        "LEVER 1 - activity cutoff (labels and prevalence change)",
        445 if archived_output else None)

    target = archived_output or os.path.join(RES,"headroom_splithalf.json")
    with open(target,"x" if archived_output else "w") as dest:
        json.dump(summ,dest,indent=2)
    print(f"\nwrote {target}")

if __name__=="__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archived-offsets", metavar="NEW_JSON",
                     help="Use the two RNG offsets recovered from the archived log and save a separate result.")
    main(archived_output=cli.parse_args().archived_offsets)
