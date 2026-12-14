#!/usr/bin/env python3
"""M5 step 4 - is the same-clade effect phylogeny, or shared screening libraries?

Same-clade donors share up to ~46% of their compounds with the target (the same
panels get screened against congeners in the same papers); cross-kingdom donors
share ~0%. Test folds were always stripped, so this is not test leakage - but it
means a same-clade pool re-supplies the target's own chemistry with correlated
labels, which would mimic a phylogenetic effect exactly.

This run repeats the comparison with COMPOUND-DISJOINT pools: every compound
that appears anywhere in the target's data is removed from every donor pool.
If the same-clade advantage is phylogenetic it should survive; if it is library
overlap it should collapse.
"""
import json, os, warnings
import numpy as np, pandas as pd, lightgbm as lgb
warnings.filterwarnings("ignore")
from collections import defaultdict
from sklearn.metrics import roc_auc_score
from scipy.stats import wilcoxon

HERE=os.path.dirname(os.path.abspath(__file__)); M5=os.path.join(HERE,"..")
PROC=os.path.join(M5,"data"); RES=os.path.join(M5,"results")
REPS=int(os.environ.get("REPS","6")); N_TARGET=300; N_POOL=2500; W=400.0; FRAC=0.3
P=dict(objective="binary",learning_rate=0.05,num_leaves=48,min_child_samples=15,
       subsample=0.8,subsample_freq=1,colsample_bytree=0.6,reg_lambda=1.0,
       n_estimators=350,verbose=-1,n_jobs=-1)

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

def main(include_sampling_cap=False):
    act=pd.read_parquet(os.path.join(PROC,"activity.parquet"))
    z=np.load(os.path.join(PROC,"features.npz"),allow_pickle=True)
    X=z["F"]; idx={s:i for i,s in enumerate(z["smiles"])}; scaf=z["scaffold"]
    act=act[act["std_smiles"].isin(idx)].copy()
    act["fi"]=act["std_smiles"].map(idx); act["scaffold"]=act["fi"].map(lambda i: scaf[i])
    info=act.drop_duplicates("target_organism").set_index("target_organism")[["clade","kingdom"]]
    sizes=act.groupby("target_organism").size()
    clade_n=info.reset_index().groupby("clade")["target_organism"].nunique()
    elig=[o for o in info.index if clade_n[info.loc[o,"clade"]]>=3 and sizes[o]>=400]
    targets=[]
    for cl,grp in pd.Series(elig).groupby(lambda i: info.loc[elig[i],"clade"]):
        targets+=sorted(grp.tolist(),key=lambda o:-sizes[o])[:2]
    donors=[o for o in info.index if sizes[o]>=N_POOL]
    print(f"targets {len(targets)}, donors {len(donors)}, mode=COMPOUND-DISJOINT pools")

    rows=[]
    for tgt in targets:
        t_cl,t_kd=info.loc[tgt,"clade"],info.loc[tgt,"kingdom"]
        T=act[act["target_organism"]==tgt].drop_duplicates("std_smiles").reset_index(drop=True)
        target_cpds=set(T["std_smiles"])          # ALL of the target's chemistry
        print(f"\n[{tgt}] {t_kd}/{t_cl}",flush=True)
        for rep in range(REPS):
            Ts=T.sample(n=min(N_TARGET,len(T)),random_state=rep).reset_index(drop=True)
            tri,tei=scaffold_split(Ts["scaffold"].tolist(),FRAC,1000+rep)
            tr,te=Ts.iloc[tri],Ts.iloc[tei]
            if len(set(te["active"]))<2 or len(set(tr["active"]))<2: continue
            tsc=set(te["scaffold"])
            Xte=X[te["fi"].values]; yte=te["active"].values
            Xa=X[tr["fi"].values];  ya=tr["active"].values
            m0=lgb.LGBMClassifier(**{**P,"random_state":rep}); m0.fit(Xa,ya)
            base=roc_auc_score(yte,m0.predict_proba(Xte)[:,1])
            for d in donors:
                if d==tgt: continue
                D=act[act["target_organism"]==d].drop_duplicates("std_smiles")
                D=D[~D["scaffold"].isin(tsc)]
                n_before=len(D)
                D=D[~D["std_smiles"].isin(target_cpds)]      # <-- the new control
                n_after=len(D)                               # measure BEFORE downsampling
                if len(D)<N_POOL: continue
                D=D.sample(n=N_POOL,random_state=rep)
                Xb=X[D["fi"].values]; yb=D["active"].values
                Xc=np.vstack([Xb,Xa]); yc=np.concatenate([yb,ya])
                w=np.concatenate([np.ones(len(yb)),np.full(len(ya),W)])
                m=lgb.LGBMClassifier(**{**P,"random_state":rep}); m.fit(Xc,yc,sample_weight=w)
                r=roc_auc_score(yte,m.predict_proba(Xte)[:,1])
                dist=0 if info.loc[d,"clade"]==t_cl else (1 if info.loc[d,"kingdom"]==t_kd else 2)
                rows.append(dict(target=tgt,donor=d,distance=dist,rep=rep,base=base,
                                 roc=r,delta=r-base,
                                 pct_removed=1-(N_POOL if include_sampling_cap else n_after)/max(1,n_before)))
            print(f"  rep {rep} (base {base:.3f})",flush=True)

    df=pd.DataFrame(rows); df.to_csv(os.path.join(RES,"compound_disjoint.csv"),index=False)
    NM={0:"same clade",1:"same kingdom",2:"cross-kingdom"}
    print("\n=== COMPOUND-DISJOINT pools: benefit vs distance ===")
    for d_,g in df.groupby("distance"):
        print(f"  {NM[d_]:16s}{g['delta'].mean():>+9.4f} ± {g['delta'].std():.3f}   n={len(g)}"
              f"   (pool trimmed by {g['pct_removed'].mean():.0%})")
    pv=df.groupby(["target","rep","distance"])["delta"].mean().unstack().dropna()
    if 0 in pv.columns and 2 in pv.columns:
        w=wilcoxon(pv[0],pv[2])
        print(f"\n  same-clade vs cross-kingdom: gap {pv[0].mean()-pv[2].mean():+.4f}, "
              f"p={w.pvalue:.4f}, same higher in {int((pv[0]>pv[2]).sum())}/{len(pv)}")
    json.dump({NM[k]:float(v) for k,v in df.groupby("distance")["delta"].mean().items()},
              open(os.path.join(RES,"compound_disjoint_summary.json"),"w"),indent=2)
    print("\nwrote results/compound_disjoint.csv")

if __name__=="__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--include-sampling-cap", action="store_true",
                     help="Count downsampling in the archived pool-removal percentage")
    main(include_sampling_cap=cli.parse_args().include_sampling_cap)
