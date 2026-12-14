#!/usr/bin/env python3
"""M5 step 2 - does transfer benefit decay with phylogenetic distance?

Every donor is graded on a three-level distance scale rather than a binary:
    0  same clade            (e.g. E. faecium  <- E. faecalis)
    1  same kingdom, other clade (e.g. E. faecium <- E. coli)
    2  different kingdom     (e.g. E. faecium <- Plasmodium falciparum)
All pools are SIZE-MATCHED, so distance is the only thing that varies, and all
arms are scored on the SAME scaffold-disjoint target test fold with test-fold
scaffolds stripped from every pool.

If phylogeny drives transfer, benefit should decay monotonically with distance.
"""
import json, os, warnings
import numpy as np, pandas as pd, lightgbm as lgb
warnings.filterwarnings("ignore")
from collections import defaultdict
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

HERE=os.path.dirname(os.path.abspath(__file__)); M5=os.path.join(HERE,"..")
PROC=os.path.join(M5,"data"); RES=os.path.join(M5,"results"); os.makedirs(RES,exist_ok=True)
REPS=int(os.environ.get("M5_REPEATS","8"))
N_TARGET=int(os.environ.get("N_TARGET","300"))
N_POOL=int(os.environ.get("N_POOL","4000"))
W=400.0; FRAC=0.3
PER_CLADE=int(os.environ.get("PER_CLADE","2"))   # targets per eligible clade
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

def distance(t_cl,t_kd,d_cl,d_kd):
    if d_cl==t_cl: return 0
    if d_kd==t_kd: return 1
    return 2

def main():
    act=pd.read_parquet(os.path.join(PROC,"activity.parquet"))
    z=np.load(os.path.join(PROC,"features.npz"),allow_pickle=True)
    X=z["F"]; idx={s:i for i,s in enumerate(z["smiles"])}; scaf=z["scaffold"]
    act=act[act["std_smiles"].isin(idx)].copy()
    act["fi"]=act["std_smiles"].map(idx); act["scaffold"]=act["fi"].map(lambda i: scaf[i])
    info=act.drop_duplicates("target_organism").set_index("target_organism")[["clade","kingdom"]]
    sizes=act.groupby("target_organism").size()
    clade_n=info.reset_index().groupby("clade")["target_organism"].nunique()

    # a target must sit in a clade with >=3 members (so >=2 same-clade donors exist)
    elig=[o for o in info.index if clade_n[info.loc[o,"clade"]]>=3 and sizes[o]>=400]
    # cap targets per clade (largest first) to keep the fit count tractable while
    # still covering every eligible clade in every kingdom
    targets=[]
    for cl,grp in pd.Series(elig).groupby(lambda i: info.loc[elig[i],"clade"]):
        cand=sorted(grp.tolist(),key=lambda o:-sizes[o])[:PER_CLADE]
        targets+=cand
    donors=[o for o in info.index if sizes[o]>=N_POOL]
    print(f"targets ({len(targets)}): {targets}")
    print(f"donors  ({len(donors)})")

    rows=[]
    for tgt in targets:
        t_cl,t_kd=info.loc[tgt,"clade"],info.loc[tgt,"kingdom"]
        T=act[act["target_organism"]==tgt].drop_duplicates("std_smiles").reset_index(drop=True)
        print(f"\n[{tgt}] {t_kd}/{t_cl}  {len(T)} cpds",flush=True)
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
                if len(D)<N_POOL: continue
                D=D.sample(n=N_POOL,random_state=rep)
                Xb=X[D["fi"].values]; yb=D["active"].values
                Xc=np.vstack([Xb,Xa]); yc=np.concatenate([yb,ya])
                w=np.concatenate([np.ones(len(yb)),np.full(len(ya),W)])
                m=lgb.LGBMClassifier(**{**P,"random_state":rep}); m.fit(Xc,yc,sample_weight=w)
                r=roc_auc_score(yte,m.predict_proba(Xte)[:,1])
                rows.append(dict(target=tgt,target_clade=t_cl,target_kingdom=t_kd,
                                 donor=d,donor_clade=info.loc[d,"clade"],
                                 donor_kingdom=info.loc[d,"kingdom"],
                                 distance=distance(t_cl,t_kd,info.loc[d,"clade"],
                                                   info.loc[d,"kingdom"]),
                                 rep=rep,base=base,roc=r,delta=r-base))
            print(f"  rep {rep} (base {base:.3f})",flush=True)

    df=pd.DataFrame(rows); df.to_csv(os.path.join(RES,"transfer.csv"),index=False)
    NAMES={0:"same clade",1:"same kingdom",2:"cross-kingdom"}
    print("\n=== transfer benefit vs phylogenetic distance (size-matched pools) ===")
    print(f"{'distance':18s}{'Δ ROC-AUC':>20}{'n':>8}")
    print("-"*46)
    for d_,g in df.groupby("distance"):
        print(f"{NAMES[d_]:18s}{g['delta'].mean():>+12.4f} ± {g['delta'].std():.3f}{len(g):>8}")
    rho=spearmanr(df["distance"],df["delta"])
    print(f"\nSpearman(distance, benefit) = {rho.statistic:+.3f}  p = {rho.pvalue:.2e}")

    # within-target: mean benefit per distance, paired across (target, split)
    pv=df.groupby(["target","rep","distance"])["delta"].mean().unstack()
    pv=pv.dropna()
    print(f"\nwithin-target paired means (n={len(pv)} target-splits):")
    for d_ in sorted(pv.columns):
        print(f"   {NAMES[d_]:18s}{pv[d_].mean():>+9.4f}")
    if 0 in pv.columns and 2 in pv.columns:
        from scipy.stats import wilcoxon
        w=wilcoxon(pv[0],pv[2])
        print(f"   same-clade vs cross-kingdom: gap {pv[0].mean()-pv[2].mean():+.4f}, "
              f"p={w.pvalue:.2e}, same higher in {int((pv[0]>pv[2]).sum())}/{len(pv)}")
    per=(df.groupby(["target_kingdom","target","distance"])["delta"].mean().reset_index())
    per.to_csv(os.path.join(RES,"by_target.csv"),index=False)
    json.dump(dict(spearman=float(rho.statistic),p=float(rho.pvalue),
                   n_obs=int(len(df)),n_targets=int(df.target.nunique()),
                   n_pool=N_POOL,n_target=N_TARGET,
                   means={NAMES[k]:float(v) for k,v in df.groupby("distance")["delta"].mean().items()}),
              open(os.path.join(RES,"summary.json"),"w"),indent=2)
    print("\nwrote results/transfer.csv, by_target.csv, summary.json")

if __name__=="__main__":
    main()
