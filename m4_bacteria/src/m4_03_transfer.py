#!/usr/bin/env python3
"""M4 step 3 - does phylogenetic relatedness predict cross-organism transfer?

Module 1 found, in fungi, that once transfer pools are SIZE-MATCHED, the donor
species' phylogenetic distance to the target stops mattering. Fungi gave only
one clean contrast (yeasts vs one mould). Bacteria give three deep clades that
differ in the cell envelope most antibacterials must cross, so this is the real
test of that claim.

For each target organism:
  * subsample the target to N_TARGET compounds, mimicking the scarce-data regime
    that makes transfer worth doing at all
  * build a SIZE-MATCHED pool from each donor species in turn
  * score every arm on the SAME scaffold-disjoint target test fold, with all
    test-fold scaffolds removed from every pool
The question is whether same-clade donors beat different-clade donors.
"""
import json, os, warnings
import numpy as np, pandas as pd, lightgbm as lgb
warnings.filterwarnings("ignore")
from collections import defaultdict
from sklearn.metrics import roc_auc_score

HERE=os.path.dirname(os.path.abspath(__file__)); M4=os.path.join(HERE,"..")
PROC=os.path.join(M4,"data","proc"); RES=os.path.join(M4,"results"); os.makedirs(RES,exist_ok=True)
REPS=int(os.environ.get("M4_REPEATS","10"))
N_TARGET=int(os.environ.get("N_TARGET","300"))
N_POOL=int(os.environ.get("N_POOL","5000"))
W=400.0; FRAC=0.3
TARGETS=["Enterococcus faecium","Acinetobacter baumannii","Mycobacterium tuberculosis"]
P=dict(objective="binary",learning_rate=0.05,num_leaves=48,min_child_samples=15,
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
    return np.array([i for i in range(len(sc)) if i not in te]),np.array(sorted(te))

def main():
    act=pd.read_parquet(os.path.join(PROC,"activity.parquet"))
    z=np.load(os.path.join(PROC,"features.npz"),allow_pickle=True)
    X=z["F"]; idx={s:i for i,s in enumerate(z["smiles"])}; scaf=z["scaffold"]
    act=act[act["std_smiles"].isin(idx)].copy()
    act["fi"]=act["std_smiles"].map(idx); act["scaffold"]=act["fi"].map(lambda i: scaf[i])
    clade=act.drop_duplicates("target_organism").set_index("target_organism")["clade"].to_dict()
    print("organisms:",json.dumps(clade,indent=1))

    rows=[]
    for tgt in TARGETS:
        if tgt not in clade: print(f"  skip {tgt}: no data"); continue
        T=act[act["target_organism"]==tgt].drop_duplicates("std_smiles").reset_index(drop=True)
        donors=[o for o in clade if o!=tgt]
        print(f"\n[{tgt}]  ({clade[tgt]})  {len(T)} compounds, active {T['active'].mean():.0%}")
        for rep in range(REPS):
            rng=np.random.default_rng(500+rep)
            Ts=T.sample(n=min(N_TARGET,len(T)),random_state=rep).reset_index(drop=True)
            tri,tei=scaffold_split(Ts["scaffold"].tolist(),FRAC,1000+rep)
            tr,te=Ts.iloc[tri],Ts.iloc[tei]
            if len(set(te["active"]))<2 or len(set(tr["active"]))<2: continue
            tsc=set(te["scaffold"])
            Xte=X[te["fi"].values]; yte=te["active"].values
            Xa=X[tr["fi"].values];  ya=tr["active"].values
            m0=lgb.LGBMClassifier(**{**P,"random_state":rep}); m0.fit(Xa,ya)
            base=roc_auc_score(yte,m0.predict_proba(Xte)[:,1])
            rows.append(dict(target=tgt,target_clade=clade[tgt],pool="(none)",
                             pool_clade="-",same_clade=None,rep=rep,roc=base,delta=0.0))
            for d in donors:
                D=act[act["target_organism"]==d].drop_duplicates("std_smiles")
                D=D[~D["scaffold"].isin(tsc)]
                if len(D)<N_POOL: continue
                D=D.sample(n=N_POOL,random_state=rep)
                Xb=X[D["fi"].values]; yb=D["active"].values
                Xc=np.vstack([Xb,Xa]); yc=np.concatenate([yb,ya])
                w=np.concatenate([np.ones(len(yb)),np.full(len(ya),W)])
                m=lgb.LGBMClassifier(**{**P,"random_state":rep}); m.fit(Xc,yc,sample_weight=w)
                r=roc_auc_score(yte,m.predict_proba(Xte)[:,1])
                rows.append(dict(target=tgt,target_clade=clade[tgt],pool=d,
                                 pool_clade=clade[d],same_clade=(clade[d]==clade[tgt]),
                                 rep=rep,roc=r,delta=r-base))
            print(f"  rep {rep} done (base {base:.3f})",flush=True)

    df=pd.DataFrame(rows); df.to_csv(os.path.join(RES,"transfer.csv"),index=False)
    pooled=df[df["pool"]!="(none)"]
    print("\n=== does same-clade donor beat different-clade, at matched pool size? ===")
    for tgt,g in pooled.groupby("target"):
        same=g[g.same_clade==True]["delta"]; diff=g[g.same_clade==False]["delta"]
        print(f"\n{tgt}  ({g['target_clade'].iloc[0]})")
        print(f"   same-clade donors      delta {same.mean():+.3f} +/- {same.std():.3f}  (n={len(same)})")
        print(f"   different-clade donors delta {diff.mean():+.3f} +/- {diff.std():.3f}  (n={len(diff)})")
        print(f"   difference (same - different): {same.mean()-diff.mean():+.3f}")
    s=pooled.groupby(["target","pool","pool_clade","same_clade"])["delta"].agg(["mean","std","size"]).reset_index()
    s.to_csv(os.path.join(RES,"transfer_by_donor.csv"),index=False)
    allsame=pooled[pooled.same_clade==True]["delta"]; alldiff=pooled[pooled.same_clade==False]["delta"]
    from scipy.stats import mannwhitneyu
    try: pv=mannwhitneyu(allsame,alldiff).pvalue
    except Exception: pv=float("nan")
    print(f"\nPOOLED ACROSS TARGETS: same {allsame.mean():+.3f}  different {alldiff.mean():+.3f}  "
          f"gap {allsame.mean()-alldiff.mean():+.3f}  Mann-Whitney p={pv:.3f}")
    json.dump(dict(same_mean=float(allsame.mean()),diff_mean=float(alldiff.mean()),
                   gap=float(allsame.mean()-alldiff.mean()),p=float(pv),
                   n_same=int(len(allsame)),n_diff=int(len(alldiff)),
                   n_target=N_TARGET,n_pool=N_POOL),
              open(os.path.join(RES,"summary.json"),"w"),indent=2)
    print("\nwrote results/transfer.csv, transfer_by_donor.csv, summary.json")

if __name__=="__main__":
    main()
