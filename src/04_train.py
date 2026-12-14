#!/usr/bin/env python3
"""Cross-species transfer for C. auris antifungal activity prediction.

Three arms, all evaluated on the SAME scaffold-disjoint C. auris test split:
  A  auris-only        : train on C. auris train scaffolds only
  B  zero-shot transfer: train on non-auris species only
  C  combined          : non-auris + auris train scaffolds (auris upweighted)

Leakage control: every Bemis-Murcko scaffold in the auris TEST fold is removed
from ALL training data in every arm, including the non-auris pool. Without this
the transfer arms are inflated by compounds measured in both species.

Repeated over N random scaffold splits; we report mean +/- sd and paired
per-split deltas, because a single split of ~60 test compounds is not
informative on its own.
"""
import json, os, warnings
import numpy as np, pandas as pd
import lightgbm as lgb
from collections import defaultdict
from sklearn.metrics import roc_auc_score, average_precision_score, matthews_corrcoef, balanced_accuracy_score
warnings.filterwarnings("ignore")

HERE=os.path.dirname(os.path.abspath(__file__))
PROC=os.path.join(HERE,"..","data","proc")
RES=os.path.join(HERE,"..","results"); os.makedirs(RES,exist_ok=True)
AURIS="Candidozyma auris"
N_REPEATS=int(os.environ.get("N_REPEATS","10"))
FRAC_TEST=0.3

PARAMS=dict(objective="binary",learning_rate=0.05,num_leaves=63,min_child_samples=20,
            subsample=0.8,subsample_freq=1,colsample_bytree=0.6,reg_lambda=1.0,
            n_estimators=1200,verbose=-1,n_jobs=-1)

def scaffold_split(scaffolds, frac_test, seed):
    """Random scaffold-disjoint split: whole scaffold groups go to one side."""
    groups=defaultdict(list)
    for i,s in enumerate(scaffolds): groups[s].append(i)
    keys=list(groups.keys())
    rng=np.random.default_rng(seed); rng.shuffle(keys)
    n_test_target=int(round(len(scaffolds)*frac_test))
    test=[]
    for k in keys:
        if len(test)>=n_test_target: break
        test.extend(groups[k])
    test=set(test)
    train=np.array([i for i in range(len(scaffolds)) if i not in test])
    return train, np.array(sorted(test))

def metrics(y,p,thr=0.5):
    yh=(p>=thr).astype(int); out={}
    out["n"]=int(len(y)); out["pos_rate"]=float(np.mean(y))
    out["roc_auc"]=float(roc_auc_score(y,p)) if len(set(y))>1 else float("nan")
    out["pr_auc"]=float(average_precision_score(y,p)) if len(set(y))>1 else float("nan")
    out["mcc"]=float(matthews_corrcoef(y,yh)) if len(set(yh))>1 else 0.0
    out["bal_acc"]=float(balanced_accuracy_score(y,yh))
    return out

def fit(X,y,Xv=None,yv=None,w=None,seed=0):
    p=dict(PARAMS); p["random_state"]=seed
    m=lgb.LGBMClassifier(**p)
    if Xv is not None and len(Xv)>50 and len(set(yv))>1:
        m.fit(X,y,sample_weight=w,eval_X=Xv,eval_y=yv,eval_metric="auc",
              callbacks=[lgb.early_stopping(80,verbose=False),lgb.log_evaluation(0)])
    else:
        m.set_params(n_estimators=400); m.fit(X,y,sample_weight=w)
    return m

def main():
    act=pd.read_parquet(os.path.join(PROC,"activity.parquet"))
    z=np.load(os.path.join(PROC,"features.npz"),allow_pickle=True)
    fps,desc,smiles,scaf=z["fps"],z["desc"],z["smiles"],z["scaffold"]
    X_all=np.hstack([fps.astype(np.float32),np.nan_to_num(desc,nan=0.0,posinf=0.0,neginf=0.0)])
    idx={s:i for i,s in enumerate(smiles)}
    act=act[act["std_smiles"].isin(idx)].copy()
    act["fi"]=act["std_smiles"].map(idx)
    act["scaffold"]=act["fi"].map(lambda i: scaf[i])

    au=act[act["target_organism"]==AURIS].drop_duplicates("std_smiles").reset_index(drop=True)
    ot=act[act["target_organism"]!=AURIS]
    ot_c=(ot.groupby("std_smiles")
            .agg(active=("active","max"),n_species=("target_organism","nunique"),
                 fi=("fi","first"),scaffold=("scaffold","first")).reset_index())
    print(f"C. auris compounds : {len(au):>6}   active {au['active'].mean():.1%}")
    print(f"non-auris compounds: {len(ot_c):>6}   active {ot_c['active'].mean():.1%}")
    print(f"non-auris species  : {sorted(ot['target_organism'].unique())}")
    print(f"repeats            : {N_REPEATS}  (scaffold-disjoint, test frac {FRAC_TEST})\n")

    per_split=[]
    for rep in range(N_REPEATS):
        tr_i,te_i=scaffold_split(au["scaffold"].tolist(),FRAC_TEST,seed=1000+rep)
        au_tr,au_te=au.iloc[tr_i],au.iloc[te_i]
        if len(set(au_te["active"]))<2 or len(au_te)<20: continue
        test_scaf=set(au_te["scaffold"])
        assert not (set(au_tr["scaffold"]) & test_scaf), "scaffold leak in auris split"

        pool=ot_c[~ot_c["scaffold"].isin(test_scaf)]          # leakage control
        Xte=X_all[au_te["fi"].values]; yte=au_te["active"].values
        Xa=X_all[au_tr["fi"].values]; ya=au_tr["active"].values
        Xb=X_all[pool["fi"].values];  yb=pool["active"].values

        rng=np.random.default_rng(rep); perm=rng.permutation(len(yb))
        nv=max(300,int(0.1*len(yb))); vi,ti=perm[:nv],perm[nv:]

        mA=fit(Xa,ya,seed=rep)
        mB=fit(Xb[ti],yb[ti],Xb[vi],yb[vi],seed=rep)
        Xc=np.vstack([Xb[ti],Xa]); yc=np.concatenate([yb[ti],ya])
        wc=np.concatenate([np.ones(len(ti)),np.full(len(ya),5.0)])
        mC=fit(Xc,yc,Xb[vi],yb[vi],w=wc,seed=rep)

        row={"rep":rep,"n_test":int(len(yte)),"pos_rate":float(yte.mean()),
             "n_pool":int(len(pool)),"dropped_scaf":int(len(ot_c)-len(pool))}
        for name,mdl in [("A",mA),("B",mB),("C",mC)]:
            mm=metrics(yte,mdl.predict_proba(Xte)[:,1])
            for k,v in mm.items():
                if k not in ("n","pos_rate"): row[f"{name}_{k}"]=v
        per_split.append(row)

    df=pd.DataFrame(per_split)
    df.to_csv(os.path.join(RES,"per_split.csv"),index=False)

    print("=== C. auris held-out scaffold test: mean +/- sd over "
          f"{len(df)} splits ===")
    hdr=f"{'arm':26s}{'ROC-AUC':>16}{'PR-AUC':>16}{'MCC':>16}{'BalAcc':>16}"
    print(hdr); print("-"*len(hdr))
    names={"A":"A auris-only","B":"B zero-shot transfer","C":"C combined"}
    summary={}
    for a in ["A","B","C"]:
        cells=[]
        summary[names[a]]={}
        for m in ["roc_auc","pr_auc","mcc","bal_acc"]:
            v=df[f"{a}_{m}"]
            cells.append(f"{v.mean():.3f} +/- {v.std():.3f}")
            summary[names[a]][m]={"mean":float(v.mean()),"sd":float(v.std())}
        print(f"{names[a]:26s}"+"".join(f"{c:>16}" for c in cells))
    print(f"\nmedian test-set size {int(df['n_test'].median())}, "
          f"median positives {df['pos_rate'].mean():.1%}")

    print("\n=== paired per-split deltas in ROC-AUC ===")
    for x,y in [("C","A"),("C","B"),("A","B")]:
        d=df[f"{x}_roc_auc"]-df[f"{y}_roc_auc"]
        wins=int((d>0).sum())
        print(f"  {x} - {y}: {d.mean():+.3f} +/- {d.std():.3f}   "
              f"({x} better in {wins}/{len(d)} splits)")
        summary[f"delta_{x}_{y}"]={"mean":float(d.mean()),"sd":float(d.std()),
                                   "wins":wins,"n":int(len(d))}
    json.dump(summary,open(os.path.join(RES,"transfer_summary.json"),"w"),indent=2)
    print("\nwrote results/per_split.csv, results/transfer_summary.json")

if __name__=="__main__":
    main()
