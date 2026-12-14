#!/usr/bin/env python3
"""M2 step 3 - can selectivity be predicted from structure?

Two tasks, both on scaffold-disjoint splits:
  T1  antifungal activity     (best fungal MIC <= 10 uM)
  T2  SELECTIVITY             (SI >= 10, i.e. kills fungus well below the dose
                               that kills human cells) - restricted to actives,
                               which is the decision a chemist actually faces.
The contrast matters: if T2 is much harder than T1, structure-based triage can
find antifungals but not safe ones, which is precisely the gap the toxicity
pillar of an antifungal platform has to close.
"""
import json, os, sys, warnings
import numpy as np, pandas as pd, lightgbm as lgb
warnings.filterwarnings("ignore")
from collections import defaultdict
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics import roc_auc_score, average_precision_score
RDLogger.DisableLog("rdApp.*")

HERE=os.path.dirname(os.path.abspath(__file__)); M2=os.path.join(HERE,"..")
RES=os.path.join(M2,"results")
NBITS=2048; REPS=int(os.environ.get("M2_REPEATS","15")); FRAC=0.3
_gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=NBITS)
DESCS=["MolWt","MolLogP","TPSA","NumHDonors","NumHAcceptors","NumRotatableBonds",
       "RingCount","NumAromaticRings","FractionCSP3","HeavyAtomCount","qed"]
_d={n:getattr(Descriptors,n) for n in DESCS if hasattr(Descriptors,n)}
P=dict(objective="binary",learning_rate=0.05,num_leaves=48,min_child_samples=15,
       subsample=0.8,subsample_freq=1,colsample_bytree=0.6,reg_lambda=1.0,
       n_estimators=500,verbose=-1,n_jobs=-1)

def feats(smis):
    F=np.zeros((len(smis),NBITS+len(_d)),dtype=np.float32); ok=np.zeros(len(smis),bool); sc=[]
    for i,s in enumerate(smis):
        m=Chem.MolFromSmiles(s)
        if m is None: sc.append(""); continue
        try:
            F[i,:NBITS]=_gen.GetFingerprintAsNumPy(m)
            F[i,NBITS:]=[f(m) for f in _d.values()]
            ok[i]=True
            sc.append(Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m)) or "ACYCLIC")
        except Exception: sc.append("")
    return np.nan_to_num(F,nan=0.,posinf=0.,neginf=0.),ok,np.array(sc,dtype=object)

def split(sc,frac,seed):
    g=defaultdict(list)
    for i,s in enumerate(sc): g[s].append(i)
    k=list(g.keys()); np.random.default_rng(seed).shuffle(k)
    tgt=int(round(len(sc)*frac)); te=[]
    for kk in k:
        if len(te)>=tgt: break
        te.extend(g[kk])
    te=set(te)
    return np.array([i for i in range(len(sc)) if i not in te]),np.array(sorted(te))

def run(X,y,sc,name):
    out=[]
    for r in range(REPS):
        tr,te=split(list(sc),FRAC,1000+r)
        if len(set(y[te]))<2 or len(set(y[tr]))<2: continue
        m=lgb.LGBMClassifier(**{**P,"random_state":r}); m.fit(X[tr],y[tr])
        p=m.predict_proba(X[te])[:,1]
        out.append(dict(task=name,rep=r,n_train=len(tr),n_test=len(te),
                        pos_rate=float(y[te].mean()),
                        roc_auc=roc_auc_score(y[te],p),
                        pr_auc=average_precision_score(y[te],p)))
    return out

def main():
    m=pd.read_parquet(os.path.join(RES,"selectivity.parquet"))
    print(f"matched compounds: {len(m)}")
    X,ok,sc=feats(m["std_smiles"].tolist())
    m=m[ok].reset_index(drop=True); X=X[ok]; sc=sc[ok]
    print(f"featurized: {X.shape}  unique scaffolds {len(set(sc))}")

    rows=[]
    rows+=run(X,m["fungal_active"].values,sc,"T1 antifungal activity")
    act=m["fungal_active"].values==1
    if act.sum()>=60:
        rows+=run(X[act],m.loc[act,"selective"].values,sc[act],"T2 selectivity (SI>=10)")
    else:
        print(f"  too few actives ({act.sum()}) for the selectivity task")
    d=pd.DataFrame(rows); d.to_csv(os.path.join(RES,"model_perf.csv"),index=False)
    s=d.groupby("task").agg(roc=("roc_auc","mean"),roc_sd=("roc_auc","std"),
                            pr=("pr_auc","mean"),n=("roc_auc","size"),
                            pos=("pos_rate","mean"))
    print("\n=== scaffold-disjoint performance ===")
    print(f"{'task':26s}{'ROC-AUC':>18}{'PR-AUC':>9}{'pos':>7}{'splits':>8}")
    print("-"*68)
    for k,r in s.iterrows():
        print(f"{k:26s}{r['roc']:>10.3f} +/-{r['roc_sd']:>5.3f}{r['pr']:>9.3f}"
              f"{r['pos']:>7.0%}{int(r['n']):>8}")
    s.to_csv(os.path.join(RES,"model_summary.csv"))
    print("\nwrote results/model_perf.csv, results/model_summary.csv")

if __name__=="__main__":
    main()
