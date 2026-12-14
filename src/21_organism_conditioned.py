#!/usr/bin/env python3
"""Module 13 - is there organism-specific information the max-pool destroys?

Every experiment up to here collapses the donor data with

    y_pool(compound) = max over organisms of y(compound, organism)

so a compound inactive against two species and active against a third enters
the pool as active. That learns

    P(exists organism : active | compound)          -- a chemical prior

not

    P(active | compound, organism)                  -- cross-species transfer

which is the quantity the phrase "cross-species transfer learning" denotes.
The two are different learning problems and the distinction was not made.

This tests it directly. All arms are scored on the SAME scaffold-disjoint
C. auris test compounds, predicted with the C. auris organism code where the
arm has one:

  1 target_only    C. auris compounds only                       (no donor data)
  2 maxpool        one row per compound, active = max            (what was used)
  3 pairs_blind    one row per (compound, organism) pair,
                   organism identity WITHHELD                    (control)
  4 pairs_onehot   one row per pair + organism one-hot           (conditioned)
  5 pairs_onehot_w as 4, C. auris rows upweighted to target share rho

Arm 4 minus arm 3 isolates the value of knowing which organism a measurement
came from. Arm 4 minus arm 2 says whether conditioning beats collapsing.
If 4 is no better than 2 and 3, there is no organism-specific signal to
transfer here, and "chemical prior" is the only defensible description.
"""
import os, json, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from collections import defaultdict
from scipy import stats
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

HERE=os.path.dirname(os.path.abspath(__file__))
PROC=os.path.join(HERE,"..","data","proc"); RES=os.path.join(HERE,"..","results")
AURIS="Candidozyma auris"; FRAC=0.3
REPS=int(os.environ.get("REPS","10"))
RHO=float(os.environ.get("RHO","0.5"))
P=dict(objective="binary",learning_rate=0.05,num_leaves=63,min_child_samples=20,
       subsample=.8,subsample_freq=1,colsample_bytree=.6,reg_lambda=1.,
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

def fit(Xtr,ytr,Xte,seed,w=None):
    m=lgb.LGBMClassifier(**{**P,"random_state":seed}); m.fit(Xtr,ytr,sample_weight=w)
    return m.predict_proba(Xte)[:,1]

def main():
    act=pd.read_parquet(os.path.join(PROC,"activity.parquet"))
    z=np.load(os.path.join(PROC,"features.npz"),allow_pickle=True)
    Xc=np.hstack([z["fps"].astype(np.float32),
                  np.nan_to_num(z["desc"],nan=0.,posinf=0.,neginf=0.)])
    idx={s:i for i,s in enumerate(z["smiles"])}; scaf=z["scaffold"]
    act=act[act["std_smiles"].isin(idx)].copy()
    act["fi"]=act["std_smiles"].map(idx); act["scaffold"]=act["fi"].map(lambda i: scaf[i])
    orgs=sorted(act["target_organism"].unique()); oi={o:i for i,o in enumerate(orgs)}
    act["oi"]=act["target_organism"].map(oi)
    NO=len(orgs); NF=Xc.shape[1]
    print(f"{len(act)} compound-organism pairs over {act.std_smiles.nunique()} "
          f"compounds and {NO} organisms")
    for o in orgs:
        q=act[act.target_organism==o]
        print(f"   {o:26s} {len(q):>6} pairs  {q.active.mean():.1%} active")
    au=act[act.target_organism==AURIS].drop_duplicates("std_smiles").reset_index(drop=True)
    ot=act[act.target_organism!=AURIS]
    maxpool=(ot.groupby("std_smiles").agg(active=("active","max"),fi=("fi","first"),
             scaffold=("scaffold","first")).reset_index())
    print(f"\nmax-pooled donor rows {len(maxpool)} ({maxpool.active.mean():.1%} active) "
          f"vs {len(ot)} pairs ({ot.active.mean():.1%} active)")
    # how much does max-pooling actually change?  compounds active in some but not all
    mm=ot.groupby("std_smiles")["active"].agg(["min","max","size"])
    disc=mm[(mm["min"]==0)&(mm["max"]==1)]
    print(f"donor compounds measured in >1 organism with DISCORDANT labels: "
          f"{len(disc)} of {int((mm['size']>1).sum())} multi-organism compounds "
          f"({len(disc)/max((mm['size']>1).sum(),1):.1%}) — "
          f"{len(disc)/len(mm):.1%} of all donor compounds\n",flush=True)

    def onehot(o_idx,n):
        M=np.zeros((n,NO),dtype=np.float32); M[np.arange(n),o_idx]=1.0; return M

    rows=[]
    for rep in range(REPS):
        tri,tei=scaffold_split(au["scaffold"].tolist(),FRAC,1000+rep)
        atr,ate=au.iloc[tri],au.iloc[tei]
        if len(set(ate["active"]))<2: continue
        tsc=set(ate["scaffold"])
        yte=ate["active"].values; n_te=len(yte)
        Xte_c=Xc[ate["fi"].values]
        Xte_oh=np.hstack([Xte_c,onehot(np.full(n_te,oi[AURIS]),n_te)])
        r={"rep":rep,"n_test":int(n_te)}

        # 1 target only
        Xt=Xc[atr["fi"].values]; yt=atr["active"].values
        r["target_only"]=roc_auc_score(yte,fit(Xt,yt,Xte_c,rep))
        # 2 max-pooled prior  (+ auris train rows, weighted to share RHO)
        mp=maxpool[~maxpool["scaffold"].isin(tsc)]
        Xp=Xc[mp["fi"].values]; yp=mp["active"].values
        XA=np.vstack([Xp,Xt]); yA=np.concatenate([yp,yt])
        w=(RHO/(1-RHO))*(len(yp)/max(len(yt),1))
        swA=np.concatenate([np.ones(len(yp)),np.full(len(yt),w)])
        r["maxpool"]=roc_auc_score(yte,fit(XA,yA,Xte_c,rep,w=swA))
        # 3/4 pair-level, organism blind and organism one-hot
        pr=act[~act["scaffold"].isin(tsc)]
        pr=pr[~((pr.target_organism==AURIS)&(pr.std_smiles.isin(ate.std_smiles)))]
        Xpr_c=Xc[pr["fi"].values]; ypr=pr["active"].values
        r["pairs_blind"]=roc_auc_score(yte,fit(Xpr_c,ypr,Xte_c,rep))
        Xpr_oh=np.hstack([Xpr_c,onehot(pr["oi"].values,len(pr))])
        r["pairs_onehot"]=roc_auc_score(yte,fit(Xpr_oh,ypr,Xte_oh,rep))
        # 5 conditioned + auris rows upweighted to share RHO
        is_au=(pr.target_organism==AURIS).values
        n_au=int(is_au.sum()); n_ot=len(pr)-n_au
        w2=(RHO/(1-RHO))*(n_ot/max(n_au,1))
        sw2=np.where(is_au,w2,1.0)
        r["pairs_onehot_w"]=roc_auc_score(yte,fit(Xpr_oh,ypr,Xte_oh,rep,w=sw2))
        rows.append(r)
        print(f"  rep {rep}: "+"  ".join(f"{k}={r[k]:.3f}" for k in
              ["target_only","maxpool","pairs_blind","pairs_onehot","pairs_onehot_w"]),
              flush=True)

    df=pd.DataFrame(rows); df.to_csv(os.path.join(RES,"organism_conditioned.csv"),index=False)
    arms=["target_only","maxpool","pairs_blind","pairs_onehot","pairs_onehot_w"]
    lbl={"target_only":"1 target only (no donor data)",
         "maxpool":f"2 max-pooled prior (rho={RHO:g})",
         "pairs_blind":"3 pairs, organism withheld",
         "pairs_onehot":"4 pairs + organism one-hot",
         "pairs_onehot_w":f"5 pairs + one-hot, auris rho={RHO:g}"}
    print(f"\n=== C. auris held-out scaffolds, {len(df)} splits ===")
    print(f"{'arm':38s}{'ROC-AUC':>18}")
    print("-"*56)
    for a in sorted(arms,key=lambda a:-df[a].mean()):
        print(f"{lbl[a]:38s}{df[a].mean():>10.3f} +/-{df[a].std():>5.3f}")
    print("\n=== the contrasts that matter ===")
    out={"means":{a:float(df[a].mean()) for a in arms}}
    for x,y,q in [("pairs_onehot","pairs_blind","value of knowing the organism"),
                  ("pairs_onehot","maxpool","conditioning vs collapsing"),
                  ("pairs_onehot_w","maxpool","conditioning+weighting vs collapsing"),
                  ("pairs_onehot","target_only","conditioned transfer vs no donor data"),
                  ("maxpool","target_only","chemical prior vs no donor data")]:
        d=df[x]-df[y]; p=stats.wilcoxon(df[x],df[y]).pvalue
        print(f"  {q:44s} {d.mean():+.3f}  p={p:.4f}  {int((d>0).sum())}/{len(d)}")
        out[f"{x}_minus_{y}"]=dict(delta=float(d.mean()),p=float(p),
                                   wins=int((d>0).sum()),n=int(len(d)),question=q)
    json.dump(out,open(os.path.join(RES,"organism_conditioned.json"),"w"),indent=2)
    print("\nwrote results/organism_conditioned.{csv,json}")

if __name__=="__main__":
    main()
