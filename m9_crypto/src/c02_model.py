#!/usr/bin/env python3
"""An honest predictive model for Cryptococcus neoformans whole-cell activity.

Everything this project learned, applied once:

  - MIC-like endpoint only, censoring flagged        (Module 2)
  - model family AND hyperparameters selected inside the training folds,
    never on the test fold                            (Module 13)
  - evaluated under BOTH protocols: scaffold-disjoint, which is what the
    field reports, and document-disjoint, which is what a new chemical
    series actually looks like                        (Module 14)
  - a pooled cross-organism arm, included because it is the obvious thing to
    try and Module 14b says it is worth nothing at scale -- reported either way

The headline number is the document-disjoint one. The scaffold-disjoint
number is reported beside it to quantify how much the standard protocol
would have overstated this model.
"""
import os, json, time, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from collections import defaultdict
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")

HERE=os.path.dirname(os.path.abspath(__file__))
M9=os.path.join(HERE,".."); ROOT=os.path.join(M9,"..")
RES=os.path.join(M9,"results"); os.makedirs(RES,exist_ok=True)
M5=os.path.join(ROOT,"m5_crosskingdom","data")
M7=os.path.join(ROOT,"m7_external")
OUTER=int(os.environ.get("OUTER","10")); INNER=int(os.environ.get("INNER","2"))
FRAC=0.30; NPOOL=int(os.environ.get("NPOOL","8000")); RHO=0.8
ORG="Cryptococcus neoformans"

def GRID():
    g=[]
    for C in (0.01,0.05,0.5):        g.append(("Logistic",{"C":C}))
    for nl in (31,63):               g.append(("LightGBM",{"num_leaves":nl,"learning_rate":0.05}))
    g.append(("LightGBM",{"num_leaves":15,"learning_rate":0.02,"reg_lambda":10.}))
    for md in (4,6):                 g.append(("XGBoost",{"max_depth":md,"learning_rate":0.05}))
    g.append(("XGBoost",{"max_depth":3,"learning_rate":0.02,"reg_lambda":10.}))
    for msl in (1,4):                g.append(("ExtraTrees",{"min_samples_leaf":msl}))
    g.append(("RandomForest",{"min_samples_leaf":2}))
    g.append(("MLP",{"hidden_layer_sizes":(256,64),"alpha":1e-4}))
    g.append(("MLP",{"hidden_layer_sizes":(512,),"alpha":1e-3}))
    return g

def build(fam,hp,seed):
    if fam=="Logistic":     return LogisticRegression(max_iter=3000,random_state=seed,**hp)
    if fam=="LightGBM":     return lgb.LGBMClassifier(objective="binary",n_estimators=400,
        min_child_samples=20,subsample=.8,subsample_freq=1,colsample_bytree=.6,
        verbose=-1,n_jobs=-1,random_state=seed,**hp)
    if fam=="XGBoost":      return XGBClassifier(n_estimators=400,subsample=.8,
        colsample_bytree=.6,eval_metric="logloss",n_jobs=-1,random_state=seed,**hp)
    if fam=="ExtraTrees":   return ExtraTreesClassifier(n_estimators=250,n_jobs=-1,
        random_state=seed,**hp)
    if fam=="RandomForest": return RandomForestClassifier(n_estimators=250,n_jobs=-1,
        random_state=seed,**hp)
    if fam=="MLP":          return MLPClassifier(max_iter=400,early_stopping=True,
        random_state=seed,**hp)
SCALE={"Logistic","MLP"}; NO_W={"MLP"}

def std32(A,B):
    mu=A.mean(0,dtype=np.float32); sd=A.std(0,dtype=np.float32); sd[sd<1e-8]=1.
    return ((A-mu)/sd).astype(np.float32),((B-mu)/sd).astype(np.float32)

def fit_score(fam,hp,Xt,yt,Xe,ye,seed,Xp=None,yp=None,rho=None):
    if Xp is None: A,B,y=Xt,Xe,yt; sw=None
    else:
        A=np.vstack([Xp,Xt]); y=np.concatenate([yp,yt]); B=Xe
        w=(rho/(1-rho))*(len(yp)/max(len(yt),1))
        sw=np.concatenate([np.ones(len(yp)),np.full(len(yt),w)])
    if fam in SCALE: A,B=std32(A,B)
    m=build(fam,hp,seed)
    if sw is None: m.fit(A,y)
    elif fam in NO_W:
        rng=np.random.default_rng(seed); p=sw/sw.sum()
        i=rng.choice(len(y),len(y),replace=True,p=p); m.fit(A[i],y[i])
    else: m.fit(A,y,sample_weight=sw)
    if fam in ("ExtraTrees","RandomForest") and os.getenv("SERIAL_FOREST_PREDICTION") == "1":
        m.set_params(n_jobs=1)
    pr=m.predict_proba(B)[:,1]
    return roc_auc_score(ye,pr),average_precision_score(ye,pr),pr

def split_scaffold(sc,frac,seed):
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
    t0=time.time()
    g=pd.read_parquet(os.path.join(M9,"data","cn_mic.parquet"))
    g["docs"]=g.documents.map(lambda s:set(s.split("|")))
    z=np.load(os.path.join(M5,"features.npz"),allow_pickle=True)
    X=z["F"].astype(np.float32); idx={s:i for i,s in enumerate(z["smiles"])}
    scaf={s:c for s,c in zip(z["smiles"],z["scaffold"])}
    g=g[g.std_smiles.isin(idx)].reset_index(drop=True)
    g["fi"]=g.std_smiles.map(idx); g["scaffold"]=g.std_smiles.map(scaf)
    docs_all=sorted({d for D in g.docs for d in D})
    print(f"CN-MIC: {len(g)} compounds, {len(docs_all)} documents, "
          f"{g.active.mean():.1%} active")
    # cross-organism donor pool
    act=pd.read_parquet(os.path.join(M5,"activity.parquet"))
    act=act[(act.target_organism!=ORG)&(act.std_smiles.isin(idx))]
    pool_all=(act.groupby("std_smiles").agg(active=("active","max")).reset_index())
    pool_all["fi"]=pool_all.std_smiles.map(idx)
    pool_all["scaffold"]=pool_all.std_smiles.map(scaf)
    # Document memberships for the donor pool. Without them the pool can only
    # be stripped of test scaffolds, and a donor compound measured in a
    # held-out publication re-enters training through the pool, which is the
    # leak the document protocol exists to prevent.
    pool_docs=json.load(open(os.path.join(M7,"results","smi_docs.json")))
    pool_all["docs"]=pool_all.std_smiles.map(lambda s: set(pool_docs.get(s,())))
    # a donor compound with no document IDs cannot be checked against the
    # held-out set, so it is dropped rather than assumed clean
    _nodoc=int((~pool_all.docs.map(bool)).sum())
    pool_all=pool_all[pool_all.docs.map(bool)].reset_index(drop=True)
    print(f"  donor pool: {len(pool_all):,} compounds carry document IDs; "
          f"{_nodoc} without them were dropped",flush=True)
    grid=GRID()
    print(f"pool {len(pool_all)} | {len(grid)} configs | {OUTER} outer x {INNER} inner "
          f"x 2 protocols\n",flush=True)

    rows=[]; preds=[]
    for mode in ("scaffold","document"):
        for rep in range(OUTER):
            if mode=="scaffold":
                tri,tei=split_scaffold(g.scaffold.tolist(),FRAC,1000+rep)
                tr,te=g.iloc[tri].reset_index(drop=True),g.iloc[tei]
                strip=set()
            else:
                rng=np.random.default_rng(2000+rep); D=list(docs_all); rng.shuffle(D)
                strip=set(D[:max(3,int(round(len(D)*FRAC)))])
                m=g.docs.map(lambda S: bool(S&strip)).values
                tr,te=g[~m].reset_index(drop=True),g[m]
            if len(te)<100 or te.active.nunique()<2: continue
            Xte,yte=X[te.fi.values],te.active.values
            # ---- inner selection, target-only ----
            acc=defaultdict(list)
            for j in range(INNER):
                if mode=="scaffold":
                    i1,i2=split_scaffold(tr.scaffold.tolist(),FRAC,5000+rep*31+j)
                    a,b=tr.iloc[i1],tr.iloc[i2]
                else:
                    r2=np.random.default_rng(6000+rep*31+j)
                    D2=sorted({d for D in tr.docs for d in D}); r2.shuffle(D2)
                    s2=set(D2[:max(2,int(round(len(D2)*FRAC)))])
                    mm=tr.docs.map(lambda S: bool(S&s2)).values
                    a,b=tr[~mm],tr[mm]
                if len(b)<60 or b.active.nunique()<2: continue
                for k,(fam,hp) in enumerate(grid):
                    v,_,_=fit_score(fam,hp,X[a.fi.values],a.active.values,
                                    X[b.fi.values],b.active.values,rep*10+j)
                    acc[k].append(v)
            if not acc: continue
            best=max(acc,key=lambda k:np.mean(acc[k])); fam,hp=grid[best]
            auc,pr_,p_te=fit_score(fam,hp,X[tr.fi.values],tr.active.values,Xte,yte,rep)
            # ---- fixed reference arms on the same fold ----
            ref={}
            for nm,(f2,h2) in [("LightGBM_default",("LightGBM",{"num_leaves":63,"learning_rate":0.05})),
                               ("Logistic_C0.05",("Logistic",{"C":0.05}))]:
                ref[nm]=fit_score(f2,h2,X[tr.fi.values],tr.active.values,Xte,yte,rep)[0]
            # ---- pooled arm ----
            keep=~pool_all.scaffold.isin(set(te.scaffold))
            if strip: keep&=~pool_all.docs.map(lambda D: bool(D&strip))
            pl=pool_all[keep]
            if len(pl)>NPOOL: pl=pl.sample(NPOOL,random_state=rep)
            pa,_,_=fit_score(fam,hp,X[tr.fi.values],tr.active.values,Xte,yte,rep,
                             X[pl.fi.values],pl.active.values,RHO)
            rows.append(dict(mode=mode,rep=rep,n_train=len(tr),n_test=len(te),
                pos=float(te.active.mean()),best=f"{fam}{hp}",family=fam,
                auc=auc,pr_auc=pr_,pooled_auc=pa,**ref))
            preds.append(pd.DataFrame(dict(mode=mode,rep=rep,
                std_smiles=te.std_smiles.values,y=yte,p=p_te,
                censored=te.all_censored.values)))
            print(f"  {mode:9s} rep {rep}: n_test={len(te):>5} best={fam:12s} "
                  f"AUC={auc:.3f} PR={pr_:.3f} pooled={pa:.3f}  "
                  f"[{(time.time()-t0)/60:.0f}m]",flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(RES,"cn_model.csv"),index=False)

    df=pd.DataFrame(rows); df.to_csv(os.path.join(RES,"cn_model.csv"),index=False)
    pd.concat(preds).to_parquet(os.path.join(RES,"cn_predictions.parquet"),index=False)
    print(f"\n{'='*88}\nC. NEOFORMANS WHOLE-CELL ACTIVITY — honest performance\n{'='*88}")
    print(f"{'protocol':22s}{'ROC-AUC':>16}{'PR-AUC':>16}{'pooled':>14}"
          f"{'LightGBM ref':>15}")
    print("-"*83)
    out={}
    for mode,d in df.groupby("mode",sort=False):
        print(f"{mode+'-disjoint':22s}{d.auc.mean():>9.3f} ±{d.auc.std():>5.3f}"
              f"{d.pr_auc.mean():>9.3f} ±{d.pr_auc.std():>5.3f}"
              f"{d.pooled_auc.mean():>9.3f}{d.LightGBM_default.mean():>15.3f}")
        out[mode]=dict(auc=float(d.auc.mean()),auc_sd=float(d.auc.std()),
                       pr=float(d.pr_auc.mean()),pooled=float(d.pooled_auc.mean()),
                       lgb_ref=float(d.LightGBM_default.mean()),n=int(len(d)))
    s=df[df["mode"]=="scaffold"].auc; dd=df[df["mode"]=="document"].auc
    if len(s) and len(dd):
        u=stats.mannwhitneyu(s,dd)
        print(f"\n  scaffold − document = {s.mean()-dd.mean():+.3f}  "
              f"(Mann-Whitney p = {u.pvalue:.4f})")
        print(f"  the standard protocol would overstate this model by "
              f"{(s.mean()-dd.mean())/dd.mean()*100:.0f}% of its honest AUC")
        out["overstatement"]=float(s.mean()-dd.mean())
    print(f"\n  families chosen: {dict(df.family.value_counts())}")
    pool_d=(df.pooled_auc-df.auc)
    print(f"  cross-organism pool: {pool_d.mean():+.3f} "
          f"(p = {stats.wilcoxon(df.pooled_auc,df.auc).pvalue:.3f})")
    out["pool_gain"]=float(pool_d.mean())
    json.dump(out,open(os.path.join(RES,"cn_model.json"),"w"),indent=2)
    print(f"\nwrote results/cn_model.{{csv,json}}, cn_predictions.parquet "
          f"({(time.time()-t0)/60:.0f} min)")

if __name__=="__main__":
    main()
