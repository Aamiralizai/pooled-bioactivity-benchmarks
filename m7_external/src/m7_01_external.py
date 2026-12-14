#!/usr/bin/env python3
"""Module 14 - the hardest held-out tests this corpus allows.

WHY NOT A TRUE EXTERNAL BENCHMARK.  PubChem lists 672 bioassays mentioning
Candida auris. All 672 are ChEMBL depositions (currentsourcename == 'ChEMBL'
for every one). Zenodo returns 52 hits, none a structured activity dataset.
CO-ADD is unreachable from this environment. There is, as far as this search
can establish, no independent public compound-activity dataset for C. auris
outside ChEMBL. Every "external" validation would re-test on training data.

So the two strongest available tests are run instead, both of which the review
asked for and neither of which had been done:

  DOCUMENT-DISJOINT  train and test share no source publication, and every
                     donor-pool compound measured in a test document is
                     removed as well. This severs the shared-provenance
                     confound that Module 9 showed is inseparable from clade.

  TEMPORAL           train on everything published up to a cutoff year, test
                     on what came after. This is the closest thing to a
                     prospective test that retrospective data permits.

Every configuration here is PRESPECIFIED from Modules 10-13. Nothing is
selected on these splits.
"""
import os, json, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from collections import defaultdict
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
warnings.filterwarnings("ignore")

HERE=os.path.dirname(os.path.abspath(__file__))
M7=os.path.join(HERE,".."); ROOT=os.path.join(M7,"..")
PROC=os.path.join(ROOT,"data","proc"); RES=os.path.join(M7,"results")
os.makedirs(RES,exist_ok=True)
AURIS="Candidozyma auris"
REPS=int(os.environ.get("REPS","12")); FRAC_DOC=0.30
RHO=0.8

def rho_to_w(rho,n_pool,n_tgt): return (rho/(1-rho))*(n_pool/max(n_tgt,1))

def mk(kind,seed):
    if kind=="lgb":   return lgb.LGBMClassifier(objective="binary",learning_rate=.05,
        num_leaves=63,min_child_samples=20,subsample=.8,subsample_freq=1,
        colsample_bytree=.6,reg_lambda=1.,n_estimators=400,verbose=-1,n_jobs=-1,
        random_state=seed)
    if kind=="et":    return ExtraTreesClassifier(n_estimators=400,min_samples_leaf=1,
        n_jobs=-1,random_state=seed)
    if kind=="logit": return LogisticRegression(C=0.05,max_iter=3000,random_state=seed)

def std32(Xf,Xe):
    mu=Xf.mean(0,dtype=np.float32); sd=Xf.std(0,dtype=np.float32); sd[sd<1e-8]=1.
    return ((Xf-mu)/sd).astype(np.float32),((Xe-mu)/sd).astype(np.float32)

def run(kind,Xt,yt,Xte,yte,seed,Xp=None,yp=None,rho=None,w_abs=None):
    if Xp is None:
        A,B=(std32(Xt,Xte) if kind=="logit" else (Xt,Xte))
        m=mk(kind,seed); m.fit(A,yt)
        if kind=="et" and os.getenv("SERIAL_FOREST_PREDICTION") == "1":
            m.set_params(n_jobs=1)
        return roc_auc_score(yte,m.predict_proba(B)[:,1]),average_precision_score(yte,m.predict_proba(B)[:,1])
    Xc=np.vstack([Xp,Xt]); yc=np.concatenate([yp,yt])
    w=w_abs if w_abs is not None else rho_to_w(rho,len(yp),len(yt))
    sw=np.concatenate([np.ones(len(yp)),np.full(len(yt),float(w))])
    A,B=(std32(Xc,Xte) if kind=="logit" else (Xc,Xte))
    m=mk(kind,seed); m.fit(A,yc,sample_weight=sw)
    if kind=="et" and os.getenv("SERIAL_FOREST_PREDICTION") == "1":
        m.set_params(n_jobs=1)
    p=m.predict_proba(B)[:,1]
    return roc_auc_score(yte,p),average_precision_score(yte,p)

ARMS=[("LightGBM, target only","lgb",None),
      ("L2 logistic, target only","logit",None),
      ("ExtraTrees, target only","et",None),
      ("LightGBM + pool, w=400","lgb","w400"),
      ("LightGBM + pool, rho=0.8","lgb","rho"),
      ("ExtraTrees + pool, rho=0.8","et","rho")]

def score_all(Xt,yt,Xte,yte,Xp,yp,seed):
    out={}
    for lab,kind,mode in ARMS:
        if mode is None: a,p=run(kind,Xt,yt,Xte,yte,seed)
        elif mode=="w400": a,p=run(kind,Xt,yt,Xte,yte,seed,Xp,yp,w_abs=400.)
        else: a,p=run(kind,Xt,yt,Xte,yte,seed,Xp,yp,rho=RHO)
        out[lab]=a; out[lab+" |PR"]=p
    return out

def main():
    rec=pd.read_parquet(os.path.join(PROC,"records.parquet"))
    act=pd.read_parquet(os.path.join(PROC,"activity.parquet"))
    z=np.load(os.path.join(PROC,"features.npz"),allow_pickle=True)
    X=np.hstack([z["fps"].astype(np.float32),
                 np.nan_to_num(z["desc"],nan=0.,posinf=0.,neginf=0.)]).astype(np.float32)
    idx={s:i for i,s in enumerate(z["smiles"])}; scaf=z["scaffold"]
    years={k:v for k,v in json.load(open(os.path.join(M7,"data","doc_years.json"))).items()
           if v}

    # compound -> set of documents, per organism side
    au_rec=rec[(rec.target_organism==AURIS)&(rec.std_smiles.isin(idx))]
    doc_of=au_rec.groupby("std_smiles")["document_chembl_id"].apply(lambda s:set(s.dropna()))
    pool_doc=(rec[(rec.target_organism!=AURIS)&(rec.std_smiles.isin(idx))]
              .groupby("std_smiles")["document_chembl_id"].apply(lambda s:set(s.dropna())))

    a=act[act.std_smiles.isin(idx)].copy()
    a["fi"]=a.std_smiles.map(idx); a["scaffold"]=a.fi.map(lambda i: scaf[i])
    au=a[a.target_organism==AURIS].drop_duplicates("std_smiles").reset_index(drop=True)
    au["docs"]=au.std_smiles.map(lambda s: doc_of.get(s,set()))
    au["year"]=au.docs.map(lambda D:max([years.get(d,0) for d in D]) if D else 0)
    ot=a[a.target_organism!=AURIS]
    pool_all=(ot.groupby("std_smiles").agg(active=("active","max"),fi=("fi","first"),
              scaffold=("scaffold","first")).reset_index())
    pool_all["docs"]=pool_all.std_smiles.map(lambda s: pool_doc.get(s,set()))
    docs=sorted({d for D in au.docs for d in D})
    print(f"C. auris {len(au)} compounds over {len(docs)} documents; "
          f"pool {len(pool_all)}")
    print(f"years: {au.year.value_counts().sort_index().to_dict()}\n",flush=True)

    def build(test_mask,strip_docs,tag,seed):
        te=au[test_mask]; tr=au[~test_mask]
        if len(set(te.active))<2 or len(te)<15 or len(set(tr.active))<2: return None
        tsc=set(te.scaffold)
        keep=~pool_all.docs.map(lambda D: bool(D & strip_docs))
        pool=pool_all[keep & ~pool_all.scaffold.isin(tsc)]
        r=score_all(X[tr.fi.values],tr.active.values,X[te.fi.values],te.active.values,
                    X[pool.fi.values],pool.active.values,seed)
        # save per-compound predictions so the within/between-paper
        # decomposition can be run (added after Module 16)
        _m=lgb.LGBMClassifier(objective="binary",learning_rate=.05,num_leaves=63,
            min_child_samples=20,subsample=.8,subsample_freq=1,colsample_bytree=.6,
            reg_lambda=1.,n_estimators=400,verbose=-1,n_jobs=-1,random_state=seed)
        _Xc=np.vstack([X[pool.fi.values],X[tr.fi.values]])
        _yc=np.concatenate([pool.active.values,tr.active.values])
        _sw=np.concatenate([np.ones(len(pool)),np.full(len(tr),400.)])
        _m.fit(_Xc,_yc,sample_weight=_sw)
        _mt=lgb.LGBMClassifier(objective="binary",learning_rate=.05,num_leaves=63,
            min_child_samples=20,subsample=.8,subsample_freq=1,colsample_bytree=.6,
            reg_lambda=1.,n_estimators=400,verbose=-1,n_jobs=-1,random_state=seed)
        _mt.fit(X[tr.fi.values],tr.active.values)
        cn_preds.append(pd.DataFrame(dict(tag=tag,rep=seed,
            std_smiles=te.std_smiles.values,y=te.active.values,
            p_target=_mt.predict_proba(X[te.fi.values])[:,1],
            p_pooled=_m.predict_proba(X[te.fi.values])[:,1],
            doc=[sorted(D)[0] if D else "?" for D in te.docs],
            docs=["|".join(sorted(D)) if D else "?" for D in te.docs])))
        r.update(split=tag,n_train=len(tr),n_test=len(te),
                 pos=float(te.active.mean()),n_pool=len(pool),
                 pool_dropped=int((~keep).sum()))
        return r

    rows=[]; cn_preds=[]
    # ---------------- document-disjoint, repeated ------------------------
    print("=== document-disjoint splits ===")
    for rep in range(REPS):
        rng=np.random.default_rng(3000+rep); D=list(docs); rng.shuffle(D)
        ntest=max(3,int(round(len(D)*FRAC_DOC))); test_docs=set(D[:ntest])
        m=au.docs.map(lambda S: bool(S & test_docs))
        # a compound appearing in both sides goes to TEST, and is removed from train
        r=build(m.values,test_docs,"document-disjoint",rep)
        if r: rows.append(r); print(f"  rep {rep}: {r['n_test']:>3} test cpds, "
              f"{r['pool_dropped']:>5} pool cpds dropped, "
              f"lgb_t={r['LightGBM, target only']:.3f} "
              f"lgb_p={r['LightGBM + pool, w=400']:.3f} "
              f"et_t={r['ExtraTrees, target only']:.3f}",flush=True)

    # ---------------- temporal ------------------------------------------
    print("\n=== temporal holdouts ===")
    for cut in (2022,2023):
        test_docs={d for d in docs if years.get(d,0)>cut}
        m=(au.year>cut).values
        r=build(m,test_docs,f"temporal >{cut}",0)
        if r: rows.append(r); print(f"  train <={cut} ({r['n_train']} cpds) -> "
              f"test >{cut} ({r['n_test']} cpds, {r['pos']:.0%} active): "
              f"lgb_t={r['LightGBM, target only']:.3f} "
              f"lgb_p={r['LightGBM + pool, w=400']:.3f} "
              f"et_t={r['ExtraTrees, target only']:.3f}",flush=True)

    df=pd.DataFrame(rows); df.to_csv(os.path.join(RES,"external_validation.csv"),index=False)
    if cn_preds:
        pd.concat(cn_preds).to_parquet(os.path.join(RES,"auris_predictions.parquet"),index=False)
    names=[a[0] for a in ARMS]
    dd=df[df.split=="document-disjoint"]
    print(f"\n{'='*84}\nDOCUMENT-DISJOINT ({len(dd)} splits) — no shared publication, "
          f"pool stripped too\n{'='*84}")
    print(f"{'arm':30s}{'ROC-AUC':>18}{'PR-AUC':>16}")
    print("-"*64)
    for n in sorted(names,key=lambda n:-dd[n].mean()):
        print(f"{n:30s}{dd[n].mean():>10.3f} ±{dd[n].std():>5.3f}"
              f"{dd[n+' |PR'].mean():>10.3f} ±{dd[n+' |PR'].std():>5.3f}")
    print("\n  key contrasts (paired over splits):")
    summ={}
    for x,y in [("LightGBM + pool, w=400","LightGBM, target only"),
                ("ExtraTrees, target only","LightGBM, target only"),
                ("ExtraTrees, target only","LightGBM + pool, w=400"),
                ("L2 logistic, target only","LightGBM + pool, w=400"),
                ("ExtraTrees + pool, rho=0.8","ExtraTrees, target only")]:
        d=dd[x]-dd[y]; p=stats.wilcoxon(dd[x],dd[y]).pvalue
        print(f"    {x:28s} − {y:28s}  {d.mean():+.3f}  p={p:.4f}  "
              f"{int((d>0).sum())}/{len(d)}")
        summ[f"{x} - {y}"]=dict(delta=float(d.mean()),p=float(p),
                                wins=int((d>0).sum()),n=int(len(d)))
    tm=df[df.split.str.startswith("temporal")]
    if len(tm):
        print(f"\n{'='*84}\nTEMPORAL\n{'='*84}")
        print(f"{'arm':30s}"+"".join(f"{s.replace('temporal ',''):>14}" for s in tm.split))
        print("-"*(30+14*len(tm)))
        for n in names:
            print(f"{n:30s}"+"".join(f"{v:>14.3f}" for v in tm[n]))
    json.dump(dict(doc_disjoint={n:dict(mean=float(dd[n].mean()),sd=float(dd[n].std()))
                                 for n in names},
                   contrasts=summ,
                   temporal={r["split"]:{n:float(r[n]) for n in names}
                             for _,r in tm.iterrows()},
                   note="PubChem: 672/672 C. auris assays are ChEMBL depositions; "
                        "no independent public dataset found"),
              open(os.path.join(RES,"external_validation.json"),"w"),indent=2)
    print("\nwrote results/external_validation.{csv,json}")

if __name__=="__main__":
    main()
