#!/usr/bin/env python3
"""Within-paper vs between-paper: how much of a pooled AUC is real?

Module 16 found that for C. neoformans the document-disjoint AUC of 0.781
decomposes into 0.775 between-paper and 0.566 within-paper. The model ranks
PUBLICATIONS by their hit rate (2% to 93% active) rather than ranking
compounds inside a series, and only the latter is useful.

This tests whether that holds across the 25-organism panel. For each organism
a document-disjoint split is run and the predictions decomposed:

  pooled        AUC on raw predictions            (what papers report)
  between       AUC on each paper's MEAN prediction, broadcast to its members
  within        AUC on predictions centred within each paper
  median paper  median of the per-paper AUCs

If within-paper AUC sits near chance across organisms while pooled AUC sits
near 0.8, then pooled AUC on a multi-publication benchmark is not measuring
what it is taken to measure.
"""
import os, json, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from scipy import stats
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

HERE=os.path.dirname(os.path.abspath(__file__))
M9=os.path.join(HERE,".."); ROOT=os.path.join(M9,"..")
RES=os.path.join(M9,"results"); R7=os.path.join(ROOT,"m7_external","results")
M5=os.path.join(ROOT,"m5_crosskingdom","data")
REPS=int(os.environ.get("REPS","4")); FRAC=0.30
P=dict(objective="binary",learning_rate=.05,num_leaves=63,min_child_samples=20,
       subsample=.8,subsample_freq=1,colsample_bytree=.6,reg_lambda=1.,
       n_estimators=300,verbose=-1,n_jobs=-1)

def decompose(df):
    """df: y, p, doc. Returns pooled, between, within, median-per-paper."""
    if df.y.nunique()<2: return (np.nan,)*4
    pooled=roc_auc_score(df.y,df.p)
    pm=df.groupby("doc").p.transform("mean")
    between=roc_auc_score(df.y,pm) if df.y.nunique()>1 else np.nan
    pc=df.p-pm
    within=roc_auc_score(df.y,pc)
    pers=[roc_auc_score(s.y,s.p) for _,s in df.groupby("doc")
          if len(s)>=20 and s.y.nunique()>1]
    return pooled,between,within,(float(np.median(pers)) if pers else np.nan)

def main():
    z=np.load(os.path.join(M5,"features.npz"),allow_pickle=True)
    X=z["F"].astype(np.float32); idx={s:i for i,s in enumerate(z["smiles"])}
    scaf={s:c for s,c in zip(z["smiles"],z["scaffold"])}
    act=pd.read_parquet(os.path.join(M5,"activity.parquet"))
    act=act[act.std_smiles.isin(idx)].copy(); act["fi"]=act.std_smiles.map(idx)
    act["scaffold"]=act.std_smiles.map(scaf)
    dm=json.load(open(os.path.join(R7,"smi_docs.json")))
    act["docs"]=act.std_smiles.map(lambda s:set(dm.get(s,[])))
    perf=pd.read_csv(os.path.join(R7,"replicate_summary.csv"))
    rows=[]
    for org in perf.organism:
        g=act[act.target_organism==org].drop_duplicates("std_smiles")
        g=g[g.docs.map(len)>0].reset_index(drop=True)
        docs=sorted({d for D in g.docs for d in D})
        if len(g)<400 or len(docs)<30: continue
        for rep in range(REPS):
            rng=np.random.default_rng(900+rep); D=list(docs); rng.shuffle(D)
            strip=set(D[:max(3,int(round(len(D)*FRAC)))])
            m=g.docs.map(lambda S: bool(S&strip)).values
            tr,te=g[~m],g[m]
            if len(te)<100 or te.active.nunique()<2 or tr.active.nunique()<2: continue
            mdl=lgb.LGBMClassifier(**{**P,"random_state":rep})
            mdl.fit(X[tr.fi.values],tr.active.values)
            d=pd.DataFrame(dict(y=te.active.values,
                p=mdl.predict_proba(X[te.fi.values])[:,1],
                doc=[sorted(S)[0] for S in te.docs]))
            po,be,wi,md=decompose(d)
            # spread of hit rate across held-out papers
            hr=d.groupby("doc").y.mean()
            rows.append(dict(organism=org,rep=rep,n_test=len(d),
                pooled=po,between=be,within=wi,median_paper=md,
                hit_rate_sd=float(hr.std()),n_papers=int(d.doc.nunique())))
        r=[x for x in rows if x["organism"]==org]
        if r:
            q=pd.DataFrame(r)
            print(f"  {org[:32]:32s} pooled={q.pooled.mean():.3f} "
                  f"between={q.between.mean():.3f} within={q.within.mean():.3f} "
                  f"median-paper={q.median_paper.mean():.3f}",flush=True)
    df=pd.DataFrame(rows); df.to_csv(os.path.join(RES,"decomposition.csv"),index=False)
    g2=df.groupby("organism")[["pooled","between","within","median_paper","hit_rate_sd"]].mean()
    g2=g2.sort_values("within")
    print(f"\n{'='*96}\nWHERE DOES A POOLED AUC COME FROM?  {len(g2)} organisms, "
          f"document-disjoint\n{'='*96}")
    print(f"{'organism':32s}{'pooled':>10}{'between':>10}{'within':>10}"
          f"{'median paper':>14}{'hit-rate sd':>13}")
    print("-"*96)
    for o,r in g2.iterrows():
        print(f"{o[:32]:32s}{r.pooled:>10.3f}{r['between']:>10.3f}{r.within:>10.3f}"
              f"{r.median_paper:>14.3f}{r.hit_rate_sd:>13.3f}")
    print("-"*96)
    print(f"{'MEAN':32s}{g2.pooled.mean():>10.3f}{g2.between.mean():>10.3f}"
          f"{g2.within.mean():>10.3f}{g2.median_paper.mean():>14.3f}"
          f"{g2.hit_rate_sd.mean():>13.3f}")
    print(f"\n  pooled − within = {(g2.pooled-g2.within).mean():+.3f} "
          f"(Wilcoxon p = {stats.wilcoxon(g2.pooled,g2.within).pvalue:.2e}, "
          f"{int((g2.pooled>g2.within).sum())}/{len(g2)} organisms)")
    r,p=stats.pearsonr(g2.hit_rate_sd,g2.pooled-g2.within)
    print(f"  inflation vs spread of per-paper hit rates: r = {r:+.3f}, p = {p:.4f}")
    print(f"  organisms whose WITHIN-paper AUC is below 0.60: "
          f"{int((g2.within<0.60).sum())}/{len(g2)}")
    json.dump(dict(mean_pooled=float(g2.pooled.mean()),
                   mean_between=float(g2.between.mean()),
                   mean_within=float(g2.within.mean()),
                   mean_median_paper=float(g2.median_paper.mean()),
                   inflation=float((g2.pooled-g2.within).mean()),
                   n_organisms=int(len(g2)),
                   r_hitrate_sd=float(r),p_hitrate_sd=float(p)),
              open(os.path.join(RES,"decomposition.json"),"w"),indent=2)
    g2.round(4).to_csv(os.path.join(RES,"decomposition_summary.csv"))
    print("\nwrote results/decomposition.{csv,json}, decomposition_summary.csv")

if __name__=="__main__":
    main()
