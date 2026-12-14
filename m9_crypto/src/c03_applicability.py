#!/usr/bin/env python3
"""When can this model be trusted, and where does it fail?

A model reported as one AUC is not usable. Two things a medicinal chemist
needs before acting on a prediction:

  APPLICABILITY DOMAIN  how close is my compound to anything the model has
                        seen? Performance is reported in bands of maximum
                        Tanimoto similarity to the training set, separately
                        under both protocols, so the reader can see how far
                        the domain extends when the training set and the
                        query come from different publications.

  FAILURE MODES         under the document-disjoint protocol, which held-out
                        PAPERS does the model get wrong? If the errors
                        concentrate in a few series, that is actionable; if
                        they are uniform, the model is simply mediocre.

Also reports calibration, since a probability that is not calibrated cannot
be used to rank a purchase list.
"""
import os, json, warnings
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
warnings.filterwarnings("ignore")

HERE=os.path.dirname(os.path.abspath(__file__))
M9=os.path.join(HERE,".."); ROOT=os.path.join(M9,"..")
RES=os.path.join(M9,"results"); M5=os.path.join(ROOT,"m5_crosskingdom","data")

def main():
    P=pd.read_parquet(os.path.join(RES,"cn_predictions.parquet"))
    g=pd.read_parquet(os.path.join(M9,"data","cn_mic.parquet"))
    g["docs"]=g.documents.map(lambda s:set(s.split("|")))
    z=np.load(os.path.join(M5,"features.npz"),allow_pickle=True)
    X=z["F"].astype(np.float32); idx={s:i for i,s in enumerate(z["smiles"])}
    g=g[g.std_smiles.isin(idx)].reset_index(drop=True); g["fi"]=g.std_smiles.map(idx)
    fi=dict(zip(g.std_smiles,g.fi)); dmap=dict(zip(g.std_smiles,g.docs))
    B=(X>0).astype(np.float32); pc=B.sum(1)

    rows=[]
    for (mode,rep),d in P.groupby(["mode","rep"]):
        test=set(d.std_smiles); train=g[~g.std_smiles.isin(test)]
        ti=train.fi.values; qi=np.array([fi[s] for s in d.std_smiles])
        sim=np.zeros(len(qi))
        for i0 in range(0,len(qi),256):
            q=qi[i0:i0+256]
            inter=B[q]@B[ti].T
            uni=pc[q,None]+pc[ti][None,:]-inter
            sim[i0:i0+256]=np.where(uni>0,inter/np.maximum(uni,1e-9),0.).max(1)
        t=d.copy(); t["max_sim"]=sim; rows.append(t)
    T=pd.concat(rows)
    T.to_parquet(os.path.join(RES,"cn_applicability.parquet"),index=False)

    BANDS=[(0.0,0.4),(0.4,0.6),(0.6,0.8),(0.8,1.01)]
    print(f"{'='*94}\nAPPLICABILITY DOMAIN — performance by similarity to the training set\n{'='*94}")
    print(f"{'protocol':12s}{'Tanimoto band':>16}{'n':>8}{'% of test':>11}"
          f"{'ROC-AUC':>10}{'PR-AUC':>9}{'pos rate':>10}")
    print("-"*94)
    out={}
    for mode,d in T.groupby("mode",sort=False):
        for lo,hi in BANDS:
            s=d[(d.max_sim>=lo)&(d.max_sim<hi)]
            if len(s)<40 or s.y.nunique()<2:
                print(f"{mode:12s}{f'{lo:.1f}-{hi if hi<=1 else 1.0:.1f}':>16}"
                      f"{len(s):>8}{len(s)/len(d)*100:>10.1f}%{'--':>10}{'--':>9}"
                      f"{(s.y.mean() if len(s) else float('nan')):>10.2f}")
                continue
            a=roc_auc_score(s.y,s.p); pr=average_precision_score(s.y,s.p)
            print(f"{mode:12s}{f'{lo:.1f}-{hi if hi<=1 else 1.0:.1f}':>16}"
                  f"{len(s):>8}{len(s)/len(d)*100:>10.1f}%{a:>10.3f}{pr:>9.3f}"
                  f"{s.y.mean():>10.2f}")
            out[f"{mode}_{lo}-{hi}"]=dict(n=int(len(s)),auc=float(a),pr=float(pr))
        print("-"*94)

    print(f"\n{'='*94}\nCALIBRATION\n{'='*94}")
    print(f"{'protocol':12s}{'Brier':>9}{'mean p':>9}{'actual':>9}   deciles (predicted → observed)")
    for mode,d in T.groupby("mode",sort=False):
        q=pd.qcut(d.p,10,duplicates="drop")
        dec=d.groupby(q,observed=True).agg(p=("p","mean"),y=("y","mean"))
        s=" ".join(f"{a:.2f}→{b:.2f}" for a,b in zip(dec.p,dec.y))
        print(f"{mode:12s}{brier_score_loss(d.y,d.p):>9.3f}{d.p.mean():>9.3f}"
              f"{d.y.mean():>9.3f}   {s}")
        out[f"{mode}_brier"]=float(brier_score_loss(d.y,d.p))

    dd=T[T["mode"]=="document"].copy()
    dd["doc"]=dd.std_smiles.map(lambda s: sorted(dmap.get(s,{"?"}))[0])
    per=dd.groupby("doc").agg(n=("y","size"),pos=("y","mean"),
        auc=("y",lambda v: np.nan)).reset_index()
    aucs=[]
    for doc,s in dd.groupby("doc"):
        aucs.append(roc_auc_score(s.y,s.p) if (len(s)>=20 and s.y.nunique()>1) else np.nan)
    per["auc"]=aucs
    per=per.dropna(subset=["auc"]).sort_values("auc")
    print(f"\n{'='*94}\nPER-PUBLICATION PERFORMANCE, document-disjoint "
          f"({len(per)} papers with ≥20 compounds and both classes)\n{'='*94}")
    print(f"  median per-paper AUC {per.auc.median():.3f}   "
          f"IQR {per.auc.quantile(.25):.3f}-{per.auc.quantile(.75):.3f}")
    print(f"  papers below chance: {int((per.auc<0.5).sum())}/{len(per)} "
          f"({(per.auc<0.5).mean():.0%})")
    print(f"\n  worst 8 papers:")
    for _,r in per.head(8).iterrows():
        print(f"    {r.doc:>16}  n={int(r.n):>4}  {r.pos:>5.0%} active  AUC={r.auc:.3f}")
    print(f"  best 5 papers:")
    for _,r in per.tail(5).iloc[::-1].iterrows():
        print(f"    {r.doc:>16}  n={int(r.n):>4}  {r.pos:>5.0%} active  AUC={r.auc:.3f}")
    out["per_paper"]=dict(median=float(per.auc.median()),n_papers=int(len(per)),
                          frac_below_chance=float((per.auc<0.5).mean()))
    per.to_csv(os.path.join(RES,"cn_per_paper.csv"),index=False)

    cen=T[T["mode"]=="document"]
    if cen.censored.nunique()>1:
        print(f"\n{'='*94}\nCENSORED-ONLY COMPOUNDS (27% of the dataset)\n{'='*94}")
        for v,s in cen.groupby("censored"):
            if s.y.nunique()>1:
                print(f"  {'only censored' if v else 'has exact values'}: n={len(s):>5} "
                      f"AUC={roc_auc_score(s.y,s.p):.3f}  pos={s.y.mean():.2f}")
    json.dump(out,open(os.path.join(RES,"cn_applicability.json"),"w"),indent=2)
    print("\nwrote results/cn_applicability.{parquet,json}, cn_per_paper.csv")

if __name__=="__main__":
    main()
