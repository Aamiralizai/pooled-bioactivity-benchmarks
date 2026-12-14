#!/usr/bin/env python3
"""Does the cross-publication SAR diagnostic actually predict the collapse?

Module 14 proposed kappa_xdoc -- the chance-corrected agreement between a
compound's label and that of its nearest chemical neighbour FROM A DIFFERENT
PUBLICATION -- as a pre-flight check on whether a corpus can support a model
that generalises out-of-publication.

That was inferred from four corpora. Module 14b measured the actual
scaffold->document AUC drop for 25 organisms. This tests the diagnostic
against those 25 measurements. If kappa_xdoc predicts the drop, it is a usable
screening step; if not, it is a story told about four points.

Compute note: nearest neighbours are searched against the FULL compound set
for each organism, but only a random subsample of QUERY compounds is used
(NQ, default 2000). That keeps the neighbour correct while bounding cost.
"""
import os, json, warnings
import numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings("ignore")

HERE=os.path.dirname(os.path.abspath(__file__))
M8=os.path.join(HERE,".."); ROOT=os.path.join(M8,"..")
RES=os.path.join(M8,"results"); R7=os.path.join(ROOT,"m7_external","results")
M5=os.path.join(ROOT,"m5_crosskingdom","data")
NQ=int(os.environ.get("NQ","2000")); SEED=0

def kappa_xdoc(F,docs,act,nq,seed):
    """chance-corrected label agreement with the nearest DIFFERENT-document
    neighbour. Returns (kappa, raw_agreement, n_used, frac_same_doc)."""
    n=len(F)
    rng=np.random.default_rng(seed)
    q=rng.choice(n,min(nq,n),replace=False)
    B=(F>0).astype(np.float32); pc=B.sum(1)
    agree=[]; same=0; tot=0
    for i0 in range(0,len(q),256):
        qi=q[i0:i0+256]
        inter=B[qi]@B.T
        uni=pc[qi,None]+pc[None,:]-inter
        t=np.where(uni>0,inter/np.maximum(uni,1e-9),0.).astype(np.float32)
        for r,gi in enumerate(qi): t[r,gi]=-1.0
        # global nearest neighbour, then nearest neighbour outside the document
        j_all=t.argmax(1)
        for r,gi in enumerate(qi):
            tot+=1
            if docs[gi] & docs[j_all[r]]: same+=1
            row=t[r].copy()
            # mask every compound sharing a document with the query
            for k in np.argsort(-row)[:400]:
                if not (docs[gi] & docs[k]):
                    agree.append(act[gi]==act[k]); break
    if not agree: return None,None,0,None
    a=float(np.mean(agree)); p=float(act.mean()); e=p*p+(1-p)*(1-p)
    return (a-e)/(1-e) if e<1 else np.nan, a, len(agree), same/max(tot,1)

def main():
    z=np.load(os.path.join(M5,"features.npz"),allow_pickle=True)
    X=z["F"].astype(np.float32); smi=z["smiles"]
    idx={s:i for i,s in enumerate(smi)}
    act=pd.read_parquet(os.path.join(M5,"activity.parquet"))
    act=act[act.std_smiles.isin(idx)].copy(); act["fi"]=act.std_smiles.map(idx)
    dm=json.load(open(os.path.join(R7,"smi_docs.json")))
    act["docs"]=act.std_smiles.map(lambda s: set(dm.get(s,[])))
    perf=pd.read_csv(os.path.join(R7,"replicate_summary.csv"))
    print(f"{len(perf)} organisms with measured scaffold/document AUCs\n",flush=True)

    rows=[]
    for org in perf.organism:
        g=act[act.target_organism==org].drop_duplicates("std_smiles")
        g=g[g.docs.map(len)>0].reset_index(drop=True)
        if len(g)<200: continue
        k,a,nu,fs=kappa_xdoc(X[g.fi.values],g.docs.tolist(),g.active.values,NQ,SEED)
        if k is None: continue
        rows.append(dict(organism=org,n=len(g),pos=float(g.active.mean()),
                         kappa_xdoc=round(k,3),raw_agree=round(a,3),
                         n_query=nu,frac_nn_same_doc=round(fs,3)))
        print(f"  {org[:34]:34s} n={len(g):>6}  kappa_xdoc={k:+.3f}",flush=True)
    K=pd.DataFrame(rows)
    M=K.merge(perf,on="organism")
    M.to_csv(os.path.join(RES,"kappa_validation.csv"),index=False)

    print(f"\n{'='*96}\nDOES kappa_xdoc PREDICT THE COLLAPSE?  ({len(M)} organisms)\n{'='*96}")
    print(f"{'outcome':38s}{'Pearson r':>12}{'p':>10}{'Spearman':>11}{'p':>10}")
    print("-"*81)
    out={}
    for col,lab in [("target_only_document","document-disjoint AUC"),
                    ("drop_target","scaffold → document drop"),
                    ("target_only_scaffold","scaffold-disjoint AUC (control)"),
                    ("pool_gain_document","pool gain under document split")]:
        if col not in M: continue
        r,p=stats.pearsonr(M.kappa_xdoc,M[col]); s,q=stats.spearmanr(M.kappa_xdoc,M[col])
        print(f"{lab:38s}{r:>+12.3f}{p:>10.4f}{s:>+11.3f}{q:>10.4f}")
        out[col]=dict(pearson_r=float(r),pearson_p=float(p),
                      spearman_r=float(s),spearman_p=float(q))
    # does it add anything beyond corpus size?
    import numpy.linalg as la
    A=np.column_stack([np.ones(len(M)),np.log10(M.n),M.kappa_xdoc])
    y=M.target_only_document.values
    b,*_=la.lstsq(A,y,rcond=None)
    yh=A@b; ss=1-((y-yh)**2).sum()/((y-y.mean())**2).sum()
    A2=np.column_stack([np.ones(len(M)),np.log10(M.n)])
    b2,*_=la.lstsq(A2,y,rcond=None); yh2=A2@b2
    ss2=1-((y-yh2)**2).sum()/((y-y.mean())**2).sum()
    print(f"\n  R2 predicting document-disjoint AUC")
    print(f"    log10(n compounds) alone          : {ss2:.3f}")
    print(f"    + kappa_xdoc                      : {ss:.3f}   (gain {ss-ss2:+.3f})")
    out["r2_size_only"]=float(ss2); out["r2_size_plus_kappa"]=float(ss)

    # where does C. auris sit against the fitted line?
    au_k,au_doc=0.333,0.341
    pred=b[0]+b[1]*np.log10(202)+b[2]*au_k
    print(f"\n  C. auris: kappa_xdoc {au_k:+.3f}, observed document-disjoint AUC {au_doc:.3f}")
    print(f"    predicted from the 25-organism fit: {pred:.3f}  "
          f"(residual {au_doc-pred:+.3f})")
    out["c_auris"]=dict(kappa=au_k,observed=au_doc,predicted=float(pred))
    json.dump(out,open(os.path.join(RES,"kappa_validation.json"),"w"),indent=2)
    print(f"\n{M[['organism','n','kappa_xdoc','target_only_scaffold','target_only_document','drop_target']].sort_values('kappa_xdoc').to_string(index=False)}")
    print("\nwrote results/kappa_validation.{csv,json}")

if __name__=="__main__":
    main()
