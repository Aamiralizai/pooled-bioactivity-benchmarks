#!/usr/bin/env python3
"""SUPERSEDED by m7_05_diversity_v2.py. Kept for provenance; do not cite.

This script reports P(nearest neighbour agrees on the label | that neighbour is
in a different publication) without printing the denominator. For C. auris the
denominator is twelve compounds, because 94% of that corpus has its nearest
neighbour inside its own paper. The 0.50 it prints was read as "no
cross-publication SAR in this corpus"; that reading is withdrawn.
m7_05_diversity_v2.py re-estimates the same question on the whole corpus with a
forced cross-document neighbour, prints every denominator, and reports Cohen's
kappa alongside raw agreement.

--- original docstring follows ---
Module 14d - why is C. auris an outlier beyond what corpus size predicts?

The size ladder (14c) subsampled C. albicans, E. coli and M. tuberculosis down
to C. auris dimensions. None reproduced C. auris's collapse: at 33 documents
their document-disjoint AUCs are 0.558/0.661/0.703, all above chance, against
C. auris at 0.341. Scale alone does not explain it, and the drop does not even
correlate with document count across the ladder (r = -0.29, p = 0.36).

The obvious alternative is the STRUCTURE of the literature rather than its
size: if a compound's nearest chemical neighbour almost always sits in the
same publication, then splitting on publications removes exactly the
neighbours a model relies on. 33 documents sampled from C. albicans' 6,097
span decades and many programmes; C. auris's 33 documents are its entire
literature, concentrated in 2019-2025.

Measured here, for C. auris and for matched 33-document subsamples:
  - scaffold diversity          distinct Murcko scaffolds per compound
  - within-set similarity       mean nearest-neighbour Tanimoto
  - SAME-DOCUMENT NEIGHBOUR     P(nearest neighbour shares a document)   <-- key
  - label agreement with that neighbour
"""
import os, json, glob, warnings
import numpy as np, pandas as pd
from collections import defaultdict
warnings.filterwarnings("ignore")

HERE=os.path.dirname(os.path.abspath(__file__))
M7=os.path.join(HERE,".."); ROOT=os.path.join(M7,"..")
RES=os.path.join(M7,"results"); M5=os.path.join(ROOT,"m5_crosskingdom","data")
NSUB=int(os.environ.get("NSUB","10"))
HOSTS=["Candida albicans","Escherichia coli","Mycobacterium tuberculosis"]

def tanimoto_nn(F):
    """nearest-neighbour Tanimoto and index, on binary fingerprints."""
    B=(F>0).astype(np.float32)
    pc=B.sum(1)
    best=np.zeros(len(B)); bidx=np.zeros(len(B),dtype=int)
    step=512
    for i in range(0,len(B),step):
        blk=B[i:i+step]
        inter=blk@B.T
        union=pc[i:i+step,None]+pc[None,:]-inter
        t=np.where(union>0,inter/np.maximum(union,1e-9),0.0)
        for r in range(len(blk)): t[r,i+r]=-1.0
        j=t.argmax(1); best[i:i+step]=t[np.arange(len(blk)),j]; bidx[i:i+step]=j
    return best,bidx

def profile(sub,X,label):
    F=X[sub.fi.values]
    nn,ni=tanimoto_nn(F)
    docs=sub.docs.tolist(); act=sub.active.values
    same=np.array([bool(docs[i] & docs[ni[i]]) for i in range(len(sub))])
    agree=(act==act[ni])
    nscaf=sub.scaffold.nunique()
    return dict(set=label,n=len(sub),n_docs=len({d for D in docs for d in D}),
                scaf_per_cpd=round(nscaf/len(sub),3),
                mean_nn_tanimoto=round(float(nn.mean()),3),
                frac_nn_same_doc=round(float(same.mean()),3),
                frac_nn_same_label=round(float(agree.mean()),3),
                frac_nn_same_label_if_same_doc=round(float(agree[same].mean()),3) if same.any() else None,
                frac_nn_same_label_if_diff_doc=round(float(agree[~same].mean()),3) if (~same).any() else None,
                pos_rate=round(float(act.mean()),3))

def main():
    z=np.load(os.path.join(M5,"features.npz"),allow_pickle=True)
    X=z["F"].astype(np.float32); smi=z["smiles"]; scaf=z["scaffold"]
    idx={s:i for i,s in enumerate(smi)}
    act=pd.read_parquet(os.path.join(M5,"activity.parquet"))
    act=act[act.std_smiles.isin(idx)].copy()
    act["fi"]=act.std_smiles.map(idx); act["scaffold"]=act.fi.map(lambda i: scaf[i])
    dm=json.load(open(os.path.join(RES,"smi_docs.json")))
    act["docs"]=act.std_smiles.map(lambda s: set(dm.get(s,[])))

    rows=[]
    au=act[act.target_organism=="Candidozyma auris"].drop_duplicates("std_smiles").reset_index(drop=True)
    au=au[au.docs.map(len)>0].reset_index(drop=True)
    rows.append(profile(au,X,"C. auris (all)"))
    print(pd.DataFrame(rows[-1:]).to_string(index=False),flush=True)

    for host in HOSTS:
        tg=act[act.target_organism==host].drop_duplicates("std_smiles").reset_index(drop=True)
        tg=tg[tg.docs.map(len)>0].reset_index(drop=True)
        alld=sorted({d for D in tg.docs for d in D})
        acc=[]
        for rep in range(NSUB):
            rng=np.random.default_rng(6000+rep)
            ds=set(rng.choice(alld,33,replace=False))
            sub=tg[tg.docs.map(lambda S: bool(S & ds))]
            if len(sub)>len(au): sub=sub.sample(len(au),random_state=rep)
            if len(sub)<60: continue
            acc.append(profile(sub.reset_index(drop=True),X,host))
        if acc:
            d=pd.DataFrame(acc)
            m=d.drop(columns=["set"]).mean(numeric_only=True).round(3).to_dict()
            m["set"]=f"{host} (33-doc subsample, x{len(acc)})"
            rows.append(m); print(pd.DataFrame([m]).to_string(index=False),flush=True)

    out=pd.DataFrame(rows)
    cols=["set","n","n_docs","pos_rate","scaf_per_cpd","mean_nn_tanimoto",
          "frac_nn_same_doc","frac_nn_same_label",
          "frac_nn_same_label_if_same_doc","frac_nn_same_label_if_diff_doc"]
    out=out[[c for c in cols if c in out.columns]]
    out.to_csv(os.path.join(RES,"diversity.csv"),index=False)
    print(f"\n{'='*118}\nWHY C. AURIS IS DIFFERENT\n{'='*118}")
    print(out.to_string(index=False))
    a=out.iloc[0]
    print(f"\n  C. auris: {a.frac_nn_same_doc:.0%} of compounds have their nearest chemical "
          f"neighbour in the same publication.")
    if a.frac_nn_same_label_if_same_doc and a.frac_nn_same_label_if_diff_doc:
        print(f"  That neighbour agrees on the label {a.frac_nn_same_label_if_same_doc:.0%} of "
              f"the time when it shares a document, {a.frac_nn_same_label_if_diff_doc:.0%} when it "
              f"does not.")
    print("\nwrote results/diversity.csv")

if __name__=="__main__":
    main()
