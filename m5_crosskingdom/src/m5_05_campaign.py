#!/usr/bin/env python3
"""M5 step 5 - is the same-clade effect phylogeny, or the same screening campaign?

Clade membership is confounded with provenance: congeners are screened in the
same papers, by the same labs, on the same panels. Compound- and analogue-
disjointness remove shared molecules, but not shared assay context.

Here we measure provenance directly from ChEMBL document IDs and ask whether it
explains transfer better than taxonomy does. If document overlap subsumes the
clade term, the "phylogenetic" effect is really a same-campaign effect.
"""
import glob, json, os, warnings
import numpy as np, pandas as pd, statsmodels.api as sm
warnings.filterwarnings("ignore")
from scipy.stats import spearmanr

HERE=os.path.dirname(os.path.abspath(__file__)); M5=os.path.join(HERE,"..")
ROOT=os.path.join(M5,".."); RES=os.path.join(M5,"results")

def load_docs():
    files=[p for p in sorted(glob.glob(os.path.join(ROOT,"data","raw","*.jsonl")))
           +sorted(glob.glob(os.path.join(ROOT,"m4_bacteria","data","*.jsonl")))
           if "human_" not in os.path.basename(p)]
    docs={}
    for p in files:
        for line in open(p):
            line=line.strip()
            if not line: continue
            try: d=json.loads(line)
            except Exception: continue
            o=d.get("target_organism"); doc=d.get("document_chembl_id")
            if o and doc: docs.setdefault(o,set()).add(doc)
    return docs

def main():
    docs=load_docs()
    print(f"organisms with document sets: {len(docs)}")
    print(f"median documents per organism: {int(np.median([len(v) for v in docs.values()]))}")

    tr=pd.read_csv(os.path.join(RES,"transfer.csv"))
    pairs=(tr.groupby(["target","donor","distance"])
             .agg(delta=("delta","mean"),base=("base","mean")).reset_index())
    rows=[]
    for _,r in pairs.iterrows():
        a,b=docs.get(r["target"],set()),docs.get(r["donor"],set())
        if not a or not b: continue
        inter=len(a&b)
        rows.append(dict(**r.to_dict(),
                         doc_jaccard=inter/max(1,len(a|b)),
                         doc_frac_of_donor=inter/max(1,len(b)),
                         n_shared_docs=inter))
    d=pd.DataFrame(rows)
    d["same_clade"]=(d["distance"]==0).astype(float)
    print(f"pairs: {len(d)}\n")

    print("=== how much provenance do donors share with their target? ===")
    NM={0:"same clade",1:"same kingdom",2:"cross-kingdom"}
    for k,g in d.groupby("distance"):
        print(f"  {NM[k]:16s} document Jaccard {g.doc_jaccard.mean():.3f}   "
              f"shared docs {g.n_shared_docs.mean():.0f}")

    print("\n=== marginal association with transfer benefit ===")
    for v,lab in [("same_clade","same clade (binary)"),("doc_jaccard","document Jaccard"),
                  ("doc_frac_of_donor","fraction of donor's papers shared")]:
        r=spearmanr(d[v],d["delta"])
        print(f"  {lab:34s} rho {r.statistic:+.3f}  p {r.pvalue:.2e}")

    print("\n=== THE TEST: clade vs provenance, fitted together ===")
    for name,cols in [("clade only",["same_clade"]),
                      ("provenance only",["doc_jaccard"]),
                      ("both",["same_clade","doc_jaccard"]),
                      ("both + headroom",["same_clade","doc_jaccard","base"])]:
        X=sm.add_constant(d[cols].astype(float))
        m=sm.OLS(d["delta"].astype(float),X).fit()
        bits=[f"{c} {m.params[c]:+.4f} (p={m.pvalues[c]:.3f})" for c in cols]
        print(f"  {name:18s} R²={m.rsquared:.3f}   " + "   ".join(bits))

    # does clade survive among pairs that share NO papers at all?
    z=d[d["n_shared_docs"]==0]
    print(f"\n=== donors sharing ZERO papers with the target (n={len(z)}) ===")
    if z["same_clade"].nunique()>1:
        sc=z[z.same_clade==1]["delta"]; ot=z[z.same_clade==0]["delta"]
        from scipy.stats import mannwhitneyu
        u=mannwhitneyu(sc,ot)
        print(f"  same clade      {sc.mean():+.4f}  (n={len(sc)})")
        print(f"  different clade {ot.mean():+.4f}  (n={len(ot)})")
        print(f"  gap {sc.mean()-ot.mean():+.4f}   Mann-Whitney p={u.pvalue:.4f}")
    else:
        print("  no same-clade pairs share zero papers -> clade and provenance are")
        print("  INSEPARABLE in this corpus; the effect cannot be attributed to biology.")
    d.to_csv(os.path.join(RES,"campaign.csv"),index=False)
    print("\nwrote results/campaign.csv")

if __name__=="__main__":
    main()
