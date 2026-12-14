#!/usr/bin/env python3
"""M5 step 3 - what actually explains transfer: taxonomy, chemistry, or headroom?

Three competing explanations for the donor->target transfer benefit:
  TAXONOMY   phylogenetic distance (same clade / same kingdom / cross-kingdom)
  CHEMISTRY  how well the donor's chemical space covers the target's
  HEADROOM   how bad the target-only baseline was (low baseline = more to gain)

Headroom is the confound that matters most: M. tuberculosis has both the lowest
baseline AND the largest gain, so its apparent "benefits most as a target" may
be regression toward the mean rather than anything chemical. We therefore fit
all three together and report partial effects, not marginal ones.

Chemical coverage is DIRECTIONAL - the fraction of target compounds that have a
close neighbour among donor compounds - which is what an asymmetric effect needs.
"""
import json, os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from scipy.stats import spearmanr

HERE=os.path.dirname(os.path.abspath(__file__)); M5=os.path.join(HERE,"..")
PROC=os.path.join(M5,"data"); RES=os.path.join(M5,"results")
NBITS=2048
SIM_T=0.35          # "close neighbour" Tanimoto threshold
MAXN=2500           # cap compounds per organism for the similarity matrices

def tanimoto_block(A,B):
    """Rows of A vs rows of B, binary fingerprints -> Tanimoto matrix."""
    inter=A@B.T
    a=A.sum(1)[:,None]; b=B.sum(1)[None,:]
    return inter/np.maximum(a+b-inter,1e-9)

def main():
    act=pd.read_parquet(os.path.join(PROC,"activity.parquet"))
    z=np.load(os.path.join(PROC,"features.npz"),allow_pickle=True)
    X=z["F"]; idx={s:i for i,s in enumerate(z["smiles"])}; scaf=z["scaffold"]
    act=act[act["std_smiles"].isin(idx)].copy()
    act["fi"]=act["std_smiles"].map(idx); act["scaffold"]=act["fi"].map(lambda i: scaf[i])
    fp=(X[:,:NBITS]>0).astype(np.float32)

    tr=pd.read_csv(os.path.join(RES,"transfer.csv"))
    pairs=(tr.groupby(["target","donor","distance","target_kingdom","donor_kingdom"])
             .agg(delta=("delta","mean"),base=("base","mean"),n=("delta","size")).reset_index())
    print(f"donor-target pairs: {len(pairs)}")

    org_idx={}
    for o,g in act.groupby("target_organism"):
        ii=g.drop_duplicates("std_smiles")["fi"].values
        if len(ii)>MAXN:
            ii=np.random.default_rng(0).choice(ii,MAXN,replace=False)
        org_idx[o]=ii
    org_scaf={o:set(scaf[i] for i in ii) for o,ii in org_idx.items()}

    rows=[]
    for _,r in pairs.iterrows():
        t,d=r["target"],r["donor"]
        if t not in org_idx or d not in org_idx: continue
        A=fp[org_idx[t]]; B=fp[org_idx[d]]
        S=tanimoto_block(A,B)
        mx=S.max(axis=1)                       # best donor match for each target cpd
        rows.append(dict(target=t,donor=d,distance=r["distance"],
                         target_kingdom=r["target_kingdom"],donor_kingdom=r["donor_kingdom"],
                         delta=r["delta"],base=r["base"],
                         coverage=float((mx>=SIM_T).mean()),   # directional coverage
                         mean_max_sim=float(mx.mean()),
                         scaffold_jaccard=float(len(org_scaf[t]&org_scaf[d])/
                                                max(1,len(org_scaf[t]|org_scaf[d])))))
    df=pd.DataFrame(rows); df.to_csv(os.path.join(RES,"applicability.csv"),index=False)
    print(f"computed chemical overlap for {len(df)} pairs\n")

    print("=== marginal association with transfer benefit (Spearman) ===")
    for v,lab in [("distance","phylogenetic distance"),("coverage","chemical coverage"),
                  ("mean_max_sim","mean max Tanimoto"),("scaffold_jaccard","scaffold Jaccard"),
                  ("base","target-only baseline (headroom)")]:
        r=spearmanr(df[v],df["delta"])
        print(f"  {lab:34s} rho {r.statistic:+.3f}   p {r.pvalue:.2e}")

    # --- partial effects: all three explanations together ---
    import statsmodels.api as sm
    d=df.copy()
    d["same_clade"]=(d["distance"]==0).astype(float)
    Xm=sm.add_constant(d[["same_clade","coverage","base"]].astype(float))
    m=sm.OLS(d["delta"].astype(float),Xm).fit()
    print("\n=== all three together (OLS on mean delta per pair) ===")
    print(f"{'term':26s}{'coef':>10}{'std err':>10}{'t':>8}{'p':>10}")
    print("-"*64)
    for k in Xm.columns:
        print(f"{k:26s}{m.params[k]:>10.4f}{m.bse[k]:>10.4f}{m.tvalues[k]:>8.2f}{m.pvalues[k]:>10.4f}")
    print(f"R² = {m.rsquared:.3f}   n = {int(m.nobs)}")

    print("\n=== the asymmetry, re-examined ===")
    mtb="Mycobacterium tuberculosis"
    if mtb in set(df["donor"]):
        asd=df[df["donor"]==mtb]
        print(f"  M. tb AS DONOR   : delta {asd['delta'].mean():+.4f}  "
              f"coverage of targets {asd['coverage'].mean():.3f}")
    oth=df[df["donor"]!=mtb]
    print(f"  all other donors : delta {oth['delta'].mean():+.4f}  "
          f"coverage {oth['coverage'].mean():.3f}")
    print("\n  coverage by donor (how much of a target's chemistry a donor spans):")
    cv=df.groupby("donor")["coverage"].mean().sort_values()
    for k,v in list(cv.items())[:5]:  print(f"    {k:30s} {v:.3f}   (narrowest)")
    for k,v in list(cv.items())[-3:]: print(f"    {k:30s} {v:.3f}   (broadest)")
    json.dump(dict(spearman_coverage=float(spearmanr(df['coverage'],df['delta']).statistic),
                   spearman_distance=float(spearmanr(df['distance'],df['delta']).statistic),
                   spearman_base=float(spearmanr(df['base'],df['delta']).statistic),
                   ols_r2=float(m.rsquared),
                   ols={k:[float(m.params[k]),float(m.pvalues[k])] for k in Xm.columns}),
              open(os.path.join(RES,"applicability_summary.json"),"w"),indent=2)
    print("\nwrote results/applicability.csv, applicability_summary.json")

if __name__=="__main__":
    main()
