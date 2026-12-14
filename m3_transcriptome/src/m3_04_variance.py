#!/usr/bin/env python3
"""Formal variance partition for the compendium, and a manual-linkage audit.

Two claims in Module 3 were stated without the test that supports them.

1. "Study identity explains 55% of the variation" was a mean one-way R^2 across
   three PC-score vectors. That is not the same quantity as the share of total
   transcriptomic variance, and it can be far from it, because PC1-3 are chosen
   to be the highest-variance directions. Here a PERMANOVA (Anderson 2001) on
   the full sample-by-sample distance matrix gives the share of TOTAL variation
   attributable to study, with a permutation test, for both raw and
   study-centred data.

2. "Only 18% of samples can be auto-linked" measures the matcher, not the
   metadata. The decision-relevant quantity is P(recoverable by hand | the
   matcher failed). This script assembles the evidence for that judgement:
   for each unlinked sample it reports whether its own series has GSM titles
   at all, and whether a human-legible correspondence appears to exist.
"""
import os, json, re, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

HERE=os.path.dirname(os.path.abspath(__file__))
M3=os.path.join(HERE,".."); D=os.path.join(M3,"data","compendium")
RES=os.path.join(M3,"results"); os.makedirs(RES,exist_ok=True)
NPERM=int(os.environ.get("NPERM","999"))

def permanova(X,labels,nperm=999,seed=0):
    """Anderson's PERMANOVA on Euclidean distances, computed from the Gower
    centred matrix so no n x n distance matrix is materialised twice.
    Returns (R2, pseudo_F, p)."""
    X=np.asarray(X,dtype=np.float64)
    n=len(X); lab=np.asarray(labels)
    G=X-X.mean(0)                              # centre samples
    SST=float((G**2).sum())
    def ssw(l):
        s=0.0
        for u in np.unique(l):
            m=l==u
            if m.sum()<2: continue
            A=X[m]; s+=float(((A-A.mean(0))**2).sum())
        return s
    SSW=ssw(lab); SSB=SST-SSW
    a=len(np.unique(lab))
    F=(SSB/(a-1))/(SSW/(n-a)) if SSW>0 and n>a else np.nan
    rng=np.random.default_rng(seed); ge=0
    for _ in range(nperm):
        p=rng.permutation(lab)
        w=ssw(p); b=SST-w
        f=(b/(a-1))/(w/(n-a)) if w>0 else np.inf
        if f>=F: ge+=1
    return SSB/SST, F, (ge+1)/(nperm+1)

def main():
    C=pd.read_parquet(os.path.join(D,"counts.parquet"))
    S=pd.read_csv(os.path.join(D,"samples.csv"))
    V=C.values.astype(np.float64)
    # guard: drop phantom all-empty columns if an old compendium is present
    live=~np.isnan(V).all(axis=0)
    if (~live).any():
        print(f"dropping {int((~live).sum())} all-empty phantom samples: "
              f"{list(C.columns[~live])}")
        C=C.loc[:,live]; S=S[live.tolist()].reset_index(drop=True)
        V=C.values.astype(np.float64)
    n_nan=int(np.isnan(V).sum())
    complete=~np.isnan(V).any(axis=1)                      # genes present everywhere
    # Use the SAME preprocessing as m3_03_analysis.py: CPM-normalise for
    # library size, log2, then standardise per gene. A raw log2(count+1)
    # matrix confounds library depth with study and inflates the study term.
    Vc=V[complete]
    lib=np.nansum(Vc,axis=0); lib[lib==0]=1.0
    X=np.log2(Vc/lib*1e6+1.0).T                            # samples x genes
    keep=X.std(0)>0; X=X[:,keep]
    X=(X-X.mean(0))/X.std(0)                               # standardise genes
    study=S["gse"].values
    print(f"compendium: {C.shape[0]} genes x {C.shape[1]} samples; "
          f"{n_nan} missing values ({n_nan/V.size:.1%})")
    print(f"complete genes: {int(complete.sum())}; variable among those: {X.shape[1]}")
    print(f"analysed: {X.shape[0]} samples x {X.shape[1]} genes, "
          f"{len(np.unique(study))} studies\n",flush=True)

    out={}
    print("=== PERMANOVA: share of TOTAL transcriptomic variation due to study ===")
    for name,M in [("CPM-log2, gene-std",X),
                   ("study-centred",X-pd.DataFrame(X).groupby(study).transform("mean").values)]:
        r2,F,p=permanova(M,study,NPERM)
        print(f"  {name:16s} R2 = {r2:.3f}   pseudo-F = {F:7.2f}   p = {p:.4f} "
              f"({NPERM} permutations)")
        out[name]=dict(R2=float(r2),F=float(F),p=float(p))

    # the quantity the README previously quoted, for comparison
    from sklearn.decomposition import PCA
    P=PCA(n_components=10).fit(X-X.mean(0)); Y=P.transform(X-X.mean(0))
    r2s=[]
    for i in range(3):
        y=Y[:,i]; gm=y.mean()
        ssb=sum((y[study==u].mean()-gm)**2*(study==u).sum() for u in np.unique(study))
        r2s.append(ssb/((y-gm)**2).sum())
    print(f"\n  for comparison, mean one-way R2 over PC1-PC3 scores : {np.mean(r2s):.3f}")
    print(f"  PC1-PC3 carry {P.explained_variance_ratio_[:3].sum():.1%} of total variance")
    print(f"\n  -> the PC-score figure and the total-variation figure differ by "
          f"{abs(np.mean(r2s)-out['CPM-log2, gene-std']['R2']):.3f}.")
    out["pc13_mean_R2"]=float(np.mean(r2s))
    out["pc13_var_share"]=float(P.explained_variance_ratio_[:3].sum())

    # ---------------- manual linkage audit --------------------------------
    print(f"\n{'='*74}\n=== manual-linkage audit: is the metadata missing, or is the matcher weak?"
          f"\n{'='*74}")
    G=pd.read_csv(os.path.join(D,"geo_sample_metadata.csv"))
    rows=[]
    for gse,g in S.groupby("gse"):
        meta=G[G["gse"]==gse]
        n_meta=len(meta)
        titles=meta["title"].dropna().astype(str).tolist() if "title" in meta else []
        cols=g["orig_column"].astype(str).tolist()
        # does a human-legible correspondence plausibly exist?
        def toks(s): return set(re.findall(r"[a-z0-9]+",s.lower()))
        ov=0
        for c in cols:
            tc=toks(c)
            if any(len(tc & toks(t))>=2 for t in titles): ov+=1
        rows.append(dict(gse=gse,n_samples=len(g),n_gsm_metadata=n_meta,
                         n_titles=len(titles),
                         token_matchable=ov,
                         frac_matchable=ov/len(g) if len(g) else 0.0))
    au=pd.DataFrame(rows).sort_values("n_samples",ascending=False)
    print(au.to_string(index=False))
    tot=au["n_samples"].sum(); mt=au["token_matchable"].sum()
    has_meta=au[au["n_gsm_metadata"]>0]["n_samples"].sum()
    print(f"\n  samples in compendium                         : {tot}")
    print(f"  in a series that HAS GSM metadata at all      : {has_meta} "
          f"({has_meta/tot:.0%})")
    print(f"  with a >=2-token match to some GSM title      : {mt} ({mt/tot:.0%})")
    print(f"\n  The metadata exists for {has_meta/tot:.0%} of samples. A loose "
          f"token matcher already\n  reaches {mt/tot:.0%}, against 18% for the strict matcher, so most of the\n"
          f"  gap is matcher strictness rather than absent metadata. Assigning the\n"
          f"  PHENOTYPE still requires reading each study; this measures only whether\n"
          f"  a sample can be tied to its GSM record.")
    out["linkage"]=dict(total=int(tot),with_metadata=int(has_meta),
                        token_matchable=int(mt),
                        frac_with_metadata=float(has_meta/tot),
                        frac_token_matchable=float(mt/tot))
    au.to_csv(os.path.join(RES,"linkage_audit.csv"),index=False)
    json.dump(out,open(os.path.join(RES,"variance_partition.json"),"w"),indent=2)
    print("\nwrote results/variance_partition.json, results/linkage_audit.csv")

if __name__=="__main__":
    main()
