#!/usr/bin/env python3
"""M3 step 3 - compendium QC, study-structure quantification, and power analysis.

Outputs the evidence for the module's central claim: the public C. auris
transcriptome corpus is large in samples but tiny in independent labelled units,
and we quantify how many units a resistance classifier would actually need.
"""
import json, os, re, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE=os.path.dirname(os.path.abspath(__file__))
COMP=os.path.join(HERE,"..","data","compendium")
RES=os.path.join(HERE,"..","results"); os.makedirs(RES,exist_ok=True)
rng=np.random.default_rng(0)

def cpm_log(X):
    lib=X.sum(axis=0).replace(0,np.nan)
    return np.log2(X.div(lib,axis=1)*1e6+1)

def collapse_replicates(names):
    """Strip replicate suffixes so we can count INDEPENDENT biological units."""
    out=[]
    for n in names:
        s=str(n)
        s=re.sub(r'[\s_\-\.]*(biol(ogical)?[\s_]*)?(rep(licate)?|r)[\s_\-\.]*\d+$','',s,flags=re.I)
        s=re.sub(r'[\s_\-\.]*\d+$','',s)
        out.append(s.strip(" _-.").lower())
    return out

def main():
    X=pd.read_parquet(os.path.join(COMP,"counts.parquet"))
    sm=pd.read_csv(os.path.join(COMP,"samples.csv"))
    print(f"compendium: {X.shape[0]} genes x {X.shape[1]} samples")

    # ---------- QC ----------
    lib=X.sum(axis=0); det=(X>0).sum(axis=0)
    qc=pd.DataFrame({"sample":X.columns,"lib_size":lib.values,"genes_detected":det.values})
    qc["gse"]=[s.split("|")[0] for s in qc["sample"]]
    qc.to_csv(os.path.join(RES,"qc.csv"),index=False)
    print(f"library size  median {lib.median():,.0f}  range {lib.min():,.0f}-{lib.max():,.0f}")
    print(f"genes detected median {det.median():,.0f}")
    keep=(X>0).sum(axis=1)>=0.2*X.shape[1]
    Xf=X[keep]
    print(f"genes kept (detected in >=20% samples): {Xf.shape[0]}")

    L=cpm_log(Xf).dropna(axis=1,how="all").fillna(0)
    sm=sm[sm["sample"].isin(L.columns)].reset_index(drop=True)

    # ---------- study structure ----------
    Z=StandardScaler().fit_transform(L.T.values)
    p=PCA(n_components=min(10,Z.shape[0]-1),random_state=0).fit(Z)
    pcs=p.transform(Z)
    study=sm.set_index("sample").loc[L.columns,"gse"].values
    # variance explained by study, per PC (one-way ANOVA R^2)
    rows=[]
    for i in range(pcs.shape[1]):
        y=pcs[:,i]; gm=y.mean()
        ssb=sum(len(y[study==s])*(y[study==s].mean()-gm)**2 for s in np.unique(study))
        r2=ssb/((y-gm)**2).sum()
        rows.append(dict(PC=i+1,var_explained=p.explained_variance_ratio_[i],study_R2=r2))
    pcdf=pd.DataFrame(rows); pcdf.to_csv(os.path.join(RES,"pca_study_structure.csv"),index=False)
    print("\n=== how much of the compendium's variance is study-of-origin? ===")
    print(pcdf.head(5).round(3).to_string(index=False))
    print(f"PC1-3 mean study R^2: {pcdf.head(3)['study_R2'].mean():.2f}")

    # study-centred version (naive batch correction)
    Lc=L.copy()
    for s in np.unique(study):
        cols=L.columns[study==s]
        Lc[cols]=L[cols].sub(L[cols].mean(axis=1),axis=0)
    Zc=StandardScaler().fit_transform(Lc.T.values)
    pc2=PCA(n_components=min(10,Zc.shape[0]-1),random_state=0).fit(Zc)
    pcs2=pc2.transform(Zc)
    r2c=[]
    for i in range(3):
        y=pcs2[:,i]; gm=y.mean()
        ssb=sum(len(y[study==s])*(y[study==s].mean()-gm)**2 for s in np.unique(study))
        r2c.append(ssb/((y-gm)**2).sum())
    print(f"after study-centering, PC1-3 mean study R^2: {np.mean(r2c):.2f}")
    np.savez_compressed(os.path.join(RES,"pca.npz"),pcs=pcs,pcs2=pcs2,study=study,
                        var=p.explained_variance_ratio_,var2=pc2.explained_variance_ratio_)

    # ---------- can GEO metadata even be linked to the matrices? ----------
    gm_meta=pd.read_csv(os.path.join(COMP,"geo_sample_metadata.csv"))
    def norm(x): return re.sub(r'[^a-z0-9]','',str(x).lower())
    lrows=[]
    for gse,grp in gm_meta.groupby("gse"):
        cols={c.split("|",1)[1] for c in X.columns if c.startswith(gse+"|")}
        if not cols: continue
        t={norm(x) for x in grp["title"].astype(str)}
        cn={norm(c) for c in cols}
        exact=len(t & cn)
        fuzzy=sum(1 for c in cn if any(c in x or x in c for x in t if len(x)>3))
        n_units=pd.Series(collapse_replicates(grp["title"])).nunique()
        lrows.append(dict(gse=gse,matrix_cols=len(cols),geo_samples=len(grp),
                          linked=max(exact,fuzzy),geo_units=n_units))
    ld=pd.DataFrame(lrows)
    # This table counts GEO sample titles after suffix removal, in descending
    # order of GEO sample count. Matrix columns have a separate denominator.
    units=(ld[["gse","geo_samples","geo_units"]]
           .rename(columns={"geo_samples":"n_samples","geo_units":"n_units"})
           .sort_values("n_samples",ascending=False))
    units.to_csv(os.path.join(RES,"independent_units.csv"),index=False)
    ld=ld.sort_values("matrix_cols",ascending=False)
    ld.to_csv(os.path.join(RES,"metadata_linkage.csv"),index=False)
    link_rate=ld["linked"].sum()/ld["matrix_cols"].sum()
    print("\n=== can GEO sample metadata be linked to the expression matrices? ===")
    print(ld.to_string(index=False))
    print(f"auto-linkable: {ld['linked'].sum()}/{ld['matrix_cols'].sum()} ({link_rate:.0%})")
    print("NOTE: GEO sample titles and supplementary-matrix column names are")
    print("      independent naming schemes. Phenotype labels therefore require")
    print("      per-study manual curation - this is the real bottleneck.")

    # ---------- power analysis by simulation (label-free, honest) ----------
    # Real C. auris expression supplies the correlation structure and noise;
    # we inject a differential signal of known effect size into k genes and ask
    # how many INDEPENDENT samples are needed to recover it out-of-sample.
    base=Lc.T.values                       # study-centred, samples x genes
    base=base[~np.isnan(base).any(axis=1)]
    ng=base.shape[1]
    sd=base.std(axis=0); sd[sd==0]=1e-9
    print(f"\n=== power analysis by simulation ({base.shape[0]} samples, {ng} genes) ===")
    print("effect injected into 200 genes; AUC is out-of-sample, 30 repeats")
    curve=[]
    for d in [0.25,0.5,1.0]:
        for n in [8,12,20,30,50,80,120]:
            if n>base.shape[0]-10: break
            aucs=[]
            for rep in range(30):
                r=np.random.default_rng(rep)
                idx=r.permutation(base.shape[0])
                Xs=base[idx].copy()
                y=np.zeros(len(Xs),dtype=int); y[:len(Xs)//2]=1
                y=y[r.permutation(len(y))]
                genes=r.choice(ng,200,replace=False)
                Xs[y==1][:,genes]
                Xs[np.ix_(np.where(y==1)[0],genes)] += d*sd[genes]
                tr=np.arange(n); te=np.arange(n,min(n+60,len(Xs)))
                if len(set(y[tr]))<2 or len(set(y[te]))<2: continue
                m=LogisticRegression(C=0.05,max_iter=3000)
                m.fit(Xs[tr],y[tr])
                aucs.append(roc_auc_score(y[te],m.predict_proba(Xs[te])[:,1]))
            if aucs:
                curve.append(dict(effect_sd=d,n_train=n,auc_mean=float(np.mean(aucs)),
                                  auc_sd=float(np.std(aucs))))
    cdf=pd.DataFrame(curve); cdf.to_csv(os.path.join(RES,"power_curve.csv"),index=False)
    for d in sorted(cdf.effect_sd.unique()):
        sub=cdf[cdf.effect_sd==d]
        line="  ".join(f"n={int(r.n_train)}:{r.auc_mean:.2f}" for r in sub.itertuples())
        print(f"  effect {d} SD   {line}")

    json.dump(dict(genes=int(X.shape[0]),samples=int(X.shape[1]),
                   studies=int(sm["gse"].nunique()),
                   metadata_link_rate=float(link_rate),
                   pc13_study_r2=float(pcdf.head(3)["study_R2"].mean()),
                   pc13_study_r2_centered=float(np.mean(r2c))),
              open(os.path.join(RES,"summary.json"),"w"),indent=2)
    print("\nwrote results/: qc.csv, pca_study_structure.csv, independent_units.csv, power_curve.csv, summary.json")

if __name__=="__main__":
    main()
