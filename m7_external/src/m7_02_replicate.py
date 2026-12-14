#!/usr/bin/env python3
"""Module 14b - is the document-disjoint collapse a C. auris quirk, or ChEMBL?

Module 14 found that for C. auris, separating publications between train and
test drops ROC-AUC from ~0.85 (scaffold-disjoint, the field standard) to
~0.34-0.41 - below chance - and that cross-organism pooling, worthless under
scaffold-disjoint evaluation, becomes worth +0.244.

If that is a property of how ChEMBL is assembled rather than of C. auris, it
should reproduce across unrelated pathogens. This runs the identical
comparison on every organism in the 26-organism cross-kingdom panel with
enough compounds and enough source documents, holding everything else fixed.

For each target, the SAME model and the SAME donor pool are evaluated under:
  scaffold-disjoint   Bemis-Murcko groups split (what Modules 1-13 used)
  document-disjoint   source publications split, donor pool stripped of
                      compounds measured in any test document
"""
import os, json, glob, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from collections import defaultdict
from scipy import stats
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

HERE=os.path.dirname(os.path.abspath(__file__))
M7=os.path.join(HERE,".."); ROOT=os.path.join(M7,"..")
RES=os.path.join(M7,"results"); os.makedirs(RES,exist_ok=True)
M5=os.path.join(ROOT,"m5_crosskingdom","data")
REPS=int(os.environ.get("REPS","6")); NPOOL=int(os.environ.get("NPOOL","8000"))
MIN_CPD=int(os.environ.get("MIN_CPD","400")); MIN_DOC=int(os.environ.get("MIN_DOC","30"))
RHO=0.8
P=dict(objective="binary",learning_rate=.05,num_leaves=63,min_child_samples=20,
       subsample=.8,subsample_freq=1,colsample_bytree=.6,reg_lambda=1.,
       n_estimators=300,verbose=-1,n_jobs=-1)

def split_groups(groups,frac,seed):
    g=defaultdict(list)
    for i,s in enumerate(groups): g[s].append(i)
    k=list(g.keys()); np.random.default_rng(seed).shuffle(k)
    tgt=int(round(len(groups)*frac)); te=[]
    for kk in k:
        if len(te)>=tgt: break
        te.extend(g[kk])
    te=set(te)
    return np.array([i for i in range(len(groups)) if i not in te]),np.array(sorted(te))

def fit_auc(Xt,yt,Xte,yte,seed,Xp=None,yp=None):
    if Xp is None:
        m=lgb.LGBMClassifier(**{**P,"random_state":seed}); m.fit(Xt,yt)
    else:
        Xc=np.vstack([Xp,Xt]); yc=np.concatenate([yp,yt])
        w=(RHO/(1-RHO))*(len(yp)/max(len(yt),1))
        sw=np.concatenate([np.ones(len(yp)),np.full(len(yt),w)])
        m=lgb.LGBMClassifier(**{**P,"random_state":seed}); m.fit(Xc,yc,sample_weight=sw)
        Xte_=Xte
    return roc_auc_score(yte,m.predict_proba(Xte)[:,1])

def load_docs():
    """compound SMILES are not in the raw files; map molecule_chembl_id -> docs,
    then molecule_chembl_id -> std_smiles via the curated fungal records and a
    fresh pass over the raw jsonl for the rest."""
    import gzip
    m2d=defaultdict(set); m2org=defaultdict(set)
    files=glob.glob(os.path.join(ROOT,"data","raw","*.jsonl"))+ \
          glob.glob(os.path.join(ROOT,"m4_bacteria","data","*.jsonl"))
    for f in files:
        for line in open(f):
            line=line.strip()
            if not line: continue
            try: r=json.loads(line)
            except Exception: continue
            m=r.get("molecule_chembl_id"); d=r.get("document_chembl_id")
            if m and d: m2d[m].add(d)
    return m2d,files

def main():
    z=np.load(os.path.join(M5,"features.npz"),allow_pickle=True)
    X=z["F"].astype(np.float32); smi=z["smiles"]; scaf=z["scaffold"]
    idx={s:i for i,s in enumerate(smi)}
    act=pd.read_parquet(os.path.join(M5,"activity.parquet"))
    act=act[act.std_smiles.isin(idx)].copy()
    act["fi"]=act.std_smiles.map(idx); act["scaffold"]=act.fi.map(lambda i: scaf[i])
    print(f"panel: {len(act)} pairs, {act.std_smiles.nunique()} compounds, "
          f"{act.target_organism.nunique()} organisms",flush=True)

    print("building molecule -> document map from raw ChEMBL ...",flush=True)
    m2d,files=load_docs()
    print(f"  {len(files)} raw files, {len(m2d)} molecules with documents",flush=True)

    # molecule_chembl_id -> std_smiles, rebuilt from the raw files we already read
    import importlib.util
    spec=importlib.util.spec_from_file_location("prep",os.path.join(ROOT,"src","02_prepare.py"))
    prep=importlib.util.module_from_spec(spec); spec.loader.exec_module(prep)
    mol2smi={}
    cache={}
    for f in files:
        for line in open(f):
            line=line.strip()
            if not line: continue
            try: r=json.loads(line)
            except Exception: continue
            m=r.get("molecule_chembl_id"); cs=r.get("canonical_smiles")
            if not m or not cs or m in mol2smi: continue
            if cs not in cache: cache[cs]=prep.standardize(cs)[0]
            s=cache[cs]
            if s: mol2smi[m]=s
    smi2docs=defaultdict(set)
    for m,D in m2d.items():
        s=mol2smi.get(m)
        if s: smi2docs[s]|=D
    print(f"  {len(smi2docs)} standardized compounds carry documents",flush=True)
    act["docs"]=act.std_smiles.map(lambda s: smi2docs.get(s,set()))

    # eligible targets
    cnt=act.groupby("target_organism").agg(
        n=("std_smiles","nunique"),
        ndoc=("docs",lambda S:len({d for D in S for d in D})),
        pos=("active","mean"))
    elig=cnt[(cnt.n>=MIN_CPD)&(cnt.ndoc>=MIN_DOC)&(cnt.pos>0.05)&(cnt.pos<0.95)]
    elig=elig.sort_values("n",ascending=False)
    print(f"\neligible targets (>={MIN_CPD} cpds, >={MIN_DOC} docs): {len(elig)}")
    print(elig.round(3).to_string())

    rows=[]
    for org in elig.index:
        tg=act[act.target_organism==org].drop_duplicates("std_smiles").reset_index(drop=True)
        ot=act[act.target_organism!=org]
        pool_all=(ot.groupby("std_smiles").agg(active=("active","max"),fi=("fi","first"),
                  scaffold=("scaffold","first"),docs=("docs","first")).reset_index())
        docs=sorted({d for D in tg.docs for d in D})
        for mode in ("scaffold","document"):
            for rep in range(REPS):
                if mode=="scaffold":
                    tri,tei=split_groups(tg.scaffold.tolist(),0.3,700+rep)
                    tr,te=tg.iloc[tri],tg.iloc[tei]; strip=set()
                else:
                    rng=np.random.default_rng(900+rep); D=list(docs); rng.shuffle(D)
                    strip=set(D[:max(3,int(round(len(D)*0.3)))])
                    m=tg.docs.map(lambda S: bool(S & strip)).values
                    tr,te=tg[~m],tg[m]
                if len(te)<25 or len(set(te.active))<2 or len(set(tr.active))<2: continue
                keep=~pool_all.scaffold.isin(set(te.scaffold))
                if strip: keep&=~pool_all.docs.map(lambda D: bool(D & strip))
                pool=pool_all[keep]
                if len(pool)>NPOOL: pool=pool.sample(NPOOL,random_state=rep)
                Xt,yt=X[tr.fi.values],tr.active.values
                Xte,yte=X[te.fi.values],te.active.values
                Xp,yp=X[pool.fi.values],pool.active.values
                rows.append(dict(organism=org,mode=mode,rep=rep,
                    n_train=len(tr),n_test=len(te),pos=float(te.active.mean()),
                    target_only=fit_auc(Xt,yt,Xte,yte,rep),
                    pooled=fit_auc(Xt,yt,Xte,yte,rep,Xp,yp)))
        d=pd.DataFrame([r for r in rows if r["organism"]==org])
        if len(d):
            sc=d[d["mode"]=="scaffold"]; dc=d[d["mode"]=="document"]
            print(f"  {org[:34]:34s} scaffold t={sc.target_only.mean():.3f} "
                  f"p={sc.pooled.mean():.3f} | document t={dc.target_only.mean():.3f} "
                  f"p={dc.pooled.mean():.3f} | drop {sc.target_only.mean()-dc.target_only.mean():+.3f}",
                  flush=True)

    df=pd.DataFrame(rows); df.to_csv(os.path.join(RES,"replicate_splits.csv"),index=False)
    g=df.groupby(["organism","mode"])[["target_only","pooled"]].mean().unstack()
    g.columns=[f"{a}_{b}" for a,b in g.columns]
    g["drop_target"]=g["target_only_scaffold"]-g["target_only_document"]
    g["pool_gain_scaffold"]=g["pooled_scaffold"]-g["target_only_scaffold"]
    g["pool_gain_document"]=g["pooled_document"]-g["target_only_document"]
    g=g.sort_values("drop_target",ascending=False)
    print(f"\n{'='*104}\nSCAFFOLD-DISJOINT vs DOCUMENT-DISJOINT, {len(g)} organisms\n{'='*104}")
    print(f"{'organism':32s}{'scaf t':>9}{'scaf p':>9}{'doc t':>9}{'doc p':>9}"
          f"{'drop':>9}{'pool@scaf':>11}{'pool@doc':>10}")
    print("-"*104)
    for o,r in g.iterrows():
        print(f"{o[:32]:32s}{r.target_only_scaffold:>9.3f}{r.pooled_scaffold:>9.3f}"
              f"{r.target_only_document:>9.3f}{r.pooled_document:>9.3f}"
              f"{r.drop_target:>+9.3f}{r.pool_gain_scaffold:>+11.3f}{r.pool_gain_document:>+10.3f}")
    print("-"*104)
    print(f"{'MEAN':32s}{g.target_only_scaffold.mean():>9.3f}{g.pooled_scaffold.mean():>9.3f}"
          f"{g.target_only_document.mean():>9.3f}{g.pooled_document.mean():>9.3f}"
          f"{g.drop_target.mean():>+9.3f}{g.pool_gain_scaffold.mean():>+11.3f}"
          f"{g.pool_gain_document.mean():>+10.3f}")
    print(f"\n  target-only drop, scaffold -> document : {g.drop_target.mean():+.3f} "
          f"(Wilcoxon p = {stats.wilcoxon(g.target_only_scaffold,g.target_only_document).pvalue:.4f}, "
          f"{int((g.drop_target>0).sum())}/{len(g)} organisms)")
    print(f"  pool gain under scaffold-disjoint      : {g.pool_gain_scaffold.mean():+.3f} "
          f"(p = {stats.wilcoxon(g.pooled_scaffold,g.target_only_scaffold).pvalue:.4f})")
    print(f"  pool gain under document-disjoint      : {g.pool_gain_document.mean():+.3f} "
          f"(p = {stats.wilcoxon(g.pooled_document,g.target_only_document).pvalue:.4f})")
    g.round(4).to_csv(os.path.join(RES,"replicate_summary.csv"))
    print("\nwrote results/replicate_{splits,summary}.csv")

if __name__=="__main__":
    main()
