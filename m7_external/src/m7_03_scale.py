#!/usr/bin/env python3
"""Module 14c - is the document-disjoint collapse about C. auris, or about scale?

Module 14 found C. auris falls from ~0.85 (scaffold-disjoint) to ~0.37
(document-disjoint). Module 14b found that organisms with thousands of
compounds across thousands of documents fall by only 0.05-0.10 and stay well
above chance. Those are not the same phenomenon, and the difference is
confounded with species.

This decides it by controlled subsampling. A data-rich organism is cut down to
C. auris dimensions -- the same number of compounds drawn from the same number
of source documents -- and both splits are re-run. If the collapse reproduces,
it is a property of the DATA REGIME (few compounds, few publications, so a
held-out publication is a held-out chemical series), not of C. auris.

A size ladder is run as well, so the relationship between corpus size and the
optimism of scaffold-disjoint validation can be read off directly.
"""
import os, json, glob, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from collections import defaultdict
from scipy import stats
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

HERE=os.path.dirname(os.path.abspath(__file__))
M7=os.path.join(HERE,".."); ROOT=os.path.join(M7,"..")
RES=os.path.join(M7,"results"); M5=os.path.join(ROOT,"m5_crosskingdom","data")
REPS=int(os.environ.get("REPS","10")); NPOOL=int(os.environ.get("NPOOL","8000"))
# (n_documents, approximate n_compounds) rungs; the last matches C. auris
LADDER=[(300,2000),(150,1000),(80,500),(33,213)]
HOSTS=os.environ.get("HOSTS","Candida albicans,Escherichia coli,Mycobacterium tuberculosis").split(",")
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
        m=lgb.LGBMClassifier(**{**P,"random_state":seed})
        m.fit(Xc,yc,sample_weight=np.concatenate([np.ones(len(yp)),np.full(len(yt),w)]))
    return roc_auc_score(yte,m.predict_proba(Xte)[:,1])

def main():
    z=np.load(os.path.join(M5,"features.npz"),allow_pickle=True)
    X=z["F"].astype(np.float32); smi=z["smiles"]; scaf=z["scaffold"]
    idx={s:i for i,s in enumerate(smi)}
    act=pd.read_parquet(os.path.join(M5,"activity.parquet"))
    act=act[act.std_smiles.isin(idx)].copy()
    act["fi"]=act.std_smiles.map(idx); act["scaffold"]=act.fi.map(lambda i: scaf[i])
    # compound -> source documents, rebuilt exactly as in 14b
    cache_p=os.path.join(RES,"smi_docs.json")
    if os.path.exists(cache_p):
        dm=json.load(open(cache_p))
    else:
        import importlib.util
        spec=importlib.util.spec_from_file_location("prep",
             os.path.join(ROOT,"src","02_prepare.py"))
        prep=importlib.util.module_from_spec(spec); spec.loader.exec_module(prep)
        files=glob.glob(os.path.join(ROOT,"data","raw","*.jsonl"))+ \
              glob.glob(os.path.join(ROOT,"m4_bacteria","data","*.jsonl"))
        print(f"building compound -> document map from {len(files)} raw files ...",flush=True)
        dm=defaultdict(set); cache={}
        for f in files:
            for line in open(f):
                line=line.strip()
                if not line: continue
                try: r=json.loads(line)
                except Exception: continue
                cs=r.get("canonical_smiles"); d=r.get("document_chembl_id")
                if not cs or not d: continue
                if cs not in cache: cache[cs]=prep.standardize(cs)[0]
                sm=cache[cs]
                if sm: dm[sm].add(d)
        dm={k:sorted(v) for k,v in dm.items()}
        json.dump(dm,open(cache_p,"w"))
        print(f"  {len(dm)} compounds carry documents",flush=True)
    act["docs"]=act.std_smiles.map(lambda s: set(dm.get(s,[])))

    rows=[]
    for host in HOSTS:
        tg_all=act[act.target_organism==host].drop_duplicates("std_smiles").reset_index(drop=True)
        tg_all=tg_all[tg_all.docs.map(len)>0].reset_index(drop=True)
        ot=act[act.target_organism!=host]
        pool_all=(ot.groupby("std_smiles").agg(active=("active","max"),fi=("fi","first"),
                  scaffold=("scaffold","first"),docs=("docs","first")).reset_index())
        alldocs=sorted({d for D in tg_all.docs for d in D})
        print(f"\n=== {host}: {len(tg_all)} compounds, {len(alldocs)} documents ===",flush=True)
        for ndoc,ncpd in LADDER:
            if len(alldocs)<ndoc*1.2: continue
            for rep in range(REPS):
                rng=np.random.default_rng(5000+rep)
                docs=set(rng.choice(alldocs,ndoc,replace=False))
                sub=tg_all[tg_all.docs.map(lambda S: bool(S & docs))]
                if len(sub)>ncpd: sub=sub.sample(ncpd,random_state=rep)
                sub=sub.reset_index(drop=True)
                sdocs=sorted({d for D in sub.docs for d in D})
                if len(sub)<80 or len(sdocs)<8 or sub.active.nunique()<2: continue
                for mode in ("scaffold","document"):
                    if mode=="scaffold":
                        tri,tei=split_groups(sub.scaffold.tolist(),.3,700+rep)
                        tr,te=sub.iloc[tri],sub.iloc[tei]; strip=set()
                    else:
                        r2=np.random.default_rng(900+rep); D=list(sdocs); r2.shuffle(D)
                        strip=set(D[:max(2,int(round(len(D)*.3)))])
                        m=sub.docs.map(lambda S: bool(S & strip)).values
                        tr,te=sub[~m],sub[m]
                    if len(te)<15 or te.active.nunique()<2 or tr.active.nunique()<2: continue
                    keep=~pool_all.scaffold.isin(set(te.scaffold))
                    if strip: keep&=~pool_all.docs.map(lambda D: bool(D & strip))
                    pool=pool_all[keep]
                    if len(pool)>NPOOL: pool=pool.sample(NPOOL,random_state=rep)
                    rows.append(dict(host=host,ndoc_target=ndoc,ncpd_target=ncpd,
                        n_cpd=len(sub),n_doc=len(sdocs),mode=mode,rep=rep,
                        n_test=len(te),pos=float(te.active.mean()),
                        target_only=fit_auc(X[tr.fi.values],tr.active.values,
                                            X[te.fi.values],te.active.values,rep),
                        pooled=fit_auc(X[tr.fi.values],tr.active.values,
                                       X[te.fi.values],te.active.values,rep,
                                       X[pool.fi.values],pool.active.values)))
            d=pd.DataFrame([r for r in rows if r["host"]==host and r["ndoc_target"]==ndoc])
            if len(d):
                s_=d[d["mode"]=="scaffold"]; c_=d[d["mode"]=="document"]
                print(f"  {ndoc:>4} docs / ~{ncpd:>4} cpds (actual {d.n_cpd.mean():.0f}): "
                      f"scaffold t={s_.target_only.mean():.3f} | document t={c_.target_only.mean():.3f} "
                      f"| drop {s_.target_only.mean()-c_.target_only.mean():+.3f} "
                      f"| pool@doc {c_.pooled.mean()-c_.target_only.mean():+.3f}",flush=True)

    df=pd.DataFrame(rows); df.to_csv(os.path.join(RES,"scale_ladder.csv"),index=False)
    g=df.groupby(["host","ndoc_target","mode"])[["target_only","pooled"]].mean().unstack()
    g.columns=[f"{a}_{b}" for a,b in g.columns]
    g["drop"]=g.target_only_scaffold-g.target_only_document
    g["pool_gain_doc"]=g.pooled_document-g.target_only_document
    print(f"\n{'='*92}\nSIZE LADDER — how optimistic is scaffold-disjoint validation?\n{'='*92}")
    print(f"{'host':30s}{'docs':>6}{'scaf t':>9}{'doc t':>9}{'drop':>9}{'pool@doc':>11}")
    print("-"*92)
    for (h,n),r in g.iterrows():
        print(f"{h[:30]:30s}{n:>6}{r.target_only_scaffold:>9.3f}"
              f"{r.target_only_document:>9.3f}{r['drop']:>+9.3f}{r.pool_gain_doc:>+11.3f}")
    print("-"*92)
    print("  C. auris, for comparison        33    0.851    0.341   +0.510     +0.244")
    x=g.index.get_level_values(1).values.astype(float)
    r,p=stats.pearsonr(np.log10(x),g["drop"].values)
    print(f"\n  drop vs log10(n documents): r = {r:+.3f}, p = {p:.4f}")
    g.round(4).to_csv(os.path.join(RES,"scale_summary.csv"))
    print("\nwrote results/scale_ladder.csv, scale_summary.csv")

if __name__=="__main__":
    main()
