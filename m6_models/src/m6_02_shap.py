#!/usr/bin/env python3
"""M6 step 2 - SHAP: what does the model use, and does the transfer pool change it?

Two questions worth asking of a transfer model:
  1. Which substructures drive the C. auris activity prediction? ECFP bits are
     mapped back to the atom environments that set them, so the answer is
     chemistry rather than bit indices.
  2. Does adding the cross-species pool change WHICH features the model relies
     on, or only how confidently it uses the same ones? If the ranking barely
     moves, the pool is acting as a regulariser rather than contributing new
     structure-activity information - which is what the transfer results imply.
"""
import json, os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from collections import defaultdict, Counter
import lightgbm as lgb, shap
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, Draw
RDLogger.DisableLog("rdApp.*")
from scipy.stats import spearmanr

HERE=os.path.dirname(os.path.abspath(__file__)); M6=os.path.join(HERE,"..")
ROOT=os.path.join(M6,".."); RES=os.path.join(M6,"results"); os.makedirs(RES,exist_ok=True)
PROC=os.path.join(ROOT,"data","proc")
AURIS="Candidozyma auris"; NB=2048; W=400.0; FRAC=0.3; SEED=1000
DESC=["MolWt","MolLogP","TPSA","NumHDonors","NumHAcceptors","NumRotatableBonds",
      "RingCount","NumAromaticRings","FractionCSP3","HeavyAtomCount",
      "NHOHCount","NOCount","NumHeteroatoms","qed","BertzCT"]
P=dict(objective="binary",learning_rate=0.05,num_leaves=48,min_child_samples=15,
       subsample=0.8,subsample_freq=1,colsample_bytree=0.6,n_estimators=400,
       verbose=-1,random_state=0,n_jobs=-1)

def scaffold_split(sc,frac,seed):
    g=defaultdict(list)
    for i,s in enumerate(sc): g[s].append(i)
    k=list(g.keys()); np.random.default_rng(seed).shuffle(k)
    tgt=int(round(len(sc)*frac)); te=[]
    for kk in k:
        if len(te)>=tgt: break
        te.extend(g[kk])
    te=set(te)
    return np.array([i for i in range(len(sc)) if i not in te]),np.array(sorted(te))

def bit_substructures(smiles_list, bits_wanted):
    """Map ECFP bit -> the atom environments (as SMILES) that switch it on."""
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=NB)
    env=defaultdict(Counter)
    for smi in smiles_list:
        m=Chem.MolFromSmiles(smi)
        if m is None: continue
        ao=rdFingerprintGenerator.AdditionalOutput(); ao.AllocateBitInfoMap()
        gen.GetFingerprint(m,additionalOutput=ao)
        bi=ao.GetBitInfoMap()
        for b in bits_wanted:
            if b not in bi: continue
            for (atom,rad) in bi[b]:
                try:
                    if rad==0:
                        frag=m.GetAtomWithIdx(atom).GetSymbol()
                    else:
                        amap={}
                        sub=Chem.PathToSubmol(m,Chem.FindAtomEnvironmentOfRadiusN(m,rad,atom),
                                              atomMap=amap)
                        frag=Chem.MolToSmiles(sub) or "?"
                    env[b][frag]+=1
                except Exception: pass
    return {b:(c.most_common(1)[0][0] if c else "?") for b,c in env.items()}

def main():
    act=pd.read_parquet(os.path.join(PROC,"activity.parquet"))
    z=np.load(os.path.join(PROC,"features.npz"),allow_pickle=True)
    X=np.hstack([z["fps"].astype(np.float32),np.nan_to_num(z["desc"],nan=0.,posinf=0.,neginf=0.)])
    smiles=z["smiles"]; idx={s:i for i,s in enumerate(smiles)}; scaf=z["scaffold"]
    names=[f"bit_{i}" for i in range(NB)]+DESC[:X.shape[1]-NB]
    act=act[act["std_smiles"].isin(idx)].copy()
    act["fi"]=act["std_smiles"].map(idx); act["scaffold"]=act["fi"].map(lambda i: scaf[i])
    au=act[act["target_organism"]==AURIS].drop_duplicates("std_smiles").reset_index(drop=True)
    ot=(act[act["target_organism"]!=AURIS].groupby("std_smiles")
          .agg(active=("active","max"),fi=("fi","first"),scaffold=("scaffold","first")).reset_index())

    tri,tei=scaffold_split(au["scaffold"].tolist(),FRAC,SEED)
    tr,te=au.iloc[tri],au.iloc[tei]; tsc=set(te["scaffold"])
    pool=ot[~ot["scaffold"].isin(tsc)]
    Xte=X[te["fi"].values]; yte=te["active"].values
    Xa=X[tr["fi"].values]; ya=tr["active"].values
    Xb=X[pool["fi"].values]; yb=pool["active"].values
    print(f"train {len(ya)} auris | pool {len(yb)} | test {len(yte)}")

    out={}
    for arm,(Xt,yt,w) in {
            "target only":(Xa,ya,None),
            "pooled (w=400)":(np.vstack([Xb,Xa]),np.concatenate([yb,ya]),
                              np.concatenate([np.ones(len(yb)),np.full(len(ya),W)]))}.items():
        m=lgb.LGBMClassifier(**P); m.fit(Xt,yt,sample_weight=w)
        ex=shap.TreeExplainer(m)
        sv=ex.shap_values(Xte)
        if isinstance(sv,list): sv=sv[1]
        out[arm]=dict(model=m,shap=sv,imp=np.abs(sv).mean(axis=0))
        print(f"  {arm}: SHAP computed on {Xte.shape[0]} test compounds")

    a,b="target only","pooled (w=400)"
    ia,ib=out[a]["imp"],out[b]["imp"]
    rho=spearmanr(ia,ib).statistic
    topa=set(np.argsort(-ia)[:50]); topb=set(np.argsort(-ib)[:50])
    print(f"\n=== does the pool change WHAT the model uses? ===")
    print(f"  Spearman of |SHAP| across all {len(ia)} features: {rho:+.3f}")
    print(f"  overlap of top-50 features: {len(topa&topb)}/50")
    # descriptor block vs fingerprint block
    for arm in (a,b):
        imp=out[arm]["imp"]; tot=imp.sum()
        print(f"  {arm:16s} descriptors carry {imp[NB:].sum()/tot:.1%} of total |SHAP|")

    # top features with substructure mapping
    rows=[]
    tr_smiles=[smiles[i] for i in tr["fi"].values]
    bits=[i for i in np.argsort(-ib)[:40] if i<NB]
    submap=bit_substructures(tr_smiles,set(bits))
    for arm in (a,b):
        imp=out[arm]["imp"]
        for r,j in enumerate(np.argsort(-imp)[:20],1):
            rows.append(dict(arm=arm,rank=r,feature=names[j],
                             mean_abs_shap=float(imp[j]),
                             kind="descriptor" if j>=NB else "ECFP bit",
                             substructure=submap.get(j,"") if j<NB else ""))
    t=pd.DataFrame(rows); t.to_csv(os.path.join(RES,"shap_top_features.csv"),index=False)
    print(f"\n=== top 12 features, pooled model ===")
    sub=t[t.arm==b].head(12)
    for _,r in sub.iterrows():
        extra=f"  ~ {r['substructure']}" if r["substructure"] else ""
        print(f"  {r['rank']:>2}. {r['feature']:<22s} |SHAP| {r['mean_abs_shap']:.4f}  "
              f"[{r['kind']}]{extra}")
    np.savez_compressed(os.path.join(RES,"shap_values.npz"),
                        shap_target=out[a]["shap"],shap_pooled=out[b]["shap"],
                        Xte=Xte,yte=yte,names=np.array(names,dtype=object),
                        imp_target=ia,imp_pooled=ib)
    json.dump(dict(spearman_importance=float(rho),top50_overlap=int(len(topa&topb)),
                   desc_share_target=float(ia[NB:].sum()/ia.sum()),
                   desc_share_pooled=float(ib[NB:].sum()/ib.sum())),
              open(os.path.join(RES,"shap_summary.json"),"w"),indent=2)
    print("\nwrote results/shap_top_features.csv, shap_values.npz, shap_summary.json")

if __name__=="__main__":
    main()
