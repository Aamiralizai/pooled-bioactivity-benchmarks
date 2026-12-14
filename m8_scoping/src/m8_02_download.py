#!/usr/bin/env python3
"""Download the candidate species, then score each on the criterion that
actually predicts whether a model will generalise.

Module 14 established that what breaks a target is not compound count but the
absence of cross-publication SAR: in C. auris a chemically similar compound
from a DIFFERENT paper agrees on activity 50% of the time (chance), against
~70% in corpora where models generalise. That number is cheap to compute and
it should be checked BEFORE committing to a target, not after.

This downloads every candidate, curates it identically to Module 1, and
reports for each species:
    compounds, documents, compounds per document,
    P(nearest neighbour in the same paper),
    P(labels agree | neighbour in a DIFFERENT paper)    <- the decision number
"""
import json, os, sys, time, importlib.util
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np, pandas as pd, requests
import warnings; warnings.filterwarnings("ignore")

HERE=os.path.dirname(os.path.abspath(__file__))
M8=os.path.join(HERE,".."); ROOT=os.path.join(M8,"..")
RAW=os.path.join(M8,"data","raw"); RES=os.path.join(M8,"results")
os.makedirs(RAW,exist_ok=True); os.makedirs(RES,exist_ok=True)
BASE="https://www.ebi.ac.uk/chembl/api/data"
FIELDS=["molecule_chembl_id","canonical_smiles","standard_type","standard_relation",
        "standard_value","standard_units","assay_chembl_id","assay_description",
        "assay_type","target_organism","document_chembl_id","document_year",
        "data_validity_comment","potential_duplicate","activity_id"]

NEW=["Nakaseomyces glabratus","Pichia kudriavzevii","Aspergillus niger",
     "Aspergillus flavus","Trichophyton mentagrophytes","Trichophyton rubrum",
     "Fusarium oxysporum","Fusarium solani","Talaromyces marneffei",
     "Sporothrix schenckii","Saccharomyces cerevisiae","Microsporum canis",
     "Epidermophyton floccosum","Candida dubliniensis","Aspergillus terreus"]
HAVE={"Candida albicans":"Candida_albicans","Cryptococcus neoformans":"Cryptococcus_neoformans",
      "Aspergillus fumigatus":"Aspergillus_fumigatus","Candida tropicalis":"Candida_tropicalis",
      "Candida parapsilosis":"Candida_parapsilosis","Candidozyma auris":"Candidozyma_auris"}

def get(params,tries=5):
    for i in range(tries):
        try:
            r=requests.get(f"{BASE}/activity",params=params,timeout=180)
            if r.status_code==200: return r.json()
        except Exception: pass
        time.sleep(3*(i+1))
    raise RuntimeError(str(params))

def fetch(org):
    p=os.path.join(RAW,org.replace(" ","_")+".jsonl")
    if os.path.exists(p) and os.path.getsize(p)>0:
        return p,sum(1 for _ in open(p))
    got = 0
    with NamedTemporaryFile(dir=RAW, delete=False) as handle:
        pending = Path(handle.name)
    try:
        with pending.open("w", encoding="utf8", newline="\n") as out:
            while True:
                page = get({"target_organism": org, "limit": 1000, "offset": got, "format": "json"})
                records = page["activities"]
                total = page["page_meta"]["total_count"]
                for record in records:
                    out.write(json.dumps({k: record.get(k) for k in FIELDS}) + "\n")
                got += len(records)
                if got == total:
                    break
                if not records or got > total:
                    raise RuntimeError(f"Incomplete scoping query for {org}: {got}/{total}")
        pending.replace(p)
    finally:
        pending.unlink(missing_ok=True)
    print(f"  {org}: {got} records",flush=True)
    return p,got

def main():
    spec=importlib.util.spec_from_file_location("prep",os.path.join(ROOT,"src","02_prepare.py"))
    prep=importlib.util.module_from_spec(spec); spec.loader.exec_module(prep)
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)

    print("downloading candidates ...",flush=True)
    paths={}
    for o in NEW:
        try: paths[o]=fetch(o)[0]
        except Exception as e: print(f"  {o}: FAILED {e}",flush=True)
        time.sleep(.3)
    for o,f in HAVE.items():
        q=os.path.join(ROOT,"data","raw",f+".jsonl")
        if os.path.exists(q): paths[o]=q

    KEEP={"MIC","MIC50","MIC90","MIC80","MIC=>50"}   # homogeneous primary endpoint
    rows=[]
    for org,p in paths.items():
        recs=[]
        for line in open(p):
            line=line.strip()
            if not line: continue
            try: r=json.loads(line)
            except Exception: continue
            if r.get("target_organism")!=org: continue
            recs.append(r)
        if not recs: continue
        d=pd.DataFrame(recs)
        d["standard_value"]=pd.to_numeric(d.get("standard_value"),errors="coerce")
        d=d[d["standard_type"].isin(KEEP)]
        d=d[d["data_validity_comment"].isna()]
        d=d.dropna(subset=["canonical_smiles","standard_value"])
        if len(d)<60: 
            print(f"  {org:32s} only {len(d)} MIC-like records — skipped",flush=True); continue
        cache={}
        def std(s):
            if s not in cache: cache[s]=prep.standardize(s)
            return cache[s]
        d["std_smiles"]=[std(s)[0] for s in d["canonical_smiles"]]
        d["mw"]=[std(s)[1] for s in d["canonical_smiles"]]
        d=d.dropna(subset=["std_smiles"])
        d["um"]=[prep.to_um(v,u,m) for v,u,m in zip(d["standard_value"],d["standard_units"],d["mw"])]
        d=d.dropna(subset=["um"]); d=d[(d.um>0)&(d.um<1e7)]
        rel=d["standard_relation"].fillna("=")
        def lab(v,r):
            if r in ("=","~"): return 1.0 if v<=10 else 0.0
            if r == ">":  return 0.0 if v>10 or v==10 else np.nan
            # ">= c" admits a true value of exactly c, which is active,
            # so unlike "> c" it decides nothing at the cutoff itself
            if r == ">=": return 0.0 if v>10 else np.nan
            if r in ("<","<="): return 1.0 if v<=10 else np.nan
            return np.nan
        d["active"]=[lab(v,r) for v,r in zip(d.um,rel)]
        d=d.dropna(subset=["active"])
        g=(d.groupby("std_smiles").agg(frac=("active","mean"),
            docs=("document_chembl_id",lambda s:set(s.dropna())),
            n=("active","size")).reset_index())
        g=g[(g.frac<=0.3)|(g.frac>=0.7)]
        g["active"]=(g.frac>=0.7).astype(int)
        g=g[g.docs.map(len)>0].reset_index(drop=True)
        ndoc=len({x for D in g.docs for x in D})
        if len(g)<80 or ndoc<8:
            print(f"  {org:32s} {len(g):>5} cpds / {ndoc:>4} docs — too small",flush=True); continue
        mols=[Chem.MolFromSmiles(s) for s in g.std_smiles]
        ok=[i for i,m in enumerate(mols) if m is not None]
        g=g.iloc[ok].reset_index(drop=True); mols=[mols[i] for i in ok]
        F=np.array([np.frombuffer(bytes(gen.GetFingerprintAsNumPy(m).astype(np.uint8)),
                    dtype=np.uint8) for m in mols],dtype=np.float32)
        pc=F.sum(1); best=np.zeros(len(F)); bidx=np.zeros(len(F),dtype=int)
        for i in range(0,len(F),512):
            blk=F[i:i+512]; inter=blk@F.T
            uni=pc[i:i+512,None]+pc[None,:]-inter
            t=np.where(uni>0,inter/np.maximum(uni,1e-9),0.)
            for r_ in range(len(blk)): t[r_,i+r_]=-1.
            j=t.argmax(1); best[i:i+512]=t[np.arange(len(blk)),j]; bidx[i:i+512]=j
        docs=g.docs.tolist(); act=g.active.values
        same=np.array([bool(docs[i]&docs[bidx[i]]) for i in range(len(g))])
        agree=(act==act[bidx])
        rows.append(dict(species=org,compounds=len(g),documents=ndoc,
            cpd_per_doc=round(len(g)/ndoc,2),pos_rate=round(float(act.mean()),3),
            nn_tanimoto=round(float(best.mean()),3),
            nn_same_doc=round(float(same.mean()),3),
            agree_same_doc=round(float(agree[same].mean()),3) if same.any() else None,
            agree_diff_doc=round(float(agree[~same].mean()),3) if (~same).any() else None,
            n_diff_doc=int((~same).sum())))
        print(f"  {org:32s} {len(g):>5} cpds {ndoc:>5} docs  "
              f"cross-paper agreement {rows[-1]['agree_diff_doc']}",flush=True)

    out=pd.DataFrame(rows).sort_values("agree_diff_doc",ascending=False)
    out.to_csv(os.path.join(RES,"species_scorecard.csv"),index=False)
    print(f"\n{'='*112}\nCANDIDATE SCORECARD — ranked by cross-publication SAR\n{'='*112}")
    print(out.to_string(index=False))
    print("\n  'agree_diff_doc' is the number that mattered in Module 14:")
    print("  the chance that a compound's nearest chemical neighbour from a DIFFERENT")
    print("  paper carries the same label. C. auris = 0.50 (chance) and its models")
    print("  fell below chance out-of-publication. ~0.70 corpora generalise.")

if __name__=="__main__":
    main()
