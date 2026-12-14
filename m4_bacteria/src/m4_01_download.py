#!/usr/bin/env python3
"""M4 step 1 - bacterial replication data (resumable, fault-tolerant).

Tests whether Module 1's conclusion ("pool SIZE drives cross-organism transfer,
phylogenetic identity barely does") generalises beyond fungi. Bacteria give a
far sharper phylogenetic contrast than the yeast/mould split: Firmicutes (Gram+),
Gammaproteobacteria (Gram-) and Actinobacteria (acid-fast) differ profoundly in
cell envelope - the barrier most antibacterials must cross.

Failed page requests keep the previous cache and stop the stage. A successful
retry resumes at the exact number of cached records.
"""
import json, os, time
import requests
from panel_download import fetch_panel

BASE="https://www.ebi.ac.uk/chembl/api/data"
HERE=os.path.dirname(os.path.abspath(__file__))
OUT=os.path.join(HERE,"..","data"); os.makedirs(OUT,exist_ok=True)
CAP=int(os.environ.get("CAP","24000")); PAGE=1000

CLADE={
 "Staphylococcus aureus":"Firmicutes",
 "Enterococcus faecalis":"Firmicutes",
 "Enterococcus faecium":"Firmicutes",
 "Escherichia coli":"Gammaproteobacteria",
 "Klebsiella pneumoniae":"Gammaproteobacteria",
 "Acinetobacter baumannii":"Gammaproteobacteria",
 "Mycobacterium tuberculosis":"Actinobacteria",
}
FIELDS=["molecule_chembl_id","canonical_smiles","standard_type","standard_relation",
        "standard_value","standard_units","assay_chembl_id","target_organism",
        "document_chembl_id","data_validity_comment","activity_id"]
TYPES="MIC,MIC50,MIC90,MIC80,MBC,IC50"

def get(p,tries=8):
    for i in range(tries):
        try:
            r=requests.get(f"{BASE}/activity",params=p,timeout=75)
            if r.status_code==200: return r.json()
        except Exception:
            pass
        time.sleep(min(2*(i+1),12))
    return None

def fetch(org):
    return fetch_panel(OUT, org, FIELDS, {"clade": CLADE[org]}, TYPES, CAP, PAGE, get)

if __name__=="__main__":
    man=[]
    for o,c in CLADE.items():
        print("[%s]  (%s)"%(o,c),flush=True)
        n,s=fetch(o); man.append(dict(organism=o,clade=c,records=n,skipped_pages=s))
    json.dump(man,open(os.path.join(OUT,"manifest.json"),"w"),indent=1)
    print("TOTAL",sum(m["records"] for m in man))
