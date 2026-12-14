#!/usr/bin/env python3
"""M4 step 1b - extend to three kingdoms and more members per clade.

Design constraints, stated because they bound the claim:
  * Actinobacteria cannot be extended: beyond M. tuberculosis only M. avium has
    usable ChEMBL data (M. smegmatis 445 records, M. abscessus 0). That clade
    therefore stays under-powered and is reported, not padded.
  * Trypanosoma brucei brucei is excluded although it has 17,584 records: it is
    a SUBSPECIES of T. brucei, so treating the pair as two same-clade organisms
    would manufacture the very effect we are testing for.
"""
import json, os, time
import requests
from panel_download import fetch_panel

BASE="https://www.ebi.ac.uk/chembl/api/data"
HERE=os.path.dirname(os.path.abspath(__file__))
OUT=os.path.join(HERE,"..","data"); os.makedirs(OUT,exist_ok=True)
CAP=int(os.environ.get("CAP","16000")); PAGE=1000

NEW={
 # --- Bacteria: fill out the two viable clades ---
 "Streptococcus pneumoniae":("Firmicutes","Bacteria"),
 "Bacillus subtilis":("Firmicutes","Bacteria"),
 "Streptococcus pyogenes":("Firmicutes","Bacteria"),
 "Pseudomonas aeruginosa":("Gammaproteobacteria","Bacteria"),
 "Enterobacter cloacae":("Gammaproteobacteria","Bacteria"),
 "Haemophilus influenzae":("Gammaproteobacteria","Bacteria"),
 "Mycobacterium avium":("Actinobacteria","Bacteria"),
 # --- Protozoa: the third kingdom ---
 "Plasmodium falciparum":("Apicomplexa","Protozoa"),
 "Toxoplasma gondii":("Apicomplexa","Protozoa"),
 "Trypanosoma cruzi":("Kinetoplastida","Protozoa"),
 "Trypanosoma brucei":("Kinetoplastida","Protozoa"),
 "Leishmania donovani":("Kinetoplastida","Protozoa"),
 "Leishmania infantum":("Kinetoplastida","Protozoa"),
}
FIELDS=["molecule_chembl_id","canonical_smiles","standard_type","standard_relation",
        "standard_value","standard_units","assay_chembl_id","target_organism",
        "document_chembl_id","data_validity_comment","activity_id"]
TYPES="MIC,MIC50,MIC90,MIC80,MBC,IC50,EC50"

def get(p,tries=8):
    for i in range(tries):
        try:
            r=requests.get(f"{BASE}/activity",params=p,timeout=75)
            if r.status_code==200: return r.json()
        except Exception: pass
        time.sleep(min(2*(i+1),12))
    return None

def fetch(org, clade, kingdom):
    return fetch_panel(OUT, org, FIELDS, {"clade": clade, "kingdom": kingdom}, TYPES, CAP, PAGE, get)

if __name__=="__main__":
    tot=0
    for o,(c,k) in NEW.items():
        print("[%s]  %s / %s"%(o,k,c),flush=True)
        n,_=fetch(o,c,k); tot+=n
    print("TOTAL NEW",tot)
