#!/usr/bin/env python3
"""Which fungal pathogen should the next study target?

Two constraints, both learned the hard way in Modules 1-14:
  - enough COMPOUNDS to train on
  - enough independent SOURCE DOCUMENTS that a document-disjoint split is
    meaningful; C. auris failed not because 213 compounds is few but because
    33 papers carry no cross-publication SAR.

Counts every candidate species in ChEMBL by activity records, and (for the
shortlist) by usable compounds and distinct source documents.
"""
import json, os, sys, time, urllib.request, urllib.parse
HERE=os.path.dirname(os.path.abspath(__file__)); D=os.path.join(HERE,"..","data")
os.makedirs(D,exist_ok=True)
API="https://www.ebi.ac.uk/chembl/api/data"

# WHO fungal priority pathogen list (2022) + the common lab/clinical species
SPECIES=[
 # WHO critical
 "Cryptococcus neoformans","Candida auris","Candidozyma auris","Aspergillus fumigatus",
 "Candida albicans",
 # WHO high
 "Nakaseomyces glabratus","Candida glabrata","Histoplasma capsulatum",
 "Fusarium solani","Fusarium oxysporum","Candida tropicalis","Candida parapsilosis",
 "Eumycetoma","Mucor","Rhizopus oryzae","Rhizopus arrhizus","Mucor circinelloides",
 # WHO medium
 "Scedosporium apiospermum","Lomentospora prolificans","Coccidioides immitis",
 "Coccidioides posadasii","Pichia kudriavzevii","Candida krusei",
 "Cryptococcus gattii","Talaromyces marneffei","Pneumocystis jirovecii",
 "Paracoccidioides brasiliensis","Blastomyces dermatitidis",
 # dermatophytes and other clinically important
 "Trichophyton rubrum","Trichophyton mentagrophytes","Microsporum canis",
 "Epidermophyton floccosum","Sporothrix schenckii","Malassezia furfur",
 "Candida dubliniensis","Aspergillus flavus","Aspergillus niger","Aspergillus terreus",
 # models / comparators
 "Saccharomyces cerevisiae","Schizosaccharomyces pombe","Candida lusitaniae",
]

def total(params):
    q=urllib.parse.urlencode(params)
    for _ in range(3):
        try:
            with urllib.request.urlopen(f"{API}/activity.json?{q}&limit=1",timeout=45) as r:
                return json.load(r)["page_meta"]["total_count"]
        except Exception as e:
            time.sleep(2)
    return None

rows=[]
for s in SPECIES:
    n=total({"target_organism":s})
    rows.append(dict(species=s,activities=n))
    print(f"  {s:32s} {n if n is not None else 'ERR':>9}",flush=True)
    time.sleep(.25)
rows=[r for r in rows if r["activities"]]
rows.sort(key=lambda r:-r["activities"])
json.dump(rows,open(os.path.join(D,"species_counts.json"),"w"),indent=1)
print(f"\n=== ranked, {len(rows)} species with data ===")
for r in rows: print(f"  {r['activities']:>9,}  {r['species']}")
