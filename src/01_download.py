#!/usr/bin/env python3
"""Download ChEMBL whole-cell antifungal bioactivity for a panel of fungal pathogens."""
import json, os, sys, time
from pathlib import Path
from tempfile import NamedTemporaryFile
import requests

BASE = "https://www.ebi.ac.uk/chembl/api/data"
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
os.makedirs(OUT, exist_ok=True)

ORGANISMS = [
    "Candidozyma auris",
    "Candida albicans",
    "Cryptococcus neoformans",
    "Candida tropicalis",
    "Candida parapsilosis",
    "Aspergillus fumigatus",
]

FIELDS = ["molecule_chembl_id","canonical_smiles","standard_type","standard_relation",
          "standard_value","standard_units","pchembl_value","assay_chembl_id",
          "assay_description","assay_type","target_organism","target_chembl_id",
          "document_chembl_id","document_year","data_validity_comment",
          "potential_duplicate","bao_label","activity_id"]

def get(params, tries=5):
    for i in range(tries):
        try:
            r = requests.get(f"{BASE}/activity", params=params, timeout=180)
            if r.status_code == 200:
                return r.json()
            print(f"    HTTP {r.status_code}, retry {i+1}", flush=True)
        except Exception as e:
            print(f"    {type(e).__name__}, retry {i+1}", flush=True)
        time.sleep(3 * (i + 1))
    raise RuntimeError(f"failed: {params}")

def fetch(org):
    path = os.path.join(OUT, org.replace(" ", "_") + ".jsonl")
    if os.path.exists(path) and os.path.getsize(path) > 0:
        n = sum(1 for _ in open(path))
        print(f"  cached {org}: {n} records", flush=True)
        return n
    limit, got = 1000, 0
    with NamedTemporaryFile(mode="w", dir=OUT, encoding="utf8", delete=False) as fh:
        pending = Path(fh.name)
    try:
        with pending.open("w", encoding="utf8", newline="\n") as fh:
            while True:
                page = get({"target_organism": org, "limit": limit, "offset": got, "format": "json"})
                records = page["activities"]
                total = page["page_meta"]["total_count"]
                for row in records:
                    fh.write(json.dumps({k: row.get(k) for k in FIELDS}) + "\n")
                got += len(records)
                print(f"    {org}: {got}/{total}", flush=True)
                if got == total:
                    break
                if not records or got > total:
                    raise RuntimeError(f"Incomplete activity download for {org}: {got}/{total}")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    print(f"  {org}: {got} records -> {path}", flush=True)
    return got


def write_molecule_ids():
    """Derive the selectivity query cohort from the six fungal raw files."""
    ids = set()
    for organism in ORGANISMS:
        path = Path(OUT) / (organism.replace(" ", "_") + ".jsonl")
        with path.open(encoding="utf8") as records:
            for line in records:
                molecule = json.loads(line)["molecule_chembl_id"]
                if molecule:
                    ids.add(molecule)
    if not ids:
        raise ValueError("No fungal molecule IDs were downloaded")
    with NamedTemporaryFile(mode="wb", dir=OUT, delete=False) as pending:
        pending.write(("\n".join(sorted(ids)) + "\n").encode("ascii"))
    os.replace(pending.name, Path(OUT) / "antifungal_molids.txt")
    print(f"Wrote {len(ids)} molecule IDs for the human selectivity query")


if __name__ == "__main__":
    tot = 0
    for o in ORGANISMS:
        print(f"[{o}]", flush=True)
        tot += fetch(o)
    write_molecule_ids()
    print("TOTAL", tot)
