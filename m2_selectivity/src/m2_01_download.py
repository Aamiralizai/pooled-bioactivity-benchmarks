#!/usr/bin/env python3
"""M2 - selectivity module: pull HUMAN cytotoxicity for the compounds that already
have antifungal data, giving matched activity/toxicity pairs on the same molecules.

Querying all ~2.5M human IC50 records is wasteful; we only need the intersection.
So we batch-query ChEMBL by molecule_chembl_id for the antifungal compound set.
"""
import json, os, sys, time
import hashlib
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
import requests

BASE="https://www.ebi.ac.uk/chembl/api/data"
HERE=os.path.dirname(os.path.abspath(__file__))
OUT=os.path.join(HERE,"..","data"); os.makedirs(OUT,exist_ok=True)
IDS=os.path.join(HERE,"..","..","data","raw","antifungal_molids.txt")
DEST=os.path.join(OUT,"human_tox.jsonl")
BATCH=40
FIELDS=["molecule_chembl_id","canonical_smiles","standard_type","standard_relation",
        "standard_value","standard_units","pchembl_value","assay_chembl_id",
        "assay_description","target_organism","target_chembl_id","target_pref_name",
        "document_chembl_id","data_validity_comment","assay_type","activity_id"]
TYPES=["IC50","GI50","CC50","EC50","LC50","TD50"]

def get(params,tries=5):
    for i in range(tries):
        try:
            r=requests.get(f"{BASE}/activity",params=params,timeout=180)
            if r.status_code==200: return r.json()
            print(f"    HTTP {r.status_code} retry {i+1}",flush=True)
        except Exception as e:
            print(f"    {type(e).__name__} retry {i+1}",flush=True)
        time.sleep(3*(i+1))
    raise RuntimeError("ChEMBL request failed after all retries")


def fetch_batch(offset, ids, path):
    # A shard becomes visible only after all its pages have arrived.
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf8", delete=False) as handle:
        pending = Path(handle.name)
    try:
        with pending.open("w", encoding="utf8", newline="\n") as out:
            count = 0
            while True:
                page = get({"molecule_chembl_id__in": ",".join(ids),
                            "target_organism": "Homo sapiens", "standard_type__in": ",".join(TYPES),
                            "limit": 1000, "offset": count, "format": "json"})
                records = page["activities"]
                for record in records:
                    item = {field: record.get(field) for field in FIELDS}
                    item["_batch"] = offset
                    out.write(json.dumps(item) + "\n")
                count += len(records)
                total = int(page["page_meta"]["total_count"])
                if count == total:
                    break
                if not records or count > total:
                    raise RuntimeError(f"Incomplete ChEMBL batch {offset}: {count}/{total}")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def main():
    ids = Path(IDS).read_text(encoding="ascii").splitlines()
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected a nonempty list of unique molecule IDs from m1")
    signature = hashlib.sha256(json.dumps([ids, BATCH, TYPES, FIELDS]).encode()).hexdigest()
    cache = Path(OUT) / "batches" / signature
    cache.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="wb", dir=OUT, delete=False) as handle:
        pending = Path(handle.name)
    try:
        with pending.open("wb") as out:
            for offset in range(0, len(ids), BATCH):
                path = cache / f"{offset}.jsonl"
                if not path.exists():
                    fetch_batch(offset, ids[offset:offset+BATCH], path)
                with path.open("rb") as part:
                    shutil.copyfileobj(part, out)
        pending.replace(DEST)
    finally:
        pending.unlink(missing_ok=True)

if __name__ == "__main__":
    main()
