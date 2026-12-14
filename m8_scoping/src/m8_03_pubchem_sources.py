#!/usr/bin/env python3
"""Who deposits the assay records in PubChem?

The paper states that its two corpora are not independent samples of
published science, because ChEMBL and BindingDB read the same literature.
The obvious follow-up is why not add a third public database. For PubChem
BioAssay, the largest candidate, the answer is that it is mostly the two
corpora already in use, redistributed.

This module records the depositor census, from PubChem's own source table,
so the figure quoted in the Discussion is one a reader can recheck. The
endpoint lists every assay data source with its live assay-record count.

What this does and does not support. It is a census of assay records. It
does not measure how many compounds, measurements or activity values each
depositor contributes, and the Discussion does not claim otherwise.

PubChem throttles hard on a shared egress address, so the fetch retries
with a growing delay and the result is cached in data/.
"""
import json
import os
import time
import urllib.request

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
M8 = os.path.join(HERE, "..")
DATA = os.path.join(M8, "data")
RES = os.path.join(M8, "results")
os.makedirs(DATA, exist_ok=True)
os.makedirs(RES, exist_ok=True)
CACHE = os.path.join(DATA, "pubchem_assay_sources.json")
URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/sourcetable/assay/JSON"

# The two databases the paper already uses, as PubChem names them.
OURS = {"ChEMBL", "BindingDB"}


def fetch(tries=40):
    if os.path.exists(CACHE):
        return json.load(open(CACHE))
    delay = 10
    for a in range(tries):
        try:
            with urllib.request.urlopen(URL, timeout=180) as r:
                body = r.read()
            d = json.loads(body)             # a 429 page is not valid JSON
            json.dump(d, open(CACHE, "w"))
            print(f"fetched the source table after {a + 1} attempt(s)", flush=True)
            return d
        except Exception as e:
            print(f"  retry {a + 1}: {type(e).__name__} {str(e)[:50]}, "
                  f"sleeping {delay}s", flush=True)
            time.sleep(delay)
            delay = min(delay + 10, 90)
    raise RuntimeError("PubChem source table unavailable")


def main():
    d = fetch()
    cols = d["Table"]["Columns"]["Column"]
    at = cols.index("Live BioAssay Count")
    st = cols.index("Linked Substance Count")
    nm = cols.index("Source Name")
    ct = cols.index("Source Category")

    def num(v):
        try:
            return int(str(v).replace(",", "") or 0)
        except ValueError:
            return 0

    rows = [dict(source=r["Cell"][nm], category=r["Cell"][ct],
                 live_assays=num(r["Cell"][at]),
                 linked_substances=num(r["Cell"][st]))
            for r in d["Table"]["Row"]]
    t = pd.DataFrame(rows).sort_values("live_assays", ascending=False)
    # A depositor-level ratio, NOT an average of per-assay compound counts.
    # linked_substances counts distinct substances across all of a depositor's
    # assays, so a compound screened in many of them is counted once. It
    # separates literature curators from screening centres and nothing more.
    t["substances_per_assay"] = (t.linked_substances /
                                 t.live_assays.replace(0, pd.NA)).round(1)
    total = int(t.live_assays.sum())
    t["frac_of_assays"] = (t.live_assays / total).round(5)
    t.to_csv(os.path.join(RES, "pubchem_assay_sources.csv"), index=False)

    ours = t[t.source.isin(OURS)]
    rest = t[~t.source.isin(OURS)]
    out = dict(
        n_sources=int(len(t)), total_live_assays=total,
        chembl_assays=int(t.loc[t.source == "ChEMBL", "live_assays"].sum()),
        bindingdb_assays=int(t.loc[t.source == "BindingDB", "live_assays"].sum()),
        ours_assays=int(ours.live_assays.sum()),
        ours_frac=round(float(ours.live_assays.sum()) / total, 5),
        other_assays=int(rest.live_assays.sum()),
        other_frac=round(float(rest.live_assays.sum()) / total, 5),
        # the non-ChEMBL remainder is mostly screening centres, which deposit
        # few assay records against large libraries
        top_other=[dict(source=r.source, live_assays=int(r.live_assays),
                        linked_substances=int(r.linked_substances),
                        substances_per_assay=float(r.substances_per_assay or 0))
                   for r in rest.head(8).itertuples()])
    json.dump(out, open(os.path.join(RES, "pubchem_assay_sources.json"), "w"),
              indent=1)

    print(f"\n{out['n_sources']} assay sources, {total:,} live assays")
    print(f"  ChEMBL      {out['chembl_assays']:>10,}  "
          f"{out['chembl_assays'] / total:6.2%}")
    print(f"  BindingDB   {out['bindingdb_assays']:>10,}  "
          f"{out['bindingdb_assays'] / total:6.2%}")
    print(f"  both        {out['ours_assays']:>10,}  {out['ours_frac']:6.2%}")
    print(f"  all others  {out['other_assays']:>10,}  {out['other_frac']:6.2%}")
    print("\nlargest other sources, with compounds per assay:")
    for r in out["top_other"]:
        print(f"  {r['live_assays']:>6,} assays  "
              f"{r['substances_per_assay']:>8,.0f} compounds/assay  {r['source'][:52]}")
    print("\nwrote pubchem_assay_sources.csv, pubchem_assay_sources.json")


if __name__ == "__main__":
    main()
