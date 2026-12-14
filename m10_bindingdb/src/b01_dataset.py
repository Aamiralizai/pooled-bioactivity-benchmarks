#!/usr/bin/env python3
"""A second database, and a second measurement modality.

Everything in this paper so far comes from ChEMBL, and every assay group is a
whole-cell antimicrobial susceptibility test. Two limitations follow, and this
module addresses both at once by rebuilding the analysis on BindingDB.

BindingDB is curated by a different group, from the primary literature, and
records protein-target binding affinity rather than whole-organism growth
inhibition. It also carries a PMID on each measurement, so the publication is
available as a grouping unit exactly as the ChEMBL document identifier was.

BindingDB does ingest some of its content from ChEMBL. Rows whose
Curation/DataSource names ChEMBL are dropped, so what remains is curation this
paper has not already used. Note what this does and does not establish: the
curation pipeline and the measurement modality are independent of ChEMBL, but
the underlying medicinal-chemistry literature substantially overlaps, because
both databases read the same journals.
"""
import os, sys, gzip, json, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
M10  = os.path.join(HERE, ".."); ROOT = os.path.join(M10, "..")
DATA = os.path.join(M10, "data"); RES = os.path.join(M10, "results")
sys.path.insert(0, os.path.join(ROOT, "src"))

MIN_CPD  = int(os.environ.get("MIN_CPD", "400"))
MIN_DOC  = int(os.environ.get("MIN_DOC", "30"))
CUT_NM   = float(os.environ.get("CUT_NM", "100"))     # active at <= 100 nM

def find_tsv():
    expected = os.path.join(DATA, "BindingDB_All.tsv")
    if os.path.isfile(expected):
        return expected
    candidates = sorted(name for name in os.listdir(DATA) if name.endswith(".tsv"))
    if len(candidates) == 1:
        return os.path.join(DATA, candidates[0])
    raise SystemExit("Provide BindingDB_All.tsv in " + DATA + " or use bash run_all.sh fetch-bindingdb")


def main():
    src = find_tsv()
    print(f"reading {os.path.basename(src)}", flush=True)
    keep = ["Ligand SMILES", "Ki (nM)", "IC50 (nM)", "Kd (nM)",
            "Curation/DataSource", "PMID",
            "Target Source Organism According to Curator or DataSource",
            "UniProt (SwissProt) Primary ID of Target Chain 1"]
    REN = {"Ligand SMILES": "smiles", "Curation/DataSource": "source",
           "PMID": "pmid",
           "UniProt (SwissProt) Primary ID of Target Chain 1": "uniprot",
           "Target Source Organism According to Curator or DataSource": "organism"}

    def parse(col):
        """Split a BindingDB affinity cell into a relation and a magnitude.

        About 12% of the retained values are bounds, almost all of them ">x". Stripping the
        symbol and comparing the magnitude to the cutoff invents a label the
        measurement does not carry, which is the error the ChEMBL side of this
        paper is at pains to avoid.
        """
        t = col.astype(str).str.strip()
        # ">=" and "<=" are not the same as ">" and "<" at the cutoff itself,
        # so the four are kept apart
        relation = np.where(t.str.startswith("<="), "<=",
                   np.where(t.str.startswith(">="), ">=",
                   np.where(t.str.startswith("<"), "<",
                   np.where(t.str.startswith(">"), ">", "="))))
        v = pd.to_numeric(t.str.replace(r"^[<>~=]+", "", regex=True).str.strip(),
                          errors="coerce")
        return pd.Series(relation, index=col.index), v

    def resolve(relation, v, cut):
        """Label a censored measurement against the cutoff, or decline to.

        1 active, 0 inactive, -1 the measurement cannot decide. Active means a
        true value at or below the cutoff, so the boundary matters:

          exact x   active if x <= cut, otherwise inactive
          "<x"      true < x,  so active     if x <= cut
          "<=x"     true <= x, so active     if x <= cut
          ">x"      true > x,  so inactive   if x >= cut
          ">=x"     true >= x, so inactive   if x >  cut, because x == cut
                    admits a true value of exactly cut, which is active

        Anything else is undecidable at this cutoff and is dropped.
        """
        lab = np.full(len(v), -1, dtype=np.int8)
        ok = v.notna().values & (v.values > 0) & (v.values < 1e9)
        rel, val = relation.values, v.values
        ex = ok & (rel == "=")
        lt = ok & ((rel == "<") | (rel == "<="))
        gt = ok & (rel == ">")
        ge = ok & (rel == ">=")
        lab[ex & (val <= cut)] = 1
        lab[ex & (val > cut)] = 0
        lab[lt & (val <= cut)] = 1
        lab[gt & (val >= cut)] = 0
        lab[ge & (val > cut)] = 0
        return lab

    # filter inside each chunk. The full file is ~4 GB and concatenating it
    # before filtering exhausts memory.
    parts, raw, from_chembl, srccount = [], 0, 0, {}
    n_cens_total = n_cens_drop = 0
    for ch in pd.read_csv(src, sep="\t", chunksize=250_000, low_memory=False,
                          on_bad_lines="skip", quoting=3, usecols=lambda c: c in keep):
        raw += len(ch)
        ch = ch.rename(columns=REN)
        for k, v in ch.source.fillna("NA").value_counts().items():
            srccount[k] = srccount.get(k, 0) + int(v)
        m = ~ch.source.fillna("").str.contains("ChEMBL", case=False)
        from_chembl += int((~m).sum())
        ch = ch[m]
        ch = ch.dropna(subset=["smiles", "pmid", "uniprot"])
        if ch.empty: continue
        # One row can report Ki, IC50 and Kd. Each is resolved against the
        # cutoff on its own and contributes its own labelled measurement, so
        # nothing is reduced to the most potent of the three and no endpoint
        # type is silently preferred.
        sub = []
        for c in ("Ki (nM)", "IC50 (nM)", "Kd (nM)"):
            if c not in ch.columns: continue
            relation, v = parse(ch[c])
            lab = resolve(relation, v, CUT_NM)
            keepm = lab >= 0
            censored = (relation.values != "=") & v.notna().values
            n_cens_total += int(censored.sum())
            n_cens_drop += int((censored & ~keepm).sum())
            if not keepm.any(): continue
            part = ch.loc[keepm, ["smiles", "pmid", "uniprot", "organism"]].copy()
            part["value_nm"] = v.values[keepm]
            part["relation"] = relation.values[keepm]
            part["endpoint"] = c
            part["active_rec"] = lab[keepm]
            sub.append(part)
        if not sub: continue
        parts.append(pd.concat(sub, ignore_index=True))
    d = pd.concat(parts, ignore_index=True)
    del parts
    print(f"  raw rows: {raw:,}", flush=True)
    print("\n  Curation/DataSource values:", flush=True)
    for k, v in sorted(srccount.items(), key=lambda x: -x[1])[:12]:
        print(f"    {str(k)[:48]:48s} {v:>10,}", flush=True)
    print(f"\n  dropped {from_chembl:,} rows sourced from ChEMBL", flush=True)

    d["pmid"] = pd.to_numeric(d.pmid, errors="coerce")
    d = d.dropna(subset=["pmid"])
    d["pmid"] = d.pmid.astype(np.int64).astype(str)
    d["uniprot"] = d.uniprot.astype(str).str.split(",").str[0].str.strip()
    d = d[d.uniprot.str.len().between(6, 10)]
    print(f"  usable measurements with SMILES, PMID, UniProt and a label at "
          f"{CUT_NM:.0f} nM: {len(d):,}", flush=True)
    n_cens_used = int((d.relation != "=").sum())
    print(f"  censored values seen {n_cens_total:,}, of which {n_cens_drop:,} do "
          f"not decide the label at this cutoff and were dropped", flush=True)
    print("  endpoint mix:", dict(d.endpoint.value_counts()), flush=True)
    print("  relation mix:", dict(d.relation.value_counts()), flush=True)

    # --- consensus label per (compound, target), as in the ChEMBL pipeline --
    # Structures pass through the same standardizer the ChEMBL side uses, so
    # that a compound is the same object in both corpora. Canonicalising only
    # would leave salts, charge states and tautomer conventions as distinct
    # compounds, which inflates the apparent compound count and lets one
    # molecule fall into two scaffold folds.
    import importlib.util
    _spec = importlib.util.spec_from_file_location(
        "prep", os.path.join(ROOT, "src", "02_prepare.py"))
    prep = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(prep)
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    uq = d.smiles.unique()
    print(f"\n  standardizing {len(uq):,} structures ...", flush=True)
    canon = {}
    for i, s in enumerate(uq):
        canon[s] = prep.standardize(s)[0]
        if i and i % 10_000 == 0: print(f"    {i:,}", flush=True)
    d["std_smiles"] = d.smiles.map(canon)
    d = d.dropna(subset=["std_smiles"])
    print(f"  {len(uq) - len({v for v in canon.values() if v}):,} of {len(uq):,} "
          f"input structures collapsed or were rejected by standardization", flush=True)

    # the labelled measurements, kept so the endpoint-specific replications do
    # not have to re-read the 9 GB source file
    d[["std_smiles", "uniprot", "pmid", "endpoint", "relation", "value_nm",
       "active_rec", "organism"]].to_parquet(
        os.path.join(DATA, "bindingdb_measurements.parquet"), index=False)

    g = (d.groupby(["uniprot", "std_smiles"])
           .agg(frac=("active_rec", "mean"), n=("active_rec", "size"),
                pmids=("pmid", lambda s: set(s)),
                organism=("organism", "first")).reset_index())
    g = g[(g.frac <= 0.3) | (g.frac >= 0.7)].copy()
    g["active"] = (g.frac >= 0.7).astype(int)
    print(f"  compound-target pairs after consensus: {len(g):,}", flush=True)

    cnt = g.groupby("uniprot").agg(
        n=("std_smiles", "nunique"),
        ndoc=("pmids", lambda S: len({p for P in S for p in P})),
        pos=("active", "mean"))
    elig = cnt[(cnt.n >= MIN_CPD) & (cnt.ndoc >= MIN_DOC) &
               (cnt.pos > .05) & (cnt.pos < .95)].sort_values("n", ascending=False)
    print(f"\neligible targets (>= {MIN_CPD} compounds, >= {MIN_DOC} PMIDs): {len(elig)}")
    print(elig.head(40).round(3).to_string(), flush=True)

    g = g[g.uniprot.isin(elig.index)].reset_index(drop=True)
    g["pmids"] = g.pmids.map(lambda S: "|".join(sorted(S)))
    g.to_parquet(os.path.join(DATA, "bindingdb_panel.parquet"), index=False)
    elig.to_csv(os.path.join(RES, "bindingdb_targets.csv"))
    json.dump(dict(cut_nm=CUT_NM,
                   n_measurements=int(len(d)),
                   n_censored_seen=int(n_cens_total),
                   n_censored_decisive_retained=int((d.relation != "=").sum()),
                   n_censored_dropped=int(n_cens_drop),
                   endpoint_mix={str(k): int(v) for k, v in d.endpoint.value_counts().items()},
                   relation_mix={str(k): int(v) for k, v in d.relation.value_counts().items()},
                   n_targets=int(len(elig)),
                   n_pairs=int(len(g)), n_compounds=int(g.std_smiles.nunique()),
                   n_pmids=int(len({p for P in g.pmids for p in P.split("|")})),
                   min_cpd=MIN_CPD, min_doc=MIN_DOC),
              open(os.path.join(RES, "bindingdb_dataset.json"), "w"), indent=1)
    print(f"\nwrote bindingdb_panel.parquet: {len(g):,} pairs, "
          f"{g.std_smiles.nunique():,} compounds, {len(elig)} targets")

if __name__ == "__main__":
    main()
