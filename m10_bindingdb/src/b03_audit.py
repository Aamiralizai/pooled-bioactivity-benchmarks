#!/usr/bin/env python3
'Summarize source identifiers, endpoint composition and target overlap.'
import os, sys, json, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
M10 = os.path.join(HERE, ".."); DATA = os.path.join(M10, "data"); RES = os.path.join(M10, "results")
src = [os.path.join(DATA, f) for f in os.listdir(DATA) if f.endswith(".tsv")][0]

panel = pd.read_parquet(os.path.join(DATA, "bindingdb_panel.parquet"))
targets = set(panel.uniprot)
keep_smiles = set(panel.std_smiles)

REN = {"Ligand SMILES": "smiles", "Curation/DataSource": "source", "PMID": "pmid",
       "UniProt (SwissProt) Primary ID of Target Chain 1": "uniprot",
       "Target Name": "tname",
       "Target Source Organism According to Curator or DataSource": "organism"}
cols = list(REN) + ["Ki (nM)", "IC50 (nM)", "Kd (nM)"]

def num(c):
    return pd.to_numeric(c.astype(str).str.replace(r"[<>~=]", "", regex=True).str.strip(),
                         errors="coerce")

retained_src, target_src, target_end, tname = {}, {}, {}, {}
for ch in pd.read_csv(src, sep="\t", chunksize=250_000, low_memory=False,
                      on_bad_lines="skip", quoting=3, usecols=lambda c: c in cols):
    ch = ch.rename(columns=REN)
    ch = ch[~ch.source.fillna("").str.contains("ChEMBL", case=False)]
    ch = ch.dropna(subset=["smiles", "pmid", "uniprot"])
    if ch.empty: continue
    # any usable affinity keeps the row. The endpoint mix is NOT re-derived
    # here: taking the minimum across the three columns is the superseded rule
    # that b01 no longer uses, and re-deriving it would report a mix the panel
    # does not have. The mix comes from the released measurement table below.
    aff = pd.DataFrame({c: num(ch[c]) for c in ("Ki (nM)", "IC50 (nM)", "Kd (nM)") if c in ch})
    v = aff.min(axis=1); have = v.notna() & (aff.min(axis=1) > 0) & (aff.min(axis=1) < 1e9)
    if not have.any(): continue
    ch = ch[have]
    ch = ch[pd.to_numeric(ch.pmid, errors="coerce").notna()]
    ch["uniprot"] = ch.uniprot.astype(str).str.split(",").str[0].str.strip()
    ch = ch[ch.uniprot.str.len().between(6, 10)]
    if ch.empty: continue
    # row filters above follow b01_dataset.py. They differ in one detail: b01
    # screens each endpoint column on its own, while this keeps a row when the
    # smallest of its present values is in range, which is marginally stricter.
    # The denominator matches b01's to the row on this corpus.
    for k, n in ch.source.value_counts().items():
        retained_src[k] = retained_src.get(k, 0) + int(n)
    t = ch[ch.uniprot.isin(targets)]
    for u, gg in t.groupby("uniprot"):
        for k, n in gg.source.value_counts().items():
            target_src[(u, k)] = target_src.get((u, k), 0) + int(n)
        if u not in tname and "tname" in gg:
            tname[u] = (str(gg.tname.iloc[0])[:70], str(gg.organism.iloc[0])[:40])

tot = sum(retained_src.values())
print(f"Curation source of every row surviving all filters (n = {tot:,}):")
for k, v in sorted(retained_src.items(), key=lambda x: -x[1]):
    print(f"  {str(k)[:46]:46s} {v:>9,}  {100*v/tot:5.2f}%")

ts = pd.Series(target_src).groupby(level=1).sum()
print(f"\nRestricted to the 20 analysed targets (n = {int(ts.sum()):,}):")
for k, v in ts.sort_values(ascending=False).items():
    print(f"  {str(k)[:46]:46s} {int(v):>9,}  {100*v/ts.sum():5.2f}%")

# endpoint mix, from the labelled measurements b01 released rather than
# re-derived here under a rule the pipeline no longer uses
meas = pd.read_parquet(os.path.join(DATA, "bindingdb_measurements.parquet"))
meas = meas[meas.uniprot.isin(targets) & meas.std_smiles.isin(keep_smiles)]
end = (meas.groupby(["uniprot", "endpoint"]).size().unstack(fill_value=0))
end = end.div(end.sum(1), axis=0).round(3)
end.columns = [c.split(" ")[0] for c in end.columns]
_mix = meas.endpoint.value_counts()
print(f"\nEndpoint mix over the {len(meas):,} measurements on the analysed targets: "
      + ", ".join(f"{c.split(' ')[0]} {100*_mix[c]/len(meas):.1f}%"
                  for c in ("Ki (nM)", "IC50 (nM)", "Kd (nM)") if c in _mix))
print("Relation mix: " + ", ".join(
    f"{k} {100*v/len(meas):.1f}%" for k, v in meas.relation.value_counts().items()))

# ---- per-target gap, with the fold-to-fold spread as a descriptive range ---
d = pd.read_csv(os.path.join(RES, "bindingdb_decomposition.csv"))
rows = []
for u, g in d.groupby("uniprot"):
    # No test over the folds. They are different partitions of the same
    # compounds and publications, so they are not independent observations.
    # Uncertainty comes from the publication bootstrap in b04_uncertainty.py.
    gap = (g.auc_between - g.auc_within).values
    rows.append(dict(uniprot=u, target=tname.get(u, ("?", "?"))[0],
                     organism=tname.get(u, ("?", "?"))[1],
                     n_folds=len(gap), gap=gap.mean(), gap_sd=gap.std(ddof=1),
                     gap_min=gap.min(), gap_max=gap.max(),
                     folds_positive=int((gap > 0).sum()),
                     mean_n_within=int(g.n_within.mean()),
                     ic50_frac=float(end.loc[u].get("IC50", np.nan)) if u in end.index else np.nan))
gt = pd.DataFrame(rows).sort_values("gap")
gt.round(4).to_csv(os.path.join(RES, "bindingdb_gap_per_target.csv"), index=False)
print("\nPer-target gap, ordered:")
print(gt[["uniprot", "target", "organism", "n_folds", "gap", "gap_min", "gap_max",
          "folds_positive", "mean_n_within", "ic50_frac"]].round(3).to_string(index=False))
npos = int((gt.gap > 0).sum())
print(f"\nmean gap positive in {npos} of {len(gt)} targets. Fold-to-fold spread is "
      f"descriptive. Interval estimates are in bindingdb_gap_bootstrap.csv, from "
      f"resampling publications.")

# ---- how independent are the targets? -------------------------------------
sets = {u: set(g.std_smiles) for u, g in panel.groupby("uniprot")}
pm = {u: {p for P in g.pmids for p in P.split("|")} for u, g in panel.groupby("uniprot")}
import itertools
pairs = []
for a, b in itertools.combinations(sorted(sets), 2):
    inter = len(sets[a] & sets[b]); sm = min(len(sets[a]), len(sets[b]))
    pairs.append(dict(a=a, b=b, shared=inter, frac_of_smaller=inter / sm,
                      shared_pmids=len(pm[a] & pm[b])))
pp = pd.DataFrame(pairs).sort_values("frac_of_smaller", ascending=False)
pp.round(4).to_csv(os.path.join(RES, "bindingdb_target_overlap.csv"), index=False)
print("\nMost overlapping target pairs:")
print(pp.head(6).round(3).to_string(index=False))
allp = {p for P in pm.values() for p in P}
print(f"\n{len(pp[pp.frac_of_smaller>=0.10])} of {len(pp)} target pairs share >=10% of the "
      f"smaller compound set; {len(allp)} distinct PMIDs across all 20 targets")

json.dump(dict(retained_sources={str(k): int(v) for k, v in retained_src.items()},
               analysed_sources={str(k): int(v) for k, v in ts.items()},
               n_gap_positive=npos, n_targets=len(gt),
               n_pairs_overlap_10pct=int((pp.frac_of_smaller >= 0.10).sum()),
               n_target_pairs=int(len(pp)), n_distinct_pmids=int(len(allp)),
               max_pair_overlap=float(pp.frac_of_smaller.max()),
               max_pair=[str(pp.iloc[0].a), str(pp.iloc[0].b)]),
          open(os.path.join(RES, "bindingdb_audit.json"), "w"), indent=1)
print("\nwrote bindingdb_audit.json, bindingdb_gap_per_target.csv, bindingdb_target_overlap.csv")
