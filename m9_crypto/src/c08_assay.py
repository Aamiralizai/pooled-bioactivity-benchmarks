#!/usr/bin/env python3
"""Is the publication the right provenance unit, or would the assay do?

One publication can contain several assays, strains and chemistry series, and
one screening campaign can span several publications. So the choice of the
publication as the grouping unit has to be argued, not assumed. The nesting is

    compound  in  assay  in  publication

and CN-MIC has 884 assays across 557 publications, so assay is the finer unit.

Two questions, both run here on CN-MIC with the model held fixed:

  1. As a SPLIT unit -- does holding out whole publications cost more than
     holding out whole assays? If the two are equivalent, the publication adds
     nothing over assay identity and the simpler unit should be preferred.

  2. As a GROUPING unit in the decomposition -- how much of the pooled AUC is
     carried by cross-assay as against cross-publication pairs, and what is
     the within-assay discrimination?

Compounds carry sets of both, so pair-level sharing is used throughout.
"""
import os, json, importlib.util, sys, time, warnings
import numpy as np, pandas as pd
from collections import defaultdict
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
M9   = os.path.join(HERE, ".."); ROOT = os.path.join(M9, "..")
RES  = os.path.join(M9, "results"); M5 = os.path.join(ROOT, "m5_crosskingdom", "data")
sys.path.insert(0, os.path.join(ROOT, "src"))
from pairauc import decompose_pairwise

ORG, CUT = "Cryptococcus neoformans", 10.0
MIC_LIKE = {"MIC", "MIC50", "MIC80", "MIC90", "MIC=>50"}
REPS = int(os.environ.get("REPS", "8")); FRAC = 0.30
NTREE = int(os.environ.get("NTREE", "250"))

spec = importlib.util.spec_from_file_location("prep", os.path.join(ROOT, "src", "02_prepare.py"))
prep = importlib.util.module_from_spec(spec); spec.loader.exec_module(prep)

def build():
    """compound -> {docs}, {assays}, label. Same filters as c01_dataset.py."""
    d = pd.DataFrame([json.loads(l) for l in
        open(os.path.join(ROOT, "data", "raw", "Cryptococcus_neoformans.jsonl")) if l.strip()])
    d["standard_value"] = pd.to_numeric(d["standard_value"], errors="coerce")
    d = d[d.target_organism == ORG]
    d = d[d.standard_type.isin(MIC_LIKE)]
    d = d[d.data_validity_comment.isna()]
    d = d[d.potential_duplicate.isin([0, False, None, np.nan]) | d.potential_duplicate.isna()]
    d = d.dropna(subset=["canonical_smiles", "standard_value"])
    cache = {s: prep.standardize(s) for s in d.canonical_smiles.unique()}
    d["std_smiles"] = d.canonical_smiles.map(lambda s: cache[s][0])
    d["mw"] = d.canonical_smiles.map(lambda s: cache[s][1])
    d = d.dropna(subset=["std_smiles"])
    d["value_um"] = [prep.to_um(v, u, m) for v, u, m in zip(d.standard_value, d.standard_units, d.mw)]
    d = d.dropna(subset=["value_um"]); d = d[(d.value_um > 0) & (d.value_um < 1e7)]
    rel = d.standard_relation.fillna("=")
    def lab(v, r):
        if r in ("=", "~"):  return 1.0 if v <= CUT else 0.0
        if r == ">":  return 0.0 if v >= CUT else np.nan
        # ">= c" admits a true value of exactly c, which is active,
        # so unlike "> c" it decides nothing at the cutoff itself
        if r == ">=": return 0.0 if v > CUT else np.nan
        if r in ("<", "<="): return 1.0 if v <= CUT else np.nan
        return np.nan
    d["y"] = [lab(v, r) for v, r in zip(d.value_um, rel)]
    d = d.dropna(subset=["y"])
    g = (d.groupby("std_smiles").agg(
            frac=("y", "mean"),
            docs=("document_chembl_id", lambda s: set(s.dropna())),
            assays=("assay_chembl_id", lambda s: set(s.dropna()))).reset_index())
    g = g[(g.frac <= 0.3) | (g.frac >= 0.7)].copy()
    g["active"] = (g.frac >= 0.7).astype(int)
    g = g[(g.docs.map(len) > 0) & (g.assays.map(len) > 0)].reset_index(drop=True)
    return g

def split_units(sets, frac, seed):
    """hold out `frac` of the distinct unit ids; a compound goes to test if it
    touches any held-out unit."""
    units = sorted({u for S in sets for u in S})
    rng = np.random.default_rng(seed); U = list(units); rng.shuffle(U)
    strip = set(U[:max(3, int(round(len(U) * frac)))])
    return np.array([bool(S & strip) for S in sets]), len(units)

def split_scaffold(sc, frac, seed):
    gg = defaultdict(list)
    for i, s in enumerate(sc): gg[s].append(i)
    k = list(gg.keys()); np.random.default_rng(seed).shuffle(k)
    tgt = int(round(len(sc) * frac)); te = []
    for kk in k:
        if len(te) >= tgt: break
        te.extend(gg[kk])
    te = set(te)
    return np.array([i in te for i in range(len(sc))]), len(gg)

def main():
    t0 = time.time()
    g = build()
    z = np.load(os.path.join(M5, "features.npz"), allow_pickle=True)
    X = z["F"].astype(np.float32)
    idx = {s: i for i, s in enumerate(z["smiles"])}
    scaf = {s: c for s, c in zip(z["smiles"], z["scaffold"])}
    g = g[g.std_smiles.isin(idx)].reset_index(drop=True)
    g["fi"] = g.std_smiles.map(idx); g["scaffold"] = g.std_smiles.map(scaf)
    print(f"CN-MIC: {len(g)} compounds, {len({d for D in g.docs for d in D})} publications, "
          f"{len({a for A in g.assays for a in A})} assays, {g.active.mean():.1%} active")
    print(f"  assays per compound: median {g.assays.map(len).median():.0f}, "
          f"max {g.assays.map(len).max()}")
    print(f"  publications per compound: median {g.docs.map(len).median():.0f}, "
          f"max {g.docs.map(len).max()}\n", flush=True)

    rows = []
    for rep in range(REPS):
        for unit in ("scaffold", "assay", "publication"):
            if unit == "scaffold":
                m, nu = split_scaffold(g.scaffold.tolist(), FRAC, 1000 + rep)
            elif unit == "assay":
                m, nu = split_units(g.assays.tolist(), FRAC, 3000 + rep)
            else:
                m, nu = split_units(g.docs.tolist(), FRAC, 2000 + rep)
            tr, te = g[~m], g[m]
            if len(te) < 100 or te.active.nunique() < 2 or tr.active.nunique() < 2:
                continue
            mdl = ExtraTreesClassifier(n_estimators=NTREE, min_samples_leaf=1,
                                       n_jobs=-1, random_state=rep)
            mdl.fit(X[tr.fi.values], tr.active.values)
            p = mdl.predict_proba(X[te.fi.values])[:, 1]
            auc = roc_auc_score(te.active.values, p)
            rec = dict(split_unit=unit, rep=rep, n_units=nu, n_train=len(tr),
                       n_test=len(te), test_active=round(float(te.active.mean()), 4),
                       roc_auc=round(auc, 4))
            # decompose the same predictions by both grouping units
            for tag, sets in (("assay", list(te.assays)), ("publication", list(te.docs))):
                r = decompose_pairwise(te.active.values, p, sets)
                if r:
                    rec[f"AUC_W_{tag}"] = round(r["auc_within"], 4)
                    rec[f"AUC_B_{tag}"] = round(r["auc_between"], 4)
                    rec[f"f_W_{tag}"] = round(r["f_within"], 5)
                    rec[f"resid_{tag}"] = r["residual"]
            rows.append(rec)
            print(f"  rep {rep} {unit:12s} units {nu:5d}  n_test {len(te):5d}  "
                  f"AUC {auc:.4f}  |  AUC_W assay {rec.get('AUC_W_assay', float('nan')):.4f}  "
                  f"AUC_W pub {rec.get('AUC_W_publication', float('nan')):.4f}", flush=True)

    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(RES, "assay_vs_publication.csv"), index=False)
    s = r.groupby("split_unit").agg(
        n_units=("n_units", "first"), n_test=("n_test", "mean"),
        roc_auc=("roc_auc", "mean"), sd=("roc_auc", "std"),
        AUC_W_assay=("AUC_W_assay", "mean"), AUC_W_publication=("AUC_W_publication", "mean"),
        f_W_assay=("f_W_assay", "mean"), f_W_publication=("f_W_publication", "mean"),
        n=("roc_auc", "size")).round(4)
    s = s.reindex(["scaffold", "assay", "publication"])
    s.to_csv(os.path.join(RES, "assay_vs_publication_summary.csv"))
    print("\n" + "=" * 100)
    print(s.to_string())
    sc, asy, pub = [s.loc[u, "roc_auc"] for u in ("scaffold", "assay", "publication")]
    print(f"\nscaffold -> assay      {sc - asy:+.4f}")
    print(f"scaffold -> publication {sc - pub:+.4f}")
    print(f"assay    -> publication {asy - pub:+.4f}   "
          f"(what the publication adds over the assay as a split unit)")
    json.dump(dict(scaffold=float(sc), assay=float(asy), publication=float(pub),
                   scaffold_minus_assay=float(sc - asy),
                   scaffold_minus_publication=float(sc - pub),
                   assay_minus_publication=float(asy - pub),
                   n_assays=int(s.loc["assay", "n_units"]),
                   n_publications=int(s.loc["publication", "n_units"]),
                   max_residual=float(max(r.filter(like="resid_").max()))),
              open(os.path.join(RES, "assay_vs_publication.json"), "w"), indent=1)
    print(f"\nwrote assay_vs_publication_summary.csv  ({time.time()-t0:.0f}s)")

if __name__ == "__main__":
    main()
