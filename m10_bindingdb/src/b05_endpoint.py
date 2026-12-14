#!/usr/bin/env python3
"""The replication rerun on one endpoint type at a time.

The main BindingDB panel labels a compound from all of its Ki, IC50 and Kd
measurements. Those quantities are not interchangeable, which this paper says
about other people's benchmarks and so should not exempt itself from. The
check is to rebuild the panel from Ki alone and from IC50 alone and see
whether the scaffold-to-publication drop and the AUC_B minus AUC_W gap
survive. Kd is too sparse to carry a panel of its own.

Everything else is held fixed: the same consensus rule, the same eligibility
thresholds, the same features, the same model, the same splits and seeds. Only
the measurements entering the label change. Each endpoint supports fewer
targets than the combined panel, so the panels are not the same set of
proteins and the numbers are compared as directions rather than as levels.
"""
import os, sys, json, importlib.util, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
M10 = os.path.join(HERE, ".."); ROOT = os.path.join(M10, "..")
DATA = os.path.join(M10, "data"); RES = os.path.join(M10, "results")
sys.path.insert(0, os.path.join(ROOT, "src"))
from pairauc import decompose_pairwise

from panel_features import panel_matrix
spec = importlib.util.spec_from_file_location("feat", os.path.join(ROOT, "src", "03_features.py"))
feat = importlib.util.module_from_spec(spec); spec.loader.exec_module(feat)

REPS = int(os.environ.get("REPS", "6")); FRAC = 0.30
MIN_TEST = int(os.environ.get("MIN_TEST", "25"))
MIN_CPD = int(os.environ.get("MIN_CPD", "400")); MIN_DOC = int(os.environ.get("MIN_DOC", "30"))
P = dict(objective="binary", learning_rate=.05, num_leaves=63, min_child_samples=20,
         subsample=.8, subsample_freq=1, colsample_bytree=.6, reg_lambda=1.,
         n_estimators=300, verbose=-1, n_jobs=-1)

def split_groups(groups, frac, s):
    g = {}
    for i, k in enumerate(groups): g.setdefault(k, []).append(i)
    k = list(g); np.random.default_rng(s).shuffle(k)
    tgt = int(round(len(groups) * frac)); te = []
    for kk in k:
        if len(te) >= tgt: break
        te.extend(g[kk])
    te = set(te)
    return np.array([i for i in range(len(groups)) if i not in te]), np.array(sorted(te))

def build(m, endpoint):
    sub = m[m.endpoint == endpoint]
    g = (sub.groupby(["uniprot", "std_smiles"])
            .agg(frac=("active_rec", "mean"), pmids=("pmid", lambda s: set(s))).reset_index())
    g = g[(g.frac <= 0.3) | (g.frac >= 0.7)].copy()
    g["active"] = (g.frac >= 0.7).astype(int)
    cnt = g.groupby("uniprot").agg(n=("std_smiles", "nunique"),
                                   ndoc=("pmids", lambda S: len({p for Q in S for p in Q})),
                                   pos=("active", "mean"))
    elig = cnt[(cnt.n >= MIN_CPD) & (cnt.ndoc >= MIN_DOC) &
               (cnt.pos > .05) & (cnt.pos < .95)]
    return g[g.uniprot.isin(elig.index)].reset_index(drop=True), elig

def run(g, X, idx, scaf, label):
    g = g[g.std_smiles.isin(idx)].copy()
    g["fi"] = g.std_smiles.map(idx); g["scaffold"] = g.std_smiles.map(scaf)
    rows, dec = [], []
    for tgt in g.uniprot.unique():
        t = g[g.uniprot == tgt].drop_duplicates("std_smiles").reset_index(drop=True)
        docs = sorted({p for S in t.pmids for p in S})
        if len(t) < MIN_CPD or len(docs) < MIN_DOC: continue
        for mode in ("scaffold", "document"):
            for rep in range(REPS):
                if mode == "scaffold":
                    tri, tei = split_groups(t.scaffold.tolist(), FRAC, 700 + rep)
                    tr, te = t.iloc[tri], t.iloc[tei]
                else:
                    rng = np.random.default_rng(900 + rep)
                    D = list(docs); rng.shuffle(D)
                    strip = set(D[:max(3, int(round(len(D) * FRAC)))])
                    m = t.pmids.map(lambda S: bool(S & strip)).values
                    tr, te = t[~m], t[m]
                if len(te) < MIN_TEST or te.active.nunique() < 2 or tr.active.nunique() < 2:
                    continue
                mdl = lgb.LGBMClassifier(**{**P, "random_state": rep})
                mdl.fit(X[tr.fi.values], tr.active.values)
                p = mdl.predict_proba(X[te.fi.values])[:, 1]
                rows.append(dict(panel=label, uniprot=tgt, mode=mode, rep=rep,
                                 n_test=len(te), roc_auc=roc_auc_score(te.active.values, p)))
                if mode == "document":
                    r = decompose_pairwise(te.active.values, p, list(te.pmids))
                    if r:
                        dec.append(dict(panel=label, uniprot=tgt, rep=rep,
                                        auc_within=r["auc_within"],
                                        auc_between=r["auc_between"],
                                        f_between=r["f_between"]))
    return pd.DataFrame(rows), pd.DataFrame(dec)

def main():
    m = pd.read_parquet(os.path.join(DATA, "bindingdb_measurements.parquet"))
    print("measurements by endpoint:", dict(m.endpoint.value_counts()), flush=True)

    panels = {}
    for ep, lab in (("Ki (nM)", "Ki only"), ("IC50 (nM)", "IC50 only")):
        g, elig = build(m, ep)
        print(f"\n{lab}: {g.uniprot.nunique()} eligible targets, "
              f"{g.std_smiles.nunique():,} compounds, {len(g):,} pairs", flush=True)
        panels[lab] = g

    smi = sorted({s for g in panels.values() for s in g.std_smiles})
    print(f"\nfeaturizing {len(smi):,} compounds ...", flush=True)
    fps, desc, ok = feat.featurize(smi)
    # the panel's 11 descriptors, not the 15 of src/03_features.py, so that
    # the replication changes the database and the endpoint but not the
    # representation
    X = panel_matrix(fps, desc, list(feat._dfun.keys()))
    idx = {s: i for i, s in enumerate(smi) if ok[i]}
    scaf = {s: feat.scaffold(s) for s in smi}

    allr, alld, out = [], [], {}
    for lab, g in panels.items():
        r, d = run(g, X, idx, scaf, lab)
        allr.append(r); alld.append(d)
        s = r.pivot_table(index="uniprot", columns="mode", values="roc_auc", aggfunc="mean")
        s["drop"] = s["scaffold"] - s["document"]
        ds = d.groupby("uniprot")[["auc_within", "auc_between"]].mean()
        s = s.join(ds); s["gap"] = s.auc_between - s.auc_within
        out[lab] = dict(
            n_targets=int(len(s)), n_compounds=int(g.std_smiles.nunique()),
            scaffold=float(s.scaffold.mean()), document=float(s.document.mean()),
            drop=float(s["drop"].mean()), drop_wins=int((s["drop"] > 0).sum()),
            auc_within=float(s.auc_within.mean()), auc_between=float(s.auc_between.mean()),
            gap=float(s.gap.mean()), gap_wins=int((s.gap > 0).sum()),
            f_between=float(d.f_between.mean()),
            # Counts, not tests. These panels hold five to twelve targets that
            # overlap in compounds, so a test over them would overstate what
            # the design supports. The direction is what this check is for.
            targets=sorted(s.index.tolist()))
        print(f"\n{lab}: {len(s)} targets | scaffold {s.scaffold.mean():.3f} "
              f"document {s.document.mean():.3f} drop {s['drop'].mean():+.3f} "
              f"({int((s['drop']>0).sum())}/{len(s)}) | AUC_W {s.auc_within.mean():.3f} "
              f"AUC_B {s.auc_between.mean():.3f} gap {s.gap.mean():+.3f} "
              f"({int((s.gap>0).sum())}/{len(s)})", flush=True)

    r = pd.concat(allr, ignore_index=True)
    r.to_csv(os.path.join(RES, "bindingdb_endpoint_splits.csv"), index=False)
    per = (r.pivot_table(index=["panel", "uniprot"], columns="mode",
                         values="roc_auc", aggfunc="mean").reset_index())
    per["drop"] = per["scaffold"] - per["document"]
    dd = pd.concat(alld, ignore_index=True).groupby(
        ["panel", "uniprot"])[["auc_within", "auc_between"]].mean().reset_index()
    per = per.merge(dd, on=["panel", "uniprot"], how="left")
    per["gap"] = per.auc_between - per.auc_within
    per.round(4).to_csv(os.path.join(RES, "bindingdb_endpoint_per_target.csv"), index=False)

    ki, ic = set(out["Ki only"]["targets"]), set(out["IC50 only"]["targets"])
    out["overlap"] = dict(ki_only=len(ki - ic), ic50_only=len(ic - ki), both=len(ki & ic))
    json.dump(out, open(os.path.join(RES, "bindingdb_endpoint.json"), "w"), indent=1)
    print(f"\ntargets eligible under both endpoints: {len(ki & ic)}")
    print("wrote bindingdb_endpoint_splits.csv, bindingdb_endpoint_per_target.csv, "
          "bindingdb_endpoint.json")

if __name__ == "__main__":
    main()
