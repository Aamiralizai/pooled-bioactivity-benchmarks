#!/usr/bin/env python3
"""Exact pairwise decomposition of the document-disjoint AUC. SUPERSEDES the
between/within columns of c04_decompose.py.

c04 reported AUC(y, group-mean score) as "between" and AUC(y, group-centred
score) as "within". Those are transformed-score diagnostics: they do not
partition the positive-negative pairs, so they satisfy no identity and their
weighted combination does not reconstruct the pooled AUC. c04 also assigned
each multi-publication compound to sorted(docs)[0], which is arbitrary.

This replaces both. Every positive-negative pair is classified as within-
publication (the two compounds share at least one source publication) or
cross-publication, giving the exact identity

    AUC_pooled = f_W * AUC_W + f_B * AUC_B

and the weight f_B, which says what fraction of the reported metric is
carried by cross-publication comparisons. Three membership definitions are
run: all compounds with pair-level sharing (primary), compounds appearing in
exactly one publication (clean case, no sharing ambiguity), and the arbitrary
first-document assignment c04 used (to show what that choice cost).

A publication is not a chemical series, so a fourth grouping is reported:
publication x Bemis-Murcko scaffold, which is a congeneric-series proxy.
"""
import os, json, sys, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from scipy import stats
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
M9   = os.path.join(HERE, ".."); ROOT = os.path.join(M9, "..")
RES  = os.path.join(M9, "results"); R7 = os.path.join(ROOT, "m7_external", "results")
M5   = os.path.join(ROOT, "m5_crosskingdom", "data")
sys.path.insert(0, os.path.join(ROOT, "src"))
from pairauc import decompose_pairwise, decompose_fast

REPS = int(os.environ.get("REPS", "4")); FRAC = 0.30
P = dict(objective="binary", learning_rate=.05, num_leaves=63, min_child_samples=20,
         subsample=.8, subsample_freq=1, colsample_bytree=.6, reg_lambda=1.,
         n_estimators=300, verbose=-1, n_jobs=-1)

def row(tag, r, extra=None):
    if r is None: return None
    d = dict(grouping=tag, pooled=r["pooled"], auc_within=r["auc_within"],
             auc_between=r["auc_between"], f_within=r["f_within"],
             f_between=r["f_between"], n_within=r["n_within"],
             n_between=r["n_between"], residual=r["residual"])
    if extra: d.update(extra)
    return d

def all_groupings(y, p, docs, scaffolds):
    """the four groupings, on one test set."""
    out = []
    out.append(row("publication (pair-level sharing)",
                   decompose_pairwise(y, p, docs)))
    single = np.array([len(D) == 1 for D in docs])
    if single.sum() > 50:
        g1 = [sorted(D)[0] for D, s in zip(docs, single) if s]
        r = decompose_fast(y[single], p[single], g1)
        out.append(row("publication (single-publication compounds only)", r,
                       dict(n_compounds=int(single.sum()))))
    out.append(row("publication (arbitrary first document, as in c04)",
                   decompose_fast(y, p, [sorted(D)[0] for D in docs])))
    # A compound in several publications belongs to several series, exactly as
    # it belongs to several publications. Collapsing it onto its alphabetically
    # first document here would reintroduce the arbitrary assignment the
    # primary grouping was changed to avoid.
    ser = [{f"{d}|{sc}" for d in D} for D, sc in zip(docs, scaffolds)]
    out.append(row("publication x Murcko scaffold (series proxy)",
                   decompose_pairwise(y, p, ser)))
    return [o for o in out if o]

def summarise(df, label):
    print(f"\n{'='*104}\n{label}\n{'='*104}")
    g = (df.groupby("grouping")
           .agg(pooled=("pooled", "mean"), within=("auc_within", "mean"),
                between=("auc_between", "mean"), f_within=("f_within", "mean"),
                f_between=("f_between", "mean"),
                n_within=("n_within", "mean"), n_between=("n_between", "mean"),
                resid=("residual", "max"), n=("pooled", "size")))
    print(f"{'grouping':50s}{'pooled':>9}{'AUC_W':>9}{'AUC_B':>9}"
          f"{'f_W':>9}{'f_B':>9}{'max resid':>12}")
    print("-" * 104)
    for k, r in g.iterrows():
        print(f"{k[:50]:50s}{r['pooled']:9.4f}{r['within']:9.4f}{r['between']:9.4f}"
              f"{r['f_within']:9.5f}{r['f_between']:9.5f}{r['resid']:12.2e}")
    return g

def main():
    # ---------------------------------------------------------------- CN-MIC
    cn = pd.read_parquet(os.path.join(M9, "data", "cn_mic.parquet"))
    cn["docs"] = cn.documents.map(lambda s: set(s.split("|")))
    z = np.load(os.path.join(M5, "features.npz"), allow_pickle=True)
    scaf = {s: c for s, c in zip(z["smiles"], z["scaffold"])}
    d2s = dict(zip(cn.std_smiles, cn.docs))
    pred = pd.read_parquet(os.path.join(RES, "cn_predictions.parquet"))
    pred = pred[pred["mode"] == "document"]

    rows = []
    for rep, sub in pred.groupby("rep"):
        docs = [d2s[s] for s in sub.std_smiles]
        sc = [scaf.get(s, "NA") for s in sub.std_smiles]
        for r in all_groupings(sub.y.values, sub.p.values, docs, sc):
            r.update(dataset="CN-MIC", rep=int(rep), n_test=len(sub))
            rows.append(r)
    cnd = pd.DataFrame(rows)
    cnd.to_csv(os.path.join(RES, "pairwise_cn.csv"), index=False)
    gcn = summarise(cnd, "CN-MIC, document-disjoint, exact pairwise decomposition "
                         f"({cnd.rep.nunique()} folds)")
    gcn.to_csv(os.path.join(RES, "pairwise_cn_summary.csv"))

    # ------------------------------------------------------ 26-organism panel
    X = z["F"].astype(np.float32); idx = {s: i for i, s in enumerate(z["smiles"])}
    act = pd.read_parquet(os.path.join(M5, "activity.parquet"))
    act = act[act.std_smiles.isin(idx)].copy(); act["fi"] = act.std_smiles.map(idx)
    act["scaffold"] = act.std_smiles.map(scaf)
    dm = json.load(open(os.path.join(R7, "smi_docs.json")))
    act["docs"] = act.std_smiles.map(lambda s: set(dm.get(s, [])))
    perf = pd.read_csv(os.path.join(R7, "replicate_summary.csv"))
    perf = perf[perf.organism.str.strip().ne("")]

    rows = []
    for org in perf.organism:
        g = act[act.target_organism == org].drop_duplicates("std_smiles")
        g = g[g.docs.map(len) > 0].reset_index(drop=True)
        docs_all = sorted({d for D in g.docs for d in D})
        if len(g) < 400 or len(docs_all) < 30:
            continue
        for rep in range(REPS):
            rng = np.random.default_rng(900 + rep)
            D = list(docs_all); rng.shuffle(D)
            strip = set(D[:max(3, int(round(len(D) * FRAC)))])
            m = g.docs.map(lambda S: bool(S & strip)).values
            tr, te = g[~m], g[m]
            if len(te) < 100 or te.active.nunique() < 2 or tr.active.nunique() < 2:
                continue
            mdl = lgb.LGBMClassifier(**{**P, "random_state": rep})
            mdl.fit(X[tr.fi.values], tr.active.values)
            p = mdl.predict_proba(X[te.fi.values])[:, 1]
            for r in all_groupings(te.active.values, p,
                                   list(te.docs), list(te.scaffold)):
                r.update(dataset=org, rep=rep, n_test=len(te))
                rows.append(r)
        done = [x for x in rows if x["dataset"] == org
                and x["grouping"].startswith("publication (pair")]
        if done:
            q = pd.DataFrame(done)
            print(f"  {org[:30]:30s} pooled={q.pooled.mean():.3f} "
                  f"AUC_W={q.auc_within.mean():.3f} AUC_B={q.auc_between.mean():.3f} "
                  f"f_B={q.f_between.mean():.4f}", flush=True)

    pan = pd.DataFrame(rows)
    pan.to_csv(os.path.join(RES, "pairwise_panel.csv"), index=False)
    gp = summarise(pan, f"26-organism panel, document-disjoint, exact pairwise "
                        f"({pan.dataset.nunique()} organisms x {REPS} folds)")
    gp.to_csv(os.path.join(RES, "pairwise_panel_summary.csv"))

    prim = pan[pan.grouping.str.startswith("publication (pair")]
    per = prim.groupby("dataset")[["pooled", "auc_within", "auc_between",
                                   "f_within", "f_between"]].mean()
    per.round(5).to_csv(os.path.join(RES, "pairwise_panel_per_organism.csv"))

    w = stats.wilcoxon(per.auc_between - per.auc_within)
    out = dict(
        n_organisms=int(len(per)),
        panel_pooled=float(per.pooled.mean()),
        panel_auc_within=float(per.auc_within.mean()),
        panel_auc_between=float(per.auc_between.mean()),
        panel_f_between=float(per.f_between.mean()),
        panel_f_between_min=float(per.f_between.min()),
        panel_f_between_max=float(per.f_between.max()),
        gap_between_minus_within=float((per.auc_between - per.auc_within).mean()),
        gap_wins=int((per.auc_between > per.auc_within).sum()),
        gap_p=float(w[1]),
        within_min=float(per.auc_within.min()),
        within_max=float(per.auc_within.max()),
        within_min_org=str(per.auc_within.idxmin()),
        within_max_org=str(per.auc_within.idxmax()),
        max_residual_panel=float(pan.residual.max()),
        max_residual_cn=float(cnd.residual.max()),
        cn_pooled=float(gcn.loc["publication (pair-level sharing)", "pooled"]),
        cn_auc_within=float(gcn.loc["publication (pair-level sharing)", "within"]),
        cn_auc_between=float(gcn.loc["publication (pair-level sharing)", "between"]),
        cn_f_between=float(gcn.loc["publication (pair-level sharing)", "f_between"]),
    )
    json.dump(out, open(os.path.join(RES, "pairwise.json"), "w"), indent=1)
    print("\n" + "=" * 104)
    for k, v in out.items():
        print(f"  {k:28s} {v if not isinstance(v, float) else round(v, 6)}")
    print("\nwrote pairwise_cn.csv, pairwise_panel.csv, pairwise.json")

if __name__ == "__main__":
    main()
