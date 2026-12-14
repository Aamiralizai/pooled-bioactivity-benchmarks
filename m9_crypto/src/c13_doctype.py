#!/usr/bin/env python3
"""Is the within-publication term carried by journal articles or by deposits?

The paper calls its grouping unit a publication. Almost all of them are
journal articles, but ChEMBL also stores deposited screening datasets and
patents under the same document identifier, and a deposited screening
campaign is a different object from a medicinal-chemistry paper. It holds
hundreds of unrelated compounds at a low hit rate rather than tens of close
analogues, so within-group ranking means something different inside it.

Group size matters more than compound count here. A group of n positives and
m negatives contributes n*m within-group pairs, so a handful of large
deposits can carry a large share of AUC_W while being a small share of the
corpus. This module measures that share and recomputes AUC_W over journal
articles alone.

The panel loop below duplicates c07_pairwise.py exactly, same seeds, same
splits, same fixed LightGBM, and adds only the two restricted groupings, so
the numbers are comparable to the ones the paper reports.

Document types come from the ChEMBL document endpoint and are cached in
data/doc_types.json so the module does not refetch them.
"""
import json
import os
import sys
import time
import urllib.request
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
M9 = os.path.join(HERE, "..")
ROOT = os.path.join(M9, "..")
RES = os.path.join(M9, "results")
DATA = os.path.join(M9, "data")
R7 = os.path.join(ROOT, "m7_external", "results")
M5 = os.path.join(ROOT, "m5_crosskingdom", "data")
sys.path.insert(0, os.path.join(ROOT, "src"))
from pairauc import decompose_pairwise          # noqa: E402

REPS = int(os.environ.get("REPS", "4"))
FRAC = 0.30
P = dict(objective="binary", learning_rate=.05, num_leaves=63, min_child_samples=20,
         subsample=.8, subsample_freq=1, colsample_bytree=.6, reg_lambda=1.,
         n_estimators=300, verbose=-1, n_jobs=-1)
CACHE = os.path.join(DATA, "doc_types.json")
API = "https://www.ebi.ac.uk/chembl/api/data/document.json?limit=100&document_chembl_id__in="


def doc_types(ids):
    """doc_type per ChEMBL document, fetched once and cached."""
    have = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    todo = sorted(set(ids) - set(have))
    if todo:
        print(f"fetching doc_type for {len(todo):,} documents ...", flush=True)
        for i in range(0, len(todo), 50):
            for attempt in range(3):
                try:
                    r = json.load(urllib.request.urlopen(
                        API + ",".join(todo[i:i + 50]), timeout=60))
                    for e in r.get("documents", []):
                        have[e["document_chembl_id"]] = e.get("doc_type")
                    break
                except Exception as ex:
                    if attempt == 2:
                        print(f"  failed at {i}: {ex}", flush=True)
                    time.sleep(3)
            if (i // 50) % 40 == 0:
                print(f"  {min(i + 50, len(todo)):,}/{len(todo):,}", flush=True)
        json.dump(have, open(CACHE, "w"))
    return have


def split_groups(docs, keep, types):
    """Publication memberships, restricted to one document kind."""
    article = keep == "article"
    return [{d for d in D if (types.get(d) == "PUBLICATION") == article} for D in docs]


def three_ways(y, p, docs, types):
    """AUC_W over all groups, over articles only, over non-articles only."""
    out = {}
    for tag, g in (("all", list(docs)),
                   ("article", split_groups(docs, "article", types)),
                   ("deposit", split_groups(docs, "deposit", types))):
        r = decompose_pairwise(y, p, g)
        out[f"auc_w_{tag}"] = r["auc_within"]
        out[f"n_w_{tag}"] = r["n_within"]
    out["pooled"] = decompose_pairwise(y, p, list(docs))["pooled"]
    return out


def cn_mic(types):
    """CN-MIC, from the stored document-disjoint predictions."""
    cn = pd.read_parquet(os.path.join(DATA, "cn_mic.parquet"))
    dm = {s: {x for x in str(v).split("|") if x}
          for s, v in zip(cn.std_smiles, cn.documents.fillna(""))}
    pred = pd.read_parquet(os.path.join(RES, "cn_predictions.parquet"))
    rows = []
    for rep, f in pred[pred["mode"] == "document"].groupby("rep"):
        r = three_ways(f.y.values, f.p.values,
                       [dm.get(s, set()) for s in f.std_smiles], types)
        rows.append(dict(corpus="CN-MIC", rep=int(rep), **r))
    return pd.DataFrame(rows)


def panel(types):
    """The 26-organism panel, refit on the same splits c07_pairwise.py uses."""
    z = np.load(os.path.join(M5, "features.npz"), allow_pickle=True)
    X = z["F"].astype(np.float32)
    idx = {s: i for i, s in enumerate(z["smiles"])}
    act = pd.read_parquet(os.path.join(M5, "activity.parquet"))
    act = act[act.std_smiles.isin(idx)].copy()
    act["fi"] = act.std_smiles.map(idx)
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
            rng = np.random.default_rng(900 + rep)          # c07's seed
            D = list(docs_all)
            rng.shuffle(D)
            strip = set(D[:max(3, int(round(len(D) * FRAC)))])
            m = g.docs.map(lambda S: bool(S & strip)).values
            tr, te = g[~m], g[m]
            if len(te) < 100 or te.active.nunique() < 2 or tr.active.nunique() < 2:
                continue
            mdl = lgb.LGBMClassifier(**{**P, "random_state": rep})
            mdl.fit(X[tr.fi.values], tr.active.values)
            p = mdl.predict_proba(X[te.fi.values])[:, 1]
            rows.append(dict(corpus=org, rep=rep,
                             **three_ways(te.active.values, p, list(te.docs), types)))
        q = [x for x in rows if x["corpus"] == org]
        if q:
            d = pd.DataFrame(q)
            print(f"  {org[:30]:30s} AUC_W all {d.auc_w_all.mean():.3f}  "
                  f"articles {d.auc_w_article.mean():.3f}  "
                  f"deposits {d.auc_w_deposit.mean():.3f}  "
                  f"deposit pair share {d.n_w_deposit.sum()/d.n_w_all.sum():.3f}",
                  flush=True)
    return pd.DataFrame(rows)


def report(name, d):
    m = d.mean(numeric_only=True)
    share = d.n_w_deposit.sum() / d.n_w_all.sum()
    print(f"\n{name}")
    print(f"  AUC_W, all groups        {m.auc_w_all:.4f}")
    print(f"  AUC_W, journal articles  {m.auc_w_article:.4f}")
    print(f"  AUC_W, deposits/patents  {m.auc_w_deposit:.4f}")
    print(f"  non-article pair share   {share:.4f}")
    return dict(auc_w_all=float(m.auc_w_all),
                auc_w_article=float(m.auc_w_article),
                auc_w_deposit=float(m.auc_w_deposit),
                nonarticle_pair_share=float(share),
                shift_article_minus_all=float(m.auc_w_article - m.auc_w_all))


def main():
    cn = pd.read_parquet(os.path.join(DATA, "cn_mic.parquet"))
    ids = {x for v in cn.documents.fillna("") for x in str(v).split("|") if x}
    dm = json.load(open(os.path.join(R7, "smi_docs.json")))
    ids |= {d for v in dm.values() for d in v}
    types = doc_types(ids)
    counts = pd.Series(list(types.values())).value_counts().to_dict()
    print(f"\ndocument types across both corpora: {counts}\n")

    c = cn_mic(types)
    print("26-organism panel, refitting on c07's splits ...", flush=True)
    p = panel(types)
    pd.concat([c, p], ignore_index=True).round(5).to_csv(
        os.path.join(RES, "doctype_within.csv"), index=False)

    out = dict(doc_type_counts={str(k): int(v) for k, v in counts.items()},
               cn_mic=report("CN-MIC, 10 document-disjoint folds", c),
               panel=report(f"26-organism panel, {p.corpus.nunique()} organisms "
                            f"x {REPS} folds", p))
    json.dump(out, open(os.path.join(RES, "doctype_within.json"), "w"), indent=1)
    print("\nwrote doctype_within.csv, doctype_within.json")


if __name__ == "__main__":
    main()
