#!/usr/bin/env python3
"""The 25-organism comparison on compounds carrying exactly one publication.

The document protocol holds out publications, but it does not keep every
publication whole. A compound measured in both a held-out paper and a retained
one is sent to test by the first, while the second paper's other compounds
stay in training, so that paper straddles the split. CN-MIC showed this
reaches 2.8% of test compounds per fold, and that removing it makes the effect
larger rather than smaller. The panel is the headline result, so the same
check belongs there.

Restricting each organism to compounds linked to exactly one source
publication makes the bridge impossible by construction. Across the whole
corpus 5.8% of compounds carry more than one, with one structure linked to 857
documents, so the restriction bites harder here than it does in CN-MIC.

The model is the fixed panel LightGBM throughout and no donor pool is used, so
the full-corpus arm here is not identical to the pooled-arm figures of the
main panel. The two arms within this script differ only in the corpus, which
is the contrast the script exists to make.

The restriction is not a random sample. A compound survives it by never having
been re-measured in a second paper, which selects for less-studied chemistry.
That is reported rather than argued away.
"""
import os, sys, json, warnings
from collections import defaultdict
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from scipy import stats
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
M7 = os.path.join(HERE, ".."); ROOT = os.path.join(M7, "..")
M5 = os.path.join(ROOT, "m5_crosskingdom", "data")
RES = os.path.join(M7, "results")
sys.path.insert(0, os.path.join(ROOT, "src"))
from pairauc import decompose_pairwise

REPS = int(os.environ.get("REPS", "6")); FRAC = 0.30
MIN_CPD = int(os.environ.get("MIN_CPD", "400")); MIN_DOC = int(os.environ.get("MIN_DOC", "30"))
MIN_TEST = int(os.environ.get("MIN_TEST", "25"))
P = dict(objective="binary", learning_rate=.05, num_leaves=63, min_child_samples=20,
         subsample=.8, subsample_freq=1, colsample_bytree=.6, reg_lambda=1.,
         n_estimators=300, verbose=-1, n_jobs=-1)

def split_groups(groups, frac, seed):
    g = defaultdict(list)
    for i, s in enumerate(groups): g[s].append(i)
    k = list(g); np.random.default_rng(seed).shuffle(k)
    tgt = int(round(len(groups) * frac)); te = []
    for kk in k:
        if len(te) >= tgt: break
        te.extend(g[kk])
    te = set(te)
    return (np.array([i for i in range(len(groups)) if i not in te]),
            np.array(sorted(te)))

def bridged(train_docs, test_docs):
    tr = {d for D in train_docs for d in D}
    return sum(1 for D in test_docs if D & tr)

def run(tg, X, label):
    docs = sorted({d for D in tg.docs for d in D})
    rows, dec = [], []
    for mode in ("scaffold", "document"):
        for rep in range(REPS):
            if mode == "scaffold":
                tri, tei = split_groups(tg.scaffold.tolist(), FRAC, 700 + rep)
                tr, te = tg.iloc[tri], tg.iloc[tei]
            else:
                rng = np.random.default_rng(900 + rep)
                D = list(docs); rng.shuffle(D)
                strip = set(D[:max(3, int(round(len(D) * FRAC)))])
                m = tg.docs.map(lambda S: bool(S & strip)).values
                tr, te = tg[~m], tg[m]
            if len(te) < MIN_TEST or te.active.nunique() < 2 or tr.active.nunique() < 2:
                continue
            mdl = lgb.LGBMClassifier(**{**P, "random_state": rep})
            mdl.fit(X[tr.fi.values], tr.active.values)
            p = mdl.predict_proba(X[te.fi.values])[:, 1]
            nb = bridged(tr.docs, list(te.docs)) if mode == "document" else 0
            rows.append(dict(corpus=label, organism=tg.target_organism.iloc[0],
                             mode=mode, rep=rep, n_train=len(tr), n_test=len(te),
                             roc_auc=roc_auc_score(te.active.values, p),
                             n_bridged=nb, frac_bridged=nb / len(te)))
            if mode == "document":
                r = decompose_pairwise(te.active.values, p, list(te.docs))
                if r:
                    dec.append(dict(corpus=label, organism=tg.target_organism.iloc[0],
                                    rep=rep, auc_within=r["auc_within"],
                                    auc_between=r["auc_between"],
                                    f_between=r["f_between"]))
    return rows, dec

def main():
    z = np.load(os.path.join(M5, "features.npz"), allow_pickle=True)
    X = z["F"].astype(np.float32)
    idx = {s: i for i, s in enumerate(z["smiles"])}
    scaf = {s: c for s, c in zip(z["smiles"], z["scaffold"])}
    act = pd.read_parquet(os.path.join(M5, "activity.parquet"))
    act = act[act.std_smiles.isin(idx)].copy()
    act["fi"] = act.std_smiles.map(idx); act["scaffold"] = act.std_smiles.map(scaf)
    sd = json.load(open(os.path.join(RES, "smi_docs.json")))
    act["docs"] = act.std_smiles.map(lambda s: set(sd.get(s, ())))

    nd = act.drop_duplicates("std_smiles").docs.map(len)
    print(f"panel: {act.std_smiles.nunique():,} compounds, "
          f"{int((nd > 1).sum()):,} ({100*(nd > 1).mean():.1f}%) in more than one "
          f"publication, maximum {int(nd.max())}", flush=True)

    cnt = act.groupby("target_organism").agg(
        n=("std_smiles", "nunique"),
        ndoc=("docs", lambda S: len({d for D in S for d in D})),
        pos=("active", "mean"))
    elig = cnt[(cnt.n >= MIN_CPD) & (cnt.ndoc >= MIN_DOC) &
               (cnt.pos > .05) & (cnt.pos < .95)].sort_values("n", ascending=False)
    print(f"eligible under the full corpus: {len(elig)} organisms\n", flush=True)

    rows, dec, keptrow = [], [], []
    for org in elig.index:
        tg = act[act.target_organism == org].drop_duplicates("std_smiles").reset_index(drop=True)
        one = tg[tg.docs.map(len) == 1].reset_index(drop=True)
        ndoc_one = len({d for D in one.docs for d in D})
        ok = (len(one) >= MIN_CPD and ndoc_one >= MIN_DOC
              and .05 < one.active.mean() < .95)
        keptrow.append(dict(organism=org, n_full=len(tg), n_strict=len(one),
                            frac_kept=len(one) / len(tg),
                            ndoc_full=len({d for D in tg.docs for d in D}),
                            ndoc_strict=ndoc_one,
                            pos_full=float(tg.active.mean()),
                            pos_strict=float(one.active.mean()),
                            strict_eligible=bool(ok)))
        r1, d1 = run(tg, X, "full corpus")
        rows += r1; dec += d1
        if ok:
            r2, d2 = run(one, X, "single-publication compounds only")
            rows += r2; dec += d2
        f = pd.DataFrame([x for x in r1 if x["mode"] == "scaffold"]).roc_auc.mean()
        g = pd.DataFrame([x for x in r1 if x["mode"] == "document"]).roc_auc.mean()
        s = e = float("nan")
        if ok and r2:
            s = pd.DataFrame([x for x in r2 if x["mode"] == "scaffold"]).roc_auc.mean()
            e = pd.DataFrame([x for x in r2 if x["mode"] == "document"]).roc_auc.mean()
        print(f"  {org[:30]:30s} full {f:.3f}/{g:.3f} drop {f-g:+.3f} | "
              f"strict {s:.3f}/{e:.3f} drop {s-e:+.3f} | kept {len(one)}/{len(tg)}",
              flush=True)

    R = pd.DataFrame(rows); D = pd.DataFrame(dec); K = pd.DataFrame(keptrow)
    R.to_csv(os.path.join(RES, "strict_panel_splits.csv"), index=False)
    D.to_csv(os.path.join(RES, "strict_panel_decomposition.csv"), index=False)
    K.round(4).to_csv(os.path.join(RES, "strict_panel_corpora.csv"), index=False)

    out = {}
    per = []
    for lab, sub in R.groupby("corpus", sort=False):
        w = sub.pivot_table(index="organism", columns="mode", values="roc_auc", aggfunc="mean")
        w["drop"] = w["scaffold"] - w["document"]
        dd = D[D.corpus == lab].groupby("organism")[["auc_within", "auc_between"]].mean()
        w = w.join(dd); w["gap"] = w.auc_between - w.auc_within
        w["corpus"] = lab
        per.append(w.reset_index())
        br = sub[sub["mode"] == "document"].frac_bridged
        out[lab] = dict(
            n_organisms=int(len(w)),
            scaffold=float(w.scaffold.mean()), document=float(w.document.mean()),
            drop=float(w["drop"].mean()), drop_wins=int((w["drop"] > 0).sum()),
            drop_min=float(w["drop"].min()), drop_max=float(w["drop"].max()),
            drop_p=float(stats.wilcoxon(w["drop"]).pvalue),
            auc_within=float(w.auc_within.mean()), auc_between=float(w.auc_between.mean()),
            gap=float(w.gap.mean()), gap_wins=int((w.gap > 0).sum()),
            gap_p=float(stats.wilcoxon(w.gap).pvalue),
            f_between=float(D[D.corpus == lab].f_between.mean()),
            frac_bridged_mean=float(br.mean()), frac_bridged_max=float(br.max()))
    pd.concat(per, ignore_index=True).round(5).to_csv(
        os.path.join(RES, "strict_panel_per_organism.csv"), index=False)

    print(f"\n{'corpus':38s}{'n':>4}{'scaffold':>10}{'document':>10}{'drop':>9}"
          f"{'wins':>7}{'AUC_W':>9}{'AUC_B':>9}{'gap':>9}{'bridged':>10}")
    print("-" * 115)
    for lab, v in out.items():
        print(f"{lab:38s}{v['n_organisms']:>4}{v['scaffold']:>10.4f}{v['document']:>10.4f}"
              f"{v['drop']:>9.4f}{v['drop_wins']:>4}/{v['n_organisms']:<2}"
              f"{v['auc_within']:>9.4f}{v['auc_between']:>9.4f}{v['gap']:>9.4f}"
              f"{v['frac_bridged_mean']:>10.4f}")
    out["n_dropped_for_eligibility"] = int((~K.strict_eligible).sum())
    out["dropped_organisms"] = K[~K.strict_eligible].organism.tolist()
    out["frac_compounds_kept"] = float(K.n_strict.sum() / K.n_full.sum())
    json.dump(out, open(os.path.join(RES, "strict_panel.json"), "w"), indent=1)
    print(f"\n{out['n_dropped_for_eligibility']} organisms fall below the thresholds "
          f"under the restriction: {out['dropped_organisms']}")
    print("wrote strict_panel_splits.csv, strict_panel_decomposition.csv, "
          "strict_panel_per_organism.csv, strict_panel_corpora.csv, strict_panel.json")

if __name__ == "__main__":
    main()
