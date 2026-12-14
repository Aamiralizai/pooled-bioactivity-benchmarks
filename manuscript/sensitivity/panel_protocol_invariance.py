#!/usr/bin/env python3
'Does the within-study term stay flat across protocols on all 25 organisms?'
import json
import os
from pathlib import Path
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import lightgbm as lgb

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pairauc import decompose_pairwise                      # noqa: E402

M5 = os.path.join(ROOT, "m5_crosskingdom", "data")
REPS = int(os.environ.get("REPS", "4"))
MIN_CPD, MIN_DOC = 400, 30
P = dict(objective="binary", learning_rate=.05, num_leaves=63,
         min_child_samples=20, subsample=.8, subsample_freq=1,
         colsample_bytree=.6, reg_lambda=1., n_estimators=300,
         verbose=-1, n_jobs=-1)


def split_groups(groups, frac, seed):
    g = defaultdict(list)
    for i, s in enumerate(groups):
        g[s].append(i)
    k = list(g.keys())
    np.random.default_rng(seed).shuffle(k)
    tgt = int(round(len(groups) * frac))
    te = []
    for kk in k:
        if len(te) >= tgt:
            break
        te.extend(g[kk])
    te = set(te)
    return (np.array([i for i in range(len(groups)) if i not in te]),
            np.array(sorted(te)))


def main():
    features = Path(M5) / "features.npz"
    if not features.is_file():
        # The release snapshot covers every compound in the archived panel.
        features = ROOT / "reproduction/panel_features.npz"
    z = np.load(features, allow_pickle=True)
    X = z["F"].astype(np.float32)
    smi, scaf = z["smiles"], z["scaffold"]
    idx = {s: i for i, s in enumerate(smi)}
    act = pd.read_parquet(os.path.join(M5, "activity.parquet"))
    act = act[act.std_smiles.isin(idx)].copy()
    act["fi"] = act.std_smiles.map(idx)
    act["scaffold"] = act.fi.map(lambda i: scaf[i])

    # the cached compound-to-study map, rather than reparsing the raw files
    sd = json.load(open(os.path.join(ROOT, "m7_external", "results",
                                     "smi_docs.json")))
    smi2docs = {k: set(v) for k, v in sd.items()}
    act["docs"] = act.std_smiles.map(lambda s: smi2docs.get(s, set()))

    cnt = act.groupby("target_organism").agg(
        n=("std_smiles", "nunique"),
        ndoc=("docs", lambda S: len({d for D in S for d in D})),
        pos=("active", "mean"))
    elig = cnt[(cnt.n >= MIN_CPD) & (cnt.ndoc >= MIN_DOC) &
               (cnt.pos > 0.05) & (cnt.pos < 0.95)].sort_values(
                   "n", ascending=False)
    print(f"{len(elig)} eligible organisms, {REPS} repeats each", flush=True)

    rows = []
    for n, org in enumerate(elig.index, 1):
        tg = act[act.target_organism == org].drop_duplicates(
            "std_smiles").reset_index(drop=True)
        docs = sorted({d for D in tg.docs for d in D})
        for mode in ("scaffold", "document"):
            for rep in range(REPS):
                if mode == "scaffold":
                    tri, tei = split_groups(tg.scaffold.tolist(), 0.3, 700 + rep)
                    tr, te = tg.iloc[tri], tg.iloc[tei]
                else:
                    rng = np.random.default_rng(900 + rep)
                    D = list(docs)
                    rng.shuffle(D)
                    strip = set(D[:max(3, int(round(len(D) * 0.3)))])
                    m = tg.docs.map(lambda S: bool(S & strip)).values
                    tr, te = tg[~m], tg[m]
                if len(te) < 25 or len(set(te.active)) < 2 \
                        or len(set(tr.active)) < 2:
                    continue
                mdl = lgb.LGBMClassifier(**{**P, "random_state": rep})
                mdl.fit(X[tr.fi.values], tr.active.values)
                p = mdl.predict_proba(X[te.fi.values])[:, 1]
                r = decompose_pairwise(te.active.values, p, list(te.docs))
                rows.append(dict(organism=org, mode=mode, rep=rep,
                                 n_test=len(te), pooled=r["pooled"],
                                 auc_w=r["auc_within"], auc_b=r["auc_between"],
                                 f_b=r["f_between"], n_w=r["n_within"]))
        d = pd.DataFrame([r for r in rows if r["organism"] == org])
        sc, dc = d[d["mode"] == "scaffold"], d[d["mode"] == "document"]
        if len(sc) and len(dc):
            print(f"  [{n:2d}/{len(elig)}] {org[:30]:30s} "
                  f"AUC_W {dc.auc_w.mean():.3f} study, {sc.auc_w.mean():.3f} "
                  f"scaffold  |  pooled {dc.pooled.mean():.3f} / "
                  f"{sc.pooled.mean():.3f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(HERE / "panel_protocol_invariance_folds.csv", index=False)
    per = df.groupby(["organism", "mode"]).mean(numeric_only=True).reset_index()
    piv = per.pivot(index="organism", columns="mode",
                    values=["pooled", "auc_w", "auc_b"])
    out = []
    for org in piv.index:
        out.append(dict(organism=org,
                        pooled_study=piv[("pooled", "document")][org],
                        pooled_scaffold=piv[("pooled", "scaffold")][org],
                        AUC_W_study=piv[("auc_w", "document")][org],
                        AUC_W_scaffold=piv[("auc_w", "scaffold")][org],
                        AUC_B_study=piv[("auc_b", "document")][org],
                        AUC_B_scaffold=piv[("auc_b", "scaffold")][org]))
    t = pd.DataFrame(out)
    t["d_pooled"] = t.pooled_scaffold - t.pooled_study
    t["d_AUC_W"] = t.AUC_W_scaffold - t.AUC_W_study
    t["d_AUC_B"] = t.AUC_B_scaffold - t.AUC_B_study
    t = t.round(4)
    t.to_csv(HERE / "tables" / "table_S26_panel_protocol_invariance.csv", index=False)

    from scipy import stats
    print("\npanel means over", len(t), "organisms")
    print(f"  pooled   study {t.pooled_study.mean():.4f}   "
          f"scaffold {t.pooled_scaffold.mean():.4f}   "
          f"difference {t.d_pooled.mean():+.4f}")
    print(f"  AUC_W    study {t.AUC_W_study.mean():.4f}   "
          f"scaffold {t.AUC_W_scaffold.mean():.4f}   "
          f"difference {t.d_AUC_W.mean():+.4f}")
    print(f"  AUC_B    study {t.AUC_B_study.mean():.4f}   "
          f"scaffold {t.AUC_B_scaffold.mean():.4f}   "
          f"difference {t.d_AUC_B.mean():+.4f}")
    for col, name in (("d_pooled", "pooled"), ("d_AUC_W", "AUC_W"),
                      ("d_AUC_B", "AUC_B")):
        w = stats.wilcoxon(t[col])
        print(f"  {name:7s} higher under scaffold in "
              f"{(t[col] > 0).sum()} of {len(t)}, Wilcoxon p = {w.pvalue:.2g}")
    # No apportionment is reported. A change in a component AUC is not its
    # weighted contribution to the change in the pooled value, because f_W is
    # about 0.015 and the two protocols weight different pair sets.
    print(f"\n  component changes, not weighted contributions: "
          f"AUC_W {t.d_AUC_W.mean():+.4f}, AUC_B {t.d_AUC_B.mean():+.4f}, "
          f"pooled {t.d_pooled.mean():+.4f}")
    json.dump(dict(organisms=int(len(t)), reps=REPS,
                   pooled_study=float(t.pooled_study.mean()),
                   pooled_scaffold=float(t.pooled_scaffold.mean()),
                   auc_w_study=float(t.AUC_W_study.mean()),
                   auc_w_scaffold=float(t.AUC_W_scaffold.mean()),
                   auc_b_study=float(t.AUC_B_study.mean()),
                   auc_b_scaffold=float(t.AUC_B_scaffold.mean()),
                   d_pooled=float(t.d_pooled.mean()),
                   d_auc_w=float(t.d_AUC_W.mean()),
                   d_auc_b=float(t.d_AUC_B.mean()),
                   auc_w_higher_scaffold=int((t.d_AUC_W > 0).sum()),
                   auc_w_p=float(stats.wilcoxon(t.d_AUC_W).pvalue)),
              open(HERE / "panel_protocol_invariance.json", "w"), indent=1)
    print("\nwrote tables/table_S26_panel_protocol_invariance.csv")


if __name__ == "__main__":
    main()
