#!/usr/bin/env python3
"""Does the choice of metric change which model you pick?

Showing that pooled and within-publication AUC differ is a statement about
numbers. The question that decides whether it matters in practice is whether
they disagree about the ORDERING of candidate models -- because that ordering
is what a benchmark is used for.

Every configuration in the CN-MIC grid is trained on identical document-
disjoint folds and scored two ways on the same predictions:

    pooled AUC                 what a benchmark reports
    exact within-publication   the fraction of same-paper positive-negative
                               pairs ordered correctly

Then the two rankings are compared by Spearman and Kendall, and the top model
under each is recorded. If the winner differs, current benchmark practice can
select a model that is not the best one for ranking inside a series.
"""
import os, json, sys, time, warnings
import numpy as np, pandas as pd
from collections import defaultdict
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
M9   = os.path.join(HERE, ".."); ROOT = os.path.join(M9, "..")
RES  = os.path.join(M9, "results"); M5 = os.path.join(ROOT, "m5_crosskingdom", "data")
sys.path.insert(0, os.path.join(ROOT, "src"))
from pairauc import decompose_pairwise

REPS = int(os.environ.get("REPS", "6")); FRAC = 0.30

def GRID():
    g = []
    for C in (0.01, 0.05, 0.5):        g.append(("Logistic", {"C": C}))
    for nl in (31, 63):                g.append(("LightGBM", {"num_leaves": nl, "learning_rate": 0.05}))
    g.append(("LightGBM", {"num_leaves": 15, "learning_rate": 0.02, "reg_lambda": 10.}))
    for md in (4, 6):                  g.append(("XGBoost", {"max_depth": md, "learning_rate": 0.05}))
    g.append(("XGBoost", {"max_depth": 3, "learning_rate": 0.02, "reg_lambda": 10.}))
    for msl in (1, 4):                 g.append(("ExtraTrees", {"min_samples_leaf": msl}))
    g.append(("RandomForest", {"min_samples_leaf": 2}))
    g.append(("MLP", {"hidden_layer_sizes": (256, 64), "alpha": 1e-4}))
    g.append(("MLP", {"hidden_layer_sizes": (512,), "alpha": 1e-3}))
    return g

SCALE = {"Logistic", "MLP"}

def build(fam, hp, seed):
    if fam == "Logistic":     return LogisticRegression(max_iter=3000, random_state=seed, **hp)
    if fam == "LightGBM":     return lgb.LGBMClassifier(n_estimators=300, subsample=.8,
                                  subsample_freq=1, colsample_bytree=.6, verbose=-1,
                                  n_jobs=-1, random_state=seed, **hp)
    if fam == "XGBoost":      return XGBClassifier(n_estimators=400, subsample=.8,
                                  colsample_bytree=.6, n_jobs=-1, eval_metric="logloss",
                                  random_state=seed, **hp)
    if fam == "ExtraTrees":   return ExtraTreesClassifier(n_estimators=250, n_jobs=-1,
                                  random_state=seed, **hp)
    if fam == "RandomForest": return RandomForestClassifier(n_estimators=250, n_jobs=-1,
                                  random_state=seed, **hp)
    if fam == "MLP":          return MLPClassifier(max_iter=400, early_stopping=True,
                                  random_state=seed, **hp)

def std32(A, B):
    mu = A.mean(0, dtype=np.float32); sd = A.std(0, dtype=np.float32); sd[sd < 1e-8] = 1.
    return ((A - mu) / sd).astype(np.float32), ((B - mu) / sd).astype(np.float32)

def name(fam, hp):
    return f"{fam}[{','.join(f'{k}={v}' for k, v in hp.items())}]"

def main():
    t0 = time.time()
    cn = pd.read_parquet(os.path.join(M9, "data", "cn_mic.parquet"))
    cn["docs"] = cn.documents.map(lambda s: set(s.split("|")))
    z = np.load(os.path.join(M5, "features.npz"), allow_pickle=True)
    X = z["F"].astype(np.float32); idx = {s: i for i, s in enumerate(z["smiles"])}
    scaf = {s: c for s, c in zip(z["smiles"], z["scaffold"])}
    cn = cn[cn.std_smiles.isin(idx)].reset_index(drop=True)
    cn["fi"] = cn.std_smiles.map(idx); cn["scaffold"] = cn.std_smiles.map(scaf)
    docs_all = sorted({d for D in cn.docs for d in D})
    grid = GRID()
    print(f"CN-MIC {len(cn)} compounds, {len(docs_all)} publications | "
          f"{len(grid)} configurations x {REPS} document-disjoint folds\n", flush=True)

    rows = []
    for rep in range(REPS):
        rng = np.random.default_rng(2000 + rep)
        D = list(docs_all); rng.shuffle(D)
        strip = set(D[:max(3, int(round(len(D) * FRAC)))])
        m = cn.docs.map(lambda S: bool(S & strip)).values
        tr, te = cn[~m], cn[m]
        if te.active.nunique() < 2: continue
        Xt, Xe = X[tr.fi.values], X[te.fi.values]
        yt, ye = tr.active.values, te.active.values
        sets = list(te.docs)
        # a compound in several publications belongs to one series per
        # publication, as it belongs to several publications
        ser = [{f"{d}|{s}" for d in S} for S, s in zip(te.docs, te.scaffold)]
        print(f"fold {rep}: train {len(tr)} test {len(te)} "
              f"({te.active.mean():.1%} active, {len(strip)} held-out publications)",
              flush=True)
        for fam, hp in grid:
            A, B = (std32(Xt, Xe) if fam in SCALE else (Xt, Xe))
            mdl = build(fam, hp, rep); mdl.fit(A, yt)
            p = mdl.predict_proba(B)[:, 1]
            pooled = roc_auc_score(ye, p)
            r = decompose_pairwise(ye, p, sets)
            rs = decompose_pairwise(ye, p, ser)
            rows.append(dict(model=name(fam, hp), family=fam, rep=rep,
                             pooled=round(pooled, 5),
                             within_publication=round(r["auc_within"], 5),
                             between_publication=round(r["auc_between"], 5),
                             within_series=round(rs["auc_within"], 5),
                             f_between=round(r["f_between"], 5),
                             residual=r["residual"]))
            print(f"    {name(fam, hp)[:44]:44s} pooled {pooled:.4f}  "
                  f"within-pub {r['auc_within']:.4f}  within-series {rs['auc_within']:.4f}",
                  flush=True)

    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(RES, "model_ranking.csv"), index=False)
    s = (r.groupby(["model", "family"])
           .agg(pooled=("pooled", "mean"), within_publication=("within_publication", "mean"),
                within_series=("within_series", "mean"),
                between_publication=("between_publication", "mean"), n=("pooled", "size"))
           .reset_index().sort_values("pooled", ascending=False))
    s["rank_pooled"] = s.pooled.rank(ascending=False).astype(int)
    s["rank_within"] = s.within_publication.rank(ascending=False).astype(int)
    s["rank_shift"] = s.rank_pooled - s.rank_within
    s.round(5).to_csv(os.path.join(RES, "model_ranking_summary.csv"), index=False)

    sp = stats.spearmanr(s.pooled, s.within_publication)
    kt = stats.kendalltau(s.pooled, s.within_publication)
    sp_s = stats.spearmanr(s.pooled, s.within_series)
    top_p = s.loc[s.pooled.idxmax()]; top_w = s.loc[s.within_publication.idxmax()]
    print("\n" + "=" * 112)
    print(f"{'model':46s}{'pooled':>9}{'rank':>6}{'within-pub':>12}{'rank':>6}"
          f"{'shift':>7}{'within-series':>15}")
    print("-" * 112)
    for _, q in s.iterrows():
        print(f"{q.model[:46]:46s}{q.pooled:9.4f}{q.rank_pooled:6d}"
              f"{q.within_publication:12.4f}{q.rank_within:6d}{q.rank_shift:+7d}"
              f"{q.within_series:15.4f}")
    print("-" * 112)
    print(f"\nSpearman(pooled, within-publication) = {sp.statistic:+.3f}  p = {sp.pvalue:.4f}")
    print(f"Kendall (pooled, within-publication) = {kt.statistic:+.3f}  p = {kt.pvalue:.4f}")
    print(f"Spearman(pooled, within-series)      = {sp_s.statistic:+.3f}  p = {sp_s.pvalue:.4f}")
    print(f"\nbest by pooled AUC              : {top_p.model}  "
          f"(pooled {top_p.pooled:.4f}, within-pub {top_p.within_publication:.4f}, "
          f"rank {int(top_p.rank_within)} of {len(s)} on within-pub)")
    print(f"best by within-publication AUC  : {top_w.model}  "
          f"(within-pub {top_w.within_publication:.4f}, pooled {top_w.pooled:.4f}, "
          f"rank {int(top_w.rank_pooled)} of {len(s)} on pooled)")
    same = top_p.model == top_w.model
    print(f"\nsame model chosen by both metrics: {same}")
    print(f"largest rank shift: {int(s.rank_shift.abs().max())} places "
          f"({s.loc[s.rank_shift.abs().idxmax(), 'model']})")
    json.dump(dict(n_models=int(len(s)), n_folds=int(r.rep.nunique()),
                   spearman=float(sp.statistic), spearman_p=float(sp.pvalue),
                   kendall=float(kt.statistic), kendall_p=float(kt.pvalue),
                   spearman_series=float(sp_s.statistic), spearman_series_p=float(sp_s.pvalue),
                   top_by_pooled=str(top_p.model), top_by_pooled_within=float(top_p.within_publication),
                   top_by_pooled_within_rank=int(top_p.rank_within),
                   top_by_within=str(top_w.model), top_by_within_pooled=float(top_w.pooled),
                   top_by_within_pooled_rank=int(top_w.rank_pooled),
                   same_winner=bool(same),
                   max_rank_shift=int(s.rank_shift.abs().max()),
                   pooled_spread=float(s.pooled.max() - s.pooled.min()),
                   within_spread=float(s.within_publication.max() - s.within_publication.min()),
                   max_residual=float(r.residual.max())),
              open(os.path.join(RES, "model_ranking.json"), "w"), indent=1)
    print(f"\nwrote model_ranking_summary.csv  ({time.time()-t0:.0f}s)")

if __name__ == "__main__":
    main()
