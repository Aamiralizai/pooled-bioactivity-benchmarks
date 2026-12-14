#!/usr/bin/env python3
"""Module 14d, rebuilt. SUPERSEDES m7_04_diversity.py.

m7_04 reported P(nearest neighbour agrees on the label | neighbour is in a
DIFFERENT publication). For C. auris that conditional was 0.50, and it was read
as "there is no cross-publication SAR in this corpus". The denominator was not
printed. It is ~12 compounds: 94.3% of C. auris compounds have their nearest
neighbour inside their own paper, so the complement is tiny. A conditional on
twelve items cannot carry that claim, and the claim is withdrawn.

Two changes here:

  1. every fraction is printed with its denominator;

  2. the cross-publication question is asked with an estimator that uses the
     whole corpus. For each compound we take its nearest neighbour AMONG
     COMPOUNDS SHARING NO DOCUMENT WITH IT -- a forced cross-document
     neighbour, defined for essentially every compound -- and ask whether the
     labels agree.

Raw agreement is also reported as Cohen's kappa, because agreement is inflated
by class prevalence: a corpus that is 90% active gets 0.82 agreement from
chance alone.
"""
import os, json, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
M7   = os.path.join(HERE, ".."); ROOT = os.path.join(M7, "..")
RES  = os.path.join(M7, "results"); M5 = os.path.join(ROOT, "m5_crosskingdom", "data")
NSUB  = int(os.environ.get("NSUB", "10"))
HOSTS = ["Candida albicans", "Escherichia coli", "Mycobacterium tuberculosis"]

def kappa(agree_frac, p):
    """Cohen's kappa for label agreement between two draws at prevalence p."""
    pe = p * p + (1 - p) * (1 - p)
    return (agree_frac - pe) / (1 - pe) if pe < 1 else np.nan

def sim_matrix(F):
    B = (F > 0).astype(np.float32)
    pc = B.sum(1)
    inter = B @ B.T
    union = pc[:, None] + pc[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)

def profile(sub, X, label):
    F = X[sub.fi.values]
    T = sim_matrix(F)
    n = len(sub)
    np.fill_diagonal(T, -1.0)
    docs = sub.docs.tolist(); act = sub.active.values.astype(int)
    p = float(act.mean())

    # unconstrained nearest neighbour
    ni = T.argmax(1); nn = T[np.arange(n), ni]
    same = np.array([bool(docs[i] & docs[ni[i]]) for i in range(n)])
    agree = (act == act[ni])

    # forced CROSS-DOCUMENT nearest neighbour: mask out anything sharing a doc
    Tx = T.copy()
    for i in range(n):
        di = docs[i]
        if not di:
            continue
        share = np.array([bool(di & docs[j]) for j in range(n)])
        Tx[i, share] = -1.0
    has_x = (Tx.max(1) > -1.0)
    xi = Tx.argmax(1)
    x_agree = (act == act[xi])[has_x]
    x_nn = Tx[np.arange(n), xi][has_x]
    x_frac = float(x_agree.mean()) if has_x.any() else np.nan

    def blk(mask, agr):
        k = int(mask.sum())
        f = float(agr[mask].mean()) if k else np.nan
        return k, (round(f, 3) if k else None), (round(kappa(f, p), 3) if k else None)

    n_same, f_same, k_same = blk(same, agree)
    n_diff, f_diff, k_diff = blk(~same, agree)

    return dict(
        corpus=label, n=n, n_docs=len({d for D in docs for d in D}),
        pos_rate=round(p, 3),
        scaf_per_cpd=round(sub.scaffold.nunique() / n, 3),
        mean_nn_tanimoto=round(float(nn.mean()), 3),
        n_nn_same_doc=int(same.sum()), frac_nn_same_doc=round(float(same.mean()), 3),
        n_same_doc=n_same, agree_same_doc=f_same, kappa_same_doc=k_same,
        n_diff_doc=n_diff, agree_diff_doc=f_diff, kappa_diff_doc=k_diff,
        n_forced_x=int(has_x.sum()),
        mean_forced_x_tanimoto=round(float(x_nn.mean()), 3) if has_x.any() else None,
        agree_forced_x=round(x_frac, 3), kappa_forced_x=round(kappa(x_frac, p), 3))

def main():
    z = np.load(os.path.join(M5, "features.npz"), allow_pickle=True)
    X = z["F"].astype(np.float32); smi = z["smiles"]; scaf = z["scaffold"]
    idx = {s: i for i, s in enumerate(smi)}
    act = pd.read_parquet(os.path.join(M5, "activity.parquet"))
    act = act[act.std_smiles.isin(idx)].copy()
    act["fi"] = act.std_smiles.map(idx); act["scaffold"] = act.fi.map(lambda i: scaf[i])
    dm = json.load(open(os.path.join(RES, "smi_docs.json")))
    act["docs"] = act.std_smiles.map(lambda s: set(dm.get(s, [])))

    rows = []
    au = act[act.target_organism == "Candidozyma auris"].drop_duplicates("std_smiles")
    au = au[au.docs.map(len) > 0].reset_index(drop=True)
    rows.append(profile(au, X, "C. auris (whole corpus)"))
    print(pd.DataFrame(rows[-1:]).T.to_string(), flush=True)

    for host in HOSTS:
        tg = act[act.target_organism == host].drop_duplicates("std_smiles")
        tg = tg[tg.docs.map(len) > 0].reset_index(drop=True)
        alld = sorted({d for D in tg.docs for d in D})
        acc = []
        for rep in range(NSUB):
            rng = np.random.default_rng(6000 + rep)
            ds = set(rng.choice(alld, 33, replace=False))
            sub = tg[tg.docs.map(lambda S: bool(S & ds))]
            if len(sub) > len(au): sub = sub.sample(len(au), random_state=rep)
            if len(sub) < 60: continue
            acc.append(profile(sub.reset_index(drop=True), X, host))
        if acc:
            d = pd.DataFrame(acc)
            m = d.drop(columns=["corpus"]).mean(numeric_only=True).round(3).to_dict()
            m["corpus"] = f"{host} (33-publication subsample, mean of {len(acc)})"
            rows.append(m)
            print(f"\n{m['corpus']}", flush=True)
            print(pd.DataFrame([m]).T.to_string(), flush=True)

    out = pd.DataFrame(rows)
    cols = ["corpus", "n", "n_docs", "pos_rate", "scaf_per_cpd", "mean_nn_tanimoto",
            "n_nn_same_doc", "frac_nn_same_doc",
            "n_same_doc", "agree_same_doc", "kappa_same_doc",
            "n_diff_doc", "agree_diff_doc", "kappa_diff_doc",
            "n_forced_x", "mean_forced_x_tanimoto", "agree_forced_x", "kappa_forced_x"]
    out = out[cols]
    out.to_csv(os.path.join(RES, "diversity_v2.csv"), index=False)
    print("\n" + "=" * 78)
    print(out.to_string(index=False))
    print("\nwrote diversity_v2.csv")
    a = out.iloc[0]
    print(f"\nC. auris: {a.frac_nn_same_doc:.0%} of compounds have their nearest neighbour "
          f"inside their own publication, leaving n = {int(a.n_diff_doc)} for the "
          f"unconstrained cross-publication conditional. On the forced cross-document "
          f"neighbour (n = {int(a.n_forced_x)}) agreement is {a.agree_forced_x:.3f}, "
          f"kappa = {a.kappa_forced_x:+.3f}.")

if __name__ == "__main__":
    main()
