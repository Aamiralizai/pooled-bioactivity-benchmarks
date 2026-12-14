#!/usr/bin/env python3
"""Exact pairwise decomposition of ROC-AUC into within-group and cross-group
positive-negative comparisons.

ROC-AUC is the fraction of positive-negative pairs the model orders correctly,
ties counting a half:

    AUC = (1 / (n+ n-)) * sum_{i in pos, j in neg} I_ij
    I_ij = 1 if p_i > p_j, 0.5 if p_i = p_j, 0 otherwise.

Every such pair either falls inside one group or spans two. That partition is
exhaustive and disjoint, so

    AUC_pooled = f_W * AUC_W + f_B * AUC_B,     f_W = N_W / (N_W + N_B)

holds exactly, with no modelling assumption (Sudjianto and Liu 2025). This is
what the manuscript needs; an AUC computed on group-mean or group-centred
scores is a transformed-score diagnostic and satisfies no such identity.

Groups here are source studies, and a compound may belong to several. A
PAIR is therefore classified, not a compound: it is a within-pair when the two
compounds share at least one publication. That is the only definition that
stays exhaustive and disjoint without assigning multi-publication compounds
arbitrarily to one paper.

The total is computed from the rank statistic, so it is exact including ties;
the within-sum is computed by enumerating the sharing pairs, which are few;
and the cross-sum is the difference. The identity is asserted, not assumed.
"""
import numpy as np
from scipy.stats import rankdata

def _pair_sum_total(y, p):
    """sum of I_ij over all positive-negative pairs, exact with ties."""
    y = np.asarray(y); p = np.asarray(p, dtype=float)
    pos = y == 1; npos = int(pos.sum()); nneg = int((~pos).sum())
    if npos == 0 or nneg == 0:
        return np.nan, 0
    r = rankdata(p, method="average")
    U = r[pos].sum() - npos * (npos + 1) / 2.0
    return float(U), npos * nneg

def _I(a, b):
    """I_ij for score arrays a (positives) and b (negatives), summed."""
    d = a[:, None] - b[None, :]
    return float((d > 0).sum() + 0.5 * (d == 0).sum())

def decompose_pairwise(y, p, groups):
    """Exact within/between decomposition.

    y       : binary labels
    p       : scores
    groups  : sequence of iterables -- the group ids each item belongs to
              (a set per item; singletons are fine)

    Returns a dict with the two component AUCs, their pair counts and weights,
    the pooled value, and the reconstruction residual (which must be ~0).

    Computed per group with vectorised sums, which double-counts any pair that
    shares two or more groups; the excess is then subtracted exactly. Only
    items belonging to more than one group can produce such a pair, so the
    correction touches a small subset.
    """
    y = np.asarray(y).astype(int); p = np.asarray(p, dtype=float)
    gs = [frozenset(g) for g in groups]
    tot_sum, tot_n = _pair_sum_total(y, p)
    if not np.isfinite(tot_sum) or tot_n == 0:
        return None

    members = {}
    for i, G in enumerate(gs):
        for g in G:
            members.setdefault(g, []).append(i)

    w_sum = 0.0; w_n = 0
    for g, idx in members.items():
        idx = np.asarray(idx); yi = y[idx]
        P = idx[yi == 1]; N = idx[yi == 0]
        if len(P) == 0 or len(N) == 0:
            continue
        w_sum += _I(p[P], p[N]); w_n += len(P) * len(N)

    # subtract the excess from pairs sharing k > 1 groups, counted k times
    multi = [i for i, G in enumerate(gs) if len(G) > 1]
    if multi:
        cand = {}
        for i in multi:
            for g in gs[i]:
                cand.setdefault(g, set()).add(i)
        pairs = set()
        for g, S in cand.items():
            S = sorted(S)
            # partners of a multi-group item in this group: any co-member that
            # is itself multi-group (a pair needs both ends multi to share 2+)
            for a_i in range(len(S)):
                for b_i in range(a_i + 1, len(S)):
                    i, j = S[a_i], S[b_i]
                    if y[i] != y[j]:
                        pairs.add((i, j))
        for i, j in pairs:
            k = len(gs[i] & gs[j])
            if k < 2:
                continue
            a, b = (i, j) if y[i] == 1 else (j, i)
            d = p[a] - p[b]
            I = 1.0 if d > 0 else (0.5 if d == 0 else 0.0)
            w_sum -= (k - 1) * I; w_n -= (k - 1)

    b_sum = tot_sum - w_sum; b_n = tot_n - w_n
    auc_w = w_sum / w_n if w_n else np.nan
    auc_b = b_sum / b_n if b_n else np.nan
    pooled = tot_sum / tot_n
    recon = (w_n / tot_n) * (auc_w if w_n else 0) + (b_n / tot_n) * (auc_b if b_n else 0)
    return dict(pooled=pooled, auc_within=auc_w, auc_between=auc_b,
                n_within=w_n, n_between=b_n, n_pairs=tot_n,
                f_within=w_n / tot_n, f_between=b_n / tot_n,
                reconstructed=recon, residual=abs(recon - pooled))

def decompose_fast(y, p, group_ids):
    """Same decomposition for the single-membership case (one group per item).

    Vectorised; use when every item has exactly one group id.
    """
    y = np.asarray(y).astype(int); p = np.asarray(p, dtype=float)
    g = np.asarray(group_ids)
    tot_sum, tot_n = _pair_sum_total(y, p)
    if not np.isfinite(tot_sum) or tot_n == 0:
        return None
    w_sum = 0.0; w_n = 0
    for gg in np.unique(g):
        m = g == gg
        a = p[m & (y == 1)]; b = p[m & (y == 0)]
        if len(a) == 0 or len(b) == 0:
            continue
        w_sum += _I(a, b); w_n += len(a) * len(b)
    b_sum = tot_sum - w_sum; b_n = tot_n - w_n
    auc_w = w_sum / w_n if w_n else np.nan
    auc_b = b_sum / b_n if b_n else np.nan
    pooled = tot_sum / tot_n
    recon = (w_n / tot_n) * (auc_w if w_n else 0) + (b_n / tot_n) * (auc_b if b_n else 0)
    return dict(pooled=pooled, auc_within=auc_w, auc_between=auc_b,
                n_within=w_n, n_between=b_n, n_pairs=tot_n,
                f_within=w_n / tot_n, f_between=b_n / tot_n,
                reconstructed=recon, residual=abs(recon - pooled))

def verify_direct(y, p, groups, tol=1e-9):
    """Independent check that does NOT rely on subtraction.

    decompose_* obtains the cross-group sum as (total - within). That makes the
    reconstruction identity true by construction, so a small reconstruction
    residual proves nothing. This enumerates the cross-group pairs directly and
    compares. It is O(n_pos * n_neg) in memory, so it is meant for verification
    on a fold, not for production use.

    Returns (ok, detail) where detail carries both the subtracted and the
    directly enumerated AUC_B and pair counts.
    """
    y = np.asarray(y).astype(int); p = np.asarray(p, dtype=float)
    gs = [frozenset(g) for g in groups]
    r = decompose_pairwise(y, p, gs)
    if r is None:
        return True, None
    keys = sorted({g for G in gs for g in G})
    ki = {g: i for i, g in enumerate(keys)}
    M = np.zeros((len(gs), len(keys)), dtype=bool)
    for i, G in enumerate(gs):
        for g in G:
            M[i, ki[g]] = True
    pos = np.flatnonzero(y == 1); neg = np.flatnonzero(y == 0)
    # int32, not int8: a pair sharing >=128 groups would overflow and be
    # misclassified as cross-group. Compounds here reach 857 linked publications.
    share = (M[pos].astype(np.int32) @ M[neg].astype(np.int32).T) > 0
    d = p[pos][:, None] - p[neg][None, :]
    I = (d > 0).astype(float) + 0.5 * (d == 0)
    n_b = int((~share).sum()); n_w = int(share.sum())
    auc_b_direct = float(I[~share].sum() / n_b) if n_b else np.nan
    auc_w_direct = float(I[share].sum() / n_w) if n_w else np.nan
    def _agree(a, b):
        # both undefined (a degenerate grouping leaves one class of pair empty)
        # counts as agreement; NaN != NaN would otherwise fail a correct result
        if np.isnan(a) and np.isnan(b):
            return True
        return abs(a - b) < tol
    ok = (n_b == r["n_between"] and n_w == r["n_within"]
          and _agree(auc_b_direct, r["auc_between"])
          and _agree(auc_w_direct, r["auc_within"]))
    return ok, dict(auc_between_subtracted=r["auc_between"],
                    auc_between_direct=auc_b_direct,
                    auc_within_computed=r["auc_within"],
                    auc_within_direct=auc_w_direct,
                    n_between_computed=r["n_between"], n_between_direct=n_b,
                    n_within_computed=r["n_within"], n_within_direct=n_w,
                    max_abs_diff=max(abs(auc_b_direct - r["auc_between"]),
                                     abs(auc_w_direct - r["auc_within"])))
