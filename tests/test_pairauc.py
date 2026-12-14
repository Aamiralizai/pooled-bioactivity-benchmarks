#!/usr/bin/env python3
"""Tests for the exact pairwise AUC decomposition.

The decomposition obtains the cross-group sum by subtracting the within-group
sum from the total, so the reconstruction identity is true by construction and
proves nothing. Correctness rests on the within-group sum. These tests check it
against a brute-force enumeration of every positive-negative pair, written
independently from the definition in the manuscript, under the conditions that
break naive implementations: exact ties, membership in many groups at once, and
degenerate groupings.

The cases are grouped into four test functions so that plain `pytest` collects
and runs them. Running the file directly executes the same cases and prints how
many individual checks passed, which is more than the number of functions.

    pytest tests/
    python3 tests/test_pairauc.py
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pairauc import decompose_pairwise, decompose_fast, verify_direct
from sklearn.metrics import roc_auc_score

def brute(y, p, G):
    """The definition, written out: every positive-negative pair, classified."""
    ws = wn = bs = bn = 0.0
    for i in range(len(y)):
        if y[i] != 1: continue
        for j in range(len(y)):
            if y[j] != 0: continue
            I = 1.0 if p[i] > p[j] else (0.5 if p[i] == p[j] else 0.0)
            if G[i] & G[j]: ws += I; wn += 1
            else:           bs += I; bn += 1
    return (ws / wn if wn else np.nan, int(wn),
            bs / bn if bn else np.nan, int(bn))

CHECKS = 0

def check(y, p, G, label):
    global CHECKS
    r = decompose_pairwise(y, p, G)
    aw, nw, ab, nb = brute(y, p, G)
    assert r["n_within"] == nw, f"{label}: n_within {r['n_within']} != {nw}"
    assert r["n_between"] == nb, f"{label}: n_between {r['n_between']} != {nb}"
    for k, v in (("auc_within", aw), ("auc_between", ab)):
        if np.isnan(v):
            assert np.isnan(r[k]), f"{label}: {k} should be nan"
        else:
            assert abs(r[k] - v) < 1e-12, f"{label}: {k} {r[k]} != {v}"
    assert abs(r["pooled"] - roc_auc_score(y, p)) < 1e-12, f"{label}: pooled"
    assert r["n_within"] + r["n_between"] == r["n_pairs"], f"{label}: pair counts"
    assert abs(r["f_within"] + r["f_between"] - 1.0) < 1e-12, f"{label}: weights"
    ok, _ = verify_direct(y, p, G)
    assert ok, f"{label}: verify_direct disagreed"
    CHECKS += 1

def test_random_scores_ties_and_overlapping_groups():
    """Random data at three tie densities and up to five groups per item."""
    global CHECKS
    rng = np.random.default_rng(0)
    for trial in range(6):
        n = 260
        y = rng.integers(0, 2, n)
        for tie_round in (None, 2, 1):           # none / some / heavy ties
            p = rng.random(n) if tie_round is None else np.round(rng.random(n), tie_round)
            for gmax in (1, 2, 5):               # groups per item
                G = [set(rng.choice(9, size=rng.integers(1, gmax + 1), replace=False).tolist())
                     for _ in range(n)]
                check(y, p, G, f"random t{trial} tie{tie_round} g{gmax}")
                if gmax == 1:                    # the vectorised single-group path
                    g1 = [next(iter(s)) for s in G]
                    a = decompose_fast(y, p, g1)
                    b = decompose_pairwise(y, p, G)
                    for k in ("auc_within", "auc_between", "n_within", "n_between"):
                        assert abs(a[k] - b[k]) < 1e-12, f"fast/general disagree on {k}"
                    CHECKS += 1

def test_degenerate_groupings():
    """One class of pair is empty: every item together, then every item alone."""
    rng = np.random.default_rng(1)
    n = 80; y = rng.integers(0, 2, n); p = rng.random(n)
    check(y, p, [{"only"}] * n, "all one group")
    check(y, p, [{i} for i in range(n)], "every item its own group")

def test_pair_sharing_many_groups_counted_once():
    """A pair sharing many groups is one pair.

    int8 accumulation wraps at 128 and would misclassify such a pair as
    cross-group. One compound in this corpus carries 857 linked publications.
    """
    global CHECKS
    for k in (2, 127, 128, 200, 300):
        y = np.array([1, 0]); p = np.array([0.9, 0.1])
        G = [set(range(k)), set(range(k))]
        r = decompose_pairwise(y, p, G)
        assert r["n_within"] == 1, f"k={k}: pair shared {k} groups, counted {r['n_within']}"
        ok, det = verify_direct(y, p, G)
        assert ok, f"k={k}: verify_direct wrong, {det}"
        CHECKS += 1

def test_tie_counts_one_half():
    global CHECKS
    y = np.array([1, 0]); p = np.array([0.5, 0.5])
    r = decompose_pairwise(y, p, [{"a"}, {"a"}])
    assert r["auc_within"] == 0.5 and r["pooled"] == 0.5, "tie not scored 0.5"
    CHECKS += 1

def main():
    test_random_scores_ties_and_overlapping_groups()
    test_degenerate_groupings()
    test_pair_sharing_many_groups_counted_once()
    test_tie_counts_one_half()
    print(f"pairauc: {CHECKS} checks passed against brute-force enumeration")

if __name__ == "__main__":
    main()
