"""Exact paired, nonparametric percentile bootstrap for the S11 rank correlation.

Each multiset of 14 configuration indices represents a multinomial number of
ordered samples. Midrank ties arise when a configuration is drawn repeatedly.
The two original metrics must each have distinct ranks. This calculation takes
the inverse empirical distribution at 2.5% and 97.5%, conditional on a defined
Spearman correlation. The study reports the rank correlation descriptively.
"""
import argparse
import csv
import hashlib
import json
import math
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
from numba import njit
from scipy.stats import spearmanr


@njit
def frequency_table(within_order, factorials):
    n = len(within_order)
    max_variance = n * (n * n - 1) // 3
    frequencies = np.zeros((max_variance + 1, 2 * max_variance + 1), dtype=np.int64)
    counts = np.zeros(n, dtype=np.int64)
    counts[-1] = n
    pooled_ranks = np.zeros(n, dtype=np.int64)
    samples = 0
    while True:
        pooled_weight = 0
        variance = 0
        divisor = 1
        for i in range(n):
            count = counts[i]
            # Twice the centered midrank for this configuration.
            rank = 2 * pooled_weight + count - n
            pooled_ranks[i] = rank
            variance += count * rank * rank
            pooled_weight += count
            divisor *= factorials[count]
        within_weight = 0
        covariance = 0
        for i in within_order:
            count = counts[i]
            rank = 2 * within_weight + count - n
            covariance += count * rank * pooled_ranks[i]
            within_weight += count
        # Both rankings have identical tie multiplicities and variance.
        frequencies[variance, covariance + max_variance] += factorials[n] // divisor
        samples += 1

        # Advance to the next composition of n draws into n multiplicities.
        suffix_count = 0
        for i in range(n - 2, -1, -1):
            suffix_count += counts[i + 1]
            if suffix_count:
                counts[i] += 1
                counts[i + 1:] = 0
                counts[-1] = suffix_count - 1
                break
        else:
            break
    return frequencies, samples


def distribution(within_order):
    n = len(within_order)
    factorials = np.array([math.factorial(i) for i in range(n + 1)], dtype=np.int64)
    counts, vectors = frequency_table(np.asarray(within_order), factorials)
    assert vectors == math.comb(2 * n - 1, n - 1)
    assert int(counts.sum()) == n**n
    middle = (counts.shape[1] - 1) // 2
    undefined = int(counts[0, middle])
    assert undefined == n
    counts[0, middle] = 0
    distribution = {}
    for variance, offset in zip(*np.nonzero(counts)):
        coefficient = Fraction(int(offset) - middle, int(variance))
        distribution[coefficient] = distribution.get(coefficient, 0) + int(counts[variance, offset])
    return distribution, vectors, undefined


def exact_quantile(distribution, numerator, denominator):
    total = sum(distribution.values())
    cumulative = 0
    for rho, weight in sorted(distribution.items()):
        cumulative += weight
        if denominator * cumulative >= numerator * total:
            return rho
    raise AssertionError("Quantile outside distribution")


def self_check():
    # Independent brute-force check on every ordered four-configuration draw.
    ranks = np.array([3, 1, 4, 2])
    dist, _, _ = distribution(np.argsort(ranks))
    expected = {}
    for draw in product(range(len(ranks)), repeat=len(ranks)):
        if len(set(draw)) < 2:
            continue
        rho = float(spearmanr(draw, ranks[list(draw)]).statistic)
        q = Fraction(rho).limit_denominator(1000)
        expected[q] = expected.get(q, 0) + 1
    assert dist == expected


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model_ranking_summary", type=Path)
    args = cli.parse_args()
    self_check()
    with args.model_ranking_summary.open(encoding="utf8", newline="") as file:
        models = sorted(csv.DictReader(file), key=lambda row: int(row["rank_pooled"]))
    n = len(models)
    if n != 14 or len({row["model"] for row in models}) != n:
        raise ValueError("Expected 14 distinct model configurations")
    for score, rank_name in (("pooled", "rank_pooled"), ("within_publication", "rank_within")):
        values = [float(model[score]) for model in models]
        if len(set(values)) != n:
            raise ValueError(f"Tied original scores in {score}")
        ranks = [1 + sum(y > x for y in values) for x in values]
        if ranks != [int(model[rank_name]) for model in models]:
            raise ValueError(f"Recorded ranks disagree with {score}")
    within = np.array([int(model["rank_within"]) for model in models])
    dist, vectors, undefined = distribution(np.argsort(within))
    lower, upper = (exact_quantile(dist, q, 40) for q in (1, 39))
    print(json.dumps({
        "model_summary_sha256": hashlib.sha256(args.model_ranking_summary.read_bytes()).hexdigest(),
        "within_ranks_in_pooled_rank_order": within.tolist(),
        "spearman": float(spearmanr(range(1, n + 1), within).statistic),
        "multiplicity_vectors_enumerated": vectors,
        "ordered_draws": n**n,
        "undefined_draws_excluded": undefined,
        "bootstrap_percentiles_as_fractions": [str(lower), str(upper)],
        "bootstrap_percentiles": [float(lower), float(upper)],
        "rounded_to_two_decimals": [round(float(lower), 2), round(float(upper), 2)],
        "four_configuration_bruteforce_control": "passed",
    }, indent=2))


if __name__ == "__main__":
    main()
