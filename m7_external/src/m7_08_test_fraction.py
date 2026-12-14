#!/usr/bin/env python3
"""Does the drop just come from the document protocol holding out more?

Scaffold splitting holds out 30% of the scaffolds and publication splitting
30% of the publications, so the share of compounds that lands in the test set
is not identical. If the document arm systematically holds out more, it also
trains on less, and part of the reported drop could be a training-set-size
effect rather than a provenance effect.

This measures the excess and asks whether it tracks the loss. It cannot
address the systematic mean offset, only the variation around it, which is
stated with the result.
"""
import os, json
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")

def main():
    s = pd.read_csv(os.path.join(RES, "replicate_splits.csv"))
    s["frac_test"] = s.n_test / (s.n_train + s.n_test)
    by = s.groupby("mode").frac_test.agg(["mean", "min", "max"])
    print("test-set fraction by protocol:\n" + by.round(4).to_string(), flush=True)

    w = s.pivot_table(index=["organism", "rep"], columns="mode",
                      values=["frac_test", "target_only"])
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    w = w.dropna()
    w["excess"] = w.frac_test_document - w.frac_test_scaffold
    w["loss"] = w.target_only_scaffold - w.target_only_document

    rs, ps = stats.spearmanr(w.excess, w.loss)
    rp, pp = stats.pearsonr(w.excess, w.loss)
    g = w.groupby(level=0)[["excess", "loss"]].mean()
    gs, gps = stats.spearmanr(g.excess, g.loss)
    gp, gpp = stats.pearsonr(g.excess, g.loss)

    print(f"\nfold level   (n={len(w)}): spearman {rs:+.4f} p={ps:.4f} | "
          f"pearson {rp:+.4f} p={pp:.4f}")
    print(f"organism mean (n={len(g)}): spearman {gs:+.4f} p={gps:.4f} | "
          f"pearson {gp:+.4f} p={gpp:.4f}")
    print("\nA negative correlation means folds that hold out more under the "
          "document protocol lose less, so the unequal fractions work against "
          "the reported effect rather than producing it. This speaks to the "
          "variation in the excess, not to its mean offset.")

    g.round(4).to_csv(os.path.join(RES, "test_fraction_check.csv"))
    json.dump(dict(scaffold_test_frac=float(by.loc["scaffold", "mean"]),
                   document_test_frac=float(by.loc["document", "mean"]),
                   mean_excess=float(w.excess.mean()),
                   n_folds=int(len(w)), n_organisms=int(len(g)),
                   spearman_fold=float(rs), p_fold=float(ps),
                   pearson_fold=float(rp), p_fold_pearson=float(pp),
                   spearman_organism=float(gs), p_organism=float(gps),
                   pearson_organism=float(gp), p_organism_pearson=float(gpp)),
              open(os.path.join(RES, "test_fraction_check.json"), "w"), indent=1)
    print("\nwrote test_fraction_check.{csv,json}")

if __name__ == "__main__":
    main()
