#!/usr/bin/env python3
"""Extend the shared feature matrix to cover every CN-MIC compound.

The feature matrix in m5_crosskingdom was built from the 26-organism activity
table. CN-MIC is built from the raw Cryptococcus records under a different
endpoint filter, so a handful of its compounds have no row in that matrix and
were silently dropped by every CN-MIC script, which modelled 8,644 of the
8,683 released compounds.

This script featurizes the stragglers with the same function and appends them.
Existing rows are untouched and no compound in the 26-organism activity table
is added, so panel results are unaffected. Idempotent.
"""
import os, sys, importlib.util
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
M9   = os.path.join(HERE, ".."); ROOT = os.path.join(M9, "..")
NPZ  = os.path.join(ROOT, "m5_crosskingdom", "data", "features.npz")
CN   = os.path.join(M9, "data", "cn_mic.csv")

sys.path.insert(0, os.path.join(ROOT, "src"))
from panel_features import panel_matrix, PANEL_DESCS
spec = importlib.util.spec_from_file_location("feat", os.path.join(ROOT, "src", "03_features.py"))
feat = importlib.util.module_from_spec(spec); spec.loader.exec_module(feat)

def main():
    z = np.load(NPZ, allow_pickle=True)
    F, smi, scaf = z["F"], z["smiles"], z["scaffold"]
    have = set(smi)
    want = pd.read_csv(CN).std_smiles.dropna().unique().tolist()
    miss = [s for s in want if s not in have]
    print(f"feature matrix {F.shape}, CN-MIC compounds {len(want):,}, missing {len(miss)}")
    if not miss:
        print("nothing to add"); return

    # the panel's own 11 descriptors, from the one shared definition, so the
    # added rows are the same width and the same order as the existing ones
    assert F.shape[1] == feat.NBITS + len(PANEL_DESCS), (F.shape, len(PANEL_DESCS))
    fps, desc, ok = feat.featurize(miss)
    add = panel_matrix(fps, desc, list(feat._dfun.keys())).astype(F.dtype)
    sc = np.array([feat.scaffold(s) for s in miss], dtype=object)
    print(f"  featurized {int(ok.sum())} of {len(miss)}")

    np.savez_compressed(NPZ,
                        F=np.vstack([F, add[ok]]),
                        smiles=np.concatenate([smi, np.array(miss, dtype=object)[ok]]),
                        scaffold=np.concatenate([scaf, sc[ok]]))
    z2 = np.load(NPZ, allow_pickle=True)
    print(f"  wrote {z2['F'].shape}, {len(set(z2['smiles']))} distinct compounds")
    still = [s for s in want if s not in set(z2["smiles"])]
    print(f"  CN-MIC compounds still without features: {len(still)}")

if __name__ == "__main__":
    main()
