#!/usr/bin/env python3
"""The 26-organism panel's feature vector, as one definition.

The panel's representation is 2,048-bit ECFP4 plus the 11 RDKit descriptors
that m5_crosskingdom/src/m5_01_unify.py hard-codes. src/03_features.py
computes 15. Two modules drifted onto the longer list by accident, which made
the BindingDB replication differ from the panel in representation as well as
in database, curator and endpoint.

Anything that needs to match the panel imports from here, so the list is
written once and the drift cannot recur.
"""
import numpy as np

# exactly the DESCS list of m5_crosskingdom/src/m5_01_unify.py, in its order
PANEL_DESCS = ["MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors",
               "NumRotatableBonds", "RingCount", "NumAromaticRings",
               "FractionCSP3", "HeavyAtomCount", "qed"]

def panel_matrix(fps, desc, desc_names):
    """ECFP4 bits plus the panel's 11 descriptors, in the panel's order."""
    missing = [d for d in PANEL_DESCS if d not in desc_names]
    if missing:
        raise KeyError(f"descriptors missing from the featurizer: {missing}")
    take = [list(desc_names).index(d) for d in PANEL_DESCS]
    sel = np.nan_to_num(np.asarray(desc)[:, take], nan=0., posinf=0., neginf=0.)
    X = np.hstack([np.asarray(fps), sel]).astype(np.float32)
    assert X.shape[1] == np.asarray(fps).shape[1] + len(PANEL_DESCS)
    return X
