#!/usr/bin/env python3
"""The panel's own featurizer, shared by every script that needs features.

Descriptor drift between the panel and a side analysis is the failure this
guards against, so the eleven descriptors are imported from
src/panel_features.py rather than restated here. Nothing in this file names
a descriptor.

Caching is keyed on a hash of everything that determines the matrix, which
is the ordered SMILES, the descriptor names in order, the fingerprint
specification, the RDKit version and a version counter for this file. A
cache written under any other combination is ignored and rebuilt. Keying on
the array shape alone would not be enough, since two different descriptor
sets of the same length give matrices of identical shape.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import rdkit
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from panel_features import PANEL_DESCS, panel_matrix        # noqa: E402

RDLogger.DisableLog("rdApp.*")
_FN = {n: getattr(Descriptors, n) for n in PANEL_DESCS}
IMPL_VERSION = 1


def feature_key(smiles, nbits=2048, radius=2):
    """Everything that determines the matrix, as one hex digest."""
    h = hashlib.sha256()
    h.update(json.dumps({
        "impl": IMPL_VERSION,
        "descriptors": list(PANEL_DESCS),
        "fingerprint": f"morgan-r{radius}-{nbits}",
        "rdkit": rdkit.__version__,
    }, sort_keys=True).encode())
    for s in smiles:
        h.update(s.encode())
        h.update(b"\x00")
    return h.hexdigest()


def featurize(smiles, cache=None, nbits=2048, radius=2):
    """ECFP4 bits plus the panel's descriptors, in the panel's order."""
    key = feature_key(smiles, nbits, radius)
    side = Path(str(cache) + ".key") if cache is not None else None
    if cache is not None and Path(cache).exists() and side.exists():
        if side.read_text().strip() == key:
            X = np.load(cache)
            if X.shape == (len(smiles), nbits + len(PANEL_DESCS)):
                return X
    gen = AllChem.GetMorganGenerator(radius=radius, fpSize=nbits)
    fps, desc = [], []
    for smi in smiles:
        m = Chem.MolFromSmiles(smi)
        a = np.zeros(nbits, dtype=np.int8)
        DataStructs.ConvertToNumpyArray(gen.GetFingerprint(m), a)
        fps.append(a)
        desc.append([_FN[n](m) for n in PANEL_DESCS])
    X = panel_matrix(np.array(fps), np.array(desc, dtype=float), PANEL_DESCS)
    if cache is not None:
        np.save(cache, X)
        side.write_text(key + "\n")
    return X


def desc_columns(nbits=2048):
    """Indices of the descriptor block, for the fingerprint-free arms."""
    return list(range(nbits, nbits + len(PANEL_DESCS)))


def fingerprint_hash(X):
    """A hash of the featurized rows, so a table can state what it used."""
    return hashlib.sha256(np.ascontiguousarray(X).tobytes()).hexdigest()[:16]


if __name__ == "__main__":
    print("panel descriptors:", PANEL_DESCS)
    print("rdkit:", rdkit.__version__, " impl:", IMPL_VERSION)
    print("key for two molecules:", feature_key(["CCO", "c1ccccc1"])[:24])
