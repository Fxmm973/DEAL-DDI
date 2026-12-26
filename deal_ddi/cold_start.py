"""Single-sided cold start using structure and same-role training records."""

from functools import lru_cache

import numpy as np


def _choose_event(similarities, labels, counts):
    # First count labels among all nearest ties, then among all same-role records.
    nearest = labels[similarities == similarities.max()]
    votes = np.bincount(nearest, minlength=len(counts))
    candidates = np.flatnonzero(votes == votes.max())
    # NumPy's first maximum preserves the smallest event ID for an exact tie.
    return candidates[counts[candidates].argmax()]


def nearest_events(train, pairs, smiles):
    """Classify pairs with exactly one unseen drug, preserving their order."""
    from rdkit import DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    from .molecular.featurization import parse_smiles

    train, pairs = np.asarray(train), np.asarray(pairs)
    if isinstance(smiles, str) or not len(smiles):
        raise ValueError("Supply a sequence of SMILES in feature-row order.")
    for rows, width in ((train, 3), (pairs, 2)):
        if rows.ndim != 2 or rows.shape[1] != width or not len(rows):
            raise ValueError("Expected training triples and unlabeled query pairs.")
        if rows.dtype.kind not in "iu" or rows.min() < 0 or rows[:, :2].max() >= len(smiles):
            raise ValueError("Invalid drug or event index.")
    seen = np.isin(pairs, train[:, :2])
    if np.any(seen.sum(1) != 1):
        raise ValueError("Structural matching requires exactly one previously observed drug.")

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    @lru_cache(maxsize=None)
    def fingerprint(index):
        return generator.GetFingerprint(parse_smiles(smiles[index]))

    overall = np.bincount(train[:, 2].astype(np.int64))
    predictions = np.empty(len(pairs), dtype=np.int64)
    for role in (0, 1):
        for anchor in np.unique(pairs[seen[:, role], role]):
            rows = np.flatnonzero((pairs[:, role] == anchor) & seen[:, role])
            refs = train[train[:, role] == anchor]
            if not len(refs):
                predictions[rows] = overall.argmax()
                continue
            fp = [fingerprint(i) for i in refs[:, 1 - role]]
            labels = refs[:, 2].astype(np.int64)
            counts = np.bincount(labels, minlength=len(overall))
            for row in rows:
                target = fingerprint(pairs[row, 1 - role])
                scores = np.asarray(DataStructs.BulkTanimotoSimilarity(target, fp))
                predictions[row] = _choose_event(scores, labels, counts)
    return predictions
