"""Read benchmark inputs using the molecular row order as the drug index."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .partitions import single_label_records, stratified_split, exclude_shared_pairs


@dataclass(frozen=True)
class Split:
    identifiers: tuple
    smiles: tuple
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray

    @property
    def queries(self):
        """Expose only the two endpoints for prediction."""
        return self.test[:, :2].copy()


def _rows(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(fields):
            raise ValueError(f"Unexpected columns in {path.name}.")
        for row in reader:
            yield tuple(row[field] for field in fields)


def _interactions(path):
    return [(a, b, int(event)) for a, b, event in _rows(path, ("d1", "d2", "type"))]


def _deng(directory, split):
    base = directory / "Deng" / f"split_{split}"
    return [_interactions(base / f"{name}.csv") for name in ("train", "validation", "test")]


def load_split(dataset, split=0, *, directory="data"):
    """Read one supplied Deng partition or reconstruct one Ryu partition."""
    if dataset not in ("Deng", "Ryu") or split not in range(5):
        raise ValueError("Choose Deng or Ryu and a split from 0 to 4.")
    directory = Path(directory)
    folder = directory / dataset
    drugs = list(_rows(folder / "drugs.csv", ("drug_id", "smiles")))
    ids, smiles = zip(*drugs)
    index = {drug: i for i, drug in enumerate(ids)}
    if len(index) != len(ids):
        raise ValueError("Duplicate drug IDs.")
    if dataset == "Deng":
        parts = _deng(directory, split)
    else:
        raw = _interactions(folder / "interactions.csv")
        parts = stratified_split(single_label_records(raw), seed=split)

    def encode(rows):
        return np.array([(index[a], index[b], y) for a, b, y in rows], dtype=np.int64)

    arrays = [encode(rows) for rows in parts]
    full = np.concatenate(arrays)
    keys = np.sort(full[:, :2], axis=1)
    if np.any(keys[:, 0] == keys[:, 1]) or len(np.unique(keys, axis=0)) != len(keys):
        raise ValueError("Self-pair or repeated unordered pair across partitions.")
    labels = np.unique(full[:, 2])
    if not np.array_equal(np.unique(arrays[0][:, 2]), labels):
        raise ValueError("The training partition lacks an event.")
    return Split(ids, smiles, *arrays)


def case_study_records(*, directory="data"):
    """Filter Dataset2 against both original benchmarks before any local splitting."""
    directory = Path(directory)
    original = _interactions(directory / "Ryu" / "interactions.csv")
    for part in _deng(directory, 0):
        original.extend(part)
    case = _interactions(directory / "Dataset2" / "interactions.csv")
    return exclude_shared_pairs(case, original)
