"""Train on a standard drug-pair split from the distributed benchmark inputs."""

import argparse
import json

import numpy as np
import torch

from .benchmarks import load_split
from .model import DEALDDI
from .molecular import ESPFTokenizer, MolecularEncoder


def training_options(dataset):
    """A common validation criterion and dataset-specific classifier budgets."""
    if dataset == "Deng":
        return dict(epochs=100, min_gain=1e-4)
    if dataset == "Ryu":
        return dict(epochs=48, min_gain=1e-4, min_epochs=32, patience=8)
    raise ValueError("Expected Deng or Ryu.")


def aligned_features(path, identifiers):
    """Reindex a local feature cache by drug ID. Never infer order from array length."""
    with np.load(path, allow_pickle=False) as archive:
        ids = archive["drug_ids"]
        if ids.ndim != 1 or ids.dtype.kind != "U":
            raise ValueError("drug_ids must be a vector of Unicode strings.")
        pos = {drug: i for i, drug in enumerate(ids)}
        if len(pos) != len(ids) or set(pos) != set(identifiers):
            raise ValueError("Feature identifiers must match the dataset exactly.")
        order = [pos[drug] for drug in identifiers]
        values = {}
        for field in ("sequence", "bond_graph", "metric_bond_graph"):
            if field == "metric_bond_graph" and field not in archive:
                continue
            array = archive[field]
            if array.ndim != 2 or len(array) != len(ids):
                raise ValueError(f"Invalid rows for {field}.")
            values[field] = array[order]
        return values


def run(args):
    split = load_split(args.dataset, args.split, directory=args.directory)
    if args.features:
        if args.bpe_codes or args.vocabulary:
            raise ValueError("Tokenizer options require --encoder-state.")
        views = aligned_features(args.features, split.identifiers)
    else:
        if not args.bpe_codes or not args.vocabulary:
            raise ValueError("Supply --bpe-codes and --vocabulary for SMILES encoding.")
        tokenizer = ESPFTokenizer.from_files(args.bpe_codes, args.vocabulary)
        state = torch.load(args.encoder_state, map_location="cpu", weights_only=True)
        encoder = MolecularEncoder.from_state(state, device=args.device)
        sequence, bonds = encoder.encode(split.smiles, tokenizer)
        views = dict(sequence=sequence, bond_graph=bonds)
        del encoder, state
    model = DEALDDI(**views, train=split.train, drug_ids=split.identifiers,
                    device=args.device, seed=args.seed)
    model.fit(validation=split.validation, **training_options(args.dataset))
    return model.predict(split.queries, smiles=split.smiles)


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("dataset", choices=("Deng", "Ryu"))
    cli.add_argument("--split", type=int, choices=range(5), default=0)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--directory", default="data")
    cli.add_argument("--device", default="cpu")
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--features", help="Local drug-indexed NumPy feature archive")
    source.add_argument("--encoder-state", help="Compatible frozen molecular encoder")
    cli.add_argument("--bpe-codes")
    cli.add_argument("--vocabulary")
    args = cli.parse_args()
    try:
        predictions = run(args)
    except (ValueError, KeyError, OSError) as exc:
        cli.error(str(exc))
    print(json.dumps(predictions.tolist()))


if __name__ == "__main__":
    main()
