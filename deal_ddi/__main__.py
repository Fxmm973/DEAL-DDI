"""Train and predict with local inputs. No paths or experiment artifacts are bundled."""

import argparse
import json

import numpy as np
import torch

from .model import DEALDDI
from .molecular import ESPFTokenizer, MolecularEncoder


def parser():
    cli = argparse.ArgumentParser(
        prog="python -m deal_ddi",
        description="Train DEAL-DDI and return event IDs in query order.",
        allow_abbrev=False,
    )
    cli.add_argument("inputs", help="Local NumPy archive with train, queries and molecular inputs")
    cli.add_argument("--epochs", type=int, required=True, help="Maximum classifier epochs")
    cli.add_argument("--min-epochs", type=int, default=1)
    cli.add_argument("--min-gain", type=float, default=0.0)
    cli.add_argument("--patience", type=int, help="Stop after this many epochs without improvement")
    cli.add_argument("--metric-steps", type=int, default=520)
    cli.add_argument("--batch-size", type=int, default=256)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--seed", type=int, default=0)
    group = cli.add_argument_group("Optional frozen encoder for SMILES input")
    group.add_argument("--encoder-state", help="Local tensor state dict")
    group.add_argument("--bpe-codes", help="BPE merge rules")
    group.add_argument("--vocabulary", help="Matching vocabulary with an index column")
    return cli


def run(args):
    with np.load(args.inputs, allow_pickle=False) as arrays:
        train, pairs = arrays["train"], arrays["queries"]
        drug_ids = arrays["drug_ids"] if "drug_ids" in arrays else None
        metric_bonds = arrays["metric_bond_graph"] if "metric_bond_graph" in arrays else None
        validation = arrays["validation"] if "validation" in arrays else None
        smiles = arrays["smiles"] if "smiles" in arrays else None
        encoder_inputs = (args.encoder_state, args.bpe_codes, args.vocabulary)
        if any(encoder_inputs):
            if not all(encoder_inputs) or smiles is None:
                raise ValueError("SMILES encoding requires weights, merge rules and vocabulary.")
            tokenizer = ESPFTokenizer.from_files(args.bpe_codes, args.vocabulary)
            state = torch.load(args.encoder_state, map_location="cpu", weights_only=True)
            encoder = MolecularEncoder.from_state(state, device=args.device)
            sequence, bonds = encoder.encode(smiles, tokenizer)
            del encoder, state
        else:
            sequence, bonds = arrays["sequence"], arrays["bond_graph"]

    model = DEALDDI(sequence, bonds, train, device=args.device, seed=args.seed,
                    drug_ids=drug_ids, metric_bond_graph=metric_bonds)
    model.fit(
        epochs=args.epochs, validation=validation, patience=args.patience,
        min_epochs=args.min_epochs, min_gain=args.min_gain,
        metric_steps=args.metric_steps, batch_size=args.batch_size,
    )
    return model.predict(pairs, smiles=smiles)


def main():
    cli = parser()
    args = cli.parse_args()
    try:
        predictions = run(args)
    except (ValueError, KeyError, OSError) as exc:
        cli.error(str(exc))
    print(json.dumps(predictions.tolist()))


if __name__ == "__main__":
    main()
