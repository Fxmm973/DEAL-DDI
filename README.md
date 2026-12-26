# DEAL-DDI

DEAL-DDI predicts the interaction event for an ordered drug pair. It combines a relational classifier with evidence from labeled training interactions. A separate structural matching rule handles pairs with one previously unseen drug.

## Installation

Use Python 3.10 or newer in a virtual environment. From the repository root run

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests generate small tensors and graphs in memory. This repository distributes source code only. Supply your own molecular inputs and labeled pairs. No datasets, vocabularies, model weights, experiment outputs or paper-generation scripts are included.

## Model components

- [`molecular/`](deal_ddi/molecular) tokenizes SMILES, builds molecular graphs and extracts frozen sequence and bond-graph representations. The graph encoder uses bond-aware GIN layers and a Transformer with shortest-path attention biases.
- [`backbone.py`](deal_ddi/backbone.py) builds bidirectional training edges and classifies ordered pairs using an R-GCN and an MLP.
- [`redvr.py`](deal_ddi/redvr.py) compares observed event support with its expectation using molecular similarity and event-labeled interaction profiles.
- [`es2dml.py`](deal_ddi/es2dml.py) learns a similarity function on 2D bond-graph features. Each training query is masked in both directions before counting neighboring events and computing votes.
- [`references.py`](deal_ddi/references.py) ranks references separately for each fixed endpoint. Limiting the number of displayed references does not truncate the model's votes.
- [`cold_start.py`](deal_ddi/cold_start.py) compares an unseen drug with previous counterparts of the observed drug using Morgan fingerprints and Tanimoto similarity.
- [`training.py`](deal_ddi/training.py) handles classifier optimization and optional validation selection. [`model.py`](deal_ddi/model.py) coordinates training and prediction.

## Using existing molecular features

Supply NumPy arrays or PyTorch tensors in a consistent drug order. Drug indices start at zero.

```python
from deal_ddi import DEALDDI

model = DEALDDI(sequence, bond_graph, train, device="cpu")
model.fit(epochs=epochs, validation=validation, patience=patience)
event_ids = model.predict(queries, smiles=smiles)
```

- `sequence` and `bond_graph` are finite feature matrices with one row per drug. Use the average of the two encoder readouts within each view, before projection.
- `train` contains integer triples `(drug_i, drug_j, event)`. Include each unordered pair once, preserving its original orientation. Use contiguous event IDs starting at zero. Every class must occur in training.
- `validation` is an optional set of disjoint labeled triples. The classifier uses a fixed shuffle per seed. With validation, the selected epoch maximizes classifier macro-F1 over observed and predicted validation classes, subject to the chosen improvement threshold. Without validation, omit `patience` and use the final epoch.
- `queries` has exactly two columns and no labels. Neither order of a query may occur in training. Keep final evaluation pairs separate from validation.
- `smiles` is a sequence of molecular strings aligned with the feature rows. It is optional when both drugs in every query have training histories.

For pairs of known drugs, `model.score_pairs(queries)` returns unnormalized event scores. `model.references(queries, k=5)` returns two ranked lists per query, first fixing the first drug and then the second. Each reference contains a neighbor index, its training event and the learned cosine similarity.

For exactly one unseen drug, `predict` searches records with the observed drug in the same position. Tied nearest neighbors vote by event, then by same-role frequency, then by lowest event ID. If there is no same-role history, the most frequent training event is used. Queries containing two unseen drugs are rejected.

## Starting from SMILES

Use a compatible pretrained MHAFR-DDI encoder, its BPE merge rules and the corresponding vocabulary. The vocabulary must contain an `index` column in embedding order. The encoder loads the downstream layers from a state dict or its `cl_model` entry. Supply trusted weights only.

```python
import torch
from deal_ddi import ESPFTokenizer, MolecularEncoder

tokenizer = ESPFTokenizer.from_files(codes_path, vocabulary_path)
state = torch.load(weights_path, map_location="cpu", weights_only=True)
encoder = MolecularEncoder.from_state(state)
sequence, bond_graph = encoder.encode(smiles, tokenizer)
```

The raw SMILES string is tokenized before canonicalization of the atom graph. The sequence and graph attention windows each retain up to 50 positions. The GIN readout pools the full graph. The 3D pretraining branch is outside this release.

## Command line

`python -m deal_ddi --help` lists the available options. Provide a local NumPy archive with `train`, `queries`, `sequence` and `bond_graph` arrays. Optional arrays are `validation` and `smiles`. Store `smiles` as Unicode strings. Object arrays are disabled.

```bash
python -m deal_ddi INPUT.npz --epochs 10
```

To compute the two views from `smiles` instead, supply `--encoder-state`, `--bpe-codes` and `--vocabulary`. The command prints a JSON array of predicted event IDs in query order. The example epoch count is illustrative. This interface does not run benchmark protocols or export results to disk.

## Attribution

The molecular encoder and classifier are adapted from MHAFR-DDI. See [third-party notices](THIRD_PARTY_NOTICES.md).
