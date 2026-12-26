# DEAL-DDI

DEAL-DDI predicts the interaction event for an ordered drug pair. It combines a relational classifier with evidence from labeled training interactions. A separate structural matching rule handles pairs with one previously unseen drug.

## Installation

Use Python 3.10 or newer in a virtual environment. From the repository root run

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests use synthetic examples. This repository includes the downstream model and [benchmark inputs](data/README.md). Pretrained weights, tokenization files, cached features, prediction files and manuscript artifacts are excluded.

## Using the benchmark inputs

From the repository root you can read the input records without a model checkpoint.

```python
from deal_ddi.benchmarks import load_split, case_study_records

split = load_split("Deng", split=0)  # or "Ryu"
assert split.queries.shape[1] == 2
filtered_records = case_study_records()
```

The following commands train one standard split and print predicted event IDs in test order. Choose either a local feature archive or a compatible frozen encoder with its matching tokenizer. Replace the example paths with your own.

```bash
python -m deal_ddi.standard Deng --split 0 --seed 0 --features local/deng.npz
python -m deal_ddi.standard Ryu --split 0 --seed 0 --encoder-state local/encoder.pt --bpe-codes local/codes.txt --vocabulary local/vocab.csv
```

Use split indices 0 through 4 and seeds 0 through 2 to run the standard protocol. Add `--device cuda` to use a compatible GPU. The archive must contain `drug_ids` as a Unicode vector and aligned `sequence` and `bond_graph` matrices. An optional `metric_bond_graph` can hold the separately cached 2D readout in the same order. The loader matches each row by ID. Only the training graph contributes reference labels. Validation selects a checkpoint, and the prediction API gets only the test endpoints.

The classifier uses Adam with a learning rate of 0.001, weight decay of 0.0005 and batches of 256. The validation macro-F1 improvement threshold is 0.0001. Deng runs for 100 epochs. The extended Ryu schedule allows up to 48 epochs, with patience 8 and stopping enabled from epoch 32. This entry point trains from scratch on the supplied frozen representations. Numerical results can vary with the encoder state, device and software versions.

## Model components

- [`molecular/`](deal_ddi/molecular) tokenizes SMILES, builds molecular graphs and extracts frozen sequence and bond-graph representations. The graph encoder uses bond-aware GIN layers and a Transformer with shortest-path attention biases.
- [`backbone.py`](deal_ddi/backbone.py) builds bidirectional training edges and classifies ordered pairs using an R-GCN and an MLP.
- [`redvr.py`](deal_ddi/redvr.py) compares observed event support with its expectation using molecular similarity and event-labeled interaction profiles.
- [`es2dml.py`](deal_ddi/es2dml.py) learns a similarity function on 2D bond-graph features. Each training query is masked in both directions before counting neighboring events and computing votes.
- [`references.py`](deal_ddi/references.py) ranks references separately for each fixed endpoint. Limiting the number of displayed references does not truncate the model's votes.
- [`cold_start.py`](deal_ddi/cold_start.py) compares an unseen drug with previous counterparts of the observed drug using Morgan fingerprints and Tanimoto similarity.
- [`training.py`](deal_ddi/training.py) handles classifier optimization and optional validation selection. [`model.py`](deal_ddi/model.py) coordinates training and prediction.

## Retrieval and additional protocols

RE-DVR fixes one endpoint in its original role and compares the observed similarity mass for each event with its expected mass under uniform matching. It smooths the ratio with 0.15, takes the logarithm and averages the two directions. The molecular and event-labeled interaction-profile terms use weights 2 and 8. Global event frequency and endpoint roles contribute separate corrections.

ES-2DML standardizes the frozen bond-graph view using training drugs. For each direction it excludes the query from both local counts and votes. The training-wide smoothed class prior remains fixed. The learned metric uses a similarity scale of 8 and all eligible references. The two directional log votes are averaged and corrected for the class prior. The default fusion weight is 1.

- [Partitions](deal_ddi/partitions.py) handles event-stratified splitting, frequency groups, pair overlap and held-drug filtering. For weak supervision, `model.score_pairs(queries, history_only=True)` bypasses structural fallback. Restricting candidate classes to a known frequency group is a separate evaluation choice.
- [SO-RR](deal_ddi/single_observation.py) updates reference weights after one observation. Call `model.score_after_observation((i, j, event), queries)` with one previously unseen drug. The queries must pair that drug with other known drugs. The original graph and metric state stay unchanged.
- The separate [three-view extension](deal_ddi/three_view.py) uses sequence, bond-graph and [USRCAT shape](deal_ddi/shape.py) features with event-specific mixing. It is used for the Dataset2 analysis only. Its `ThreeViewVote.fit_seeded` helper trains the voting component. It is separate from the ES-2DML route used by the standard entry point.

## Using existing molecular features

Supply NumPy arrays or PyTorch tensors in a consistent drug order. Drug indices start at zero.

```python
from deal_ddi import DEALDDI

model = DEALDDI(sequence, bond_graph, train, device="cpu")
model.fit(epochs=epochs, validation=validation, patience=patience)
event_ids = model.predict(queries, smiles=smiles)
```

- `sequence` and `bond_graph` are finite feature matrices with one row per drug. Use the average of the two encoder readouts within each view, before projection.
- `train` contains integer triples `(drug_i, drug_j, event)`. Include each unordered pair once, preserving its original orientation. Use contiguous event IDs starting at zero. For standard scoring, every class must occur in training. For unseen-drug prediction with a larger known label space, pass an explicit `n_classes`.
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

`python -m deal_ddi --help` lists the available options. Provide a local NumPy archive with `train`, `queries`, `sequence` and `bond_graph` arrays. Optional arrays are `validation`, `smiles`, `drug_ids` and `metric_bond_graph`. Store `smiles` as Unicode strings. Object arrays are disabled.

```bash
python -m deal_ddi INPUT.npz --epochs 10
```

To compute the two views from `smiles` instead, supply `--encoder-state`, `--bpe-codes` and `--vocabulary`. The command prints a JSON array of predicted event IDs in query order. The example epoch count is illustrative. Use the separate `deal_ddi.standard` entry point above for the supplied standard splits.

## Attribution

The molecular encoder and classifier are adapted from MHAFR-DDI. See [third-party notices](THIRD_PARTY_NOTICES.md) and [data sources and terms](data/README.md).
