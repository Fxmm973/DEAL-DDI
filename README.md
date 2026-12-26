# DEAL-DDI

Core model code for multiclass drug–drug interaction event prediction. This release covers new combinations of drugs that both have a labeled interaction history.

- `deal_ddi/backbone.py` builds the training graph and scores ordered pairs with an R-GCN and an MLP.
- `deal_ddi/redvr.py` estimates event support from molecular similarity and event-labeled interaction profiles. It compares that support with its expectation for the shared drug in each role.
- `deal_ddi/es2dml.py` learns a molecular similarity function from 2D bond-graph features. It excludes the queried record in both directions when learning to predict its event.
- `deal_ddi/model.py` trains the classifier and the metric, then combines their scores with RE-DVR.

## Using the model

Run `python -m pip install -r requirements.txt` in a compatible Python environment. From the repository root, use your own NumPy arrays or PyTorch tensors.

```python
from deal_ddi import DEALDDI

model = DEALDDI(sequence, bond_graph, train_triples, device="cpu")
model.fit(epochs=epochs)
scores = model.score_pairs(query_pairs)
predicted_events = scores.argmax(axis=1)
```

- `sequence` and `bond_graph` are frozen feature matrices with one row per drug in the same order. Supply the average of the two encoder readouts for each view before projection.
- `train_triples` has integer rows `(drug_i, drug_j, event)`. Drug indices refer to feature rows. Use event IDs from `0` to `K-1` with all classes present. Include each unordered pair once and preserve drug order.
- `epochs` is the classifier training budget. Training uses a fixed shuffle per seed and returns the last epoch. `query_pairs` has two columns of drug indices, without labels. Neither order of a query may appear in training.
- `scores` is a NumPy array of unnormalized event scores with shape `(number_of_queries, K)`.

This source-only release starts from precomputed features. It excludes molecular pretraining, cold-start routing, experiment pipelines, datasets, trained weights, and evaluation outputs.

The classifier is adapted from MHAFR-DDI. See [third-party notices](THIRD_PARTY_NOTICES.md).
