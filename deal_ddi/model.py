"""Train and combine the three downstream components of DEAL-DDI."""

import numpy as np
import torch

from .backbone import PairHead, training_graph
from .es2dml import ES2DML
from .redvr import correction
from .cold_start import nearest_events
from .references import rank_references
from .training import fit_classifier


def _array(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def _features(x):
    x = np.array(_array(x), dtype=np.float32, copy=True)
    if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError("Expected a finite matrix with one feature row per drug.")
    return x


def _indices(x, columns, n):
    x = _array(x)
    if x.ndim != 2 or x.shape[1] != columns or not len(x) or x.dtype.kind not in "iu":
        raise ValueError(f"Expected a nonempty integer array with {columns} columns.")
    if x.min() < 0 or x[:, :2].max() >= n or np.any(x[:, 0] == x[:, 1]):
        raise ValueError("Invalid index or self-pair.")
    return np.array(x, dtype=np.int64, copy=True)


class DEALDDI:
    """Train on labeled edges and predict events for previously unobserved pairs."""

    def __init__(self, sequence, bond_graph, train, *, device="cpu", seed=0, beta=8.0,
                 drug_ids=None, metric_bond_graph=None, n_classes=None):
        seq, bonds = _features(sequence), _features(bond_graph)
        if len(seq) != len(bonds):
            raise ValueError("The two views must use the same drug order.")
        self.train = _indices(train, 3, len(seq))
        labels = np.unique(self.train[:, 2])
        self.n_classes = len(labels) if n_classes is None else n_classes
        if self.n_classes < 2 or labels[-1] >= self.n_classes:
            raise ValueError("Provide contiguous event IDs or an explicit class count.")
        self.drug_ids = None if drug_ids is None else tuple(map(str, drug_ids))
        if self.drug_ids is not None:
            if len(self.drug_ids) != len(seq) or len(set(self.drug_ids)) != len(seq):
                raise ValueError("Expected one unique drug identifier per feature row.")
        self.seed = seed
        self.selected_epoch = None
        self._fitted = False
        self.seen = np.zeros(len(seq), dtype=bool)
        self.seen[self.train[:, :2]] = True
        features = np.concatenate((seq, bonds), axis=1)
        self.features = torch.tensor(features, device=device)
        self.triples = torch.tensor(self.train, device=device)
        # Both the classifier graph and its minibatches use the same permutation.
        # The metric's sampling stream refers to the original training order.
        order = np.random.RandomState(seed).permutation(len(self.train))
        self.classifier_rows = self.triples[torch.as_tensor(order, device=device)]
        self.graph = training_graph(self.classifier_rows)

        torch.manual_seed(seed)
        self.backbone = PairHead(self.n_classes, features.shape[1]).to(device)
        torch.manual_seed(731 + seed)
        # A separately cached readout must represent the same 2D view and row order.
        metric_bonds = bonds if metric_bond_graph is None else _features(metric_bond_graph)
        if metric_bonds.shape != bonds.shape:
            raise ValueError("Mismatched 2D readout shapes.")
        self.metric = ES2DML(metric_bonds, self.train, self.n_classes, beta).to(device)

    def _held_out(self, pairs):
        q = torch.as_tensor(pairs, device=self.features.device)
        if (self.metric.edge[q[:, 0], q[:, 1]] >= 0).any():
            raise ValueError("Query pairs must be disjoint from training in both orders.")
        return q

    def _queries(self, pairs, *, allow_unseen=False, history_only=False):
        if not self._fitted:
            raise RuntimeError("Fit the model before scoring pairs.")
        pairs = _indices(pairs, 2, len(self.features))
        seen = self.seen[pairs].sum(axis=1)
        if not history_only and np.any(seen == 0):
            raise ValueError("At least one drug must have a training history.")
        if not history_only and not allow_unseen and np.any(seen != 2):
            raise ValueError("Both drugs must have a training history.")
        return pairs, self._held_out(pairs)

    def fit(self, *, epochs, metric_steps=520, batch_size=256, validation=None,
            patience=None, min_gain=0.0, min_epochs=1):
        """Fit each module on training records. Validation selects the classifier epoch."""
        if min(epochs, metric_steps, batch_size) < 1:
            raise ValueError("Training lengths and batch size must be positive.")
        if validation is not None:
            validation = _indices(validation, 3, len(self.features))
            if validation[:, 2].max() >= self.n_classes:
                raise ValueError("Validation label is outside the training event space.")
            self._held_out(validation[:, :2])
            validation = torch.as_tensor(validation, device=self.features.device)
        self._fitted = False
        self.selected_epoch = fit_classifier(
            self.backbone, self.features, self.graph, self.classifier_rows, seed=self.seed,
            epochs=epochs, batch_size=batch_size, validation=validation,
            patience=patience, min_gain=min_gain, min_epochs=min_epochs,
        )
        self.metric.fit(self.triples, seed=self.seed, steps=metric_steps)
        self._fitted = True
        return self

    def references(self, pairs, *, k=5):
        """Rank training neighbors with the first and then the second drug fixed."""
        _, q = self._queries(pairs)
        return rank_references(self.metric, q, k=k, drug_ids=self.drug_ids)

    def score_after_observation(self, observation, pairs, **kwargs):
        """Predict for a previously unseen drug after one private labeled observation."""
        from .single_observation import adjusted_scores

        if not self._fitted:
            raise RuntimeError("Fit the model before adding a private observation.")
        observed = _indices([_array(observation)], 3, len(self.features))[0]
        queries = _indices(pairs, 2, len(self.features))
        return adjusted_scores(self, observed, queries, **kwargs)

    def predict(self, pairs, *, smiles=None, alpha=0.15, fusion_weight=1.0):
        """Return event IDs, using same-role structural matching for one unseen drug."""
        pairs, _ = self._queries(pairs, allow_unseen=True)
        cold = ~self.seen[pairs].all(1)
        predictions = np.empty(len(pairs), dtype=np.int64)
        if cold.any():
            if smiles is None or len(smiles) != len(self.features):
                raise ValueError("Cold start requires one SMILES per feature row.")
            predictions[cold] = nearest_events(self.train, pairs[cold], smiles)
        if (~cold).any():
            scores = self.score_pairs(pairs[~cold], alpha=alpha, fusion_weight=fusion_weight)
            predictions[~cold] = scores.argmax(1)
        return predictions

    @torch.no_grad()
    def score_pairs(self, pairs, *, alpha=0.15, fusion_weight=1.0, history_only=False,
                    molecular_weight=2.0, profile_weight=8.0):
        """Use history_only for weak supervision without fingerprint routing."""
        pairs, q = self._queries(pairs, history_only=history_only)
        if not np.isfinite(fusion_weight):
            raise ValueError("The fusion weight must be finite.")
        self.backbone.eval()
        self.metric.eval()
        nodes = self.backbone.encode_nodes(self.features, *self.graph)
        logits = torch.cat([
            self.backbone.predict_pairs(nodes, batch) for batch in q.split(256)
        ]).cpu().numpy().astype(np.float64)
        evidence = correction(
            self.train, pairs, self.features, self.n_classes, alpha=alpha,
            molecular_weight=molecular_weight, profile_weight=profile_weight,
        )
        vote = self.metric.correction(q).cpu().numpy()
        return (logits + evidence).astype(np.float32) + fusion_weight * vote
