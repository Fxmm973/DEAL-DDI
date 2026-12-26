"""Train and combine the three downstream components of DEAL-DDI."""

import numpy as np
import torch
from torch.nn import functional as F

from .backbone import PairHead, training_graph
from .es2dml import ES2DML
from .redvr import correction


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
    """Known-drug branch. Use aligned sequence and bond-graph descriptors."""

    def __init__(self, sequence, bond_graph, train, *, device="cpu", seed=0, beta=8.0):
        seq, bonds = _features(sequence), _features(bond_graph)
        if len(seq) != len(bonds):
            raise ValueError("The two views must use the same drug order.")
        self.train = _indices(train, 3, len(seq))
        labels = np.unique(self.train[:, 2])
        if len(labels) < 2 or not np.array_equal(labels, np.arange(len(labels))):
            raise ValueError("Event IDs must cover 0 through K-1 with K >= 2.")
        self.n_classes = len(labels)
        self.seed = seed
        self._fitted = False
        self.seen = np.zeros(len(seq), dtype=bool)
        self.seen[self.train[:, :2]] = True
        features = np.concatenate((seq, bonds), axis=1)
        self.features = torch.tensor(features, device=device)
        self.triples = torch.tensor(self.train, device=device)
        self.graph = training_graph(self.triples)

        torch.manual_seed(seed)
        self.backbone = PairHead(self.n_classes, features.shape[1]).to(device)
        torch.manual_seed(731 + seed)
        self.metric = ES2DML(bonds, self.train, self.n_classes, beta).to(device)

    def fit(self, *, epochs, metric_steps=520, batch_size=256):
        """Fit the classifier and the masked-event projection independently."""
        if min(epochs, metric_steps, batch_size) < 1:
            raise ValueError("Training lengths and batch size must be positive.")
        self._fitted = False
        torch.manual_seed(self.seed)
        self.backbone.train()
        opt = torch.optim.Adam(self.backbone.parameters(), lr=0.001, weight_decay=0.0005)
        order = np.random.RandomState(self.seed).permutation(len(self.train))
        index = torch.as_tensor(order, device=self.features.device, dtype=torch.long)
        batches = self.triples[index].split(batch_size)
        for _ in range(epochs):
            for batch in batches:
                opt.zero_grad(set_to_none=True)
                logits = self.backbone(self.features, *self.graph, batch[:, :2])
                loss = F.cross_entropy(logits, batch[:, 2])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite classifier loss.")
                loss.backward()
                opt.step()
        self.backbone.eval()
        self.metric.fit(self.triples, seed=self.seed, steps=metric_steps)
        self._fitted = True
        return self

    @torch.no_grad()
    def score_pairs(self, pairs, *, alpha=0.15, fusion_weight=1.0):
        """Return raw event scores for unseen pairs of previously observed drugs."""
        if not self._fitted:
            raise RuntimeError("Fit the model before scoring pairs.")
        pairs = _indices(pairs, 2, len(self.features))
        if not self.seen[pairs].all():
            raise ValueError("Both drugs must have a training history.")
        if not np.isfinite(fusion_weight):
            raise ValueError("The fusion weight must be finite.")
        q = torch.as_tensor(pairs, device=self.features.device)
        if (self.metric.edge[q[:, 0], q[:, 1]] >= 0).any():
            raise ValueError("Query pairs must be disjoint from training in both orders.")
        self.backbone.eval()
        self.metric.eval()
        nodes = self.backbone.encode_nodes(self.features, *self.graph)
        logits = torch.cat([
            self.backbone.predict_pairs(nodes, batch) for batch in q.split(256)
        ]).cpu().numpy().astype(np.float64)
        evidence = correction(self.train, pairs, self.features, self.n_classes, alpha=alpha)
        vote = self.metric.correction(q).cpu().numpy()
        return (logits + evidence).astype(np.float32) + fusion_weight * vote
