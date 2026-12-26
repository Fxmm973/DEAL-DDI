"""ES-2DML: learn a bond-graph metric from masked interaction events."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ES2DML(nn.Module):
    """Predict the withheld event using both endpoints as retrieval anchors."""

    def __init__(self, bond_features, train, n_classes, beta=8.0):
        super().__init__()
        if not math.isfinite(beta) or beta <= 0:
            raise ValueError("The similarity scale must be positive and finite.")
        active = np.unique(train[:, :2])
        scale = np.maximum(bond_features[active].std(0), 0.01)
        values = np.clip((bond_features - bond_features[active].mean(0)) / scale, -6, 6)
        self.register_buffer("features", torch.as_tensor(values, dtype=torch.float32))
        self.projection = nn.Sequential(
            nn.Linear(values.shape[1], 48), nn.SiLU(), nn.Linear(48, 24)
        )
        self.beta = beta
        n = len(values)
        edge = np.full((n, n), -1, dtype=np.int64)
        a, b, y = train.T
        edge[a, b] = edge[b, a] = y
        if np.count_nonzero(edge >= 0) != 2 * len(train):
            raise ValueError("Training requires unique, non-self unordered pairs.")
        self.register_buffer("edge", torch.from_numpy(edge))
        p = np.bincount(y, minlength=n_classes) + 0.5
        self.register_buffer("prior", torch.tensor(p / p.sum(), dtype=torch.float32))

    def embed(self):
        return F.normalize(self.projection(self.features), dim=1)

    def forward(self, pairs, embedding=None, *, edge=None):
        if pairs.ndim != 2 or pairs.shape[1] != 2:
            raise ValueError("Expected only two drug indices per query.")
        anchor = torch.cat((pairs[:, 0], pairs[:, 1]))
        target = torch.cat((pairs[:, 1], pairs[:, 0]))
        events = (self.edge if edge is None else edge)[anchor]
        valid = events >= 0
        # Exclude the query itself before computing either counts or votes.
        valid.scatter_(1, target[:, None], False)
        index = events.clamp_min(0)
        counts = self.prior.new_zeros((len(anchor), len(self.prior)))
        counts.scatter_add_(1, index, valid.float())
        background = (counts + 3 * self.prior) / (counts.sum(1, keepdim=True) + 3)

        x = self.embed() if embedding is None else embedding
        similarity = (x[target] @ x.T) * self.beta
        similarity = similarity.masked_fill(~valid, -torch.inf)
        # Select one maximizing index as in the training implementation. Dividing
        # the gradient among tied maxima can change the learned projection.
        peak = similarity.max(1, keepdim=True).values
        # A row without any eligible record contributes only the background.
        peak = torch.where(valid.any(1, keepdim=True), peak, 0.0)
        weights = (similarity - peak).exp()
        mass = torch.zeros_like(counts)
        mass.scatter_add_(1, index, weights)
        prob = (mass + 1.5 * background) / (mass.sum(1, keepdim=True) + 1.5)
        left, right = prob.clamp_min(1e-14).log().chunk(2, 0)
        return 0.5 * (left + right)

    def fit(self, triples, *, seed=0, steps=520, batch_size=160):
        if steps <= 0 or batch_size <= 0:
            raise ValueError("Training steps and batch size must be positive.")
        self.train()
        device = self.features.device
        gen = torch.Generator(device=device).manual_seed(1132 + seed)
        opt = torch.optim.AdamW(self.parameters(), lr=0.002, weight_decay=0.002)
        for _ in range(steps):
            idx = torch.randint(len(triples), (batch_size,), generator=gen, device=device)
            batch = triples[idx]
            loss = F.cross_entropy(self(batch[:, :2]), batch[:, 2])
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite metric loss.")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        return self.eval()

    @torch.no_grad()
    def correction(self, pairs, batch_size=192, *, edge=None):
        embedding = self.embed()
        chunks = max(1, (len(pairs) + batch_size - 1) // batch_size)
        return torch.cat([
            self(q, embedding, edge=edge) - self.prior.log()
            for q in torch.tensor_split(pairs, chunks)
        ])
