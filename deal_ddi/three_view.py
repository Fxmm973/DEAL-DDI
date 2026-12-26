"""Optional event-specific three-view voting. Independent of the main 2D metric."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def reference_graph_rows(train):
    """Only the metric graph skips self-pairs and keeps the first unordered record."""
    kept, seen = [], set()
    for index, (a, b, _) in enumerate(train):
        key = (min(a, b), max(a, b))
        if a != b and key not in seen:
            kept.append(index)
            seen.add(key)
    return np.asarray(train, dtype=np.int64)[kept]


class ThreeViewVote(nn.Module):
    """Learn one distribution over sequence, bond and shape votes per event."""

    def __init__(self, sequence, bond_graph, shape, shape_available, train, n_classes):
        super().__init__()
        rows = reference_graph_rows(train)
        if not len(rows):
            raise ValueError("The reference graph is empty.")
        n = len(sequence)
        active = np.unique(rows[:, :2])
        graph = np.full((n, n), -1, dtype=np.int64)
        a, b, y = rows.T
        if rows.min() < 0 or max(a.max(), b.max()) >= n or y.max() >= n_classes:
            raise ValueError("Invalid training indices.")
        graph[a, b] = graph[b, a] = y
        self.register_buffer("edge", torch.tensor(graph))
        self.register_buffer("rows", torch.tensor(rows))
        prior = np.bincount(y, minlength=n_classes) + 0.5
        self.register_buffer("prior", torch.tensor(prior / prior.sum(), dtype=torch.float32))
        self.maps = nn.ModuleList()
        present = np.ones(n, dtype=bool)
        masks = [present, present, np.asarray(shape_available, dtype=bool)]
        for i, (raw, mask) in enumerate(zip((sequence, bond_graph, shape), masks)):
            x = np.asarray(raw, dtype=np.float32)
            if x.ndim != 2 or len(x) != n or mask.shape != (n,) or not np.isfinite(x[mask]).all():
                raise ValueError("Expected aligned finite feature rows for each usable view.")
            selected = active[mask[active]]
            if not len(selected):
                raise ValueError("No usable training drugs for one of the requested views.")
            features = (x - x[selected].mean(0)) / np.maximum(x[selected].std(0), 0.01)
            features[~mask] = 0
            self.register_buffer(f"features_{i}", torch.from_numpy(features.clip(-6, 6)))
            self.register_buffer(f"mask_{i}", torch.tensor(mask))
            self.maps.append(nn.Sequential(nn.Linear(x.shape[1], 48), nn.SiLU(), nn.Linear(48, 24)))
        self.log_mix = nn.Parameter(torch.zeros(n_classes, 3))
        self.scale = nn.Parameter(torch.full((3,), 1.8))

    @classmethod
    def fit_seeded(cls, sequence, bond_graph, shape, shape_available, train, n_classes,
                   *, seed=0, steps=520, device="cpu"):
        """Match the original three-view initialization and minibatch stream."""
        torch.manual_seed(731 + seed)
        model = cls(sequence, bond_graph, shape, shape_available, train, n_classes)
        # The multi-mode implementation initialized two extra linear layers for
        # its pair-only control before sampling. Preserve those CPU random draws.
        if torch.device(device).type == "cpu":
            width = sum(x.shape[1] for x in (sequence, bond_graph, shape)) + 1
            nn.Linear(2 * width, 192)
            nn.Linear(192, n_classes)
        return model.to(device).fit(steps=steps)

    def forward(self, pairs):
        if pairs.ndim != 2 or pairs.shape[1] != 2:
            raise ValueError("Expected unlabeled pairs.")
        anchor, target = torch.cat((pairs, pairs.flip(1)), dim=0).T
        labels = self.edge[anchor]
        valid = (labels >= 0).scatter(1, target[:, None], False)
        index = labels.clamp_min(0)
        counts = self.prior.new_zeros((len(anchor), len(self.prior)))
        counts.scatter_add_(1, index, valid.float())
        background = (counts + 3 * self.prior) / (counts.sum(1, keepdim=True) + 3)
        votes = []
        for i, transform in enumerate(self.maps):
            available = getattr(self, f"mask_{i}")
            eligible = valid & available[None, :] & available[target, None]
            x = F.normalize(transform(getattr(self, f"features_{i}")), dim=1)
            logits = (x[target] @ x.T) * self.scale[i].exp().clamp(1, 25)
            logits = logits.masked_fill(~eligible, -100)
            weights = (logits - logits.max(1, keepdim=True).values).exp() * eligible
            mass = torch.zeros_like(counts).scatter_add_(1, index, weights)
            votes.append((mass + 1.5 * background) / (mass.sum(1, keepdim=True) + 1.5))
        probability = (torch.stack(votes, 2) * self.log_mix.softmax(-1)).sum(2)
        left, right = probability.clamp_min(1e-14).log().chunk(2, 0)
        return (left + right) * 0.5

    def fit(self, *, steps=520, batch_size=160):
        if min(steps, batch_size) <= 0:
            raise ValueError("Training steps and batch size must be positive.")
        self.train()
        opt = torch.optim.AdamW(self.parameters(), lr=0.002, weight_decay=0.002)
        for _ in range(steps):
            ids = torch.randint(len(self.rows), (batch_size,), device=self.rows.device)
            batch = self.rows[ids]
            loss = F.cross_entropy(self(batch[:, :2]), batch[:, 2])
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite metric loss.")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        return self.eval()

    @torch.no_grad()
    def correction(self, pairs):
        q = torch.as_tensor(pairs, dtype=torch.long, device=self.edge.device)
        if q.ndim != 2 or q.shape[1] != 2 or not len(q):
            raise ValueError("Supply unlabeled query pairs.")
        if q.min() < 0 or q.max() >= len(self.edge) or (self.edge[q[:, 0], q[:, 1]] >= 0).any():
            raise ValueError("Expected unseen pairs with valid endpoints.")
        blocks = torch.tensor_split(q, (len(q) + 191) // 192)
        return torch.cat([self(b) - self.prior.log() for b in blocks])
