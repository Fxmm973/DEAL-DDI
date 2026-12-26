"""SO-RR for a single labeled interaction involving a previously unseen drug."""

import numpy as np
import torch

from .backbone import training_graph
from .redvr import correction


def training_kernel(features, seen):
    """Keep the pre-observation center fixed for SO-RR and the augmented RE-DVR."""
    values = features.detach().cpu().numpy()
    x = values - values[seen].mean(0, keepdims=True)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    matrix = torch.as_tensor(x)
    kernel = (matrix @ matrix.T).relu().square().numpy()
    np.fill_diagonal(kernel, 0)
    return kernel


def reweight(train, kernel, observation, queries, n_classes, *,
             neighbors=8, theta=0.65, smoothing=10.0):
    """Log change of the event mixture for each new partner, in query order."""
    if neighbors < 1 or not 0 < theta < 1 or not np.isfinite(smoothing) or smoothing <= 0:
        raise ValueError("Invalid reference parameters.")
    seen = np.unique(train[:, :2])
    known = np.isin(observation[:2], seen)
    if known.sum() != 1 or not 0 <= observation[2] < n_classes:
        raise ValueError("An observation needs one new drug, one known drug and a valid label.")
    side = int(known[0])
    x, anchor = observation[side], observation[1 - side]
    if not np.all((queries == x).sum(1) == 1) or np.any(queries == anchor):
        raise ValueError("Every query must involve the new drug and exclude the observed partner.")
    sides = (queries[:, 1] == x).astype(int)
    others = queries[np.arange(len(queries)), 1 - sides]
    if not np.all(np.isin(others, seen)):
        raise ValueError("Query counterparts must belong to the original training graph.")

    candidates = seen[np.argsort(-kernel[x, seen], kind="stable")[:neighbors]]
    weights = kernel[x, candidates].astype(float)
    if not weights.sum():
        weights.fill(1.0)
    weights /= weights.sum()
    prior = np.bincount(train[:, 2], minlength=n_classes) + 0.5
    prior /= prior.sum()

    # Both mixtures use the original training graph and the same role-specific counts.
    lookup = {}
    for a, b, event in train:
        lookup.setdefault((0, b), {})[a] = event
        lookup.setdefault((1, a), {})[b] = event

    def distributions(role, partner):
        records = lookup.get((role, partner), {})
        counts = np.bincount(list(records.values()), minlength=n_classes)
        background = (counts + smoothing * prior) / (len(records) + smoothing)
        result = np.tile(background, (len(candidates), 1))
        for i, drug in enumerate(candidates):
            if drug in records:
                result[i] *= 1.0 - theta
                result[i, records[drug]] += theta
        return result

    likelihood = distributions(side, anchor)[:, observation[2]]
    updated = weights * likelihood
    updated /= updated.sum()
    delta = np.empty((len(queries), n_classes))
    for index, (role, partner) in enumerate(zip(sides, others)):
        table = distributions(role, partner)
        after = np.einsum("h,hr->r", updated, table)
        before = np.einsum("h,hr->r", weights, table)
        delta[index] = np.log(after / before)
    return delta


@torch.no_grad()
def adjusted_scores(model, observation, queries, *, alpha=0.15, fusion_weight=1.0):
    """Augment local copies of all three histories without retraining any module."""
    if not np.isfinite(fusion_weight):
        raise ValueError("Invalid fusion weight.")
    kernel = training_kernel(model.features, model.seen)
    delta = reweight(model.train, kernel, observation, queries, model.n_classes)
    history = np.vstack((model.train, observation))
    device = model.features.device
    query = torch.as_tensor(queries, device=device)
    graph = training_graph(torch.as_tensor(history, device=device))
    model.backbone.eval()
    model.metric.eval()
    nodes = model.backbone.encode_nodes(model.features, *graph)
    base = model.backbone.predict_pairs(nodes, query).cpu().numpy().astype(np.float64)
    evidence = correction(
        history, queries, model.features, model.n_classes,
        alpha=alpha, kernel=kernel, pseudocount=0.5,
    )
    # The metric projection, normalization statistics and global prior stay frozen.
    edges = model.metric.edge.clone()
    a, b, event = map(int, observation)
    edges[a, b] = edges[b, a] = event
    votes = model.metric.correction(query, edge=edges).cpu().numpy()
    return base + evidence + fusion_weight * votes + delta
