"""Inspect the molecular references underlying an ES-2DML prediction."""

from typing import NamedTuple

import torch


class RankedReference(NamedTuple):
    """A training neighbor of the fixed drug and its learned similarity."""

    drug: int
    event: int
    cosine: float


@torch.no_grad()
def rank_references(metric, pairs, *, k=5, drug_ids=None):
    """Return both directional top-k lists. Scoring still uses all eligible records."""
    if not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer.")
    embedding = metric.embed()
    # The original ranking audit breaks equal similarities by drug identifier.
    order = range(len(embedding))
    if drug_ids is not None:
        order = sorted(order, key=lambda i: drug_ids[i])
    priority = torch.tensor(list(order), device=embedding.device)
    output = []
    for block in pairs.split(192):
        directions = []
        for role in (0, 1):
            anchor, target = block[:, role], block[:, 1 - role]
            events = metric.edge[anchor]
            eligible = events >= 0
            eligible.scatter_(1, target[:, None], False)
            similarity = embedding[target] @ embedding.T
            similarity.masked_fill_(~eligible, -torch.inf)
            ranks = torch.argsort(similarity[:, priority], dim=1, descending=True, stable=True)
            indices = priority[ranks[:, :k]]
            scores = similarity.gather(1, indices)
            labels = events.gather(1, indices)
            refs = []
            for ids, ys, values in zip(indices.tolist(), labels.tolist(), scores.tolist()):
                refs.append([RankedReference(i, y, score) for i, y, score in zip(ids, ys, values)
                             if score != -float("inf")])
            directions.append(refs)
        output.extend(zip(*directions))
    return output
