"""Fit the relational classifier and optionally select a validation checkpoint."""

from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F


@torch.no_grad()
def _validation_f1(head, features, graph, validation):
    """Macro-F1 on the union of true and predicted validation labels."""
    head.eval()
    nodes = head.encode_nodes(features, *graph)
    guesses = torch.cat([
        head.predict_pairs(nodes, rows[:, :2]).argmax(dim=1)
        for rows in validation.split(256)
    ])
    true = validation[:, 2]
    size = int(torch.maximum(true.max(), guesses.max()).item()) + 1
    support = torch.bincount(true, minlength=size) + torch.bincount(guesses, minlength=size)
    hits = torch.bincount(true[true == guesses], minlength=size)
    active = support > 0
    return float((2 * hits[active].double() / support[active]).mean().item())


def fit_classifier(head, features, graph, triples, *, seed, epochs, batch_size,
                   validation=None, patience=None, min_gain=0.0, min_epochs=1):
    """Train on the same ordered triples as the graph. Keep only the selected state in memory."""
    if not 1 <= min_epochs <= epochs:
        raise ValueError("Minimum epochs must be between one and the training budget.")
    if patience is not None and (validation is None or patience < 1):
        raise ValueError("Patience requires validation triples and a positive limit.")
    if min_gain < 0 or not np.isfinite(min_gain):
        raise ValueError("Minimum improvement must be nonnegative and finite.")
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(head.parameters(), lr=0.001, weight_decay=0.0005)
    batches = triples.split(batch_size)
    best_epoch, best_score, best_state = 0, -np.inf, None

    for epoch in range(1, epochs + 1):
        head.train()
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            logits = head(features, *graph, batch[:, :2])
            loss = F.cross_entropy(logits, batch[:, 2])
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite classifier loss.")
            loss.backward()
            optimizer.step()

        if validation is None:
            continue
        score = _validation_f1(head, features, graph, validation)
        if score > best_score + min_gain:
            best_epoch, best_score = epoch, score
            best_state = deepcopy(head.state_dict())
        elif patience is not None and epoch >= min_epochs and epoch - best_epoch >= patience:
            break

    if best_state is not None:
        head.load_state_dict(best_state)
    head.eval()
    return best_epoch if validation is not None else epochs
