"""RE-DVR: compare observed event support with its conditional expectation."""

import numpy as np
from scipy.sparse import csr_matrix
from torch.nn import functional as F


def molecule_kernel(features):
    features = features.detach().cpu()
    centered = F.normalize(features - features.mean(0))
    kernel = (centered @ centered.T).relu().square().numpy()
    np.fill_diagonal(kernel, 0)
    return kernel


def support(kernel, adj, queries, alpha=0.15):
    """Columns of adj fix the shared drug. Rows index its reference drugs."""
    u, v = queries.T
    degree = np.asarray(adj.sum(0)).ravel()
    observed = (adj.T @ kernel.T)[v, u]
    expected = kernel.sum(1)[u] * degree[v] / (kernel.shape[0] - 1)
    return np.log((observed + alpha) / (expected + alpha))


def _one_side(train, pairs, molecular, n_classes, alpha):
    n = len(molecular)
    a, b, event = train.T
    bank = []
    profile = np.zeros((n, n), np.float32)
    for label in range(n_classes):
        mask = event == label
        adj = csr_matrix(
            (np.ones(mask.sum(), np.float32), (a[mask], b[mask])), shape=(n, n)
        )
        # Two drugs share evidence only for the same event with the same drug.
        scale = 1 / np.sqrt(np.maximum(1, np.asarray(adj.sum(0))))
        weighted = adj.multiply(scale).tocsr()
        profile += (weighted @ weighted.T).toarray()
        bank.append(adj)

    inv = 1 / np.sqrt(np.maximum(profile.diagonal(), 1e-8))
    profile *= inv[:, None]
    profile *= inv[None, :]
    np.fill_diagonal(profile, 0)
    np.square(profile, out=profile)
    mol = np.column_stack([support(molecular, adj, pairs, alpha) for adj in bank])
    rel = np.column_stack([support(profile, adj, pairs, alpha) for adj in bank])
    return mol, rel


def priors(train, pairs, n_drugs, n_classes, *, pseudocount=0.0):
    a, b, event = train.T

    def counts(index):
        flat = np.bincount(n_classes * index + event, minlength=n_drugs * n_classes)
        return flat.reshape(n_drugs, n_classes)

    left, right = counts(a), counts(b)
    if not np.isfinite(pseudocount) or pseudocount < 0:
        raise ValueError("Invalid event pseudocount.")
    prior = (left.sum(0) + pseudocount) / (len(train) + pseudocount * n_classes)
    if pseudocount:
        prior = prior.astype(np.float32)
        left, right = left.astype(np.float32), right.astype(np.float32)
    if np.any(prior == 0):
        raise ValueError("Each event must occur in the training graph.")

    def rate(ct):
        return np.log((ct + 10 * prior) / (ct.sum(1, keepdims=True) + 10) / prior)

    role = rate(left)[pairs[:, 0]] + rate(right)[pairs[:, 1]]
    return -0.25 * np.log(prior), 0.125 * role


def correction(train, pairs, features, n_classes, *, alpha=0.15,
               molecular_weight=2.0, profile_weight=8.0, kernel=None, pseudocount=0.0):
    """Return the additive correction for ordered, unlabeled pairs."""
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError("Expected an array of ordered pairs without event labels.")
    if alpha <= 0 or not np.isfinite(alpha):
        raise ValueError("Smoothing must be positive and finite.")
    if kernel is None:
        kernel = molecule_kernel(features)
    elif kernel.shape != (len(features), len(features)) or not np.isfinite(kernel).all():
        raise ValueError("Invalid molecular kernel.")
    left = _one_side(train, pairs, kernel, n_classes, alpha)
    right = _one_side(train[:, [1, 0, 2]], pairs[:, ::-1], kernel, n_classes, alpha)
    molecular, profile = [(u + v) * 0.5 for u, v in zip(left, right)]
    freq, role = priors(train, pairs, len(features), n_classes, pseudocount=pseudocount)
    return freq + role + molecular_weight * molecular + profile_weight * profile
