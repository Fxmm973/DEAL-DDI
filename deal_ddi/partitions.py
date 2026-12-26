"""Training-set construction for ordered, single-label DDI events."""

import random
from collections import defaultdict


def pair_key(row):
    """Use an unordered key only for overlap checks. Preserve the supplied orientation."""
    return tuple(sorted(row[:2]))


def single_label_records(records):
    groups = defaultdict(list)
    for row in records:
        groups[pair_key(row)].append(row)
    result = []
    for pair in sorted(groups):
        group = groups[pair]
        if len({row[2] for row in group}) != 1:
            continue
        if len(group) > 1:
            raise ValueError("Repeated single-label pair needs an explicit duplicate policy.")
        result.append(group[0])
    return result


def stratified_split(records, *, seed):
    """One independent event-stratified split, with singleton events kept in training."""
    if len({pair_key(row) for row in records}) != len(records):
        raise ValueError("Expected unique unordered pairs.")
    groups = defaultdict(list)
    for row in records:
        groups[row[2]].append(row)
    rng = random.Random(seed)
    train, validation, test = [], [], []
    for event in sorted(groups):
        rows = sorted(groups[event])
        rng.shuffle(rows)
        n = len(rows)
        n_test = max(1, int(0.2 * n)) if n > 1 else 0
        n_val = max(1, int(0.1 * n)) if n > 2 else 0
        test.extend(rows[:n_test])
        validation.extend(rows[n_test:n_test + n_val])
        train.extend(rows[n_test + n_val:])
    for part in (train, validation, test):
        rng.shuffle(part)
    return train, validation, test


def exclude_shared_pairs(records, references):
    forbidden = {pair_key(row) for row in references}
    return [row for row in records if pair_key(row) not in forbidden]


def held_drug_split(records, held):
    """Keep seen–unseen queries and exclude held–held pairs from this protocol."""
    held = set(held)
    train, test = [], []
    for row in records:
        count = int(row[0] in held) + int(row[1] in held)
        if count == 0:
            train.append(row)
        elif count == 1:
            test.append(row)
    known = {drug for row in train for drug in row[:2]}
    return train, [row for row in test if row[0] in known or row[1] in known]


def frequency_groups(records):
    """Assign classes using their frequencies before the weak-supervision split."""
    counts = defaultdict(int)
    for _, _, event in records:
        counts[event] += 1
    return {event: "Common" if count > 50 else "Fewer" if count > 15 else "Rare"
            for event, count in counts.items()}
