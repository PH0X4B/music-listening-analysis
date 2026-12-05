"""Metrics for one held-out track per user, with None denoting a miss."""

from math import log2

CUTOFFS = (10, 50, 100)


def evaluate_ranks(ranks):
    users = len(ranks)
    if not users:
        raise ValueError("At least one holdout user is required.")
    hits = {k: 0 for k in CUTOFFS}
    discounted = 0.0
    for rank in ranks:
        if rank is None:
            continue
        if rank < 1:
            raise ValueError("Ranks must start at one.")
        for k in CUTOFFS:
            hits[k] += int(rank <= k)
        if rank <= 10:
            discounted += 1 / log2(rank + 1)
    return {
        "users": users,
        **{f"hits@{k}": n for k, n in hits.items()},
        **{f"recall@{k}": n / users for k, n in hits.items()},
        "ndcg@10": discounted / users,
    }
