"""Small, dependency-free information-retrieval evaluation metrics."""


def precision_at_k(retrieved_ids, relevant_ids, k):
    if k <= 0:
        return 0.0
    selected = list(retrieved_ids[:k])
    if not selected:
        return 0.0
    relevant = set(relevant_ids)
    return sum(1 for item in selected if item in relevant) / len(selected)


def recall_at_k(retrieved_ids, relevant_ids, k):
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    selected = set(retrieved_ids[:max(k, 0)])
    return len(selected & relevant) / len(relevant)


def reciprocal_rank(retrieved_ids, relevant_ids):
    relevant = set(relevant_ids)
    for rank, item in enumerate(retrieved_ids, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(run_results):
    """run_results: iterable of (retrieved_ids, relevant_ids) pairs."""
    values = [
        reciprocal_rank(retrieved, relevant)
        for retrieved, relevant in run_results
    ]
    return sum(values) / len(values) if values else 0.0
