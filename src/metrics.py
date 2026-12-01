import math


def _is_rel(relevant, doc):
    return relevant.get(doc, 0) > 0


def hit_at_k(ranked, relevant, k):
    """1 if any of the top-k docs is relevant, else 0."""
    return int(any(_is_rel(relevant, d) for d in ranked[:k]))


def reciprocal_rank(ranked, relevant, k=10):
    """1 / rank of the first relevant doc within the top k; 0 if none."""
    for rank, doc in enumerate(ranked[:k], start=1):
        if _is_rel(relevant, doc):
            return 1.0 / rank
    return 0.0


def recall_at_k(ranked, relevant, k):
    """Fraction of all relevant docs that appear in the top k."""
    total = sum(1 for g in relevant.values() if g > 0)
    if total == 0:
        return 0.0
    found = sum(1 for d in set(ranked[:k]) if _is_rel(relevant, d))
    return found / total


def ndcg_at_k(ranked, relevant, k=10):
    """DCG of the ranking divided by DCG of the ideal ranking."""
    dcg = sum(
        relevant.get(doc, 0) / math.log2(rank + 1)
        for rank, doc in enumerate(ranked[:k], start=1)
    )
    ideal = sorted((g for g in relevant.values() if g > 0), reverse=True)[:k]
    idcg = sum(g / math.log2(rank + 1) for rank, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate(run, qrels, metric, k):
    """Score every query. Returns {query_id: score} (per-query, not averaged)."""
    return {qid: metric(run.get(qid, []), qrels[qid], k) for qid in qrels}
