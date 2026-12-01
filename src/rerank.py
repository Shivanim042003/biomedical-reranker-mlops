import numpy as np


def doc_text(doc):
    return (doc["title"] + " " + doc["text"]).strip()


def rerank_run(model, corpus, queries, first_stage, top_k=50, batch_size=32):
    """Re-order the top_k first-stage candidates of every query.

    model: anything with .predict(list_of_(query, doc)_pairs) -> scores
    first_stage: {query_id: [doc_id, ...]} ranked best first
    Returns {query_id: [doc_id, ...]} with the same top_k docs, re-sorted.
    """
    reranked = {}
    for qid, text in queries.items():
        candidates = first_stage[qid][:top_k]
        pairs = [(text, doc_text(corpus[d])) for d in candidates]
        scores = np.asarray(model.predict(pairs, batch_size=batch_size))
        order = np.argsort(-scores, kind="stable")
        reranked[qid] = [candidates[i] for i in order]
    return reranked
