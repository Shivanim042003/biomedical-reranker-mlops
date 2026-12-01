import numpy as np

from src.rerank import doc_text


def dense_run(model, corpus, queries, top_k=100, batch_size=64, query_prefix="",
              show_progress_bar=False):
    """Rank the corpus for every query by embedding similarity.

    model: anything with .encode(list_of_texts, ...) -> array of embeddings
    Returns {query_id: [doc_id, ...]} best first.
    """
    doc_ids = list(corpus)
    doc_emb = np.asarray(
        model.encode(
            [doc_text(corpus[d]) for d in doc_ids],
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=show_progress_bar,
        ),
        dtype=np.float32,
    )
    qids = list(queries)
    q_emb = np.asarray(
        model.encode(
            [query_prefix + queries[q] for q in qids],
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ),
        dtype=np.float32,
    )
    scores = q_emb @ doc_emb.T
    run = {}
    for i, qid in enumerate(qids):
        top = np.argsort(-scores[i], kind="stable")[:top_k]
        run[qid] = [doc_ids[j] for j in top]
    return run
