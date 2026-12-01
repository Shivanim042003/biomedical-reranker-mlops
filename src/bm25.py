import re

import numpy as np
from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"\w+")


def tokenize(text):
    """Lowercase and split into word tokens."""
    return _TOKEN.findall(text.lower())


def bm25_run(corpus, queries, top_k=100):
    """Rank the corpus for every query. Returns {query_id: [doc_id, ...]}."""
    doc_ids = list(corpus)
    tokenized = [
        tokenize(corpus[d]["title"] + " " + corpus[d]["text"]) for d in doc_ids
    ]
    bm25 = BM25Okapi(tokenized)

    run = {}
    for qid, text in queries.items():
        scores = bm25.get_scores(tokenize(text))
        top = np.argsort(-scores, kind="stable")[:top_k]
        run[qid] = [doc_ids[i] for i in top]
    return run
