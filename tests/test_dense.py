import numpy as np

from src.dense import dense_run

VOCAB = ["heart", "attack", "cats", "food"]
CORPUS = {
    "d1": {"title": "Heart attack", "text": "treatment guide"},
    "d2": {"title": "Cats", "text": "food"},
    "d3": {"title": "Dogs", "text": "walks"},
}


class FakeEncoder:
    def __init__(self):
        self.seen = []

    def encode(self, texts, batch_size=64, normalize_embeddings=True,
               convert_to_numpy=True, show_progress_bar=False):
        self.seen.append(list(texts))
        vecs = np.array(
            [[t.lower().split().count(w) for w in VOCAB] for t in texts], dtype=float
        ) + 1e-6
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def test_most_similar_document_ranks_first():
    run = dense_run(FakeEncoder(), CORPUS, {"q1": "heart attack"}, top_k=3)
    assert run["q1"][0] == "d1"


def test_top_k_limits_the_length():
    run = dense_run(FakeEncoder(), CORPUS, {"q1": "heart attack"}, top_k=2)
    assert len(run["q1"]) == 2


def test_large_top_k_returns_every_document_once():
    run = dense_run(FakeEncoder(), CORPUS, {"q1": "cats"}, top_k=100)
    assert sorted(run["q1"]) == ["d1", "d2", "d3"]


def test_query_prefix_goes_on_queries_only():
    enc = FakeEncoder()
    dense_run(enc, CORPUS, {"q1": "heart"}, query_prefix="PREFIX: ")
    assert enc.seen[1] == ["PREFIX: heart"]
    assert all("PREFIX" not in t for t in enc.seen[0])
