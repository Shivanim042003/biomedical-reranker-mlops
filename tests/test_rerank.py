from src.rerank import rerank_run

CORPUS = {
    "d1": {"title": "Heart attack", "text": "treatment guide"},
    "d2": {"title": "Heart", "text": "rate monitor"},
    "d3": {"title": "Cats", "text": "feeding"},
}
QUERIES = {"q1": "heart attack"}
FIRST_STAGE = {"q1": ["d3", "d2", "d1"]}


class FakeModel:
    """Scores a pair by how many query words appear in the document."""

    def predict(self, pairs, batch_size=32):
        return [
            sum(w in doc.lower() for w in query.lower().split())
            for query, doc in pairs
        ]


def test_best_match_moves_to_the_top():
    run = rerank_run(FakeModel(), CORPUS, QUERIES, FIRST_STAGE, top_k=3)
    assert run["q1"] == ["d1", "d2", "d3"]


def test_only_top_k_candidates_are_reranked():
    run = rerank_run(FakeModel(), CORPUS, QUERIES, FIRST_STAGE, top_k=2)
    assert run["q1"] == ["d2", "d3"]  # d1 was outside the top 2, so excluded


def test_output_is_a_reordering_of_the_same_docs():
    run = rerank_run(FakeModel(), CORPUS, QUERIES, FIRST_STAGE, top_k=3)
    assert sorted(run["q1"]) == sorted(FIRST_STAGE["q1"])
