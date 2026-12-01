from src.bm25 import bm25_run, tokenize

CORPUS = {
    "d1": {"title": "Heart attack", "text": "treatment of myocardial infarction"},
    "d2": {"title": "Cats", "text": "feeding and caring for cats"},
    "d3": {"title": "Dogs", "text": "training a puppy to sit"},
    "d4": {"title": "Weather", "text": "rain and wind forecast"},
}


def test_tokenize_lowercases_and_splits_punctuation():
    assert tokenize("MI, Heart-attack!") == ["mi", "heart", "attack"]


def test_obvious_match_ranks_first():
    run = bm25_run(CORPUS, {"q1": "heart attack"}, top_k=3)
    assert run["q1"][0] == "d1"
    assert len(run["q1"]) == 3


def test_query_with_no_words_does_not_crash():
    run = bm25_run(CORPUS, {"q1": "!!!"}, top_k=3)
    assert len(run["q1"]) == 3
