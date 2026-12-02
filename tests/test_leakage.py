from src.leakage import eval_fingerprints, find_overlap, fingerprint


def test_fingerprint_ignores_case_and_punctuation():
    assert fingerprint("Aspirin, reduces  DEATHS.") == fingerprint("aspirin reduces deaths")


def test_find_overlap_flags_shared_documents():
    seen = eval_fingerprints({"scifact": {"d1": "Aspirin reduces deaths."}})
    hits = find_overlap({"t1": "aspirin reduces deaths", "t2": "Something else"}, seen)
    assert hits == [("t1", "scifact", "d1")]


def test_no_overlap_returns_empty():
    seen = eval_fingerprints({"nfcorpus": {"d1": "alpha beta"}})
    assert find_overlap({"t1": "gamma"}, seen) == []
