from src.llm_rerank import MAX_DOC_CHARS, LLMScorer, build_prompt, parse_score


class FakeCall:
    def __init__(self):
        self.calls = 0

    def __call__(self, model, prompt):
        self.calls += 1
        doc = prompt.split("Document:")[1].lower()
        return {
            "content": "3" if "heart" in doc else "0",
            "prompt_tokens": 10,
            "completion_tokens": 1,
        }


def test_parse_score():
    assert parse_score("2") == 2
    assert parse_score("Score: 3") == 3
    assert parse_score("high") is None
    assert parse_score("") is None
    assert parse_score(None) is None


def test_prompt_truncates_long_documents():
    p = build_prompt("q", "x" * (MAX_DOC_CHARS + 500))
    assert "x" * MAX_DOC_CHARS in p
    assert "x" * (MAX_DOC_CHARS + 1) not in p


def test_scores_and_cache(tmp_path):
    fake = FakeCall()
    path = tmp_path / "cache.jsonl"
    scorer = LLMScorer("m", path, call=fake, workers=2)
    pairs = [("q", "heart attack paper"), ("q", "cats")]
    assert scorer.predict(pairs) == [3.0, 0.0]
    assert fake.calls == 2
    assert scorer.predict(pairs) == [3.0, 0.0]
    assert fake.calls == 2  # second time comes from the cache
    fake2 = FakeCall()
    reloaded = LLMScorer("m", path, call=fake2)
    assert reloaded.predict(pairs) == [3.0, 0.0]
    assert fake2.calls == 0  # cache survives a restart


def test_unreadable_answer_scores_zero_is_counted_and_not_cached(tmp_path):
    def bad(model, prompt):
        return {"content": "no idea", "prompt_tokens": 1, "completion_tokens": 1}

    path = tmp_path / "c.jsonl"
    scorer = LLMScorer("m", path, call=bad)
    assert scorer.predict([("q", "d")]) == [0.0]
    assert scorer.parse_failures == 1
    assert scorer.scored == 1
    assert not path.exists()  # junk is never written to the cache


def test_different_models_do_not_share_cache_entries(tmp_path):
    path = tmp_path / "c.jsonl"
    fake_a, fake_b = FakeCall(), FakeCall()
    LLMScorer("model-a", path, call=fake_a).predict([("q", "heart")])
    LLMScorer("model-b", path, call=fake_b).predict([("q", "heart")])
    assert fake_a.calls == 1 and fake_b.calls == 1


def test_different_max_tokens_do_not_share_cache_entries(tmp_path):
    path = tmp_path / "c.jsonl"
    fake_a, fake_b = FakeCall(), FakeCall()
    LLMScorer("m", path, call=fake_a, max_tokens=16).predict([("q", "heart")])
    LLMScorer("m", path, call=fake_b, max_tokens=300).predict([("q", "heart")])
    assert fake_a.calls == 1 and fake_b.calls == 1
