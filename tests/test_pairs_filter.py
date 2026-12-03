import importlib

import pytest

bp = importlib.import_module("scripts.build_pairs_v2")
ft = importlib.import_module("scripts.filter_topic_v2")


def test_title_overlap_identical_and_disjoint():
    assert bp.title_overlap("alpha beta gamma", "Alpha beta gamma") == pytest.approx(1.0)
    assert bp.title_overlap("zebra xylophone", "Lipoic acid aflatoxin") == pytest.approx(0.0)


def test_title_overlap_partial_is_a_fraction():
    v = bp.title_overlap("alpha beta gamma delta", "Alpha beta gamma epsilon")
    assert 0.0 < v < 1.0


def test_split_is_deterministic_and_about_one_in_twenty():
    ids = [f"PMID{i}" for i in range(20000)]
    first = [bp.is_val(i) for i in ids]
    assert first == [bp.is_val(i) for i in ids]
    frac = sum(first) / len(first)
    assert 0.04 < frac < 0.06


class FakeResp:
    def __init__(self, text, code=200):
        self.status_code = code
        self._text = text

    def json(self):
        return {"choices": [{"message": {"content": self._text}}]}


def test_ask_parses_yes_no_and_unclear(monkeypatch):
    seen = {}

    def fake_post(url, headers=None, timeout=None, json=None):
        seen["payload"] = json
        return FakeResp(seen["answer"])

    monkeypatch.setattr(ft.requests, "post", fake_post)
    for answer, expected in (("Yes", True), ("no.", False), ("maybe", None)):
        seen["answer"] = answer
        assert ft.ask("m", "k", "A title") is expected
    assert seen["payload"]["reasoning"] == {"effort": "none"}


def test_ask_returns_none_after_repeated_failures(monkeypatch):
    calls = []
    monkeypatch.setattr(ft.requests, "post", lambda *a, **k: calls.append(1) or FakeResp("", 500))
    monkeypatch.setattr(ft.time, "sleep", lambda s: None)
    assert ft.ask("m", "k", "A title") is None
    assert len(calls) == 5
