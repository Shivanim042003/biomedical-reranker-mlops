from src.data import load_beir


def _make_dataset(tmp_path):
    (tmp_path / "qrels").mkdir()
    (tmp_path / "corpus.jsonl").write_text(
        '{"_id": "d1", "title": "T1", "text": "alpha"}\n'
        '{"_id": "d2", "title": "T2", "text": "beta"}\n',
        encoding="utf-8",
    )
    (tmp_path / "queries.jsonl").write_text(
        '{"_id": "q1", "text": "first", "metadata": {"d1": "SUPPORT"}}\n'
        '{"_id": "q2", "text": "second", "metadata": {}}\n'
        '{"_id": "q3", "text": "train only", "metadata": {}}\n',
        encoding="utf-8",
    )
    (tmp_path / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\td1\t1\nq1\td2\t0\nq2\td2\t1\n",
        encoding="utf-8",
    )


def test_loads_corpus_queries_and_qrels(tmp_path):
    _make_dataset(tmp_path)
    corpus, queries, qrels = load_beir(str(tmp_path))
    assert corpus["d1"] == {"title": "T1", "text": "alpha"}
    assert qrels == {"q1": {"d1": 1, "d2": 0}, "q2": {"d2": 1}}


def test_queries_are_limited_to_judged_ones_and_labels_not_loaded(tmp_path):
    _make_dataset(tmp_path)
    _, queries, _ = load_beir(str(tmp_path))
    assert queries == {"q1": "first", "q2": "second"}  # q3 has no judgments
