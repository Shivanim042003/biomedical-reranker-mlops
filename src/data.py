import csv
import json


def load_corpus(path):
    """{doc_id: {"title": ..., "text": ...}}"""
    corpus = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            corpus[row["_id"]] = {"title": row.get("title", ""), "text": row["text"]}
    return corpus


def load_queries(path):
    """{query_id: text}. Only the text; labels in metadata are never loaded."""
    queries = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            queries[row["_id"]] = row["text"]
    return queries


def load_qrels(path):
    """{query_id: {doc_id: relevance_grade}} from a BEIR tsv (header skipped)."""
    qrels = {}
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)  # header row
        for qid, did, score in reader:
            qrels.setdefault(qid, {})[did] = int(score)
    return qrels


def load_beir(folder, split="test"):
    """Load one BEIR dataset split. Queries are limited to those with judgments."""
    corpus = load_corpus(f"{folder}/corpus.jsonl")
    all_queries = load_queries(f"{folder}/queries.jsonl")
    qrels = load_qrels(f"{folder}/qrels/{split}.tsv")
    queries = {qid: all_queries[qid] for qid in qrels}
    return corpus, queries, qrels
