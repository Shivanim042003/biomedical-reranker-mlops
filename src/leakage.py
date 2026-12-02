import hashlib
import re


def normalize(text):
    return " ".join(re.findall(r"\w+", text.lower()))


def fingerprint(text):
    return hashlib.md5(normalize(text).encode("utf-8")).hexdigest()


def eval_fingerprints(corpora):
    """corpora: {name: {doc_id: text}} -> {fingerprint: (corpus_name, doc_id)}"""
    seen = {}
    for name, corpus in corpora.items():
        for doc_id, text in corpus.items():
            seen[fingerprint(text)] = (name, doc_id)
    return seen


def find_overlap(train_docs, seen):
    """train_docs: {doc_id: text}. Returns [(train_id, corpus_name, eval_id)]."""
    hits = []
    for doc_id, text in train_docs.items():
        key = fingerprint(text)
        if key in seen:
            hits.append((doc_id, *seen[key]))
    return hits
