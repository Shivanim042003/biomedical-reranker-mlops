import argparse
import gzip
import json
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from src.data import load_beir
from src.leakage import eval_fingerprints, find_overlap
from src.rerank import doc_text

BASE = "https://ftp.ncbi.nlm.nih.gov/pubmed/baseline/"
EVAL_SETS = ["scifact", "nfcorpus", "trec-covid"]
DEFAULT_FILES = [
    "pubmed26n1332.xml.gz",
    "pubmed26n1333.xml.gz",
    "pubmed26n1334.xml.gz",
]


def download(name, folder):
    path = folder / name
    if not path.exists():
        print("downloading", name)
        urllib.request.urlretrieve(BASE + name, path)
    return path


def text_of(el):
    return "" if el is None else "".join(el.itertext()).strip()


def parse(path, min_words=50):
    with gzip.open(path, "rb") as f:
        for _, el in ET.iterparse(f, events=("end",)):
            if el.tag != "PubmedArticle":
                continue
            pmid = el.findtext("MedlineCitation/PMID")
            title = text_of(el.find("MedlineCitation/Article/ArticleTitle"))
            parts = [
                text_of(a)
                for a in el.findall("MedlineCitation/Article/Abstract/AbstractText")
            ]
            abstract = " ".join(p for p in parts if p)
            mesh = [
                text_of(m)
                for m in el.findall(
                    "MedlineCitation/MeshHeadingList/MeshHeading/DescriptorName"
                )
            ]
            el.clear()
            if pmid and title and len(abstract.split()) >= min_words:
                yield {"id": pmid, "title": title, "abstract": abstract, "mesh": mesh}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--files", nargs="+", default=DEFAULT_FILES)
    p.add_argument("--require_mesh", action="store_true")
    a = p.parse_args()

    folder = Path("data/raw/pubmed")
    folder.mkdir(parents=True, exist_ok=True)
    docs = {}
    for name in a.files:
        for rec in parse(download(name, folder)):
            docs[rec["id"]] = rec
    print("parsed articles with abstracts:", len(docs))
    print("with MeSH headings:", sum(1 for r in docs.values() if r["mesh"]))

    corpora = {}
    for ds in EVAL_SETS:
        corpus, _, _ = load_beir(f"data/raw/{ds}")
        corpora[ds] = {i: doc_text(d) for i, d in corpus.items()}
        print(ds, "eval documents:", len(corpora[ds]))
    seen = eval_fingerprints(corpora)

    train_texts = {i: r["title"] + " " + r["abstract"] for i, r in docs.items()}
    hits = find_overlap(train_texts, seen)
    bad = {h[0] for h in hits}
    print("overlapping with eval corpora:", len(bad))

    Path("data/processed").mkdir(parents=True, exist_ok=True)
    kept = 0
    with open("data/processed/pubmed_sample.jsonl", "w", encoding="utf-8") as f:
        for i, r in docs.items():
            if i not in bad and (r["mesh"] or not a.require_mesh):
                f.write(json.dumps(r) + "\n")
                kept += 1
    print("kept for training:", kept)

    report = {
        "files": a.files,
        "parsed": len(docs),
        "eval_documents": {k: len(v) for k, v in corpora.items()},
        "overlap_count": len(bad),
        "overlap_examples": hits[:20],
        "kept": kept,
        "method": "exact match after lowercasing and removing punctuation",
    }
    with open("results/leakage_pubmed_v1.json", "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
