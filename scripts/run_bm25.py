import json
import statistics
import sys
from pathlib import Path

from src.bm25 import bm25_run
from src.data import load_beir
from src.metrics import evaluate, hit_at_k, ndcg_at_k, recall_at_k, reciprocal_rank

SPECS = {
    "ndcg@10": (ndcg_at_k, 10),
    "mrr@10": (reciprocal_rank, 10),
    "hit@10": (hit_at_k, 10),
    "recall@50": (recall_at_k, 50),
    "recall@100": (recall_at_k, 100),
}


def main(dataset="scifact"):
    corpus, queries, qrels = load_beir(f"data/raw/{dataset}")
    run = bm25_run(corpus, queries, top_k=100)

    per_query = {name: evaluate(run, qrels, fn, k) for name, (fn, k) in SPECS.items()}

    print(f"BM25 on {dataset}: {len(queries)} queries, {len(corpus)} docs")
    for name, scores in per_query.items():
        print(f"  {name:<12}{statistics.mean(scores.values()):.4f}")

    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    with open(f"data/processed/{dataset}_bm25_top100.json", "w") as f:
        json.dump(run, f)
    with open(f"results/{dataset}_bm25_per_query.json", "w") as f:
        json.dump(per_query, f)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "scifact")
