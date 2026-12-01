import argparse
import json
import statistics
import time
from pathlib import Path

from sentence_transformers import SentenceTransformer

from src.data import load_beir
from src.dense import dense_run
from src.metrics import evaluate, hit_at_k, ndcg_at_k, recall_at_k, reciprocal_rank
from src.stats import paired_bootstrap

SPECS = {
    "ndcg@10": (ndcg_at_k, 10),
    "mrr@10": (reciprocal_rank, 10),
    "hit@10": (hit_at_k, 10),
    "recall@50": (recall_at_k, 50),
    "recall@100": (recall_at_k, 100),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("model")
    p.add_argument("tag")
    p.add_argument("--query_prefix", default="")
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--batch_size", type=int, default=64)
    a = p.parse_args()

    corpus, queries, qrels = load_beir(f"data/raw/{a.dataset}")
    model = SentenceTransformer(a.model)
    if a.fp16:
        model.half()
    start = time.time()
    run = dense_run(
        model, corpus, queries, top_k=100, batch_size=a.batch_size,
        query_prefix=a.query_prefix, show_progress_bar=True,
    )
    print(f"Retrieved for {len(queries)} queries in {time.time() - start:.0f}s")

    per_query = {n: evaluate(run, qrels, fn, k) for n, (fn, k) in SPECS.items()}
    with open(f"results/{a.dataset}_bm25_per_query.json") as f:
        bm25 = json.load(f)

    print(f"{a.tag} (dense first stage) on {a.dataset}")
    for name, scores in per_query.items():
        new = statistics.mean(scores.values())
        old = statistics.mean(bm25[name].values())
        print(f"  {name:<11}{new:.4f}   (BM25 {old:.4f})")
    for name in ("ndcg@10", "recall@50"):
        r = paired_bootstrap(per_query[name], bm25[name])
        print(
            f"  gain over BM25, {name}: {r['mean_gain']:+.4f} "
            f"(95% CI {r['ci_low']:+.4f} to {r['ci_high']:+.4f}, "
            f"significant: {r['significant']})"
        )

    Path("results/runs").mkdir(parents=True, exist_ok=True)
    with open(f"results/runs/{a.dataset}_{a.tag}_top100.json", "w") as f:
        json.dump(run, f)
    with open(f"results/{a.dataset}_{a.tag}_per_query.json", "w") as f:
        json.dump(per_query, f)


if __name__ == "__main__":
    main()
