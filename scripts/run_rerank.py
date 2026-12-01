import json
import statistics
import sys
import time
from pathlib import Path

from sentence_transformers import CrossEncoder

from src.data import load_beir
from src.metrics import evaluate, hit_at_k, ndcg_at_k, reciprocal_rank
from src.rerank import rerank_run
from src.stats import paired_bootstrap

SPECS = {
    "ndcg@10": (ndcg_at_k, 10),
    "mrr@10": (reciprocal_rank, 10),
    "hit@10": (hit_at_k, 10),
}


def main(dataset, model_name, tag, top_k=50):
    corpus, queries, qrels = load_beir(f"data/raw/{dataset}")
    with open(f"data/processed/{dataset}_bm25_top100.json") as f:
        first_stage = json.load(f)

    model = CrossEncoder(model_name)
    start = time.time()
    run = rerank_run(model, corpus, queries, first_stage, top_k=top_k)
    print(f"Re-ranked {len(queries)} queries in {time.time() - start:.0f}s")

    per_query = {n: evaluate(run, qrels, fn, k) for n, (fn, k) in SPECS.items()}
    with open(f"results/{dataset}_bm25_per_query.json") as f:
        bm25 = json.load(f)

    print(f"{tag} on {dataset} (top {top_k} from BM25)")
    for name, scores in per_query.items():
        mean_new = statistics.mean(scores.values())
        mean_old = statistics.mean(bm25[name].values())
        print(f"  {name:<10}{mean_new:.4f}   (BM25 {mean_old:.4f})")
    for name in ("ndcg@10", "mrr@10"):
        r = paired_bootstrap(per_query[name], bm25[name])
        print(
            f"  gain over BM25, {name}: {r['mean_gain']:+.4f} "
            f"(95% CI {r['ci_low']:+.4f} to {r['ci_high']:+.4f}, "
            f"significant: {r['significant']})"
        )

    Path("data/processed").mkdir(parents=True, exist_ok=True)
    with open(f"data/processed/{dataset}_{tag}_top{top_k}.json", "w") as f:
        json.dump(run, f)
    with open(f"results/{dataset}_{tag}_per_query.json", "w") as f:
        json.dump(per_query, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
