import argparse
import json
import statistics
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("model")
    p.add_argument("tag")
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--first_stage", default="bm25")
    a = p.parse_args()

    corpus, queries, qrels = load_beir(f"data/raw/{a.dataset}")
    fs_path = Path(f"results/runs/{a.dataset}_{a.first_stage}_top100.json")
    if not fs_path.exists() and a.first_stage == "bm25":
        fs_path = Path(f"data/processed/{a.dataset}_bm25_top100.json")
    with open(fs_path) as f:
        first_stage = json.load(f)

    model = CrossEncoder(a.model)
    start = time.time()
    run = rerank_run(model, corpus, queries, first_stage, top_k=a.top_k)
    print(f"Re-ranked {len(queries)} queries in {time.time() - start:.0f}s")

    per_query = {n: evaluate(run, qrels, fn, k) for n, (fn, k) in SPECS.items()}
    with open(f"results/{a.dataset}_{a.first_stage}_per_query.json") as f:
        base = json.load(f)

    print(f"{a.tag} on {a.dataset} (top {a.top_k} from {a.first_stage})")
    for name, scores in per_query.items():
        mean_new = statistics.mean(scores.values())
        mean_old = statistics.mean(base[name].values())
        print(f"  {name:<10}{mean_new:.4f}   ({a.first_stage} {mean_old:.4f})")
    for name in ("ndcg@10", "mrr@10"):
        r = paired_bootstrap(per_query[name], base[name])
        print(
            f"  gain over {a.first_stage}, {name}: {r['mean_gain']:+.4f} "
            f"(95% CI {r['ci_low']:+.4f} to {r['ci_high']:+.4f}, "
            f"significant: {r['significant']})"
        )

    out_tag = a.tag if a.first_stage == "bm25" else f"{a.tag}_on_{a.first_stage}"
    Path("results").mkdir(exist_ok=True)
    with open(f"results/{a.dataset}_{out_tag}_per_query.json", "w") as f:
        json.dump(per_query, f)


if __name__ == "__main__":
    main()
