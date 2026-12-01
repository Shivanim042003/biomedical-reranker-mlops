import argparse
import json
import os
import statistics
import time
from pathlib import Path

from src.data import load_beir
from src.llm_rerank import LLMScorer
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
    p.add_argument("--top_k", type=int, default=20)
    p.add_argument("--n_queries", type=int, default=None)
    p.add_argument("--max_tokens", type=int, default=16)
    p.add_argument("--price_in", type=float, default=0.01, help="$ per million input tokens")
    p.add_argument("--price_out", type=float, default=0.04, help="$ per million output tokens")
    a = p.parse_args()

    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("Set OPENROUTER_API_KEY first")

    corpus, queries, qrels = load_beir(f"data/raw/{a.dataset}")
    if a.n_queries:
        queries = dict(list(queries.items())[: a.n_queries])
    qrels = {q: qrels[q] for q in queries}
    with open(f"data/processed/{a.dataset}_bm25_top100.json") as f:
        first_stage = json.load(f)

    cache = f"results/llm_cache/{a.model.replace('/', '__')}.jsonl"
    scorer = LLMScorer(a.model, cache, api_key=key, max_tokens=a.max_tokens)
    start = time.time()
    run = rerank_run(scorer, corpus, queries, first_stage, top_k=a.top_k)
    print(f"Scored {len(queries)} queries (top {a.top_k}) in {time.time() - start:.0f}s")

    cost = (scorer.prompt_tokens * a.price_in + scorer.completion_tokens * a.price_out) / 1e6
    print(
        f"New API calls: {scorer.new_calls}, input tokens: {scorer.prompt_tokens}, "
        f"output tokens: {scorer.completion_tokens}, estimated cost: ${cost:.3f}, "
        f"unreadable replies: {scorer.parse_failures} of {scorer.scored}"
    )
    if scorer.parse_failures > 0.05 * scorer.scored:
        raise SystemExit("ABORT: too many unreadable replies. Results not saved.")

    per_query = {n: evaluate(run, qrels, fn, k) for n, (fn, k) in SPECS.items()}
    with open(f"results/{a.dataset}_bm25_per_query.json") as f:
        bm25_all = json.load(f)
    bm25 = {n: {q: bm25_all[n][q] for q in queries} for n in per_query}

    print(f"{a.model} on {a.dataset}")
    for name, scores in per_query.items():
        new = statistics.mean(scores.values())
        old = statistics.mean(bm25[name].values())
        print(f"  {name:<10}{new:.4f}   (BM25 {old:.4f})")
    if len(queries) > 1:
        for name in ("ndcg@10", "mrr@10"):
            r = paired_bootstrap(per_query[name], bm25[name])
            print(
                f"  gain over BM25, {name}: {r['mean_gain']:+.4f} "
                f"(95% CI {r['ci_low']:+.4f} to {r['ci_high']:+.4f}, "
                f"significant: {r['significant']})"
            )

    tag = a.tag + ("_pilot" if a.n_queries else "")
    Path("results").mkdir(exist_ok=True)
    with open(f"results/{a.dataset}_{tag}_per_query.json", "w") as f:
        json.dump(per_query, f)


if __name__ == "__main__":
    main()
