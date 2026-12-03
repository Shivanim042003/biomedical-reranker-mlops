import argparse, json, os, statistics, time
from pathlib import Path
from src.data import load_beir
from src.metrics import evaluate, hit_at_k, ndcg_at_k, reciprocal_rank
from src.rerank import rerank_run
from src.stats import paired_bootstrap
from src.llm_rerank import LLMScorer

SPECS = {"ndcg@10": (ndcg_at_k, 10), "mrr@10": (reciprocal_rank, 10), "hit@10": (hit_at_k, 10)}

p = argparse.ArgumentParser()
p.add_argument("dataset"); p.add_argument("model"); p.add_argument("tag")
p.add_argument("--first_stage", default="bge_base")
p.add_argument("--top_k", type=int, default=50)
p.add_argument("--max_tokens", type=int, default=16); p.add_argument("--reasoning_effort", default=None)
p.add_argument("--price_in", type=float, default=0.01)
p.add_argument("--price_out", type=float, default=0.04)
a = p.parse_args()

corpus, queries, qrels = load_beir(f"data/raw/{a.dataset}")
with open(f"results/runs/{a.dataset}_{a.first_stage}_top100.json") as f:
    first_stage = json.load(f)
cache = f"results/llm_cache/{a.model.replace('/', '__')}.jsonl"
scorer = LLMScorer(a.model, cache, api_key=os.environ["OPENROUTER_API_KEY"], max_tokens=a.max_tokens, reasoning_effort=a.reasoning_effort)
start = time.time()
run = rerank_run(scorer, corpus, queries, first_stage, top_k=a.top_k)
print(f"Scored {len(queries)} queries (top {a.top_k}) in {time.time()-start:.0f}s")
cost = (scorer.prompt_tokens * a.price_in + scorer.completion_tokens * a.price_out) / 1e6
print(f"New API calls: {scorer.new_calls}, estimated cost: ${cost:.3f}, unreadable: {scorer.parse_failures} of {scorer.scored}")
if scorer.scored and scorer.parse_failures / scorer.scored > 0.05:
    raise SystemExit("Too many unreadable replies; not saving")

per_query = {n: evaluate(run, qrels, fn, k) for n, (fn, k) in SPECS.items()}
with open(f"results/{a.dataset}_{a.first_stage}_per_query.json") as f:
    base = json.load(f)
print(f"{a.tag} on {a.dataset} (top {a.top_k} from {a.first_stage})")
for name, s in per_query.items():
    print(f"  {name:<10}{statistics.mean(s.values()):.4f}   ({a.first_stage} {statistics.mean(base[name].values()):.4f})")
for name in ("ndcg@10", "mrr@10"):
    r = paired_bootstrap(per_query[name], base[name])
    print(f"  gain over {a.first_stage}, {name}: {r['mean_gain']:+.4f} (95% CI {r['ci_low']:+.4f} to {r['ci_high']:+.4f}, significant: {r['significant']})")
with open(f"results/{a.dataset}_{a.tag}_on_{a.first_stage}_per_query.json", "w") as f:
    json.dump(per_query, f)

