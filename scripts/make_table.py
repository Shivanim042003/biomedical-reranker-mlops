import json
import statistics
from pathlib import Path

from src.stats import paired_bootstrap

DATASETS = ["scifact", "nfcorpus", "trec-covid"]
SYSTEMS = [
    ("BM25", "bm25"),
    ("MiniLM (general)", "minilm_general"),
    ("MedCPT", "medcpt"),
    ("Solar-mini (LLM)", "solar_mini"),
]
METRICS = ["ndcg@10", "mrr@10", "hit@10"]
COMPARISONS = [
    ("MiniLM (general)", "BM25"),
    ("MedCPT", "BM25"),
    ("Solar-mini (LLM)", "BM25"),
    ("MedCPT", "MiniLM (general)"),
    ("Solar-mini (LLM)", "MiniLM (general)"),
    ("Solar-mini (LLM)", "MedCPT"),
]


def load(dataset, tag):
    path = Path(f"results/{dataset}_{tag}_per_query.json")
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def main():
    out = ["# Baseline results (re-ranking the BM25 top 50)", ""]
    for ds in DATASETS:
        data = {}
        for name, tag in SYSTEMS:
            d = load(ds, tag)
            if d is not None:
                data[name] = d
        if not data:
            continue
        n = len(next(iter(data.values()))["ndcg@10"])
        out += [f"## {ds} ({n} queries)", ""]
        out += ["| System | nDCG@10 | MRR@10 | Hit@10 |", "|---|---|---|---|"]
        for name, _ in SYSTEMS:
            if name in data:
                row = [f"{statistics.mean(data[name][m].values()):.4f}" for m in METRICS]
                out.append(f"| {name} | " + " | ".join(row) + " |")
        out += ["", "| Comparison | Metric | Gain | 95% CI | Significant |"]
        out.append("|---|---|---|---|---|")
        for a, b in COMPARISONS:
            if a in data and b in data:
                for m in ("ndcg@10", "mrr@10"):
                    r = paired_bootstrap(data[a][m], data[b][m])
                    sig = "Yes" if r["significant"] else "No"
                    out.append(
                        f"| {a} vs {b} | {m} | {r['mean_gain']:+.4f} | "
                        f"{r['ci_low']:+.4f} to {r['ci_high']:+.4f} | {sig} |"
                    )
        out.append("")
    text = "\n".join(out)
    print(text)
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    Path("results/tables/baselines.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
