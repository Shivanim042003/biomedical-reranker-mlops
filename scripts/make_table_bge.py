import glob
import json
import os
import statistics

from src.stats import paired_bootstrap

DATASETS = ["scifact", "nfcorpus", "trec-covid"]
SUFFIX = "_on_bge_base_per_query.json"


def load(path):
    with open(path) as f:
        return json.load(f)


def main():
    lines = ["# Re-rankers over the bge-base first stage (top 50)", ""]
    for ds in DATASETS:
        base = load(f"results/{ds}_bge_base_per_query.json")
        mean_base = statistics.mean(base["ndcg@10"].values())
        lines += [
            f"## {ds}",
            "",
            "| System | nDCG@10 | Gain vs bge-base | 95% CI | Significant |",
            "|---|---|---|---|---|",
            f"| bge-base alone | {mean_base:.4f} | - | - | - |",
        ]
        rows = []
        for path in sorted(glob.glob(f"results/{ds}_*{SUFFIX}")):
            tag = os.path.basename(path)[len(ds) + 1 : -len(SUFFIX)]
            sc = load(path)
            r = paired_bootstrap(sc["ndcg@10"], base["ndcg@10"])
            rows.append((statistics.mean(sc["ndcg@10"].values()), tag, r))
        for mean, tag, r in sorted(rows, key=lambda x: -x[0]):
            sig = "yes" if r["significant"] else "no"
            lines.append(
                f"| {tag} | {mean:.4f} | {r['mean_gain']:+.4f} | "
                f"{r['ci_low']:+.4f} to {r['ci_high']:+.4f} | {sig} |"
            )
        lines.append("")
    os.makedirs("results/tables", exist_ok=True)
    text = "\n".join(lines)
    with open("results/tables/bge_candidates.md", "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
