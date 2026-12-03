import collections, json, sys

path = sys.argv[1] if len(sys.argv) > 1 else "results/llm_scores_v2_train.jsonl"
rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
rows = [r for r in rows if r["gold"] is not None]
styles = {0: "question", 1: "keyword", 2: "claim"}


def summarize(rs):
    gold = collections.Counter(int(r["gold"]) for r in rs)
    neg = collections.Counter(int(v) for r in rs for v in r["negs"].values())
    n_neg = sum(neg.values()) or 1
    ge_gold = sum(1 for r in rs for v in r["negs"].values() if v >= r["gold"])
    any2 = sum(1 for r in rs if any(v >= 2 for v in r["negs"].values()))
    return {
        "queries": len(rs),
        "gold_score_counts": {k: gold.get(k, 0) for k in range(4)},
        "gold_judged_not_relevant_(0-1)": round((gold.get(0, 0) + gold.get(1, 0)) / max(len(rs), 1), 4),
        "neg_score_counts": {k: neg.get(k, 0) for k in range(4)},
        "neg_share_rated_2plus": round((neg.get(2, 0) + neg.get(3, 0)) / n_neg, 4),
        "neg_share_rated_3": round(neg.get(3, 0) / n_neg, 4),
        "neg_share_at_least_gold": round(ge_gold / n_neg, 4),
        "queries_with_a_2plus_negative": round(any2 / max(len(rs), 1), 4),
    }


report = {"all": summarize(rows)}
for k, name in styles.items():
    report[name] = summarize([r for r in rows if int(r["id"]) % 3 == k])
for name, s in report.items():
    print(name, json.dumps(s))
json.dump(report, open("results/llm_scores_v2_report.json", "w"), indent=1)
