import argparse, json, os, random, sys
from src.llm_rerank import LLMScorer

D = "data/processed/"


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def text(d):
    return (d.get("title", "") + ". " + d.get("abstract", "")).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000, help="training queries to score")
    ap.add_argument("--k", type=int, default=5, help="negatives taken from each system")
    ap.add_argument("--model", default="qwen/qwen3.8-27b")
    ap.add_argument("--out", default="results/llm_scores_v2_train.jsonl")
    ap.add_argument("--chunk", type=int, default=250)
    a = ap.parse_args()

    corpus = {d["id"]: d for d in read(D + "pubmed_sample.jsonl")}
    hn = {r["id"]: r for r in read(D + "hardneg_v2_train.jsonl")}
    train = [r for r in read(D + "pairs_v2c_train.jsonl") if r["id"] in hn]
    random.Random(0).shuffle(train)
    train = train[: a.n]

    done = set()
    if os.path.exists(a.out):
        done = {r["id"] for r in read(a.out)}
    todo = [r for r in train if r["id"] not in done]
    print("queries:", len(train), "already scored:", len(done), "to do:", len(todo))

    cache = "results/llm_cache/%s.jsonl" % a.model.replace("/", "__")
    scorer = LLMScorer(a.model, cache, api_key=os.environ["OPENROUTER_API_KEY"],
                       max_tokens=4, reasoning_effort="none")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    with open(a.out, "a", encoding="utf-8") as out:
        for s in range(0, len(todo), a.chunk):
            batch = todo[s : s + a.chunk]
            pairs, owners = [], []
            for r in batch:
                h = hn[r["id"]]
                negs = list(dict.fromkeys(h["neg_bm25"][: a.k] + h["neg_dense"][: a.k]))
                negs = [i for i in negs if i != r["id"] and i in corpus]
                pairs.append((r["query"], text(r)))
                owners.append((r["id"], "gold"))
                for i in negs:
                    pairs.append((r["query"], text(corpus[i])))
                    owners.append((r["id"], i))
            scores = scorer.predict(pairs)
            if scorer.scored and scorer.parse_failures / scorer.scored > 0.05:
                sys.exit("Too many unreadable replies; stopping")
            grouped = {}
            for (qid, which), sc in zip(owners, scores):
                grouped.setdefault(qid, {"gold": None, "negs": {}})
                if which == "gold":
                    grouped[qid]["gold"] = sc
                else:
                    grouped[qid]["negs"][which] = sc
            for r in batch:
                g = grouped[r["id"]]
                out.write(json.dumps({"id": r["id"], "query": r["query"], "gold": g["gold"], "negs": g["negs"]}) + "\n")
            out.flush()
            print(s + len(batch), "/", len(todo), "new calls:", scorer.new_calls, flush=True)


if __name__ == "__main__":
    main()
