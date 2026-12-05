import argparse, json, os, sys
from src.llm_rerank import LLMScorer

D = "data/processed/"


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def text(d):
    return ((d.get("title") or "") + ". " + (d.get("abstract") or "")).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", default=D + "cands_v2_train.jsonl")
    ap.add_argument("--model", default="qwen/qwen3.8-27b")
    ap.add_argument("--out", default="results/llm_scores_cands_v2_train.jsonl")
    ap.add_argument("--chunk", type=int, default=250)
    ap.add_argument("--max_calls", type=int, default=35000, help="stop if new API calls exceed this")
    a = ap.parse_args()

    corpus = {str(d["id"]): d for d in read(D + "pubmed_sample.jsonl")}
    rows = read(a.cands)
    done = set()
    if os.path.exists(a.out):
        done = {str(r["id"]) for r in read(a.out)}
    todo = [r for r in rows if str(r["id"]) not in done]
    print("queries:", len(rows), "already scored:", len(done), "to do:", len(todo), flush=True)

    cache = "results/llm_cache/%s.jsonl" % a.model.replace("/", "__")
    scorer = LLMScorer(a.model, cache, api_key=os.environ["OPENROUTER_API_KEY"],
                       max_tokens=4, reasoning_effort="none")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    with open(a.out, "a", encoding="utf-8") as out:
        for s in range(0, len(todo), a.chunk):
            batch = todo[s : s + a.chunk]
            pairs, owners = [], []
            for r in batch:
                qid = str(r["id"])
                pairs.append((r["query"], text(corpus[qid])))
                owners.append((qid, "gold"))
                for i in r["cands"]:
                    if i in corpus and i != qid:
                        pairs.append((r["query"], text(corpus[i])))
                        owners.append((qid, i))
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
                g = grouped[str(r["id"])]
                out.write(json.dumps({"id": r["id"], "query": r["query"], "gold": g["gold"], "negs": g["negs"]}) + "\n")
            out.flush()
            print(s + len(batch), "/", len(todo), "new calls:", scorer.new_calls, flush=True)
            if scorer.new_calls > a.max_calls:
                sys.exit("call cap reached; rerun to continue")


if __name__ == "__main__":
    main()
