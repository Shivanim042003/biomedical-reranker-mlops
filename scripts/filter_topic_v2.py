import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import requests

URL = "https://openrouter.ai/api/v1/chat/completions"
PROMPT = ("Is this the title of a biomedical or health-related research paper "
          "(medicine, public health, biology, clinical work, drugs, genetics, "
          "nutrition, mental health)? Answer with one word: yes or no.\n\nTitle: {t}")

def ask(model, key, title):
    for i in range(5):
        try:
            r = requests.post(URL, headers={"Authorization": "Bearer " + key}, timeout=60,
                json={"model": model, "temperature": 0, "max_tokens": 4, "reasoning": {"effort": "none"},
                      "messages": [{"role": "user", "content": PROMPT.format(t=title)}]})
            if r.status_code == 200:
                txt = r.json()["choices"][0]["message"]["content"].strip().lower()
                if txt.startswith("yes"): return True
                if txt.startswith("no"): return False
                return None
        except Exception:
            pass
        time.sleep(2 ** i)
    return None

def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen/qwen3.8-27b")
    ap.add_argument("--labels", default="data/processed/topic_labels_v2.jsonl")
    a = ap.parse_args()
    key = os.environ["OPENROUTER_API_KEY"]
    d = "data/processed/"
    train, val = read(d + "pairs_v2_train.jsonl"), read(d + "pairs_v2_val.jsonl")
    titles = {r["id"]: r["title"] for r in train + val}
    done = {}
    if os.path.exists(a.labels):
        for r in read(a.labels):
            done[r["id"]] = r["keep"]
    todo = [i for i in titles if i not in done]
    print("papers:", len(titles), "already labelled:", len(done), "to do:", len(todo))
    with open(a.labels, "a", encoding="utf-8") as out, ThreadPoolExecutor(8) as ex:
        for n, (i, k) in enumerate(zip(todo, ex.map(lambda i: ask(a.model, key, titles[i]), todo)), 1):
            if k is not None:
                done[i] = k
                out.write(json.dumps({"id": i, "keep": k}) + "\n"); out.flush()
            if n % 500 == 0: print(n, "/", len(todo))
    missing = [i for i in titles if i not in done]
    if len(missing) > 0.02 * len(titles):
        sys.exit("too many unlabelled (%d); rerun to retry" % len(missing))
    keep = lambda rows: [r for r in rows if done.get(r["id"], True)]
    tr, va = keep(train), keep(val)
    for name, rows in (("train", tr), ("val", va)):
        with open(d + "pairs_v2c_%s.jsonl" % name, "w", encoding="utf-8") as f:
            for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    dropped = [titles[i] for i, k in done.items() if not k]
    rep = {"model": a.model, "papers": len(titles), "dropped": len(dropped),
           "unlabelled_kept": len(missing), "train": len(tr), "val": len(va),
           "dropped_examples": dropped[:25]}
    json.dump(rep, open("results/pairs_v2c_report.json", "w"), indent=1)
    print({k: v for k, v in rep.items() if k != "dropped_examples"})
    print("\n".join("  drop: " + t[:90] for t in dropped[:15]))

if __name__ == "__main__":
    main()
