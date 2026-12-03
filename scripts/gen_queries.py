import argparse
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

PROMPT = (
    "Below is the title and abstract of a biomedical paper.\n"
    "Write ONE realistic search query that a researcher or clinician might "
    "type to find this paper. {style} "
    "Write it as someone would search without knowing this paper: use general terms, avoid rare names and acronyms from the title, and do not copy phrases from the title or abstract. Reply with only the query.\n\n"
    "Title: {title}\n\nAbstract: {abstract}"
)


STYLES = [
    "Write it as a short natural-language question of at most 15 words.",
    "Write it as a keyword phrase of 3 to 8 words, with no question mark.", "Write it as a one-sentence scientific claim of at most 25 words that the findings of this paper would support, stated in general terms.",
]


def ask(model, prompt, key, retries=5):
    for attempt in range(retries):
        try:
            r = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "model": model,
                    "temperature": 0,
                    "max_tokens": 64, "reasoning": {"effort": "none"},
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=60,
            )
            d = r.json()
            return d["choices"][0]["message"]["content"].strip().strip('"')
        except Exception:
            time.sleep(2 * (attempt + 1))
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--model", default="qwen/qwen3.8-27b")
    p.add_argument("--out", default="data/processed/synth_queries_pilot.jsonl")
    a = p.parse_args()
    key = os.environ["OPENROUTER_API_KEY"]

    with open("data/processed/pubmed_sample.jsonl", encoding="utf-8") as f:
        docs = [json.loads(line) for line in f]
    random.Random(0).shuffle(docs)
    docs = docs[: a.n]

    out = Path(a.out)
    done = set()
    if out.exists():
        with open(out, encoding="utf-8") as f:
            done = {json.loads(line)["id"] for line in f}
    todo = [d for d in docs if d["id"] not in done]

    def work(d):
        prompt = PROMPT.format(
            title=d["title"],
            abstract=d["abstract"][:2000],
            style=STYLES[int(d["id"]) % 3],
        )
        return d, ask(a.model, prompt, key)

    with ThreadPoolExecutor(8) as pool, open(out, "a", encoding="utf-8") as f:
        for d, q in pool.map(work, todo):
            if q:
                f.write(json.dumps({"id": d["id"], "query": q}) + "\n")
                f.flush()
                print(f"{d['id']} | {q}\n    <- {d['title'][:90]}")


if __name__ == "__main__":
    main()

