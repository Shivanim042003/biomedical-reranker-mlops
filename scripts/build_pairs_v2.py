import argparse
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

STOP = set(
    "a an the of in on for to and or with by from at as is are be how what does "
    "do can which who why when that this these those it its into than then".split()
)


def tokens(text):
    return [w for w in re.findall(r"\w+", text.lower()) if w not in STOP]


def title_overlap(query, title):
    q = set(tokens(query))
    if not q:
        return 0.0
    return len(q & set(tokens(title))) / len(q)


def is_val(doc_id):
    return int(hashlib.md5(doc_id.encode()).hexdigest(), 16) % 20 == 0


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--max_overlap", type=float, default=1.01)
    a = p.parse_args()

    docs = {d["id"]: d for d in read_jsonl("data/processed/pubmed_sample.jsonl")}
    rows = read_jsonl("data/processed/synth_queries_v2.jsonl")
    print("queries:", len(rows))

    seen, kept, dup, too_close = set(), [], 0, 0
    overlaps = []
    for r in rows:
        d = docs[r["id"]]
        ov = title_overlap(r["query"], d["title"])
        overlaps.append((ov, r))
        key = r["query"].strip().lower()
        if key in seen:
            dup += 1
            continue
        seen.add(key)
        if ov > a.max_overlap:
            too_close += 1
            continue
        kept.append({**r, "overlap": round(ov, 3)})

    n_q = sum(1 for r in rows if int(r["id"]) % 3 == 0)
    n_k = sum(1 for r in rows if int(r["id"]) % 3 == 1)
    print(f"questions: {n_q}   keyword phrases: {n_k}   claims: {len(rows) - n_q - n_k}")
    words = [len(r["query"].split()) for r in rows]
    print(f"words per query: mean {statistics.mean(words):.1f}, max {max(words)}")
    ovs = [o for o, _ in overlaps]
    cuts = statistics.quantiles(ovs, n=10)
    print("title overlap deciles:", [round(c, 2) for c in cuts])
    for t in (0.7, 0.8, 0.9, 1.0):
        print(f"  overlap >= {t}: {sum(1 for o in ovs if o >= t)}")
    print("duplicate queries dropped:", dup)
    print("dropped for title overlap:", too_close)
    print("\nhighest title overlap examples:")
    for ov, r in sorted(overlaps, key=lambda x: -x[0])[:6]:
        print(f"  {ov:.2f} | {r['query']}\n       <- {docs[r['id']]['title'][:100]}")

    train = [r for r in kept if not is_val(r["id"])]
    val = [r for r in kept if is_val(r["id"])]
    for name, part in (("train", train), ("val", val)):
        with open(f"data/processed/pairs_v2_{name}.jsonl", "w", encoding="utf-8") as f:
            for r in part:
                d = docs[r["id"]]
                out = {"id": r["id"], "query": r["query"], "title": d["title"],
                       "abstract": d["abstract"], "mesh": d["mesh"]}
                f.write(json.dumps(out) + "\n")
    print(f"\ntrain pairs: {len(train)}   val pairs: {len(val)}")
    report = {"queries": len(rows), "duplicates": dup, "too_close": too_close,
              "max_overlap": a.max_overlap, "train": len(train), "val": len(val),
              "overlap_deciles": [round(c, 3) for c in cuts]}
    Path("results").mkdir(exist_ok=True)
    with open("results/pairs_v2_report.json", "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()

