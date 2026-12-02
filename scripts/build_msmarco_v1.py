import json
from datasets import load_dataset
from src.data import load_beir
from src.leakage import eval_fingerprints, find_overlap
from src.rerank import doc_text

N = 50000
ds = load_dataset("sentence-transformers/msmarco-bm25", "triplet", split="train", streaming=True)
ds = ds.shuffle(seed=42, buffer_size=20000)
seen_q, rows = set(), []
for r in ds:
    q = r["query"].strip()
    if q in seen_q: continue
    seen_q.add(q)
    rows.append({"id": "ms%d" % len(rows), "query": q, "positive": r["positive"], "negative": r["negative"]})
    if len(rows) == N: break
print("sampled:", len(rows))

corpora = {}
for name in ["scifact", "nfcorpus", "trec-covid"]:
    corpus, _, _ = load_beir("data/raw/" + name)
    corpora[name] = {i: doc_text(d) for i, d in corpus.items()}
hits = find_overlap({r["id"]: r["positive"] for r in rows}, eval_fingerprints(corpora))
bad = {h[0] for h in hits}
rows = [r for r in rows if r["id"] not in bad]
print("exact overlap with eval docs:", len(bad), " kept:", len(rows))

with open("data/processed/msmarco_v1.jsonl", "w", encoding="utf-8") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
json.dump({"source": "sentence-transformers/msmarco-bm25 triplet", "seed": 42, "sampled": N,
           "overlap_dropped": len(bad), "kept": len(rows)}, open("results/msmarco_v1_report.json", "w"), indent=1)
