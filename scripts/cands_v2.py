import argparse, json, random
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from scripts.build_pairs_v2 import is_val

D = "data/processed/"
PREFIX = "Represent this sentence for searching relevant passages: "


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--out", default=D + "cands_v2_train.jsonl")
    a = ap.parse_args()

    corpus = read(D + "pubmed_sample.jsonl")
    ids = [str(d["id"]) for d in corpus]
    texts = [(d.get("title") or "") + ". " + (d.get("abstract") or "") for d in corpus]
    train = read(D + "pairs_v2c_train.jsonl")
    random.Random(0).shuffle(train)
    train = train[: a.n]

    m = SentenceTransformer("BAAI/bge-base-en-v1.5", device="cuda")
    m.half()
    m.max_seq_length = 256
    de = m.encode(texts, batch_size=128, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True)
    qe = m.encode([PREFIX + r["query"] for r in train], batch_size=128, normalize_embeddings=True,
                  convert_to_numpy=True, show_progress_bar=True)

    dev = "cuda"
    DT = torch.from_numpy(de.astype(np.float32)).to(dev)
    bad = torch.from_numpy(np.array([is_val(i) for i in ids])).to(dev)
    with open(a.out, "w", encoding="utf-8") as f:
        for s in range(0, len(train), 500):
            q = torch.from_numpy(qe[s : s + 500].astype(np.float32)).to(dev)
            sc = q @ DT.T
            sc[:, bad] = -1e9
            top = sc.topk(a.k + 1, dim=1).indices.cpu().numpy()
            for r, row in zip(train[s : s + 500], top):
                cands = [ids[j] for j in row if ids[j] != str(r["id"])][: a.k]
                f.write(json.dumps({"id": r["id"], "query": r["query"], "cands": cands}) + "\n")
    print("wrote", len(train), "queries with", a.k, "candidates each")


if __name__ == "__main__":
    main()
