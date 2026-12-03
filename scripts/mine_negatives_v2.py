import argparse, json, time
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sentence_transformers import SentenceTransformer

QP = "Represent this sentence for searching relevant passages: "

def read(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

def topk(S, k):
    idx = np.argpartition(-S, k, axis=1)[:, :k]
    sc = np.take_along_axis(S, idx, 1)
    o = np.argsort(-sc, axis=1)
    return np.take_along_axis(idx, o, 1)

def bm25_rank(texts, queries, k, k1=1.2, b=0.75, batch=500):
    cv = CountVectorizer(stop_words="english")
    X = cv.fit_transform(texts).astype(np.float32)
    N = X.shape[0]
    df = np.asarray((X > 0).sum(0)).ravel()
    idf = np.log(1 + (N - df + 0.5) / (df + 0.5)).astype(np.float32)
    dl = np.asarray(X.sum(1)).ravel()
    X = X.tocoo()
    data = X.data * (k1 + 1) / (X.data + k1 * (1 - b + b * dl[X.row] / dl.mean())) * idf[X.col]
    W = sparse.csr_matrix((data, (X.row, X.col)), shape=X.shape).T.tocsr()
    Q = cv.transform(queries).tocsr()
    Q.data[:] = 1
    out = []
    for s in range(0, Q.shape[0], batch):
        out.append(topk((Q[s:s + batch] @ W).toarray(), k))
    return np.vstack(out)

def dense_rank(qe, de, k, batch=500):
    return np.vstack([topk(qe[s:s + batch] @ de.T, k) for s in range(0, len(qe), batch)])

def dense_rank(qe, de, k, batch=500):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    D = torch.from_numpy(np.asarray(de, dtype=np.float32)).to(dev)
    out = []
    for s in range(0, len(qe), batch):
        q = torch.from_numpy(np.asarray(qe[s:s + batch], dtype=np.float32)).to(dev)
        out.append((q @ D.T).topk(k, dim=1).indices.cpu().numpy())
    return np.vstack(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/processed/")
    ap.add_argument("--skip", type=int, default=3)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--margin", type=float, default=0.95)
    ap.add_argument("--depth", type=int, default=100)
    a = ap.parse_args()
    corpus = read(a.dir + "pubmed_sample.jsonl")
    ids = [str(r["id"]) for r in corpus]
    pos = {i: n for n, i in enumerate(ids)}
    texts = [(r["title"] or "") + ". " + (r["abstract"] or "") for r in corpus]
    splits = {s: read(a.dir + "pairs_v2c_%s.jsonl" % s) for s in ("train", "val")}
    val_docs = {str(r["id"]) for r in splits["val"]}
    print("corpus:", len(ids), "train:", len(splits["train"]), "val:", len(splits["val"]))

    m = SentenceTransformer("BAAI/bge-base-en-v1.5", device="cuda")
    m.half(); m.max_seq_length = 256
    t = time.time()
    de = m.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=True)
    print("docs encoded in %ds" % (time.time() - t))
    report = {"skip": a.skip, "n": a.n, "margin": a.margin, "depth": a.depth}

    for name, rows in splits.items():
        qs = [r["query"] for r in rows]
        gold = np.array([pos[str(r["id"])] for r in rows])
        qe = m.encode([QP + q for q in qs], batch_size=256, normalize_embeddings=True)
        runs = {"bm25": bm25_rank(texts, qs, a.depth), "dense": dense_rank(qe, de, a.depth)}
        forbid = {pos[i] for i in val_docs} if name == "train" else set()
        rep = {}
        for sysname, run in runs.items():
            hit = lambda k: float(np.mean([(gold[i] in run[i][:k]) for i in range(len(rows))]))
            rep[sysname + "_gold_in_top1"], rep[sysname + "_top10"], rep[sysname + "_top100"] = hit(1), hit(10), hit(100)
        short = {"bm25": 0, "dense": 0}
        filt = {"bm25": 0, "dense": 0}
        with open(a.dir + "hardneg_v2_%s.jsonl" % name, "w", encoding="utf-8") as f:
            for i, r in enumerate(rows):
                g = gold[i]
                gs = float(qe[i] @ de[g])
                rec = {"id": str(r["id"]), "query": r["query"]}
                for sysname, run in runs.items():
                    cand = [c for c in run[i] if c != g and c not in forbid][a.skip:]
                    keep = []
                    for c in cand:
                        if float(qe[i] @ de[c]) <= a.margin * gs:
                            keep.append(ids[c])
                        else:
                            filt[sysname] += 1
                        if len(keep) == a.n: break
                    if len(keep) < a.n: short[sysname] += 1
                    rec["neg_" + sysname] = keep
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        rep["queries"] = len(rows)
        rep["filtered_as_possible_false_negative"] = filt
        rep["queries_with_fewer_than_n_negatives"] = short
        report[name] = rep
        print(name, json.dumps(rep, indent=1))
    json.dump(report, open("results/hardneg_v2_report.json", "w"), indent=1)

if __name__ == "__main__":
    main()
