import argparse, json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from src.data import load_beir
from src.rerank import doc_text

EVAL_SETS = ["scifact", "nfcorpus", "trec-covid"]
LEVELS = (0.5, 0.7, 0.8, 0.9)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flag", type=float, default=0.8)
    ap.add_argument("--batch", type=int, default=1000)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open("data/processed/pubmed_sample.jsonl", encoding="utf-8") if l.strip()]
    pid = [str(r["id"]) for r in rows]
    ptext = [(r["title"] or "") + ". " + (r["abstract"] or "") for r in rows]
    ptitle = {str(r["id"]): r["title"] for r in rows}
    report, flagged = {}, set()
    for ds in EVAL_SETS:
        corpus, _, _ = load_beir("data/raw/" + ds)
        eids = list(corpus.keys())
        etext = [doc_text(corpus[i]) for i in eids]
        vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2,
                              max_df=0.05, dtype=np.float32)
        E = vec.fit_transform(etext).T.tocsr()
        best = np.zeros(len(rows), dtype=np.float32)
        arg = np.zeros(len(rows), dtype=np.int64)
        for s in range(0, len(rows), a.batch):
            P = vec.transform(ptext[s:s + a.batch])
            S = (P @ E).tocsr()
            best[s:s + a.batch] = S.max(axis=1).toarray().ravel()
            arg[s:s + a.batch] = np.asarray(S.argmax(axis=1)).ravel()
            if (s // a.batch) % 10 == 0:
                print(ds, s, "/", len(rows), flush=True)
        counts = {str(t): int((best >= t).sum()) for t in LEVELS}
        top = np.argsort(-best)[:15]
        ex = [{"pubmed_id": pid[i], "eval_id": eids[arg[i]], "score": round(float(best[i]), 3),
               "pubmed_title": (ptitle[pid[i]] or "")[:100],
               "eval_title": (corpus[eids[arg[i]]].get("title") or "")[:100]} for i in top]
        flagged |= {pid[i] for i in range(len(rows)) if best[i] >= a.flag}
        report[ds] = {"eval_docs": len(eids), "pubmed_docs_at_or_above": counts, "top_examples": ex}
        print(ds, counts)
        for e in ex[:5]:
            print("  %.2f | %s || %s" % (e["score"], e["pubmed_title"][:60], e["eval_title"][:60]))
    report["flag_threshold"] = a.flag
    report["flagged_pubmed_docs"] = len(flagged)
    json.dump(report, open("results/near_dup_v1.json", "w"), indent=1)
    json.dump(sorted(flagged), open("data/processed/near_dup_ids_v1.json", "w"))
    print("flagged (>= %.2f in any eval set): %d" % (a.flag, len(flagged)))

main()
