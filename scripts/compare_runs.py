import json, sys
import numpy as np

def load(ds, tag, fs="bge_base"):
    return json.load(open("results/%s_%s_on_%s_per_query.json" % (ds, tag, fs)))["ndcg@10"]

def main():
    a, b = sys.argv[1], sys.argv[2]
    rng = np.random.default_rng(0)
    lines = ["# %s vs %s (nDCG@10, paired bootstrap, 1000 resamples)" % (a, b), "",
             "| Dataset | %s | %s | Diff (A-B) | 95%% CI | CI excludes 0 |" % (a, b), "|---|---|---|---|---|---|"]
    for ds in ["scifact", "nfcorpus", "trec-covid"]:
        da, db = load(ds, a), load(ds, b)
        qs = sorted(set(da) & set(db))
        x = np.array([da[q] for q in qs]); y = np.array([db[q] for q in qs])
        d = x - y
        boots = d[rng.integers(0, len(d), (1000, len(d)))].mean(1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        lines.append("| %s | %.4f | %.4f | %+.4f | %+.4f to %+.4f | %s |" % (
            ds, x.mean(), y.mean(), d.mean(), lo, hi, "yes" if lo > 0 or hi < 0 else "no"))
    out = "\n".join(lines)
    print(out)
    open("results/tables/compare_%s_vs_%s.md" % (a, b), "w", encoding="utf-8").write(out + "\n")

main()
