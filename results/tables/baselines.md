# Baseline results (re-ranking the BM25 top 50)

## scifact (300 queries)

| System | nDCG@10 | MRR@10 | Hit@10 |
|---|---|---|---|
| BM25 | 0.6519 | 0.6186 | 0.7967 |
| MiniLM (general) | 0.6818 | 0.6529 | 0.8167 |
| MedCPT | 0.7604 | 0.7373 | 0.8667 |

| Comparison | Metric | Gain | 95% CI | Significant |
|---|---|---|---|---|
| MiniLM (general) vs BM25 | ndcg@10 | +0.0299 | +0.0018 to +0.0578 | Yes |
| MiniLM (general) vs BM25 | mrr@10 | +0.0343 | +0.0014 to +0.0665 | Yes |
| MedCPT vs BM25 | ndcg@10 | +0.1085 | +0.0807 to +0.1373 | Yes |
| MedCPT vs BM25 | mrr@10 | +0.1187 | +0.0847 to +0.1521 | Yes |
| MedCPT vs MiniLM (general) | ndcg@10 | +0.0786 | +0.0548 to +0.1038 | Yes |
| MedCPT vs MiniLM (general) | mrr@10 | +0.0843 | +0.0554 to +0.1143 | Yes |

## nfcorpus (323 queries)

| System | nDCG@10 | MRR@10 | Hit@10 |
|---|---|---|---|
| BM25 | 0.3067 | 0.5097 | 0.6997 |
| MiniLM (general) | 0.3416 | 0.5667 | 0.7028 |
| MedCPT | 0.3380 | 0.5556 | 0.6935 |

| Comparison | Metric | Gain | 95% CI | Significant |
|---|---|---|---|---|
| MiniLM (general) vs BM25 | ndcg@10 | +0.0349 | +0.0218 to +0.0470 | Yes |
| MiniLM (general) vs BM25 | mrr@10 | +0.0569 | +0.0279 to +0.0874 | Yes |
| MedCPT vs BM25 | ndcg@10 | +0.0314 | +0.0172 to +0.0436 | Yes |
| MedCPT vs BM25 | mrr@10 | +0.0458 | +0.0154 to +0.0744 | Yes |
| MedCPT vs MiniLM (general) | ndcg@10 | -0.0036 | -0.0154 to +0.0079 | No |
| MedCPT vs MiniLM (general) | mrr@10 | -0.0111 | -0.0402 to +0.0163 | No |

## trec-covid (50 queries)

| System | nDCG@10 | MRR@10 | Hit@10 |
|---|---|---|---|
| BM25 | 0.5778 | 0.7580 | 0.9800 |
| MiniLM (general) | 0.6844 | 0.8873 | 1.0000 |
| MedCPT | 0.6985 | 0.9300 | 1.0000 |

| Comparison | Metric | Gain | 95% CI | Significant |
|---|---|---|---|---|
| MiniLM (general) vs BM25 | ndcg@10 | +0.1067 | +0.0672 to +0.1479 | Yes |
| MiniLM (general) vs BM25 | mrr@10 | +0.1293 | +0.0513 to +0.2094 | Yes |
| MedCPT vs BM25 | ndcg@10 | +0.1207 | +0.0765 to +0.1628 | Yes |
| MedCPT vs BM25 | mrr@10 | +0.1720 | +0.0843 to +0.2587 | Yes |
| MedCPT vs MiniLM (general) | ndcg@10 | +0.0140 | -0.0340 to +0.0556 | No |
| MedCPT vs MiniLM (general) | mrr@10 | +0.0427 | -0.0323 to +0.1227 | No |
