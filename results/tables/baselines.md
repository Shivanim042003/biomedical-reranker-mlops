# Baseline results (re-ranking the BM25 top 50)

## scifact (300 queries)

| System | nDCG@10 | MRR@10 | Hit@10 |
|---|---|---|---|
| BM25 | 0.6519 | 0.6186 | 0.7967 |
| MiniLM (general) | 0.6818 | 0.6529 | 0.8167 |
| MedCPT | 0.7604 | 0.7373 | 0.8667 |
| Solar-mini (LLM) | 0.7149 | 0.6918 | 0.8133 |

| Comparison | Metric | Gain | 95% CI | Significant |
|---|---|---|---|---|
| MiniLM (general) vs BM25 | ndcg@10 | +0.0299 | +0.0018 to +0.0578 | Yes |
| MiniLM (general) vs BM25 | mrr@10 | +0.0343 | +0.0014 to +0.0665 | Yes |
| MedCPT vs BM25 | ndcg@10 | +0.1085 | +0.0807 to +0.1373 | Yes |
| MedCPT vs BM25 | mrr@10 | +0.1187 | +0.0847 to +0.1521 | Yes |
| Solar-mini (LLM) vs BM25 | ndcg@10 | +0.0630 | +0.0387 to +0.0889 | Yes |
| Solar-mini (LLM) vs BM25 | mrr@10 | +0.0732 | +0.0435 to +0.1025 | Yes |
| MedCPT vs MiniLM (general) | ndcg@10 | +0.0786 | +0.0548 to +0.1038 | Yes |
| MedCPT vs MiniLM (general) | mrr@10 | +0.0843 | +0.0554 to +0.1143 | Yes |
| Solar-mini (LLM) vs MiniLM (general) | ndcg@10 | +0.0331 | +0.0043 to +0.0614 | Yes |
| Solar-mini (LLM) vs MiniLM (general) | mrr@10 | +0.0389 | +0.0072 to +0.0711 | Yes |
| Solar-mini (LLM) vs MedCPT | ndcg@10 | -0.0455 | -0.0708 to -0.0217 | Yes |
| Solar-mini (LLM) vs MedCPT | mrr@10 | -0.0454 | -0.0760 to -0.0159 | Yes |

## nfcorpus (323 queries)

| System | nDCG@10 | MRR@10 | Hit@10 |
|---|---|---|---|
| BM25 | 0.3067 | 0.5097 | 0.6997 |
| MiniLM (general) | 0.3416 | 0.5667 | 0.7028 |
| MedCPT | 0.3380 | 0.5556 | 0.6935 |
| Solar-mini (LLM) | 0.3438 | 0.5546 | 0.7028 |

| Comparison | Metric | Gain | 95% CI | Significant |
|---|---|---|---|---|
| MiniLM (general) vs BM25 | ndcg@10 | +0.0349 | +0.0218 to +0.0470 | Yes |
| MiniLM (general) vs BM25 | mrr@10 | +0.0569 | +0.0279 to +0.0874 | Yes |
| MedCPT vs BM25 | ndcg@10 | +0.0314 | +0.0172 to +0.0436 | Yes |
| MedCPT vs BM25 | mrr@10 | +0.0458 | +0.0154 to +0.0744 | Yes |
| Solar-mini (LLM) vs BM25 | ndcg@10 | +0.0372 | +0.0260 to +0.0489 | Yes |
| Solar-mini (LLM) vs BM25 | mrr@10 | +0.0449 | +0.0232 to +0.0665 | Yes |
| MedCPT vs MiniLM (general) | ndcg@10 | -0.0036 | -0.0154 to +0.0079 | No |
| MedCPT vs MiniLM (general) | mrr@10 | -0.0111 | -0.0402 to +0.0163 | No |
| Solar-mini (LLM) vs MiniLM (general) | ndcg@10 | +0.0022 | -0.0096 to +0.0149 | No |
| Solar-mini (LLM) vs MiniLM (general) | mrr@10 | -0.0121 | -0.0394 to +0.0175 | No |
| Solar-mini (LLM) vs MedCPT | ndcg@10 | +0.0058 | -0.0059 to +0.0181 | No |
| Solar-mini (LLM) vs MedCPT | mrr@10 | -0.0009 | -0.0285 to +0.0306 | No |

## trec-covid (50 queries)

| System | nDCG@10 | MRR@10 | Hit@10 |
|---|---|---|---|
| BM25 | 0.5778 | 0.7580 | 0.9800 |
| MiniLM (general) | 0.6844 | 0.8873 | 1.0000 |
| MedCPT | 0.6985 | 0.9300 | 1.0000 |
| Solar-mini (LLM) | 0.7551 | 0.9500 | 1.0000 |

| Comparison | Metric | Gain | 95% CI | Significant |
|---|---|---|---|---|
| MiniLM (general) vs BM25 | ndcg@10 | +0.1067 | +0.0672 to +0.1479 | Yes |
| MiniLM (general) vs BM25 | mrr@10 | +0.1293 | +0.0513 to +0.2094 | Yes |
| MedCPT vs BM25 | ndcg@10 | +0.1207 | +0.0765 to +0.1628 | Yes |
| MedCPT vs BM25 | mrr@10 | +0.1720 | +0.0843 to +0.2587 | Yes |
| Solar-mini (LLM) vs BM25 | ndcg@10 | +0.1773 | +0.1312 to +0.2236 | Yes |
| Solar-mini (LLM) vs BM25 | mrr@10 | +0.1920 | +0.1160 to +0.2730 | Yes |
| MedCPT vs MiniLM (general) | ndcg@10 | +0.0140 | -0.0340 to +0.0556 | No |
| MedCPT vs MiniLM (general) | mrr@10 | +0.0427 | -0.0323 to +0.1227 | No |
| Solar-mini (LLM) vs MiniLM (general) | ndcg@10 | +0.0706 | +0.0383 to +0.1048 | Yes |
| Solar-mini (LLM) vs MiniLM (general) | mrr@10 | +0.0627 | +0.0160 to +0.1160 | Yes |
| Solar-mini (LLM) vs MedCPT | ndcg@10 | +0.0566 | +0.0096 to +0.1113 | Yes |
| Solar-mini (LLM) vs MedCPT | mrr@10 | +0.0200 | -0.0417 to +0.0900 | No |
