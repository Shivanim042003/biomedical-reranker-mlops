# Re-rankers over the bge-base first stage (top 50)

## scifact

| System | nDCG@10 | Gain vs bge-base | 95% CI | Significant |
|---|---|---|---|---|
| bge-base alone | 0.7417 | - | - | - |
| medcpt | 0.7910 | +0.0493 | +0.0241 to +0.0762 | yes |
| solar_mini | 0.7778 | +0.0360 | +0.0137 to +0.0567 | yes |
| bge_reranker_large | 0.7486 | +0.0068 | -0.0196 to +0.0352 | no |
| bge_reranker_base | 0.7222 | -0.0196 | -0.0445 to +0.0083 | no |
| minilm_general | 0.7013 | -0.0405 | -0.0689 to -0.0132 | yes |
| minilm_l12 | 0.6995 | -0.0422 | -0.0716 to -0.0117 | yes |
| minilm_l4 | 0.6968 | -0.0449 | -0.0745 to -0.0150 | yes |
| tinybert_l2 | 0.6905 | -0.0513 | -0.0815 to -0.0189 | yes |
| electra_base | 0.6844 | -0.0574 | -0.0884 to -0.0271 | yes |

## nfcorpus

| System | nDCG@10 | Gain vs bge-base | 95% CI | Significant |
|---|---|---|---|---|
| bge-base alone | 0.3746 | - | - | - |
| solar_mini | 0.4104 | +0.0358 | +0.0246 to +0.0478 | yes |
| medcpt | 0.3796 | +0.0050 | -0.0108 to +0.0199 | no |
| minilm_general | 0.3588 | -0.0158 | -0.0318 to +0.0003 | no |
| bge_reranker_large | 0.3553 | -0.0193 | -0.0350 to -0.0009 | yes |
| minilm_l4 | 0.3542 | -0.0204 | -0.0373 to -0.0041 | yes |
| tinybert_l2 | 0.3450 | -0.0296 | -0.0462 to -0.0138 | yes |
| minilm_l12 | 0.3369 | -0.0377 | -0.0556 to -0.0209 | yes |
| bge_reranker_base | 0.3271 | -0.0475 | -0.0630 to -0.0288 | yes |
| electra_base | 0.3265 | -0.0481 | -0.0668 to -0.0270 | yes |

## trec-covid

| System | nDCG@10 | Gain vs bge-base | 95% CI | Significant |
|---|---|---|---|---|
| bge-base alone | 0.7819 | - | - | - |
| solar_mini | 0.8300 | +0.0481 | +0.0192 to +0.0788 | yes |
| bge_reranker_large | 0.8038 | +0.0220 | -0.0218 to +0.0696 | no |
| medcpt | 0.7917 | +0.0098 | -0.0220 to +0.0410 | no |
| minilm_l12 | 0.7896 | +0.0078 | -0.0333 to +0.0520 | no |
| bge_reranker_base | 0.7890 | +0.0071 | -0.0365 to +0.0523 | no |
| electra_base | 0.7779 | -0.0040 | -0.0552 to +0.0557 | no |
| minilm_general | 0.7752 | -0.0066 | -0.0482 to +0.0390 | no |
| minilm_l4 | 0.7695 | -0.0123 | -0.0634 to +0.0429 | no |
| tinybert_l2 | 0.7436 | -0.0382 | -0.0812 to +0.0076 | no |
