# Re-rankers over the bge-base first stage (top 50)

## scifact

| System | nDCG@10 | Gain vs bge-base | 95% CI | Significant |
|---|---|---|---|---|
| bge-base alone | 0.7417 | - | - | - |
| medcpt | 0.7910 | +0.0493 | +0.0241 to +0.0762 | yes |
| minilm_general | 0.7013 | -0.0405 | -0.0689 to -0.0132 | yes |
| minilm_l12 | 0.6995 | -0.0422 | -0.0716 to -0.0117 | yes |
| minilm_l4 | 0.6968 | -0.0449 | -0.0745 to -0.0150 | yes |
| tinybert_l2 | 0.6905 | -0.0513 | -0.0815 to -0.0189 | yes |

## nfcorpus

| System | nDCG@10 | Gain vs bge-base | 95% CI | Significant |
|---|---|---|---|---|
| bge-base alone | 0.3746 | - | - | - |
| medcpt | 0.3796 | +0.0050 | -0.0108 to +0.0199 | no |
| minilm_general | 0.3588 | -0.0158 | -0.0318 to +0.0003 | no |
| minilm_l4 | 0.3542 | -0.0204 | -0.0373 to -0.0041 | yes |
| tinybert_l2 | 0.3450 | -0.0296 | -0.0462 to -0.0138 | yes |
| minilm_l12 | 0.3369 | -0.0377 | -0.0556 to -0.0209 | yes |

## trec-covid

| System | nDCG@10 | Gain vs bge-base | 95% CI | Significant |
|---|---|---|---|---|
| bge-base alone | 0.7819 | - | - | - |
| solar_mini | 0.8300 | +0.0481 | +0.0192 to +0.0788 | yes |
| medcpt | 0.7917 | +0.0098 | -0.0220 to +0.0410 | no |
| minilm_l12 | 0.7896 | +0.0078 | -0.0333 to +0.0520 | no |
| bge_reranker_base | 0.7890 | +0.0071 | -0.0365 to +0.0523 | no |
| minilm_general | 0.7752 | -0.0066 | -0.0482 to +0.0390 | no |
| minilm_l4 | 0.7695 | -0.0123 | -0.0634 to +0.0429 | no |
| tinybert_l2 | 0.7436 | -0.0382 | -0.0812 to +0.0076 | no |
