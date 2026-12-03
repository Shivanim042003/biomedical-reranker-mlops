# Re-rankers over the bge-base first stage (top 50)

## scifact

| System | nDCG@10 | Gain vs bge-base | 95% CI | Significant |
|---|---|---|---|---|
| bge-base alone | 0.7417 | - | - | - |
| medcpt | 0.7910 | +0.0493 | +0.0241 to +0.0762 | yes |
| solar_mini | 0.7778 | +0.0360 | +0.0137 to +0.0567 | yes |
| qwen38_27b | 0.7622 | +0.0204 | -0.0057 to +0.0473 | no |
| bge_reranker_large | 0.7486 | +0.0068 | -0.0196 to +0.0352 | no |
| bge_reranker_base | 0.7222 | -0.0196 | -0.0445 to +0.0083 | no |
| ft_pubmed_s42 | 0.7076 | -0.0341 | -0.0623 to -0.0060 | yes |
| minilm_general | 0.7013 | -0.0405 | -0.0689 to -0.0132 | yes |
| minilm_l12 | 0.6995 | -0.0422 | -0.0716 to -0.0117 | yes |
| minilm_l4 | 0.6968 | -0.0449 | -0.0745 to -0.0150 | yes |
| ft_pm_neg8_s42 | 0.6929 | -0.0488 | -0.0778 to -0.0191 | yes |
| tinybert_l2 | 0.6905 | -0.0513 | -0.0815 to -0.0189 | yes |
| electra_base | 0.6844 | -0.0574 | -0.0884 to -0.0271 | yes |
| ft_pm_msm50k_s42 | 0.6768 | -0.0649 | -0.0947 to -0.0346 | yes |
| ft_pm_rawbase_s42 | 0.6714 | -0.0703 | -0.1036 to -0.0353 | yes |
| ft_pm_lr5e5_ep2_s42 | 0.6694 | -0.0724 | -0.1032 to -0.0417 | yes |

## nfcorpus

| System | nDCG@10 | Gain vs bge-base | 95% CI | Significant |
|---|---|---|---|---|
| bge-base alone | 0.3746 | - | - | - |
| qwen38_27b | 0.4221 | +0.0475 | +0.0357 to +0.0602 | yes |
| solar_mini | 0.4104 | +0.0358 | +0.0246 to +0.0478 | yes |
| medcpt | 0.3796 | +0.0050 | -0.0108 to +0.0199 | no |
| minilm_general | 0.3588 | -0.0158 | -0.0318 to +0.0003 | no |
| bge_reranker_large | 0.3553 | -0.0193 | -0.0350 to -0.0009 | yes |
| ft_pubmed_s42 | 0.3547 | -0.0200 | -0.0368 to -0.0041 | yes |
| minilm_l4 | 0.3542 | -0.0204 | -0.0373 to -0.0041 | yes |
| ft_pm_neg8_s42 | 0.3529 | -0.0217 | -0.0386 to -0.0057 | yes |
| ft_pm_lr5e5_ep2_s42 | 0.3479 | -0.0267 | -0.0430 to -0.0107 | yes |
| tinybert_l2 | 0.3450 | -0.0296 | -0.0462 to -0.0138 | yes |
| minilm_l12 | 0.3369 | -0.0377 | -0.0556 to -0.0209 | yes |
| ft_pm_rawbase_s42 | 0.3368 | -0.0379 | -0.0545 to -0.0198 | yes |
| bge_reranker_base | 0.3271 | -0.0475 | -0.0630 to -0.0288 | yes |
| electra_base | 0.3265 | -0.0481 | -0.0668 to -0.0270 | yes |
| ft_pm_msm50k_s42 | 0.3083 | -0.0663 | -0.0834 to -0.0484 | yes |

## trec-covid

| System | nDCG@10 | Gain vs bge-base | 95% CI | Significant |
|---|---|---|---|---|
| bge-base alone | 0.7819 | - | - | - |
| qwen38_27b | 0.8562 | +0.0744 | +0.0385 to +0.1127 | yes |
| solar_mini | 0.8300 | +0.0481 | +0.0192 to +0.0788 | yes |
| bge_reranker_large | 0.8038 | +0.0220 | -0.0218 to +0.0696 | no |
| medcpt | 0.7917 | +0.0098 | -0.0220 to +0.0410 | no |
| minilm_l12 | 0.7896 | +0.0078 | -0.0333 to +0.0520 | no |
| bge_reranker_base | 0.7890 | +0.0071 | -0.0365 to +0.0523 | no |
| ft_pm_lr5e5_ep2_s42 | 0.7883 | +0.0064 | -0.0282 to +0.0433 | no |
| ft_pubmed_s42 | 0.7858 | +0.0039 | -0.0303 to +0.0429 | no |
| ft_pm_neg8_s42 | 0.7848 | +0.0029 | -0.0294 to +0.0365 | no |
| electra_base | 0.7779 | -0.0040 | -0.0552 to +0.0557 | no |
| ft_pm_msm50k_s42 | 0.7766 | -0.0053 | -0.0504 to +0.0379 | no |
| minilm_general | 0.7752 | -0.0066 | -0.0482 to +0.0390 | no |
| minilm_l4 | 0.7695 | -0.0123 | -0.0634 to +0.0429 | no |
| tinybert_l2 | 0.7436 | -0.0382 | -0.0812 to +0.0076 | no |
| ft_pm_rawbase_s42 | 0.7253 | -0.0565 | -0.0974 to -0.0081 | yes |
