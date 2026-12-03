# qwen38_27b vs solar_mini (nDCG@10, paired bootstrap, 1000 resamples)

| Dataset | qwen38_27b | solar_mini | Diff (A-B) | 95% CI | CI excludes 0 |
|---|---|---|---|---|---|
| scifact | 0.7622 | 0.7778 | -0.0156 | -0.0394 to +0.0071 | no |
| nfcorpus | 0.4221 | 0.4104 | +0.0117 | +0.0037 to +0.0202 | yes |
| trec-covid | 0.8562 | 0.8300 | +0.0263 | +0.0042 to +0.0491 | yes |
