# Data card: biomedical re-ranker training data v1

Status: PubMed pairs and MS MARCO general subset built (Week 2).

## What it is
Query-to-abstract pairs for fine-tuning a cross-encoder re-ranker, plus mined hard negatives.
Queries are synthetic: an LLM wrote one query per abstract, alternating question style and keyword style.

## Sources
| Part | Source | How used |
|---|---|---|
| Abstracts | PubMed baseline files pubmed26n1290-1292 | 79,513 parsed (title plus abstract of 50+ words); 49,999 with MeSH terms kept |
| Queries | upstage/solar-mini-4-5 via OpenRouter, temperature 0 | 20,000 generated |
| General pairs | MS MARCO triplets (sentence-transformers/msmarco-bm25, triplet subset) | 50,000 random unique queries, seed 42; 0 exact overlap with eval documents |

Credit: PubMed data is Courtesy of the U.S. National Library of Medicine. NLM does not endorse this project.

## Pipeline and counts
1. Leakage check against SciFact, NFCorpus and TREC-COVID corpora: exact match on normalised text (lowercase, punctuation stripped, MD5). Overlap found: 0.
2. 20,000 queries generated (10,061 questions, 9,939 keyword phrases; mean 10.3 words).
3. Dropped 891 queries whose words were 90%+ copied from the title. No duplicate queries. 19,109 pairs left.
4. Dropped 2,070 papers judged non-health by a Solar yes/no title check (about 10.8%).
5. Final: 16,202 train pairs, 837 validation pairs. The split is by source paper (MD5 of the PMID mod 20), so no paper is in both.
6. Hard negatives: top-100 from BM25 and from bge-base-en-v1.5, skipping the top 3 ranks, dropping any candidate scoring above 95% of the true paper's bge-base similarity, 5 kept per system. Validation papers are never used as training negatives.

## Known limits
- Leakage checks: exact match (0 found) and TF-IDF near-duplicate against all three eval corpora (0 abstracts at 0.7 or above; highest 0.68, different papers on the same topic). Translations and heavy rewrites would not be caught.
- The task is easy: the true paper is rank 1 for bge-base on 94% of train queries. Gains on this data may not transfer to the BEIR sets.
- The topic filter is an LLM judgement on titles; a few real health papers may have been dropped.
- Solar mini is a Preview model. Its terms on training with its outputs are not yet checked.
- Queries are model-written, not real user queries.

## Licences and redistribution
- Abstract copyright is not settled by NLM's terms. Abstract text is not in the public repo; only IDs, queries and statistics are.
- MS MARCO: non-commercial research use only. The Hugging Face page states no licence, so we follow MS MARCO's own terms. The sampled file stays out of git.
- Base model cross-encoder/ms-marco-MiniLM-L-6-v2 and the MiniLM-L4, L12, TinyBERT-L2 and electra-base baselines: Apache-2.0. bge models: MIT.

## Files (local only, not in git)
data/processed/pubmed_sample.jsonl, pairs_v1c_train.jsonl, pairs_v1c_val.jsonl, hardneg_v1_train.jsonl, hardneg_v1_val.jsonl, msmarco_v1.jsonl
Reports in git: results/leakage_pubmed_v1.json, pairs_v1_report.json, pairs_v1c_report.json, hardneg_v1_report.json



## Update 2026-12-02: licence change and v2 data

**Why v2 exists.** The v1 queries and the v1 topic filter were produced with Upstage Solar mini. Article 7(1) of the Upstage terms restricts using outputs for competing model training and R&D. The wording is ambiguous, so it is treated as restrictive. The v1 data is therefore labelled Solar-generated: v1 results stay in the repo as experiments only, and no v1-trained model is to be released. Solar is used only as an evaluation baseline.

**v2 generator.** Queries and topic labels now come from qwen/qwen3.8-27b (Apache-2.0, listed as distillation-permitted on OpenRouter), thinking off. Provider-level terms for Qwen on OpenRouter have not been checked separately.

**v2 data (same 20,000 source papers per the query file, split by source paper).**
- 20,000 queries in three styles chosen by id mod 3: question 6,696, keyword phrase 6,690, claim 6,614.
- 1 duplicate query dropped; 963 dropped for title overlap of 0.9 or more (threshold 0.89).
- Qwen topic filter dropped 2,430 of 19,036 papers (12.8%; Solar dropped 10.8% in v1).
- Final: 15,783 train and 823 validation pairs.
- Hard negatives re-mined for v2 with BM25 and bge-base-en-v1.5; validation papers never used as training negatives.

**Reproducibility.** Model names are provider IDs and a hosted model may be retired or changed. Cached outputs and reports are in the repository where licences allow.

**Credit.** PubMed data courtesy of the U.S. National Library of Medicine.
