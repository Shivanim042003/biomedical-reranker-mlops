# Biomedical Re-ranker + MLOps

> **Disclaimer: literature search only. NOT medical advice.**
> Public text only; never patient records. Research project, not production-ready.

## Questions this project answers
1. Does domain fine-tuning beat a general re-ranker? (95% paired-bootstrap CI, several seeds)
2. How small can the model get? (distilled student, quality vs latency curve)
3. Can it run like a production model? (quantized ONNX, p50/p95, CI gate, shadow deploy, drift alerts)
4. Does it improve a RAG system? (groundedness and correctness, with vs without re-ranker)

## Setup
- Eval sets: SciFact, NFCorpus, TREC-COVID (BEIR)
- First stage: BM25 + one dense retriever, top 50
- Baselines: general re-ranker, MedCPT, ColBERTv2, prompted LLM (OpenRouter)
- Compute: Colab Pro

## Licenses
See docs/LICENSES.md
