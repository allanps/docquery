# docquery eval report

Reproduce with `python -m docquery.eval` (offline, FakeClient + local embeddings).

- Embedder: `all-MiniLM-L6-v2`
- top_k: 4
- Refusal threshold: 0.25
- In-scope questions: 8
- Out-of-scope questions: 4

| Metric | Score | Notes |
| --- | --- | --- |
| Retrieval recall@k | 1.000 | k=4, in-scope questions |
| Citation accuracy | 0.875 | cited chunks that support the claim |
| Answer keyword accuracy | 0.625 | expected keyword present in answer |
| Refusal accuracy | 1.000 | out-of-scope questions refused |
