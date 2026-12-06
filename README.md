# Paper Search

A local search engine for scientific abstracts. Compare keyword, semantic, and hybrid search on the same query, read the retrieved abstracts, and open a title search in PubMed. The demo searches the BEIR SciFact collection of 5,183 documents. The collection and query examples are in English.

## Benchmark results

| Method | nDCG@10 | Recall@10 | MRR@10 | Median query | p95 query |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.6874 | 0.8245 | 0.6513 | 8.8 ms | 18.1 ms |
| MiniLM | 0.6484 | 0.7883 | 0.6068 | 5.4 ms | 8.3 ms |
| Hybrid | **0.7143** | **0.8519** | **0.6782** | 15.1 ms | 26.2 ms |

Hybrid search gained 0.0269 nDCG@10 over BM25. The paired 95% bootstrap interval for the gain was [0.0035, 0.0492]. MiniLM alone had lower retrieval quality and the shortest measured query time on this local corpus. Timing was measured on a Core i5‑10300H with four ONNX Runtime threads.

![Retrieval quality and CPU latency on SciFact](results/benchmark.png)

[Benchmark JSON](results/benchmark.json) · [Per-query metrics](results/per_query.csv)

## Run locally

Use Python 3.12 with SQLite FTS5. Preparation downloads the SciFact archive and a pinned MiniLM ONNX export, verifies their SHA‑256 hashes, and builds the local embedding index. The app and benchmark run on CPU.

```bash
python -m pip install -r requirements.txt
python prepare.py
python evaluate.py
python plot_results.py
python -m streamlit run app.py
```

## Retrieval methods

| Mode | Implementation |
| --- | --- |
| Keywords | SQLite FTS5 BM25 over titles and abstracts. The Porter tokenizer stems English terms, and distinct query terms are combined with OR. |
| Semantic | MiniLM encodes titles and abstracts once and each incoming query on demand. Attention-mask mean pooling and L2 normalization produce 384-dimensional vectors for exact cosine ranking. The encoder reads the first 256 word pieces. |
| Hybrid | Reciprocal rank fusion combines the first 100 results from each method with a rank constant of 60. |

## Evaluation

All three methods rank the same corpus for the 300 official SciFact test queries. Settings are fixed before evaluation. nDCG@10 measures whether relevant papers appear near the top. Recall@10 measures how many annotated relevant papers make the first ten results. MRR@10 measures the position of the first relevant result.

CPU latency includes query processing, vector encoding when applicable, and ranking. Measurements exclude index creation and interface rendering. The benchmark warms up each method and rotates execution order across queries. The report includes paired bootstrap intervals for the difference in nDCG@10 versus BM25.

SciFact relevance includes abstracts that support or contradict a scientific claim. Search rank estimates relevance to the query. The engine retrieves abstracts and leaves the interpretation of the evidence to the reader.

## Sources

- [BEIR benchmark and evaluation toolkit](https://github.com/beir-cellar/beir)
- [SciFact dataset and paper](https://github.com/allenai/scifact)
- [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
