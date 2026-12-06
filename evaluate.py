import argparse
import csv
import json
import platform
import sqlite3
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from search import DATA, MODES, POOL_SIZE, ROOT, RRF_K, SearchEngine, json_lines


K = 10
BOOTSTRAP_RESAMPLES = 5000


def load_benchmark(data):
    source = data / "scifact"
    queries = {item["_id"]: item["text"] for item in json_lines(source / "queries.jsonl")}
    qrels = {}
    with (source / "qrels" / "test.tsv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            qrels.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
    return [(qid, queries[qid], relevance) for qid, relevance in qrels.items()]


def query_metrics(ranking, relevance, k=K):
    ranking = ranking[:k]
    gains = [relevance.get(paper_id, 0) for paper_id in ranking]
    ideal = sorted(relevance.values(), reverse=True)[:k]
    discount = np.log2(np.arange(2, 2 + k))
    dcg = np.dot(gains, 1 / discount[: len(gains)])
    ideal_dcg = np.dot(ideal, 1 / discount[: len(ideal)])
    hits = np.flatnonzero(np.asarray(gains) > 0)
    return {
        "ndcg": float(dcg / ideal_dcg) if ideal_dcg else 0.0,
        "recall": len(hits) / max(1, sum(grade > 0 for grade in relevance.values())),
        "mrr": 1 / (int(hits[0]) + 1) if len(hits) else 0.0,
    }


def paired_ndcg(scores, count):
    rng = np.random.default_rng(42)
    resamples = rng.integers(0, count, size=(BOOTSTRAP_RESAMPLES, count))
    baseline = np.array([query["ndcg"] for query in scores["bm25"]])
    results = {}
    for mode in ("dense", "hybrid"):
        difference = np.array([query["ndcg"] for query in scores[mode]]) - baseline
        low, high = np.percentile(difference[resamples].mean(axis=1), [2.5, 97.5])
        results[mode] = {"mean": float(difference.mean()), "ci95": [float(low), float(high)]}
    return results


def benchmark(data, output, threads):
    engine = SearchEngine(data, threads)
    queries = load_benchmark(data)
    scores = {mode: [] for mode in MODES}
    for mode in MODES:
        for _, query, _ in queries[:10]:
            engine.rank(query, mode, K)
    for index, (query_id, query, relevant) in enumerate(queries):
        order = list(MODES)
        offset = index % len(order)
        for mode in order[offset:] + order[:offset]:
            start = time.perf_counter()
            results = engine.rank(query, mode, K)
            elapsed = (time.perf_counter() - start) * 1000
            ranking = [engine.papers[rank].id for rank, _ in results]
            scores[mode].append(
                {"query_id": query_id, "latency_ms": elapsed, **query_metrics(ranking, relevant)}
            )

    report = {
        "dataset": "BEIR SciFact",
        "split": "test",
        "cutoff": K,
        "documents": len(engine.papers),
        "queries": len(queries),
        "cpu_threads": threads,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "onnxruntime": ort.__version__,
        "sqlite": sqlite3.sqlite_version,
        "rrf_pool": POOL_SIZE,
        "rrf_constant": RRF_K,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "ndcg_delta_vs_bm25": paired_ndcg(scores, len(queries)),
        "methods": {},
    }
    output.mkdir(parents=True, exist_ok=True)
    predictions = output / "per_query.csv"
    with predictions.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["method", "query_id", "ndcg", "recall", "mrr", "latency_ms"])
        writer.writeheader()
        for mode, rows in scores.items():
            writer.writerows({"method": mode, **row} for row in rows)
            summary = {k: float(np.mean([row[k] for row in rows])) for k in ("ndcg", "recall", "mrr")}
            median, p95 = np.percentile([row["latency_ms"] for row in rows], [50, 95])
            report["methods"][mode] = {**summary, "median_ms": float(median), "p95_ms": float(p95)}
    (output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the three retrieval modes on SciFact.")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("CPU threads must be positive.")
    benchmark(args.data, args.output, args.threads)
