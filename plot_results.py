import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from search import MODES, ROOT


COLORS = ("#4b635b", "#5971a3", "#22745c")


def create_chart():
    output = ROOT / "results"
    report = json.loads((output / "benchmark.json").read_text(encoding="utf-8"))
    methods = report["methods"]
    names = [MODES[method] for method in methods]
    fig, (quality, latency) = plt.subplots(
        1, 2, figsize=(10.5, 3.8), width_ratios=(1.65, 1), layout="constrained"
    )
    coordinates = np.arange(3)
    for index, (method, metrics) in enumerate(methods.items()):
        bars = quality.bar(
            coordinates + (index - 1) * 0.24,
            [metrics["ndcg"], metrics["recall"], metrics["mrr"]],
            width=0.24,
            label=MODES[method],
            color=COLORS[index],
        )
        quality.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    quality.set_xticks(coordinates, ["nDCG@10", "Recall@10", "MRR@10"])
    quality.set_yticks(np.arange(0, 1.01, 0.25))
    quality.set_ylim(0, 1.16)
    quality.grid(axis="y", alpha=0.2)
    quality.set_axisbelow(True)
    quality.legend(loc="upper left", ncols=3, frameon=False, fontsize=9)
    quality.set_title("Retrieval quality")

    times = [metrics["median_ms"] for metrics in methods.values()]
    bars = latency.barh(names, times, height=0.45, color=COLORS)
    latency.bar_label(bars, labels=[f"{value:.1f} ms" for value in times], padding=3, fontsize=9)
    latency.set_xlim(0, max(times) * 1.40)
    latency.invert_yaxis()
    latency.set_xlabel("Milliseconds")
    latency.set_title("Median CPU query")
    fig.suptitle(f"SciFact test · {report['queries']:,} queries · {report['documents']:,} articles", weight="bold")
    fig.savefig(output / "benchmark.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    create_chart()
