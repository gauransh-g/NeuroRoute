"""Generate Pareto, Latency, Confidence Reliability, and Per-Bucket Accuracy charts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    results_dir = Path("results")
    data = json.loads((results_dir / "results.json").read_text(encoding="utf-8"))
    summary = data["summary"]

    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Cost vs Accuracy Pareto Chart
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    colors = ["#6c757d", "#adb5bd", "#495057", "#0d6efd", "#198754", "#20c997"]
    for i, row in enumerate(summary):
        x = row["avg_cost_usd"] * 1000.0
        y = row["accuracy"] * 100.0
        is_nr = "NeuroRoute" in row["system"]
        ax.scatter(x, y, s=190 if is_nr else 110, color=colors[i % len(colors)], zorder=3, edgecolors="black", linewidth=0.8)
        ax.annotate(
            row["system"],
            (x, y),
            textcoords="offset points",
            xytext=(8, 6 if i % 2 == 0 else -12),
            fontsize=8.5,
            fontweight="bold" if is_nr else "normal",
        )
    ax.set_xlabel("Average Cost per Query (mUSD / $0.001)")
    ax.set_ylabel("Strict Accuracy (%)")
    ax.set_title("Cost vs. Accuracy Pareto Frontier (n=64 Held-Out Queries)")
    ax.set_ylim(0, 108)
    fig.tight_layout()
    fig.savefig(results_dir / "pareto_cost_accuracy.png", dpi=180)
    plt.close(fig)

    # 2. Avg & P95 Latency Chart
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    names = [r["system"] for r in summary]
    avg_lats = [r["avg_latency_ms"] for r in summary]
    p95_lats = [r["p95_latency_ms"] for r in summary]
    x_pos = np.arange(len(names))
    w = 0.36
    ax.bar(x_pos - w / 2, avg_lats, width=w, label="Avg Latency (ms)", color="#0d6efd")
    ax.bar(x_pos + w / 2, p95_lats, width=w, label="P95 Latency (ms)", color="#fd7e14")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(names, rotation=16, ha="right", fontsize=8.5)
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Average & P95 Latency: Fixed Pipelines vs. NeuroRoute")
    ax.legend()
    fig.tight_layout()
    fig.savefig(results_dir / "latency_comparison.png", dpi=180)
    plt.close(fig)

    # 3. Confidence Calibration / Reliability Diagram
    cal = data["calibration_buckets"]
    b_labels = list(cal.keys())
    b_accs = [cal[k]["accuracy"] * 100.0 for k in b_labels]
    b_confs = [cal[k]["avg_confidence"] * 100.0 for k in b_labels]
    b_counts = [cal[k]["n"] for k in b_labels]

    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    bars = ax.bar(b_labels, b_accs, color="#198754", alpha=0.85, edgecolor="black", label="Empirical Accuracy")
    ax.plot(range(len(b_labels)), b_confs, color="#dc3545", marker="o", linewidth=2, label="Mean Confidence")
    for bar, cnt in zip(bars, b_counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, f"n={cnt}", ha="center", fontsize=8.5)
    ax.set_xlabel("Confidence Bucket")
    ax.set_ylabel("Accuracy / Confidence (%)")
    ax.set_title(f"Confidence Reliability Diagram (ECE = {data.get('ece', 0.0):.3f})")
    ax.set_ylim(0, 112)
    ax.legend()
    fig.tight_layout()
    fig.savefig(results_dir / "confidence_calibration.png", dpi=180)
    plt.close(fig)

    # 4. Per-Bucket Accuracy Breakdown
    bmap = data["bucket_accuracy"]
    buckets = ["easy", "tool_multi_step", "rag_multi_hop", "high_risk"]
    selected_systems = ["B1: Fixed Small", "B2: Fixed Large", "B3: Fixed Large + Verify", "NeuroRoute (LogReg)"]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x = np.arange(len(buckets))
    bw = 0.19
    b_colors = ["#6c757d", "#adb5bd", "#495057", "#198754"]
    for idx, sys_n in enumerate(selected_systems):
        vals = [bmap[sys_n][b] * 100.0 for b in buckets]
        ax.bar(x + (idx - 1.5) * bw, vals, width=bw, label=sys_n, color=b_colors[idx])
    ax.set_xticks(x)
    ax.set_xticklabels(["Easy", "Tool / Multi-Step", "RAG / Multi-Hop", "High-Risk"])
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Per-Bucket Accuracy Comparison")
    ax.set_ylim(0, 112)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(results_dir / "bucket_accuracy.png", dpi=180)
    plt.close(fig)

    print("Saved 4 charts to results/.")


if __name__ == "__main__":
    main()
