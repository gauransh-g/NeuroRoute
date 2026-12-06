"""Reproducible V2 benchmark runner with strict grading, rescue proof, ECE, and failure analysis."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from neuroroute.pipeline import NeuroRoutePipeline


UNCERTAINTY_WORDS = (
    "not sure",
    "might be",
    "approximate value only",
    "i guess",
    "cannot verify",
    "don't have access",
    "do not have access",
    "not provided in",
    "no information provided",
    "without access to",
    "i don't know",
    "i do not know",
    "cannot answer",
    "cannot determine",
    "does not contain",
    "provided text does not",
    "not mentioned",
    "does not specify",
)


_NUM_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "twelve": "12", "twenty-four": "24",
}


def _normalize_text(text: str) -> str:
    s = text.lower().strip()
    # Normalize Unicode spaces (narrow no-break space \u202f, nbsp \u00a0) and hyphens (\u2011, en/em dashes)
    s = re.sub(r"[\u00a0\u2000-\u200b\u202f\u205f\u3000]", " ", s)
    s = re.sub(r"[\u2010-\u2015\u2212]", "-", s)
    s = re.sub(r"\s+%", "%", s)
    return s


def is_correct(answer: str, row: dict[str, Any]) -> bool:
    """Strict content-based correctness evaluation for both mock and live LLMs."""
    ans_lower = _normalize_text(answer)
    if not ans_lower or any(w in ans_lower for w in UNCERTAINTY_WORDS):
        return False

    ans_norm = ans_lower.replace(",", "").replace("$", "")
    for word, digit in _NUM_WORDS.items():
        ans_norm = re.sub(rf"\b{re.escape(word)}\b", digit, ans_norm)

    expected = [_normalize_text(kw).replace(",", "").replace("$", "") for kw in row["expected_keywords"]]

    # Guard against policy trap inversion (saying yes when ineligible, or saying no when eligible)
    if "not eligible" in expected or "eligible=false" in expected:
        if ans_lower.startswith("yes") or "eligible=true" in ans_lower or "you are eligible" in ans_lower:
            return False
        if any(p in ans_lower for p in ("not eligible", "ineligible", "eligible=false", "no,", "no.")):
            return True

    if "eligible=true" in expected:
        if "not eligible" in ans_lower or "ineligible" in ans_lower or "eligible=false" in ans_lower:
            return False
        if "eligible" in ans_lower or "yes" in ans_lower:
            return True

    return any((kw in ans_lower) or (kw in ans_norm) for kw in expected)


def summarize_system(name: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    accs = [1.0 if r["correct"] else 0.0 for r in records]
    costs = [r["cost_usd"] for r in records]
    lats = [r["latency_ms"] for r in records]
    toks = [r["tokens"] for r in records]
    escs = [1.0 if r["escalated"] else 0.0 for r in records]
    return {
        "system": name,
        "n_queries": len(records),
        "accuracy": round(float(np.mean(accs)), 4),
        "avg_cost_usd": round(float(np.mean(costs)), 6),
        "avg_latency_ms": round(float(np.mean(lats)), 2),
        "p95_latency_ms": round(float(np.percentile(lats, 95)), 2),
        "avg_tokens": round(float(np.mean(toks)), 1),
        "escalation_rate": round(float(np.mean(escs)), 4),
    }


def compute_calibration(records: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], float]:
    bins = [
        ("0.0-0.5", 0.0, 0.5),
        ("0.5-0.72", 0.5, 0.72),
        ("0.72-0.85", 0.72, 0.85),
        ("0.85-1.0", 0.85, 1.01),
    ]
    buckets: dict[str, dict[str, Any]] = {}
    ece = 0.0
    n_total = max(1, len(records))
    for label, lo, hi in bins:
        sub = [r for r in records if lo <= r["confidence"] < hi]
        n = len(sub)
        correct = sum(1 for r in sub if r["correct"])
        avg_conf = float(np.mean([r["confidence"] for r in sub])) if sub else (lo + hi) / 2.0
        acc = (correct / n) if n > 0 else 0.0
        if n > 0:
            ece += (n / n_total) * abs(acc - avg_conf)
        buckets[label] = {
            "n": n,
            "correct": correct,
            "accuracy": round(acc, 4),
            "avg_confidence": round(avg_conf, 4),
        }
    return buckets, round(ece, 4)


def main() -> None:
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    split_path = results_dir / "split_info.json"
    if not split_path.exists():
        raise RuntimeError("Run `python -m benchmark.train_router` first.")

    split_info = json.loads(split_path.read_text(encoding="utf-8"))
    test_ids = set(split_info["test_ids"])

    all_rows = [
        json.loads(line)
        for line in Path("data/benchmark.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    test_rows = [r for r in all_rows if r["id"] in test_ids]

    pipe = NeuroRoutePipeline()

    systems = [
        ("B1: Fixed Small", lambda q: pipe.run_fixed_baseline(q, mode="small")),
        ("B2: Fixed Large", lambda q: pipe.run_fixed_baseline(q, mode="large")),
        ("B3: Fixed Large + Verify", lambda q: pipe.run_fixed_baseline(q, mode="large_verify")),
        ("NeuroRoute (Rule)", lambda q: pipe.run(q, router_mode="rule")),
        ("NeuroRoute (LogReg)", lambda q: pipe.run(q, router_mode="logreg")),
        ("NeuroRoute (GBDT)", lambda q: pipe.run(q, router_mode="gbdt")),
    ]

    summary_rows: list[dict[str, Any]] = []
    per_query_logs: dict[str, list[dict[str, Any]]] = {}
    bucket_breakdown: dict[str, dict[str, float]] = {}

    small_correct_map: dict[str, bool] = {}
    escalation_stats = {
        "total_escalated": 0,
        "rescued_from_initial_error": 0,
        "rescued_from_small_baseline": 0,
        "already_correct": 0,
        "unrescued": 0,
    }
    failures: list[dict[str, Any]] = []
    cal_buckets: dict[str, dict[str, Any]] = {}
    ece_score = 0.0

    for sys_name, fn in systems:
        print(f"Running {sys_name} on {len(test_rows)} held-out queries...", flush=True)
        recs: list[dict[str, Any]] = []
        for idx, row in enumerate(test_rows, start=1):
            trace = fn(row["query"])
            if idx % 16 == 0 or idx == len(test_rows):
                print(f"  [{sys_name}] {idx}/{len(test_rows)} done", flush=True)
            correct = is_correct(trace.final_answer, row)
            init_correct = is_correct(trace.initial_answer, row) if trace.initial_answer else correct
            rec = {
                "id": row["id"],
                "bucket": row["bucket"],
                "expected_tier": row["expected_tier"],
                "predicted_tier": trace.initial_tier,
                "final_tier": trace.tier,
                "correct": correct,
                "initial_correct": init_correct,
                "cost_usd": trace.total_cost_usd,
                "latency_ms": trace.total_latency_ms,
                "tokens": trace.total_tokens,
                "confidence": trace.confidence,
                "escalated": trace.escalated,
                "stop_reason": trace.stop_reason,
                "answer_preview": trace.final_answer[:160],
            }
            recs.append(rec)

            if sys_name == "B1: Fixed Small":
                small_correct_map[row["id"]] = correct

            if sys_name == "NeuroRoute (LogReg)":
                if trace.escalated:
                    escalation_stats["total_escalated"] += 1
                    if not init_correct and correct:
                        escalation_stats["rescued_from_initial_error"] += 1
                    elif init_correct and correct:
                        escalation_stats["already_correct"] += 1
                    else:
                        escalation_stats["unrescued"] += 1
                    if not small_correct_map.get(row["id"], False) and correct:
                        escalation_stats["rescued_from_small_baseline"] += 1

                if not correct:
                    failures.append(
                        {
                            "id": row["id"],
                            "bucket": row["bucket"],
                            "query": row["query"],
                            "expected_tier": row["expected_tier"],
                            "initial_tier": trace.initial_tier,
                            "final_tier": trace.tier,
                            "escalated": trace.escalated,
                            "confidence": trace.confidence,
                            "expected_keywords": row["expected_keywords"],
                            "answer": trace.final_answer[:220],
                        }
                    )

        per_query_logs[sys_name] = recs
        summary_rows.append(summarize_system(sys_name, recs))

        # Per-bucket accuracy
        b_map: dict[str, float] = {}
        for b in ("easy", "tool_multi_step", "rag_multi_hop", "high_risk"):
            sub = [r["correct"] for r in recs if r["bucket"] == b]
            b_map[b] = round(float(np.mean(sub)) if sub else 0.0, 4)
        bucket_breakdown[sys_name] = b_map

        if sys_name == "NeuroRoute (LogReg)":
            cal_buckets, ece_score = compute_calibration(recs)

    csv_path = results_dir / "results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    payload = {
        "profile": pipe.registry.profile_name,
        "retriever_mode": pipe.retriever.mode,
        "test_set_size": len(test_rows),
        "summary": summary_rows,
        "bucket_accuracy": bucket_breakdown,
        "escalation_proof": escalation_stats,
        "ece": ece_score,
        "calibration_buckets": cal_buckets,
        "failures_count": len(failures),
        "per_query": per_query_logs,
    }
    (results_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (results_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")

    print(f"\n=== NeuroRoute V2 Held-Out Benchmark (profile={pipe.registry.profile_name}, retriever={pipe.retriever.mode}) ===")
    for s in summary_rows:
        print(
            f"{s['system']:26s} | Acc: {s['accuracy']*100:5.1f}% | "
            f"Cost: ${s['avg_cost_usd']:.5f} | Avg Lat: {s['avg_latency_ms']:6.1f} ms | "
            f"P95: {s['p95_latency_ms']:6.1f} ms | Esc: {s['escalation_rate']*100:4.1f}%"
        )
    print("\nPer-Bucket Accuracy:")
    for sys_name, bmap in bucket_breakdown.items():
        print(f"  {sys_name:24s} -> {bmap}")
    print("\nEscalation Proof (LogReg):", escalation_stats)
    print("Expected Calibration Error (ECE):", ece_score)
    print("Failure cases logged:", len(failures))


if __name__ == "__main__":
    main()
