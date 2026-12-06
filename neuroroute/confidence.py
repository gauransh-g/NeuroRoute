"""Confidence estimation with calibrated multi-signal scoring."""

from __future__ import annotations

import re
from dataclasses import dataclass


UNCERTAINTY_PHRASES = (
    "not sure",
    "uncertain",
    "might be",
    "cannot verify",
    "i guess",
    "unclear",
    "insufficient information",
    "approximate value only",
    "don't have access",
    "do not have access",
    "not provided",
    "no information",
    "without access",
    "i don't know",
    "i do not know",
    "cannot answer",
    "cannot determine",
    "unable to verify",
    "depends on your",
    "please provide",
    "does not contain",
    "provided text does not",
    "not mentioned",
    "does not specify",
    "cannot find",
)


@dataclass
class ConfidenceResult:
    score: float
    signals: dict[str, float]


_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in", "on",
    "at", "for", "and", "or", "it", "this", "that", "there", "here",
}


def _consistency(a: str, b: str) -> float:
    ta = {w for w in re.findall(r"\b\w+\b", a.lower()) if w not in _STOPWORDS}
    tb = {w for w in re.findall(r"\b\w+\b", b.lower()) if w not in _STOPWORDS}
    if not ta or not tb:
        ta = set(re.findall(r"\b\w+\b", a.lower()))
        tb = set(re.findall(r"\b\w+\b", b.lower()))
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    jaccard = inter / len(ta | tb)
    containment = inter / min(len(ta), len(tb))
    return 0.35 * jaccard + 0.65 * containment


class ConfidenceEstimator:
    """Combines model hint, self-consistency, retrieval grounding, tool success, and verifier verdict."""

    def score(
        self,
        answer: str,
        model_hint: float | None = None,
        second_sample: str | None = None,
        retrieval_top_score: float | None = None,
        tool_success: bool | None = None,
        verifier_passed: bool | None = None,
    ) -> ConfidenceResult:
        signals: dict[str, float] = {}
        weights: dict[str, float] = {}

        base = model_hint if model_hint is not None else 0.78
        ans_lower = answer.lower()
        if any(p in ans_lower for p in UNCERTAINTY_PHRASES) or len(answer.strip()) < 2:
            base = min(base, 0.40)
        signals["model_confidence"] = round(float(max(0.0, min(1.0, base))), 3)
        weights["model_confidence"] = 0.40

        if second_sample is not None:
            sim = _consistency(answer, second_sample)
            signals["self_consistency"] = round(sim, 3)
            weights["self_consistency"] = 0.20

        if retrieval_top_score is not None:
            grounded = min(1.0, retrieval_top_score * 1.85)
            signals["retrieval_support"] = round(grounded, 3)
            weights["retrieval_support"] = 0.20

        if tool_success is not None:
            signals["tool_grounding"] = 0.95 if tool_success else 0.40
            weights["tool_grounding"] = 0.15

        if verifier_passed is not None:
            signals["verifier_agreement"] = 0.94 if verifier_passed else 0.22
            weights["verifier_agreement"] = 0.45

        total_w = sum(weights.values()) or 1.0
        combined = sum(signals[k] * weights[k] for k in signals) / total_w
        if verifier_passed is False:
            combined = min(combined, 0.52)
        return ConfidenceResult(score=round(float(max(0.0, min(1.0, combined))), 3), signals=signals)
