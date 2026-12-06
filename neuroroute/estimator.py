"""Multi-axis Complexity & Risk Estimators (Rule baseline + LogReg / GBDT / MLP learned routers)."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from neuroroute.features import QueryFeatures, extract_features
from neuroroute.tools import get_dense_encoder


@dataclass
class ComplexityEstimate:
    complexity_score: float  # [0, 1]
    risk_score: float        # [0, 1]
    tier: int                # 1 (easy), 2 (moderate), 3 (high-risk/hard)
    needs_retrieval: bool
    tool_choice: str         # none | calculator | python_sandbox
    needs_verifier: bool
    modality: str            # text | vision | audio
    router_type: str         # rule | logreg | gbdt | mlp
    features: QueryFeatures
    route_confidence: float = 0.85

    @property
    def needs_tool(self) -> bool:
        return self.tool_choice != "none"


class RuleComplexityEstimator:
    """Interpretable multi-axis heuristic baseline."""

    def estimate(self, query: str, has_image: bool = False) -> ComplexityEstimate:
        f = extract_features(query, has_image=has_image)

        length_term = min(0.28, f.word_count / 60.0)
        math_term = 0.28 if f.has_math_expr else min(0.20, (f.math_kw_hits + f.python_kw_hits) * 0.08)
        ret_term = min(0.30, f.retrieval_kw_hits * 0.14)
        multi_term = min(0.35, f.multi_step_hits * 0.18)
        code_term = 0.22 if f.has_code_markers else 0.0
        complexity = min(1.0, round(length_term + math_term + ret_term + multi_term + code_term, 3))

        risk = min(1.0, round(f.high_risk_kw_hits * 0.28 + f.multi_step_hits * 0.12, 3))

        needs_retrieval = f.retrieval_kw_hits >= 1
        if f.has_code_markers or (f.python_kw_hits >= 1 and (f.number_count >= 2 or needs_retrieval)):
            tool_choice = "python_sandbox"
        elif f.has_math_expr or (f.math_kw_hits >= 1 and f.has_numbers):
            tool_choice = "calculator"
        else:
            tool_choice = "none"

        needs_verifier = risk >= 0.45 or complexity >= 0.72 or (needs_retrieval and tool_choice == "python_sandbox" and risk >= 0.25)

        if has_image or f.modality == "vision":
            tier = 2 if not needs_verifier else 3
        elif needs_verifier or complexity >= 0.68 or risk >= 0.50:
            tier = 3
        elif tool_choice != "none" or needs_retrieval or complexity >= 0.30:
            tier = 2
        else:
            tier = 1

        return ComplexityEstimate(
            complexity_score=complexity,
            risk_score=risk,
            tier=tier,
            needs_retrieval=needs_retrieval,
            tool_choice=tool_choice,
            needs_verifier=needs_verifier,
            modality=f.modality,
            router_type="rule",
            features=f,
            route_confidence=0.80,
        )


class LearnedComplexityEstimator:
    """Multi-head learned router (Dense MiniLM + TF-IDF + handcrafted features)."""

    def __init__(
        self,
        model_path: str | Path = "results/learned_router.pkl",
        variant: str = "logreg",
    ):
        self.model_path = Path(model_path)
        self.variant = variant
        self.fallback = RuleComplexityEstimator()
        self.bundle: dict[str, Any] | None = None
        if self.model_path.exists():
            with open(self.model_path, "rb") as fp:
                self.bundle = pickle.load(fp)

    @property
    def is_loaded(self) -> bool:
        return self.bundle is not None

    def _featurize(self, query: str, rule_est: ComplexityEstimate) -> np.ndarray:
        assert self.bundle is not None
        parts = [
            self.bundle["tfidf"].transform([query]).toarray(),
            self.bundle["scaler"].transform([rule_est.features.to_vector()]),
        ]
        if self.bundle.get("use_dense", False):
            enc = get_dense_encoder(self.bundle.get("dense_model", "sentence-transformers/all-MiniLM-L6-v2"))
            if enc is not None:
                parts.append(enc.encode([query], normalize_embeddings=True))
            else:
                parts.append(np.zeros((1, int(self.bundle.get("dense_dim", 384))), dtype=np.float32))
        return np.hstack(parts)

    def estimate(self, query: str, has_image: bool = False) -> ComplexityEstimate:
        rule_est = self.fallback.estimate(query, has_image=has_image)
        if self.bundle is None:
            return rule_est

        models = self.bundle.get("tier_models", {})
        clf = models.get(self.variant) or self.bundle.get("classifier")
        if clf is None:
            return rule_est

        x = self._featurize(query, rule_est)
        tier = int(clf.predict(x)[0])
        probs = clf.predict_proba(x)[0] if hasattr(clf, "predict_proba") else [0.33, 0.34, 0.33]
        classes = list(getattr(clf, "classes_", [1, 2, 3]))
        p3 = float(probs[classes.index(3)]) if 3 in classes else 0.0
        p2 = float(probs[classes.index(2)]) if 2 in classes else 0.0
        route_conf = float(max(probs))

        # Predict auxiliary heads if trained
        needs_retrieval = rule_est.needs_retrieval
        tool_choice = rule_est.tool_choice
        needs_verifier = (tier == 3) or rule_est.needs_verifier

        ret_clf = self.bundle.get("retrieval_clf")
        if ret_clf is not None:
            needs_retrieval = bool(ret_clf.predict(x)[0]) or rule_est.needs_retrieval

        tool_clf = self.bundle.get("tool_clf")
        if tool_clf is not None:
            pred_tool = str(tool_clf.predict(x)[0])
            tool_choice = rule_est.tool_choice if rule_est.tool_choice != "none" else pred_tool

        if has_image:
            tier = max(tier, 2)

        learned_complexity = round(min(1.0, p2 * 0.55 + p3 * 0.95), 3)
        return ComplexityEstimate(
            complexity_score=learned_complexity,
            risk_score=max(rule_est.risk_score, round(p3, 3)),
            tier=tier,
            needs_retrieval=needs_retrieval,
            tool_choice=tool_choice,
            needs_verifier=needs_verifier,
            modality=rule_est.modality,
            router_type=self.variant,
            features=rule_est.features,
            route_confidence=round(route_conf, 3),
        )
