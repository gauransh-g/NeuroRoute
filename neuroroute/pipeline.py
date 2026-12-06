"""End-to-end NeuroRoute DAG pipeline with critique-guided escalation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from neuroroute.confidence import ConfidenceEstimator
from neuroroute.escalation import EscalationPolicy
from neuroroute.estimator import (
    ComplexityEstimate,
    LearnedComplexityEstimator,
    RuleComplexityEstimator,
)
from neuroroute.executor import GraphExecutor
from neuroroute.planner import BudgetConfig, ExecutionPlan, PlanGenerator, PlanNode
from neuroroute.providers import ProviderRegistry, load_config
from neuroroute.tools import (
    HybridKnowledgeRetriever,
    PythonSandbox,
    SafeCalculator,
    VisionInspector,
)
from neuroroute.tracker import ExecutionTrace


class NeuroRoutePipeline:
    """Self-optimizing adaptive inference DAG pipeline."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        profile_override: str | None = None,
        learned_model_path: str | Path = "results/learned_router.pkl",
    ):
        self.config = load_config(config_path)
        self.registry = ProviderRegistry(self.config, profile_override=profile_override)
        ret_cfg = self.config.get("retrieval", {})
        self.retriever = HybridKnowledgeRetriever(
            kb_dir=ret_cfg.get("kb_dir", "data/kb"),
            dense_model=ret_cfg.get("dense_model", "sentence-transformers/all-MiniLM-L6-v2"),
        )
        self.calculator = SafeCalculator()
        self.python_sandbox = PythonSandbox()
        self.vision_inspector = VisionInspector()
        self.confidence_estimator = ConfidenceEstimator()
        self.executor = GraphExecutor(
            registry=self.registry,
            retriever=self.retriever,
            calculator=self.calculator,
            python_sandbox=self.python_sandbox,
            vision_inspector=self.vision_inspector,
            confidence_estimator=self.confidence_estimator,
            top_k=int(ret_cfg.get("top_k", 3)),
        )
        self.rule_estimator = RuleComplexityEstimator()
        self.learned_model_path = learned_model_path
        self._learned_cache: dict[str, LearnedComplexityEstimator] = {}
        self.planner = PlanGenerator()
        self.escalation_policy = EscalationPolicy()

    def _get_estimator(self, router_mode: str):
        if router_mode == "rule":
            return self.rule_estimator
        variant = "logreg" if router_mode == "learned" else router_mode
        if variant not in self._learned_cache:
            self._learned_cache[variant] = LearnedComplexityEstimator(
                self.learned_model_path, variant=variant
            )
        est = self._learned_cache[variant]
        return est if est.is_loaded else self.rule_estimator

    def run(
        self,
        query: str,
        router_mode: str = "logreg",
        budget_usd: float | None = None,
        budget_ms: float | None = None,
        max_steps: int | None = None,
        confidence_threshold: float | None = None,
        image_bytes: bytes | None = None,
        image_mime: str = "image/png",
    ) -> ExecutionTrace:
        routing_cfg = self.config.get("routing", {})
        budget = BudgetConfig(
            max_cost_usd=budget_usd if budget_usd is not None else float(routing_cfg.get("default_budget_usd", 0.02)),
            max_latency_ms=budget_ms if budget_ms is not None else float(routing_cfg.get("default_budget_ms", 4500.0)),
            max_steps=max_steps if max_steps is not None else int(routing_cfg.get("default_max_steps", 7)),
            confidence_threshold=(
                confidence_threshold
                if confidence_threshold is not None
                else float(routing_cfg.get("confidence_threshold", 0.72))
            ),
        )

        has_image = image_bytes is not None
        estimator = self._get_estimator(router_mode)
        estimate: ComplexityEstimate = estimator.estimate(query, has_image=has_image)

        trace = ExecutionTrace(
            query=query,
            complexity_score=estimate.complexity_score,
            risk_score=estimate.risk_score,
            tier=estimate.tier,
            initial_tier=estimate.tier,
            router_type=estimate.router_type,
            modality=estimate.modality,
        )

        current_estimate = estimate
        prior_critique = ""
        rounds = 0

        while rounds < 3:
            rounds += 1
            plan = self.planner.build_plan(
                current_estimate, budget, has_image=has_image, critique=prior_critique
            )
            trace.tier = plan.tier
            outcome = self.executor.execute_plan(
                query=query,
                plan=plan,
                trace=trace,
                self_consistency=(plan.tier == 1),
                image_bytes=image_bytes,
                image_mime=image_mime,
                prior_critique=prior_critique,
            )
            if rounds == 1:
                trace.initial_answer = outcome.answer

            trace.confidence = outcome.confidence
            trace.confidence_signals = outcome.confidence_signals
            trace.final_answer = outcome.answer
            if outcome.critique:
                trace.critiques.append(outcome.critique)

            decision = self.escalation_policy.decide(
                current_tier=plan.tier,
                confidence=outcome.confidence,
                trace=trace,
                budget=budget,
            )
            if not decision.should_escalate or decision.next_tier is None:
                trace.stop_reason = decision.stop_reason
                break

            trace.escalated = True
            trace.escalation_reason = decision.reason
            prior_critique = outcome.critique or f"Low confidence ({outcome.confidence:.2f})"

            # Detect missing tool or retrieval when escalating
            needs_py = current_estimate.tool_choice == "python_sandbox" or (
                self.python_sandbox.synthesize_code(query) is not None
            )
            needs_calc = (not needs_py) and (
                current_estimate.tool_choice == "calculator"
                or self.calculator.extract_expression(query) is not None
            )
            tool_choice = "python_sandbox" if needs_py else ("calculator" if needs_calc else "none")

            current_estimate = ComplexityEstimate(
                complexity_score=current_estimate.complexity_score,
                risk_score=current_estimate.risk_score,
                tier=decision.next_tier,
                needs_retrieval=True,
                tool_choice=tool_choice,
                needs_verifier=(decision.next_tier == 3),
                modality=current_estimate.modality,
                router_type=current_estimate.router_type,
                features=current_estimate.features,
            )

        return trace

    def run_fixed_baseline(
        self, query: str, mode: str = "large_verify", image_bytes: bytes | None = None
    ) -> ExecutionTrace:
        """Runs a fixed non-adaptive pipeline (small, large, large_verify)."""
        trace = ExecutionTrace(
            query=query,
            complexity_score=1.0 if "large" in mode else 0.0,
            risk_score=1.0 if "verify" in mode else 0.0,
            tier=3 if "large" in mode else 1,
            initial_tier=3 if "large" in mode else 1,
            router_type=f"fixed_{mode}",
        )
        nodes: list[PlanNode] = []
        if mode == "small":
            nodes = [PlanNode("llm_small", "llm", "small", "Fixed small model")]
        elif mode == "large":
            nodes = [PlanNode("llm_large", "llm", "large", "Fixed large model")]
        elif mode == "large_verify":
            nodes = [
                PlanNode("retriever_kb", "retriever", "kb_hybrid", "Fixed retrieval"),
                PlanNode("llm_large", "llm", "large", "Fixed large model", depends_on=["retriever_kb"]),
                PlanNode("verifier_judge", "verifier", "verifier", "Fixed verifier", depends_on=["llm_large", "retriever_kb"]),
            ]
        else:
            raise ValueError(f"Unknown baseline mode: {mode}")

        plan = ExecutionPlan(tier=trace.tier, nodes=nodes)
        outcome = self.executor.execute_plan(
            query=query, plan=plan, trace=trace, image_bytes=image_bytes
        )
        trace.initial_answer = outcome.answer
        trace.confidence = outcome.confidence
        trace.confidence_signals = outcome.confidence_signals
        trace.final_answer = outcome.answer
        trace.stop_reason = "fixed_pipeline"
        return trace


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "What is the Enterprise SLA uptime policy?"
    pipe = NeuroRoutePipeline()
    result = pipe.run(q)
    print(json.dumps(result.to_dict(), indent=2))
