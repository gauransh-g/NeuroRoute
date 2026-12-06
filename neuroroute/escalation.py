"""Budget-bounded automatic escalation policy."""

from __future__ import annotations

from dataclasses import dataclass

from neuroroute.planner import BudgetConfig
from neuroroute.tracker import ExecutionTrace


@dataclass
class EscalationDecision:
    should_escalate: bool
    next_tier: int | None
    reason: str
    stop_reason: str


class EscalationPolicy:
    """Decides whether to ACCEPT the current answer or ESCALATE to a higher tier."""

    def decide(
        self,
        current_tier: int,
        confidence: float,
        trace: ExecutionTrace,
        budget: BudgetConfig,
    ) -> EscalationDecision:
        if confidence >= budget.confidence_threshold:
            return EscalationDecision(
                should_escalate=False,
                next_tier=None,
                reason="",
                stop_reason="confidence_met",
            )

        if current_tier >= 3:
            return EscalationDecision(
                should_escalate=False,
                next_tier=None,
                reason="Already at maximum Tier 3.",
                stop_reason="max_tier_reached",
            )

        if (
            trace.total_cost_usd >= budget.max_cost_usd
            or trace.total_latency_ms >= budget.max_latency_ms
            or len(trace.steps) >= budget.max_steps
        ):
            return EscalationDecision(
                should_escalate=False,
                next_tier=None,
                reason="Per-query budget exhausted before escalation.",
                stop_reason="budget_exhausted",
            )

        next_tier = current_tier + 1
        return EscalationDecision(
            should_escalate=True,
            next_tier=next_tier,
            reason=f"Confidence {confidence:.2f} < threshold {budget.confidence_threshold:.2f}; escalating Tier {current_tier} -> Tier {next_tier}.",
            stop_reason="escalating",
        )
