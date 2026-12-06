"""Cost, latency, token, and DAG execution graph tracking for NeuroRoute."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class StepTrace:
    node_id: str
    node_type: str  # llm | retriever | tool | verifier | vision
    component: str
    status: str  # completed | skipped | failed
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cached: bool = False
    depends_on: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExecutionTrace:
    query: str
    complexity_score: float = 0.0
    risk_score: float = 0.0
    tier: int = 1
    initial_tier: int = 1
    router_type: str = "rule"
    modality: str = "text"
    plan_nodes: list[str] = field(default_factory=list)
    plan_edges: list[tuple[str, str]] = field(default_factory=list)
    steps: list[StepTrace] = field(default_factory=list)
    total_cost_usd: float = 0.0
    total_latency_ms: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    confidence: float = 0.0
    confidence_signals: dict[str, float] = field(default_factory=dict)
    escalated: bool = False
    escalation_reason: str = ""
    critiques: list[str] = field(default_factory=list)
    initial_answer: str = ""
    stop_reason: str = "confidence_met"
    final_answer: str = ""

    def add_step(self, step: StepTrace) -> None:
        self.steps.append(step)
        self.total_cost_usd += step.cost_usd
        self.total_latency_ms += step.latency_ms
        self.total_input_tokens += step.input_tokens
        self.total_output_tokens += step.output_tokens

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["total_tokens"] = self.total_tokens
        return data
