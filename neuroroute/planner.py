"""Dynamic Model/Tool DAG generator for NeuroRoute."""

from __future__ import annotations

from dataclasses import dataclass, field

from neuroroute.estimator import ComplexityEstimate


@dataclass
class PlanNode:
    node_id: str
    node_type: str  # vision | retriever | tool | llm | verifier
    component: str  # vision_inspector | kb_hybrid | calculator | python_sandbox | small | medium | large | verifier
    description: str
    depends_on: list[str] = field(default_factory=list)


@dataclass
class BudgetConfig:
    max_cost_usd: float = 0.02
    max_latency_ms: float = 15000.0
    max_steps: int = 7
    confidence_threshold: float = 0.72


@dataclass
class ExecutionPlan:
    tier: int
    nodes: list[PlanNode] = field(default_factory=list)
    budget_constrained: bool = False
    note: str = ""

    @property
    def node_ids(self) -> list[str]:
        return [n.node_id for n in self.nodes]

    @property
    def edges(self) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        for n in self.nodes:
            for dep in n.depends_on:
                out.append((dep, n.node_id))
        return out


class PlanGenerator:
    """Builds a dynamic Model/Tool DAG per query with sequential dependencies & budget clamping."""

    def build_plan(
        self,
        estimate: ComplexityEstimate,
        budget: BudgetConfig,
        has_image: bool = False,
        critique: str = "",
    ) -> ExecutionPlan:
        tier = estimate.tier
        constrained = False
        note = ""

        # Budget-aware clamping so the budget slider visibly alters graph topology
        if budget.max_latency_ms < 420 or budget.max_cost_usd < 0.0003:
            if tier > 1:
                tier = 1
                constrained = True
                note = "Clamped to Tier 1 due to strict latency/cost budget."
        elif budget.max_latency_ms < 1400 or budget.max_cost_usd < 0.0025:
            if tier == 3:
                tier = 2
                constrained = True
                note = "Clamped from Tier 3 to Tier 2 due to budget cap."

        nodes: list[PlanNode] = []
        upstream_ids: list[str] = []

        # Optional Vision branch
        if has_image or estimate.modality == "vision":
            if has_image:
                nodes.append(
                    PlanNode(
                        node_id="vision_inspector",
                        node_type="vision",
                        component="vision_inspector",
                        description="Extract verified image properties",
                    )
                )
                upstream_ids.append("vision_inspector")

        # Tier 1: Fast small model (plus optional calculator if ultra-cheap math)
        if tier == 1 and not critique and not has_image:
            if estimate.tool_choice == "calculator":
                nodes.append(
                    PlanNode(
                        node_id="tool_calc",
                        node_type="tool",
                        component="calculator",
                        description="Safe AST arithmetic",
                    )
                )
                upstream_ids.append("tool_calc")
            nodes.append(
                PlanNode(
                    node_id="llm_small",
                    node_type="llm",
                    component="small",
                    description="Fast small model inference",
                    depends_on=list(upstream_ids),
                )
            )
            return ExecutionPlan(tier=1, nodes=nodes[: budget.max_steps], budget_constrained=constrained, note=note)

        # Tier 2 or Tier 3: build true sequential DAG
        if (
            estimate.needs_retrieval
            or (tier == 2 and estimate.tool_choice == "none")
            or tier == 3
            or bool(critique)
        ):
            nodes.append(
                PlanNode(
                    node_id="retriever_kb",
                    node_type="retriever",
                    component="kb_hybrid",
                    description="Hybrid Dense + TF-IDF RRF KB search",
                )
            )
            upstream_ids.append("retriever_kb")

        # Tool node can depend on retriever_kb (sequential RAG -> Python Sandbox!)
        if estimate.tool_choice == "python_sandbox":
            deps = ["retriever_kb"] if "retriever_kb" in upstream_ids else []
            nodes.append(
                PlanNode(
                    node_id="tool_python",
                    node_type="tool",
                    component="python_sandbox",
                    description="Restricted AST Python computation",
                    depends_on=deps,
                )
            )
            upstream_ids.append("tool_python")
        elif estimate.tool_choice == "calculator":
            nodes.append(
                PlanNode(
                    node_id="tool_calc",
                    node_type="tool",
                    component="calculator",
                    description="Safe AST arithmetic",
                )
            )
            upstream_ids.append("tool_calc")

        if has_image:
            llm_role = "vision"
            llm_id = "llm_vision"
            llm_desc = "Multimodal Vision LLM synthesis"
        elif tier == 3 or bool(critique):
            llm_role = "large"
            llm_id = "llm_large"
            llm_desc = "Large LLM reasoning" + (" (critique repair)" if critique else "")
        else:
            llm_role = "medium"
            llm_id = "llm_medium"
            llm_desc = "Medium LLM grounded synthesis"

        nodes.append(
            PlanNode(
                node_id=llm_id,
                node_type="llm",
                component=llm_role,
                description=llm_desc,
                depends_on=list(upstream_ids),
            )
        )

        # Cross-model verification on Tier 3 (unless budget forbids)
        if (tier == 3 or estimate.needs_verifier) and not constrained:
            nodes.append(
                PlanNode(
                    node_id="verifier_judge",
                    node_type="verifier",
                    component="verifier",
                    description="Cross-model verification judge",
                    depends_on=[llm_id] + (["retriever_kb"] if "retriever_kb" in upstream_ids else []),
                )
            )

        return ExecutionPlan(
            tier=tier,
            nodes=nodes[: budget.max_steps],
            budget_constrained=constrained,
            note=note,
        )
