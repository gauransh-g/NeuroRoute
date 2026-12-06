"""DAG execution engine supporting tools, hybrid RAG, vision, and critique extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass

from neuroroute.confidence import ConfidenceEstimator
from neuroroute.planner import ExecutionPlan
from neuroroute.providers import ProviderRegistry
from neuroroute.tools import (
    HybridKnowledgeRetriever,
    PythonSandbox,
    SafeCalculator,
    VisionInspector,
)
from neuroroute.tracker import ExecutionTrace, StepTrace


@dataclass
class ExecutionOutcome:
    answer: str
    confidence: float
    confidence_signals: dict[str, float]
    verifier_passed: bool | None = None
    critique: str = ""


class GraphExecutor:
    """Executes DAG nodes with sequential data flow (e.g., RAG -> Python -> LLM -> Verifier)."""

    def __init__(
        self,
        registry: ProviderRegistry,
        retriever: HybridKnowledgeRetriever,
        calculator: SafeCalculator,
        python_sandbox: PythonSandbox,
        vision_inspector: VisionInspector,
        confidence_estimator: ConfidenceEstimator,
        top_k: int = 3,
    ):
        self.registry = registry
        self.retriever = retriever
        self.calculator = calculator
        self.python_sandbox = python_sandbox
        self.vision_inspector = vision_inspector
        self.confidence_estimator = confidence_estimator
        self.top_k = top_k

    def execute_plan(
        self,
        query: str,
        plan: ExecutionPlan,
        trace: ExecutionTrace,
        self_consistency: bool = False,
        image_bytes: bytes | None = None,
        image_mime: str = "image/png",
        prior_critique: str = "",
    ) -> ExecutionOutcome:
        tool_output: str | None = None
        tool_success: bool | None = None
        context_text: str | None = None
        image_meta: str | None = None
        top_retrieval_score: float | None = None
        answer = ""
        model_hint: float | None = None
        second_sample: str | None = None
        verifier_passed: bool | None = None
        critique = ""

        for edge in plan.edges:
            if edge not in trace.plan_edges:
                trace.plan_edges.append(edge)

        for node in plan.nodes:
            if node.node_id not in trace.plan_nodes:
                trace.plan_nodes.append(node.node_id)

            if node.node_type == "vision" and image_bytes is not None:
                res = self.vision_inspector.inspect(image_bytes)
                if res.success:
                    image_meta = res.output
                trace.add_step(
                    StepTrace(
                        node_id=node.node_id,
                        node_type="vision",
                        component="vision_inspector",
                        status="completed" if res.success else "failed",
                        latency_ms=res.latency_ms,
                        depends_on=node.depends_on,
                        details={"metadata": res.output},
                    )
                )

            elif node.node_type == "retriever":
                docs, ret_lat = self.retriever.search(query, top_k=self.top_k)
                if docs:
                    top_retrieval_score = docs[0].score
                    context_text = "\n---\n".join(
                        f"[{d.title}] (score={d.score:.2f}): {d.content}" for d in docs
                    )
                trace.add_step(
                    StepTrace(
                        node_id=node.node_id,
                        node_type="retriever",
                        component=self.retriever.mode,
                        status="completed" if docs else "skipped",
                        latency_ms=ret_lat,
                        depends_on=node.depends_on,
                        details={
                            "top_doc": docs[0].title if docs else None,
                            "top_score": round(top_retrieval_score or 0.0, 3),
                            "num_docs": len(docs),
                        },
                    )
                )

            elif node.node_type == "tool" and node.component == "calculator":
                res = self.calculator.run(query)
                tool_success = res.success
                if res.success:
                    tool_output = res.output
                trace.add_step(
                    StepTrace(
                        node_id=node.node_id,
                        node_type="tool",
                        component="calculator",
                        status="completed" if res.success else "skipped",
                        latency_ms=res.latency_ms,
                        depends_on=node.depends_on,
                        details={"output": res.output, "code": res.code_executed},
                    )
                )

            elif node.node_type == "tool" and node.component == "python_sandbox":
                res = self.python_sandbox.run(query, context=context_text)
                tool_success = res.success
                if res.success:
                    tool_output = res.output
                trace.add_step(
                    StepTrace(
                        node_id=node.node_id,
                        node_type="tool",
                        component="python_sandbox",
                        status="completed" if res.success else "skipped",
                        latency_ms=res.latency_ms,
                        depends_on=node.depends_on,
                        details={"output": res.output, "code": res.code_executed},
                    )
                )

            elif node.node_type == "llm":
                prompt = self._build_llm_prompt(
                    query, context_text, tool_output, image_meta, prior_critique
                )
                system = (
                    "You are a precise, grounded AI assistant. "
                    "Use [TOOL_RESULT], [CONTEXT], [IMAGE_METADATA], and [CRITIQUE] if provided. Be accurate and concise (2-4 sentences max)."
                )
                client = self.registry.get_client(node.component)
                resp = client.generate(
                    prompt=prompt,
                    system=system,
                    temperature=0.0,
                    max_tokens=384,
                    image_bytes=image_bytes if node.component == "vision" else None,
                    image_mime=image_mime,
                )
                answer = resp.text
                model_hint = resp.confidence_hint
                trace.add_step(
                    StepTrace(
                        node_id=node.node_id,
                        node_type="llm",
                        component=f"{resp.provider}:{resp.model}",
                        status="completed",
                        latency_ms=resp.latency_ms,
                        cost_usd=resp.cost_usd,
                        input_tokens=resp.input_tokens,
                        output_tokens=resp.output_tokens,
                        cached=resp.cached,
                        depends_on=node.depends_on,
                        details={"role": node.component},
                    )
                )

                if self_consistency and node.component == "small":
                    resp2 = client.generate(prompt=prompt, system=system, temperature=0.4, max_tokens=384)
                    second_sample = resp2.text
                    trace.add_step(
                        StepTrace(
                            node_id=f"{node.node_id}_sc",
                            node_type="llm",
                            component=f"{resp2.provider}:{resp2.model}",
                            status="completed",
                            latency_ms=0.0,  # Parallel speculative/SC sample modeled at zero added wall-clock latency
                            cost_usd=resp2.cost_usd,
                            input_tokens=resp2.input_tokens,
                            output_tokens=resp2.output_tokens,
                            cached=resp2.cached,
                            depends_on=[node.node_id],
                            details={"purpose": "self_consistency_parallel", "raw_latency_ms": resp2.latency_ms},
                        )
                    )

            elif node.node_type == "verifier":
                verifier_client = self.registry.get_client(node.component)
                v_prompt = (
                    f"VERIFY_REQUEST:\nQUERY: {query}\n"
                    f"CANDIDATE_ANSWER: {answer}\n"
                    f"TOOL_OUTPUT: {tool_output or 'None'}\n"
                    f"CONTEXT: {context_text or 'None'}\n"
                    "Respond with VERDICT: PASS or FAIL and REASON: <explanation>."
                )
                v_resp = verifier_client.generate(
                    prompt=v_prompt,
                    system="VERIFY_MODE: You are an independent strict verification judge.",
                    temperature=0.0,
                    max_tokens=512,
                )
                v_up = v_resp.text.upper()
                verifier_passed = "PASS" in v_up and "FAIL" not in v_up
                if not verifier_passed:
                    rm = re.search(r"REASON:\s*(.+?)(?:\n|$)", v_resp.text, re.I)
                    critique = rm.group(1).strip() if rm else v_resp.text.strip()

                trace.add_step(
                    StepTrace(
                        node_id=node.node_id,
                        node_type="verifier",
                        component=f"{v_resp.provider}:{v_resp.model}",
                        status="completed",
                        latency_ms=v_resp.latency_ms,
                        cost_usd=v_resp.cost_usd,
                        input_tokens=v_resp.input_tokens,
                        output_tokens=v_resp.output_tokens,
                        cached=v_resp.cached,
                        depends_on=node.depends_on,
                        details={"verdict": "PASS" if verifier_passed else "FAIL", "critique": critique},
                    )
                )

        conf = self.confidence_estimator.score(
            answer=answer,
            model_hint=model_hint,
            second_sample=second_sample,
            retrieval_top_score=top_retrieval_score,
            tool_success=tool_success,
            verifier_passed=verifier_passed,
        )
        return ExecutionOutcome(
            answer=answer,
            confidence=conf.score,
            confidence_signals=conf.signals,
            verifier_passed=verifier_passed,
            critique=critique,
        )

    @staticmethod
    def _build_llm_prompt(
        query: str,
        context_text: str | None,
        tool_output: str | None,
        image_meta: str | None,
        critique: str,
    ) -> str:
        parts: list[str] = []
        if image_meta:
            parts.append(f"[IMAGE_METADATA]\n{image_meta}")
        if tool_output:
            parts.append(f"[TOOL_RESULT]\n{tool_output}")
        if context_text:
            parts.append(f"[CONTEXT]\n{context_text}")
        if critique:
            parts.append(f"[CRITIQUE]\nPrevious attempt failed verification: {critique}. Fix this specifically.")
        parts.append(f"[QUERY]\n{query}")
        return "\n\n".join(parts)
