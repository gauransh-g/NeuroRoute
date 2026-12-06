"""End-to-end V2 tests for NeuroRoute DAG pipeline, Python sandbox, vision, and escalation."""

import io
from PIL import Image

from neuroroute.pipeline import NeuroRoutePipeline


def test_end_to_end_dag_and_escalation():
    pipe = NeuroRoutePipeline(profile_override="mock")

    # 1. Tier 1: Easy factual
    t1 = pipe.run("What is the capital of France?", router_mode="rule")
    assert t1.tier == 1
    assert "Paris" in t1.final_answer
    assert t1.escalated is False
    assert t1.total_latency_ms < 450

    # 2. Tier 2: Calculator tool
    t2 = pipe.run("What is 20% of 500?", router_mode="rule")
    assert t2.tier >= 2
    assert "100" in t2.final_answer
    assert any(s.node_type == "tool" and s.component == "calculator" for s in t2.steps)

    # 3. Tier 2 Multi-hop DAG: Hybrid RAG -> Python Sandbox -> Medium LLM
    t_multihop = pipe.run(
        "I bought an annual Growth plan 10 days ago and used 150,000 tokens. Am I eligible for a refund?",
        router_mode="rule",
    )
    assert any(s.node_type == "retriever" for s in t_multihop.steps)
    assert any(s.node_type == "tool" and s.component == "python_sandbox" for s in t_multihop.steps)
    assert ("retriever_kb", "tool_python") in t_multihop.plan_edges
    assert "not eligible" in t_multihop.final_answer.lower() or "eligible=false" in t_multihop.final_answer.lower()

    # 4. Tier 3: High-risk with cross-model verifier
    t3 = pipe.run(
        "Compare the HIPAA compliance and security trade-offs for our production outage architecture.",
        router_mode="rule",
    )
    assert t3.tier == 3
    assert any(s.node_type == "verifier" for s in t3.steps)


def test_vision_modality_routing():
    pipe = NeuroRoutePipeline(profile_override="mock")
    buf = io.BytesIO()
    Image.new("RGB", (128, 64), color="green").save(buf, format="PNG")
    tv = pipe.run("Summarize this architecture diagram.", image_bytes=buf.getvalue(), router_mode="rule")
    assert tv.modality == "vision"
    assert any(s.node_type == "vision" for s in tv.steps)
    assert "128x64" in tv.final_answer


def test_budget_slider_clamps_routing():
    pipe = NeuroRoutePipeline(profile_override="mock")
    tight = pipe.run(
        "Compare the HIPAA compliance and security trade-offs for our production outage architecture.",
        router_mode="rule",
        budget_ms=300.0,
        budget_usd=0.0002,
    )
    assert tight.tier == 1
    assert tight.stop_reason in ("budget_exhausted", "confidence_met")
