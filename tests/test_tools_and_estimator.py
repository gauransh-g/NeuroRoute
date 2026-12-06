"""Tests for SafeCalculator, PythonSandbox, HybridKnowledgeRetriever, VisionInspector, and estimators."""

import io
from PIL import Image

from neuroroute.estimator import RuleComplexityEstimator
from neuroroute.tools import (
    HybridKnowledgeRetriever,
    PythonSandbox,
    SafeCalculator,
    VisionInspector,
)


def test_safe_calculator():
    calc = SafeCalculator()
    r1 = calc.run("What is 18.5% of 2400?")
    assert r1.success is True
    assert "444" in r1.output

    r2 = calc.run("Calculate (450 * 2) - 75")
    assert r2.success is True
    assert "825" in r2.output


def test_python_sandbox_safe_and_blocked():
    sb = PythonSandbox()
    r1 = sb.run("Compute the mean and median of 12, 18, 25, 30, 40")
    assert r1.success is True
    assert "mean=25" in r1.output

    # Multi-hop refund threshold check
    r2 = sb.run("I bought an annual plan 10 days ago and used 150,000 tokens. Am I eligible for a refund?")
    assert r2.success is True
    assert "eligible=False" in r2.output

    # Security: unsafe code must be blocked by AST validator
    blocked = sb.execute_code("import os\nprint(os.listdir('.'))")
    assert blocked.success is False
    assert "Blocked import" in blocked.output


def test_hybrid_knowledge_retriever():
    retriever = HybridKnowledgeRetriever("data/kb")
    docs, latency = retriever.search("What is the Enterprise SLA uptime policy?", top_k=3)
    assert len(docs) == 3
    assert latency > 0
    assert any("99.95%" in d.content for d in docs)
    # Verify dense embeddings loaded on this environment
    assert retriever.mode == "hybrid_dense_tfidf_rrf"


def test_vision_inspector():
    buf = io.BytesIO()
    Image.new("RGB", (64, 32), color="blue").save(buf, format="PNG")
    res = VisionInspector().inspect(buf.getvalue())
    assert res.success is True
    assert "64x32" in res.output


def test_rule_estimator_tiers():
    est = RuleComplexityEstimator()

    easy = est.estimate("What is the capital of France?")
    assert easy.tier == 1
    assert easy.needs_tool is False

    math_q = est.estimate("Calculate 15% of 840")
    assert math_q.tier == 2
    assert math_q.needs_tool is True

    rag_q = est.estimate("What is our data retention policy for Enterprise plans?")
    assert rag_q.needs_retrieval is True
    assert rag_q.tier >= 2

    high_risk = est.estimate(
        "Analyze the medical compliance and HIPAA security trade-offs for our production outage architecture."
    )
    assert high_risk.tier == 3
    assert high_risk.needs_verifier is True
