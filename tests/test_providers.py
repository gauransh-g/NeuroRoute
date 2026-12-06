"""Unit tests for the unified per-tier provider layer and execution tracker."""

from neuroroute.providers import ProviderRegistry, load_config
from neuroroute.tracker import ExecutionTrace, StepTrace


def test_mock_provider_tiers_and_cache(tmp_path):
    cfg = load_config()
    cfg["cache_dir"] = str(tmp_path / "cache")
    registry = ProviderRegistry(config=cfg, profile_override="mock")

    small = registry.get_client("small")
    large = registry.get_client("large")

    r1 = small.generate("What is the capital of France?")
    assert "Paris" in r1.text
    assert r1.cached is False
    assert r1.cost_usd > 0

    r2 = small.generate("What is the capital of France?")
    assert r2.cached is True
    assert r2.text == r1.text

    r_large = large.generate("Analyze security trade-offs in distributed consensus.")
    assert r_large.role == "large"
    assert r_large.latency_ms > r1.latency_ms


def test_execution_trace_aggregation():
    trace = ExecutionTrace(query="test")
    trace.add_step(
        StepTrace(
            node_id="n1",
            node_type="llm",
            component="mock-small-v2",
            status="completed",
            latency_ms=110.0,
            cost_usd=0.0001,
            input_tokens=10,
            output_tokens=20,
        )
    )
    trace.add_step(
        StepTrace(
            node_id="n2",
            node_type="verifier",
            component="mock-verifier-v2",
            status="completed",
            latency_ms=400.0,
            cost_usd=0.001,
            input_tokens=30,
            output_tokens=15,
        )
    )
    assert trace.total_tokens == 75
    assert round(trace.total_cost_usd, 4) == 0.0011
    assert trace.total_latency_ms == 510.0
