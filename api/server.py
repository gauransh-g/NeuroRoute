"""FastAPI microservice exposing NeuroRoute as a drop-in adaptive inference API."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from neuroroute.pipeline import NeuroRoutePipeline


ROOT = Path(__file__).resolve().parent.parent
app = FastAPI(
    title="NeuroRoute Inference API",
    version="2.0.0",
    description="Self-Optimizing AI Inference Architecture (SNH-AI-02)",
)

_PIPELINES: dict[str, NeuroRoutePipeline] = {}


def get_pipeline(profile: str = "mock") -> NeuroRoutePipeline:
    if profile not in _PIPELINES:
        _PIPELINES[profile] = NeuroRoutePipeline(
            config_path=ROOT / "config.yaml",
            profile_override=profile,
            learned_model_path=ROOT / "results" / "learned_router.pkl",
        )
    return _PIPELINES[profile]


class InferRequest(BaseModel):
    query: str = Field(..., min_length=1)
    profile: str = Field(default="mock")
    router_mode: str = Field(default="logreg", description="rule | logreg | gbdt | mlp")
    budget_usd: float = Field(default=0.02, ge=0.0001)
    budget_ms: float = Field(default=15000.0, ge=100.0)
    confidence_threshold: float = Field(default=0.72, ge=0.1, le=0.99)
    image_base64: str | None = None
    image_mime: str = "image/png"


@app.get("/health")
def health() -> dict[str, Any]:
    pipe = get_pipeline("mock")
    return {
        "status": "ok",
        "retriever_mode": pipe.retriever.mode,
        "kb_docs": len(pipe.retriever.docs),
        "learned_router_loaded": pipe._get_estimator("logreg").is_loaded,
    }


@app.post("/v1/infer")
def infer(req: InferRequest) -> dict[str, Any]:
    try:
        pipe = get_pipeline(req.profile)
        img_bytes = base64.b64decode(req.image_base64) if req.image_base64 else None
        trace = pipe.run(
            query=req.query,
            router_mode=req.router_mode,
            budget_usd=req.budget_usd,
            budget_ms=req.budget_ms,
            confidence_threshold=req.confidence_threshold,
            image_bytes=img_bytes,
            image_mime=req.image_mime,
        )
        return trace.to_dict()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
