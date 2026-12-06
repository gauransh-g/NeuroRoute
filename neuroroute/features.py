"""Query feature extraction for multi-axis complexity, risk, tool, and modality routing."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass


MATH_KEYWORDS = {
    "calculate", "compute", "sum", "total", "percentage", "percent",
    "divide", "multiply", "average", "ratio", "discount", "interest",
    "sqrt", "equation", "solve", "annual", "monthly", "tax", "gst",
}

PYTHON_KEYWORDS = {
    "mean", "median", "stdev", "std", "variance", "compound", "grow",
    "eligible", "eligibility", "threshold", "compare", "python", "statistics",
    "discount", "tax", "gst", "annual", "yearly",
}

RETRIEVAL_KEYWORDS = {
    "policy", "sla", "uptime", "pricing", "tier", "quota", "retention",
    "refund", "warranty", "protocol", "neuroroute", "spectov", "document",
    "guideline", "handbook", "compliance", "audit", "limit", "onboarding",
    "support", "escalation", "incident", "backup", "encryption", "latency",
    "endpoint", "api", "rate", "schedule", "deadline", "starter", "growth",
    "enterprise", "pro", "plan", "baa", "rto", "rpo", "frankfurt", "gdpr", "hipaa",
}

HIGH_RISK_KEYWORDS = {
    "medical", "dosage", "diagnosis", "legal", "contract", "liability",
    "compliance", "gdpr", "hipaa", "security", "vulnerability", "exploit",
    "production", "outage", "financial", "investment", "verify", "critical",
    "high-risk", "trade-off", "tradeoff", "compare", "architecture", "prove",
    "adversarial", "breach", "injection",
}

MULTI_STEP_KEYWORDS = {
    "and then", "step by step", "compare", "contrast", "analyze", "evaluate",
    "design", "explain why", "implications", "if and only if", "multi-step",
    "am i eligible", "how much", "assuming",
}

VISION_KEYWORDS = {"image", "photo", "screenshot", "picture", "diagram", "chart", "ocr"}
AUDIO_KEYWORDS = {"audio", "voice", "speech", "recording", "transcript", "podcast"}


@dataclass
class QueryFeatures:
    word_count: int
    char_count: int
    question_marks: int
    number_count: int
    has_numbers: bool
    has_math_expr: bool
    has_code_markers: bool
    math_kw_hits: int
    python_kw_hits: int
    retrieval_kw_hits: int
    high_risk_kw_hits: int
    multi_step_hits: int
    has_image: bool
    modality: str  # text | vision | audio

    def to_dict(self) -> dict:
        return asdict(self)

    def to_vector(self) -> list[float]:
        return [
            float(self.word_count),
            float(self.char_count),
            float(self.question_marks),
            float(self.number_count),
            float(self.has_numbers),
            float(self.has_math_expr),
            float(self.has_code_markers),
            float(self.math_kw_hits),
            float(self.python_kw_hits),
            float(self.retrieval_kw_hits),
            float(self.high_risk_kw_hits),
            float(self.multi_step_hits),
            float(self.has_image),
        ]


def extract_features(query: str, has_image: bool = False) -> QueryFeatures:
    q = query.strip()
    q_lower = q.lower()
    words = re.findall(r"\b\w+\b", q_lower)
    word_set = set(words)

    numbers = re.findall(r"\d+(?:[.,]\d+)?", q)
    has_numbers = len(numbers) > 0
    has_math_expr = bool(
        re.search(r"\d+\s*[\+\-\*\/\%\^]\s*\d+", q)
        or re.search(r"\d+(?:\.\d+)?\s*%\s*of\s*\d+", q_lower)
        or re.search(r"(?:sqrt|abs|log)\(", q_lower)
    )
    has_code_markers = bool(
        "```" in q or "def " in q or "class " in q or "import " in q
    )

    math_hits = len(word_set & MATH_KEYWORDS)
    python_hits = len(word_set & PYTHON_KEYWORDS)
    ret_hits = len(word_set & RETRIEVAL_KEYWORDS)
    risk_hits = len(word_set & HIGH_RISK_KEYWORDS)
    multi_hits = sum(1 for phrase in MULTI_STEP_KEYWORDS if phrase in q_lower)

    modality = "text"
    if has_image or (word_set & VISION_KEYWORDS):
        modality = "vision"
    elif word_set & AUDIO_KEYWORDS:
        modality = "audio"

    return QueryFeatures(
        word_count=len(words),
        char_count=len(q),
        question_marks=q.count("?"),
        number_count=len(numbers),
        has_numbers=has_numbers,
        has_math_expr=has_math_expr,
        has_code_markers=has_code_markers,
        math_kw_hits=math_hits,
        python_kw_hits=python_hits,
        retrieval_kw_hits=ret_hits,
        high_risk_kw_hits=risk_hits,
        multi_step_hits=multi_hits,
        has_image=has_image,
        modality=modality,
    )
