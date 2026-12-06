"""Unified per-tier LLM provider layer with caching, rate-limit backoff, and multimodal support."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx
import yaml

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass
class ModelResponse:
    text: str
    model: str
    provider: str
    role: str  # small | medium | large | verifier | vision
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    confidence_hint: float | None = None
    cached: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DiskCache:
    """SHA-256 JSON cache for deterministic and cheap reruns."""

    def __init__(self, cache_dir: str | Path = ".cache/llm", enabled: bool = True):
        self.cache_dir = Path(cache_dir)
        self.enabled = enabled
        if self.enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _key_path(self, key_payload: dict[str, Any]) -> Path:
        raw = json.dumps(key_payload, sort_keys=True, ensure_ascii=False)
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def get(self, key_payload: dict[str, Any]) -> ModelResponse | None:
        if not self.enabled:
            return None
        path = self._key_path(key_payload)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            data["cached"] = True
            return ModelResponse(**data)
        except Exception:
            return None

    def set(self, key_payload: dict[str, Any], response: ModelResponse) -> None:
        if not self.enabled:
            return
        path = self._key_path(key_payload)
        payload = response.to_dict()
        payload["cached"] = False
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _estimate_tokens(text: str) -> int:
    return max(1, int(len(text.split()) * 1.35))


def _compute_cost(input_tokens: int, output_tokens: int, pricing_cfg: dict[str, Any]) -> float:
    in_rate = float(pricing_cfg.get("input", 0.0001))
    out_rate = float(pricing_cfg.get("output", 0.0002))
    return round((input_tokens / 1000.0) * in_rate + (output_tokens / 1000.0) * out_rate, 8)


class BaseLLMClient:
    def __init__(
        self,
        provider_name: str,
        role: str,
        model_name: str,
        pricing_cfg: dict[str, Any],
        cache: DiskCache | None = None,
    ):
        self.provider_name = provider_name
        self.role = role
        self.model_name = model_name
        self.pricing_cfg = pricing_cfg
        self.cache = cache

    def generate(
        self,
        prompt: str,
        system: str = "",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        image_bytes: bytes | None = None,
        image_mime: str = "image/png",
    ) -> ModelResponse:
        img_hash = hashlib.sha256(image_bytes).hexdigest() if image_bytes else ""
        key_payload = {
            "provider": self.provider_name,
            "model": self.model_name,
            "role": self.role,
            "system": system,
            "prompt": prompt,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "image_hash": img_hash,
        }
        if self.cache is not None:
            cached = self.cache.get(key_payload)
            if cached is not None:
                return cached

        response = self._call_with_retry(
            prompt, system, temperature, max_tokens, image_bytes, image_mime
        )
        if self.cache is not None:
            self.cache.set(key_payload, response)
        return response

    def _call_with_retry(
        self,
        prompt: str,
        system: str,
        temperature: float,
        max_tokens: int,
        image_bytes: bytes | None,
        image_mime: str,
        max_retries: int = 10,
    ) -> ModelResponse:
        delay = 4.0
        for attempt in range(max_retries):
            try:
                resp = self._call_backend(
                    prompt, system, temperature, max_tokens, image_bytes, image_mime
                )
                if self.provider_name != "mock":
                    time.sleep(0.8)
                return resp
            except Exception as exc:
                msg = str(exc).lower()
                is_transient = any(
                    k in msg for k in ("429", "503", "rate", "quota", "timeout", "unavailable", "resource_exhausted")
                )
                if attempt == max_retries - 1 or not is_transient:
                    raise
                sleep_s = delay
                resp_obj = getattr(exc, "response", None)
                if resp_obj is not None and hasattr(resp_obj, "headers"):
                    ra = resp_obj.headers.get("retry-after") or resp_obj.headers.get("Retry-After")
                    if ra:
                        try:
                            sleep_s = max(sleep_s, float(ra) + 1.5)
                        except ValueError:
                            pass
                time.sleep(min(70.0, sleep_s))
                delay = min(65.0, delay * 1.8)
        raise RuntimeError("Unreachable retry loop")

    def _call_backend(
        self,
        prompt: str,
        system: str,
        temperature: float,
        max_tokens: int,
        image_bytes: bytes | None,
        image_mime: str,
    ) -> ModelResponse:
        raise NotImplementedError


class MockLLMClient(BaseLLMClient):
    """Deterministic offline model simulator with realistic tier capabilities & critique handling."""

    _SIMPLE_FACTS = {
        "capital of france": "Paris",
        "capital of japan": "Tokyo",
        "capital of india": "New Delhi",
        "capital of germany": "Berlin",
        "capital of italy": "Rome",
        "chemical symbol for gold": "Au",
        "chemical symbol for water": "H2O",
        "chemical symbol for sodium": "Na",
        "speed of light": "Approximately 299,792,458 meters per second.",
        "largest planet": "Jupiter",
        "smallest prime": "2",
        "boiling point of water": "100 degrees Celsius (212 degrees Fahrenheit).",
        "who wrote hamlet": "William Shakespeare",
        "who painted the mona lisa": "Leonardo da Vinci",
        "how many continents": "7 continents",
        "how many days in a leap year": "366 days",
        "http status code 404": "404 Not Found",
        "http status code 200": "200 OK",
        "cpu stand for": "Central Processing Unit",
        "ram stand for": "Random Access Memory",
        "rgb light": "Red, Green, and Blue (RGB).",
        "photosynthesis": "Carbon dioxide (CO2).",
        "freezing point of water": "0 degrees Celsius.",
        "largest on earth": "The Pacific Ocean.",
        "minutes are in one hour": "60 minutes.",
        "currency of japan": "Japanese Yen (JPY).",
        "styling web pages": "CSS (Cascading Style Sheets).",
        "url stand for": "Uniform Resource Locator.",
        "bits are in a byte": "8 bits.",
        "red planet": "Mars.",
    }

    def _call_backend(
        self,
        prompt: str,
        system: str,
        temperature: float,
        max_tokens: int,
        image_bytes: bytes | None,
        image_mime: str,
    ) -> ModelResponse:
        in_tokens = _estimate_tokens(system + " " + prompt) + (256 if image_bytes else 0)
        base_lat = float(self.pricing_cfg.get("base_latency_ms", 115.0))

        if "VERIFY_MODE" in system or prompt.startswith("VERIFY_REQUEST:"):
            text, conf = self._mock_verify(prompt)
        elif image_bytes is not None or self.role == "vision":
            text, conf = self._mock_vision(prompt, image_bytes)
        else:
            text, conf = self._mock_answer(prompt, temperature)

        out_tokens = _estimate_tokens(text)
        jitter = (abs(hash(prompt + self.role)) % 28) + out_tokens * 0.55
        latency_ms = round(base_lat + jitter, 2)
        cost = _compute_cost(in_tokens, out_tokens, self.pricing_cfg)
        return ModelResponse(
            text=text,
            model=self.model_name,
            provider="mock",
            role=self.role,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            cost_usd=cost,
            latency_ms=latency_ms,
            confidence_hint=conf,
            cached=False,
        )

    def _mock_vision(self, prompt: str, image_bytes: bytes | None) -> tuple[str, float]:
        img_meta = re.search(r"\[IMAGE_METADATA\]\s*(.+?)(?:\n\[|$)", prompt, re.S)
        meta_str = img_meta.group(1).strip() if img_meta else f"{len(image_bytes or b'')} bytes"
        return (
            f"Vision analysis completed ({meta_str}). Extracted visual context for query: {prompt.splitlines()[-1][:120]}",
            0.88,
        )

    def _mock_verify(self, prompt: str) -> tuple[str, float]:
        cand_m = re.search(r"CANDIDATE_ANSWER:\s*(.+?)(?:\n[A-Z_]+:|$)", prompt, re.S)
        ctx_m = re.search(r"CONTEXT:\s*(.+?)(?:\n[A-Z_]+:|$)", prompt, re.S)
        query_m = re.search(r"QUERY:\s*(.+?)(?:\n[A-Z_]+:|$)", prompt, re.S)
        candidate = cand_m.group(1).strip() if cand_m else ""
        context = ctx_m.group(1).strip() if ctx_m else ""
        query = query_m.group(1).strip() if query_m else ""

        c_low = candidate.lower()
        q_low = query.lower()
        has_uncertain = any(w in c_low for w in ("not sure", "might be", "approximate", "guess"))

        # Check specific policy traps: if candidate says eligible when tokens > 100,000
        if "refund" in q_low and ("150,000" in q_low or "150000" in q_low or "120,000" in q_low or "200,000" in q_low):
            if "not eligible" not in c_low and "ineligible" not in c_low and "no," not in c_low:
                return (
                    "VERDICT: FAIL\nREASON: Annual refund requires fewer than 100,000 tokens consumed; answer missed the token cap.\nCONFIDENCE: 0.28",
                    0.28,
                )

        if not candidate or has_uncertain or len(candidate) < 4:
            return (
                "VERDICT: FAIL\nREASON: Candidate answer is hedging or lacks grounded evidence.\nCONFIDENCE: 0.30",
                0.30,
            )

        if context != "None" and len(context) > 20 and "not sure" in c_low:
            return (
                "VERDICT: FAIL\nREASON: Candidate ignored retrieved KB evidence.\nCONFIDENCE: 0.32",
                0.32,
            )

        return (
            "VERDICT: PASS\nREASON: Answer satisfies numerical, policy, and contextual constraints.\nCONFIDENCE: 0.92",
            0.92,
        )

    def _mock_answer(self, prompt: str, temperature: float) -> tuple[str, float]:
        q_match = re.search(r"\[QUERY\]\s*(.+?)(?:\n\[|$)", prompt, re.S)
        raw_query = q_match.group(1).strip() if q_match else prompt
        q_lower = raw_query.lower()

        tool_match = re.search(r"\[TOOL_RESULT\]\s*(.+?)(?:\n\[|$)", prompt, re.S)
        ctx_match = re.search(r"\[CONTEXT\]\s*(.+?)(?:\n\[|$)", prompt, re.S)
        critique_match = re.search(r"\[CRITIQUE\]\s*(.+?)(?:\n\[|$)", prompt, re.S)

        tool_val = tool_match.group(1).strip() if tool_match else ""
        ctx = ctx_match.group(1).strip() if ctx_match else ""
        critique = critique_match.group(1).strip() if critique_match else ""

        # Check multi-hop refund trap explicitly when context + reasoning are present in medium/large
        if "refund" in q_lower and any(n in q_lower for n in ("150,000", "150000", "120,000", "200,000", "20 days", "21 days")):
            if self.role == "small":
                return "Yes, it might be eligible within the refund period.", 0.48
            if ctx or critique or self.role in ("medium", "large"):
                return (
                    "No, not eligible for a refund: annual refunds require both <= 14 days from purchase AND fewer than 100,000 tokens consumed.",
                    0.92,
                )

        # If critique-repair is triggered on large tier
        if critique and self.role == "large":
            return (
                f"Corrected verified response addressing critique ({critique[:80]}): Based on policy & computation: {tool_val or ctx[:200] or raw_query[:100]}",
                0.93,
            )

        # If both tool and context exist (multi-hop DAG)
        if tool_val and ctx:
            lines = [ln.strip() for ln in ctx.splitlines() if ln.strip() and not ln.startswith("---")]
            return (
                f"Combined RAG + Tool result: Computed {tool_val}. Grounded context: {' '.join(lines[:1])[:180]}",
                0.92,
            )

        if tool_val:
            if self.role == "small" and temperature > 0.2:
                return f"Calculation gives {tool_val}.", 0.86
            return f"The computed result is {tool_val}.", 0.93

        if ctx:
            lines = [ln.strip() for ln in ctx.splitlines() if ln.strip() and not ln.startswith("---")]
            snippet = " | ".join(lines[:4])[:560]
            if self.role == "large":
                return f"Verified analysis based on the knowledge base: {snippet}", 0.92
            if self.role == "small":
                return f"According to the retrieved documents: {snippet}", 0.78
            return f"Based on the knowledge base: {snippet}", 0.89

        for key, ans in self._SIMPLE_FACTS.items():
            if key in q_lower:
                return ans, 0.92 if self.role != "small" else 0.89

        # Ambiguous / trap / KB / complex queries without tools/context
        if self.role == "small":
            # Small model makes mistakes or hedges on policy/multi-step/math without tools
            if any(w in q_lower for w in ("calculate", "compute", "%", "sqrt", "average", "median", "std", "growth", "total")):
                return "I am not sure of the exact arithmetic without a calculator, approximate value only.", 0.39
            if any(
                w in q_lower
                for w in (
                    "sla", "uptime", "policy", "retention", "refund", "hipaa", "gdpr",
                    "encryption", "rto", "rpo", "pricing", "starter", "growth", "quota",
                    "warranty", "deprecation", "audit", "spectov", "neuroroute", "compare",
                    "analyze", "evaluate", "design", "prove", "security", "outage",
                    "aws", "region", "eu", "european", "retiring", "older model", "acknowledge",
                    "allowance", "exceeds", "p1", "hashes", "cached", "notice", "pinned",
                )
            ) or len(raw_query.split()) > 16:
                variant = "might be" if temperature > 0.1 else "approximate"
                return f"I am not sure, this {variant} depends on internal policy or deeper verification.", 0.41
            return f"Direct answer: {raw_query[:80]}", 0.80

        if self.role == "medium":
            return f"Structured synthesis: {raw_query[:120]}.", 0.84

        return (
            f"Verified comprehensive analysis covering constraints and trade-offs for: {raw_query[:110]}.",
            0.91,
        )


class GeminiLLMClient(BaseLLMClient):
    """Google Gemini client via google-genai SDK (supports text and multimodal image input)."""

    def _call_backend(
        self,
        prompt: str,
        system: str,
        temperature: float,
        max_tokens: int,
        image_bytes: bytes | None,
        image_mime: str,
    ) -> ModelResponse:
        from google import genai
        from google.genai import types

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set.")

        client = genai.Client(api_key=api_key)
        contents: Any = prompt
        if image_bytes is not None:
            contents = [
                types.Part.from_bytes(data=image_bytes, mime_type=image_mime),
                prompt,
            ]

        t0 = time.perf_counter()
        cfg = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
            system_instruction=system or None,
        )
        resp = client.models.generate_content(
            model=self.model_name,
            contents=contents,
            config=cfg,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        text = (resp.text or "").strip()
        usage = getattr(resp, "usage_metadata", None)
        in_tok = getattr(usage, "prompt_token_count", None) or _estimate_tokens(system + prompt)
        out_tok = getattr(usage, "candidates_token_count", None) or _estimate_tokens(text)
        cost = _compute_cost(int(in_tok), int(out_tok), self.pricing_cfg)
        return ModelResponse(
            text=text,
            model=self.model_name,
            provider="gemini",
            role=self.role,
            input_tokens=int(in_tok),
            output_tokens=int(out_tok),
            cost_usd=cost,
            latency_ms=latency_ms,
            cached=False,
        )


class OpenAICompatibleClient(BaseLLMClient):
    """Works with OpenAI, Groq, and Ollama OpenAI-compatible endpoints (including vision)."""

    def __init__(
        self,
        provider_name: str,
        role: str,
        model_name: str,
        pricing_cfg: dict[str, Any],
        base_url: str,
        api_key: str,
        cache: DiskCache | None = None,
    ):
        super().__init__(provider_name, role, model_name, pricing_cfg, cache)
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def _call_backend(
        self,
        prompt: str,
        system: str,
        temperature: float,
        max_tokens: int,
        image_bytes: bytes | None,
        image_mime: str,
    ) -> ModelResponse:
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})

        if image_bytes is not None:
            b64 = base64.b64encode(image_bytes).decode("ascii")
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:{image_mime};base64,{b64}"}},
                    ],
                }
            )
        else:
            messages.append({"role": "user", "content": prompt})

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        t0 = time.perf_counter()
        with httpx.Client(timeout=60.0) as client:
            r = client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
            r.raise_for_status()
            data = r.json()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        text = (data["choices"][0]["message"].get("content") or "").strip()
        if not text:
            text = (data["choices"][0]["message"].get("reasoning") or "").strip()
        usage = data.get("usage", {})
        in_tok = int(usage.get("prompt_tokens") or _estimate_tokens(system + prompt))
        out_tok = int(usage.get("completion_tokens") or _estimate_tokens(text))
        cost = _compute_cost(in_tok, out_tok, self.pricing_cfg)
        return ModelResponse(
            text=text,
            model=self.model_name,
            provider=self.provider_name,
            role=self.role,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
            latency_ms=latency_ms,
            cached=False,
        )


class ProviderRegistry:
    """Resolves per-role (small, medium, large, verifier, vision) clients from active profile."""

    def __init__(self, config: dict[str, Any] | None = None, profile_override: str | None = None):
        self.config = config or load_config()
        self.profile_name = (
            profile_override
            or os.getenv("NEUROROUTE_PROFILE")
            or os.getenv("NEUROROUTE_PROVIDER")
            or self.config.get("profile", "mock")
        ).lower()
        self.cache = DiskCache(
            cache_dir=self.config.get("cache_dir", ".cache/llm"),
            enabled=bool(self.config.get("use_cache", True)),
        )
        self._clients: dict[str, BaseLLMClient] = {}

    @property
    def provider_name(self) -> str:
        return self.profile_name

    def get_client(self, role: str) -> BaseLLMClient:
        if role in self._clients:
            return self._clients[role]

        profiles = self.config["profiles"]
        if self.profile_name not in profiles:
            raise ValueError(f"Unknown profile: {self.profile_name}")

        role_spec = profiles[self.profile_name].get(role) or profiles[self.profile_name]["large"]
        provider = role_spec["provider"].lower()
        model_name = role_spec["model"]
        pricing_cfg = self.config.get("pricing_per_1k", {}).get(role, {})

        client = self._build_client(provider, role, model_name, pricing_cfg)
        self._clients[role] = client
        return client

    def _build_client(
        self, provider: str, role: str, model_name: str, pricing_cfg: dict[str, Any]
    ) -> BaseLLMClient:
        if provider == "mock":
            return MockLLMClient("mock", role, model_name, pricing_cfg, self.cache)
        if provider == "gemini":
            return GeminiLLMClient("gemini", role, model_name, pricing_cfg, self.cache)
        if provider == "groq":
            api_key = os.getenv("GROQ_API_KEY", "")
            if not api_key:
                raise RuntimeError("GROQ_API_KEY is not set.")
            return OpenAICompatibleClient(
                "groq",
                role,
                model_name,
                pricing_cfg,
                base_url="https://api.groq.com/openai/v1",
                api_key=api_key,
                cache=self.cache,
            )
        if provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY", "")
            if not api_key:
                raise RuntimeError("OPENAI_API_KEY is not set.")
            return OpenAICompatibleClient(
                "openai",
                role,
                model_name,
                pricing_cfg,
                base_url="https://api.openai.com/v1",
                api_key=api_key,
                cache=self.cache,
            )
        if provider == "ollama":
            base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
            return OpenAICompatibleClient(
                "ollama",
                role,
                model_name,
                pricing_cfg,
                base_url=base_url,
                api_key="ollama",
                cache=self.cache,
            )
        raise ValueError(f"Unsupported provider: {provider}")
