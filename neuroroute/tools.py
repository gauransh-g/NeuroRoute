"""Tools for NeuroRoute: SafeCalculator, Restricted PythonSandbox, HybridRetriever, and VisionInspector."""

from __future__ import annotations

import ast
import io
import math
import operator
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_SAFE_FUNCS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "ceil": math.ceil,
    "floor": math.floor,
}

_SAFE_CONSTS = {"pi": math.pi, "e": math.e}

_ALLOWED_IMPORTS = {"math", "statistics", "datetime", "json", "collections", "itertools"}
_BLOCKED_NAMES = {"open", "eval", "exec", "compile", "__import__", "input", "breakpoint", "globals", "locals", "vars", "getattr", "setattr", "delattr"}


@dataclass
class ToolResult:
    tool_name: str
    success: bool
    output: str
    raw_value: Any = None
    latency_ms: float = 5.0
    code_executed: str = ""


class SafeCalculator:
    """AST-based safe mathematical expression evaluator."""

    def extract_expression(self, query: str) -> str | None:
        q = query.strip()
        pct_match = re.search(r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)", q, re.I)
        if pct_match:
            pct, base = pct_match.group(1), pct_match.group(2)
            return f"({pct} / 100) * {base}"

        expr_match = re.search(
            r"([\(\)\d\.\s\+\-\*\/\%\^]+(?:[\+\-\*\/\%\^][\(\)\d\.\s\+\-\*\/\%\^]+)+)",
            q,
        )
        if expr_match:
            expr = expr_match.group(1).strip().replace("^", "**")
            if any(op in expr for op in ["+", "-", "*", "/", "%"]):
                return expr

        func_match = re.search(r"((?:sqrt|abs|round|log|log10)\([^\)]+\))", q, re.I)
        if func_match:
            return func_match.group(1).lower()

        return None

    def _eval_node(self, node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return self._eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in _SAFE_CONSTS:
            return float(_SAFE_CONSTS[node.id])
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
            return float(_SAFE_OPS[type(node.op)](self._eval_node(node.left), self._eval_node(node.right)))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
            return float(_SAFE_OPS[type(node.op)](self._eval_node(node.operand)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fname = node.func.id
            if fname in _SAFE_FUNCS and len(node.args) == 1 and not node.keywords:
                return float(_SAFE_FUNCS[fname](self._eval_node(node.args[0])))
        raise ValueError("Unsupported expression")

    def run(self, query: str) -> ToolResult:
        expr = self.extract_expression(query)
        if not expr:
            return ToolResult("calculator", False, "No mathematical expression detected.", latency_ms=2.0)
        try:
            tree = ast.parse(expr, mode="eval")
            val = self._eval_node(tree)
            formatted = str(int(round(val))) if abs(val - round(val)) < 1e-9 else f"{val:.4f}".rstrip("0").rstrip(".")
            return ToolResult("calculator", True, f"{expr} = {formatted}", raw_value=val, latency_ms=4.5, code_executed=expr)
        except Exception as exc:
            return ToolResult("calculator", False, f"Calculation error: {exc}", latency_ms=3.0)


class PythonSandbox:
    """AST-validated restricted subprocess Python sandbox for multi-step computations."""

    def _validate_ast(self, code: str) -> None:
        tree = ast.parse(code, mode="exec")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] not in _ALLOWED_IMPORTS:
                        raise ValueError(f"Blocked import: {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").split(".")[0]
                if mod not in _ALLOWED_IMPORTS:
                    raise ValueError(f"Blocked import from: {node.module}")
            elif isinstance(node, ast.Name) and node.id in _BLOCKED_NAMES:
                raise ValueError(f"Blocked builtin: {node.id}")
            elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
                raise ValueError(f"Blocked dunder attribute: {node.attr}")

    def synthesize_code(self, query: str, context: str | None = None) -> str | None:
        """Generates deterministic safe Python for common multi-step analytical queries."""
        q_low = query.lower()

        # Explicit fenced python block
        code_m = re.search(r"```python\s*(.+?)```", query, re.S | re.I)
        if code_m:
            return code_m.group(1).strip()

        # Refund policy threshold check with KB facts
        if "refund" in q_low and ("day" in q_low or "token" in q_low):
            days_m = re.search(r"(\d+)\s*day", q_low)
            tok_m = re.search(r"([\d,]+)\s*token", q_low)
            days = int(days_m.group(1)) if days_m else 0
            tokens = int(tok_m.group(1).replace(",", "")) if tok_m else 0
            return (
                f"days = {days}\n"
                f"tokens = {tokens}\n"
                "eligible = (days <= 14) and (tokens < 100000)\n"
                "print(f'days={days} (<=14: {days<=14}), tokens={tokens} (<100000: {tokens<100000}) -> eligible={eligible}')"
            )

        # Compound growth / interest
        comp_m = re.search(
            r"(\d+(?:\.\d+)?)\s*(?:dollars|\$|usd)?.*?(?:grow|compound|increase).*?(\d+(?:\.\d+)?)\s*%.*?(\d+)\s*year",
            q_low,
        )
        if comp_m:
            p, r, t = float(comp_m.group(1)), float(comp_m.group(2)) / 100.0, int(comp_m.group(3))
            return (
                f"principal, rate, years = {p}, {r}, {t}\n"
                "final = round(principal * ((1 + rate) ** years), 2)\n"
                "print(f'compound_final={final}')"
            )

        # Statistics over a list of numbers in query
        nums = [float(x.replace(",", "")) for x in re.findall(r"(?<![A-Za-z0-9_.])\d[\d,]*(?:\.\d+)?", query)]
        if len(nums) >= 3 and any(k in q_low for k in ("mean", "average", "median", "std", "stdev", "sum", "total", "variance")):
            return (
                "import statistics\n"
                f"vals = {nums}\n"
                "print(f'count={len(vals)}, sum={round(sum(vals), 4)}, mean={round(statistics.mean(vals), 4)}, "
                "median={round(statistics.median(vals), 4)}, stdev={round(statistics.stdev(vals), 4)}')"
            )

        # Pricing + discount / tax / annual calculation with KB context
        if context and any(k in q_low for k in ("annual", "yearly", "year", "months", "discount", "gst", "tax", "cost")):
            price_m = re.search(r"\$(\d+(?:\.\d+)?)\s*per\s*month", context.lower())
            if price_m:
                monthly = float(price_m.group(1))
                months_m = re.search(r"(\d+)\s*month", q_low)
                months = int(months_m.group(1)) if months_m else (12 if ("annual" in q_low or "year" in q_low) else 1)
                disc_m = re.search(r"(\d+(?:\.\d+)?)\s*%\s*discount", q_low)
                tax_m = re.search(r"(\d+(?:\.\d+)?)\s*%\s*(?:tax|gst|vat)", q_low)
                disc = float(disc_m.group(1)) / 100.0 if disc_m else 0.0
                tax = float(tax_m.group(1)) / 100.0 if tax_m else 0.0
                return (
                    f"monthly, months, disc, tax = {monthly}, {months}, {disc}, {tax}\n"
                    "subtotal = monthly * months * (1 - disc)\n"
                    "total = round(subtotal * (1 + tax), 2)\n"
                    "print(f'monthly=${monthly}, months={months}, subtotal=${round(subtotal,2)}, total=${total}')"
                )

        return None

    def execute_code(self, code: str, timeout_s: float = 2.5) -> ToolResult:
        t0 = time.perf_counter()
        try:
            self._validate_ast(code)
            proc = subprocess.run(
                [sys.executable, "-I", "-c", code],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            lat = round((time.perf_counter() - t0) * 1000.0, 2)
            if proc.returncode != 0:
                return ToolResult("python_sandbox", False, proc.stderr.strip() or "Runtime error", latency_ms=lat, code_executed=code)
            out = proc.stdout.strip() or "(no stdout)"
            return ToolResult("python_sandbox", True, out, raw_value=out, latency_ms=lat, code_executed=code)
        except Exception as exc:
            lat = round((time.perf_counter() - t0) * 1000.0, 2)
            return ToolResult("python_sandbox", False, f"Sandbox blocked/error: {exc}", latency_ms=lat, code_executed=code)

    def run(self, query: str, context: str | None = None) -> ToolResult:
        code = self.synthesize_code(query, context=context)
        if not code:
            return ToolResult("python_sandbox", False, "No multi-step Python computation applicable.", latency_ms=2.0)
        return self.execute_code(code)


@dataclass
class RetrievedDoc:
    doc_id: str
    title: str
    content: str
    score: float
    dense_score: float = 0.0
    lexical_score: float = 0.0


class _DenseEncoderSingleton:
    _tokenizer: Any = None
    _model: Any = None
    _attempted: bool = False

    @classmethod
    def _resolve_local_snapshot(cls, model_name: str) -> str | None:
        safe_name = "models--" + model_name.replace("/", "--")
        snap_root = Path.home() / ".cache" / "huggingface" / "hub" / safe_name / "snapshots"
        if snap_root.exists():
            snaps = sorted([p for p in snap_root.iterdir() if p.is_dir()])
            if snaps:
                return str(snaps[-1])
        return None

    @classmethod
    def get(cls, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> "_DenseEncoderSingleton | None":
        if cls._attempted:
            return cls() if cls._model is not None else None
        cls._attempted = True
        try:
            os.environ.setdefault("USE_TF", "0")
            os.environ.setdefault("USE_TORCH", "1")
            os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
            from transformers import AutoModel, AutoTokenizer

            local_snap = cls._resolve_local_snapshot(model_name)
            if local_snap:
                cls._tokenizer = AutoTokenizer.from_pretrained(local_snap, local_files_only=True)
                cls._model = AutoModel.from_pretrained(local_snap, local_files_only=True)
            else:
                cls._tokenizer = AutoTokenizer.from_pretrained(model_name)
                cls._model = AutoModel.from_pretrained(model_name)
            cls._model.eval()
            return cls()
        except Exception:
            cls._model = None
            cls._tokenizer = None
            return None

    def encode(self, texts: list[str], normalize_embeddings: bool = True, show_progress_bar: bool = False) -> np.ndarray:
        import torch

        encoded = self._tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
        with torch.no_grad():
            out = self._model(**encoded)
            token_emb = out.last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).expand(token_emb.size()).float()
            summed = torch.sum(token_emb * mask, dim=1)
            counts = torch.clamp(mask.sum(dim=1), min=1e-9)
            mean_pooled = summed / counts
            if normalize_embeddings:
                mean_pooled = torch.nn.functional.normalize(mean_pooled, p=2, dim=1)
        return mean_pooled.cpu().numpy().astype(np.float32)


def get_dense_encoder(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> _DenseEncoderSingleton | None:
    return _DenseEncoderSingleton.get(model_name)


class HybridKnowledgeRetriever:
    """Hybrid Dense (all-MiniLM-L6-v2) + TF-IDF retriever fused with Reciprocal Rank Fusion."""

    def __init__(
        self,
        kb_dir: str | Path = "data/kb",
        dense_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.kb_dir = Path(kb_dir)
        self.dense_model_name = dense_model
        self.docs: list[tuple[str, str, str]] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.tfidf_matrix: np.ndarray | None = None
        self.dense_matrix: np.ndarray | None = None
        self.encoder: Any = None
        self._build_index()

    def _build_index(self) -> None:
        if not self.kb_dir.exists():
            return
        files = sorted(list(self.kb_dir.glob("*.md")) + list(self.kb_dir.glob("*.txt")))
        for fp in files:
            text = fp.read_text(encoding="utf-8").strip()
            if not text:
                continue
            lines = text.splitlines()
            title = lines[0].lstrip("# ").strip() if lines else fp.stem
            self.docs.append((fp.stem, title, text))

        if not self.docs:
            return

        corpus = [f"{title}\n{content}" for _, title, content in self.docs]
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        mat = self.vectorizer.fit_transform(corpus).astype(np.float32).toarray()
        self.tfidf_matrix = normalize(mat, norm="l2", axis=1)

        self.encoder = _DenseEncoderSingleton.get(self.dense_model_name)
        if self.encoder is not None:
            emb = self.encoder.encode(corpus, normalize_embeddings=True, show_progress_bar=False)
            self.dense_matrix = np.asarray(emb, dtype=np.float32)

    @property
    def mode(self) -> str:
        return "hybrid_dense_tfidf_rrf" if self.dense_matrix is not None else "tfidf_cosine"

    def search(self, query: str, top_k: int = 3) -> tuple[list[RetrievedDoc], float]:
        t0 = time.perf_counter()
        if not self.docs or self.vectorizer is None or self.tfidf_matrix is None:
            return [], 2.0

        q_lex = self.vectorizer.transform([query]).astype(np.float32).toarray()
        q_lex = normalize(q_lex, norm="l2", axis=1)[0]
        lex_scores = self.tfidf_matrix @ q_lex

        if self.encoder is not None and self.dense_matrix is not None:
            q_dense = self.encoder.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
            dense_scores = self.dense_matrix @ np.asarray(q_dense, dtype=np.float32)
        else:
            dense_scores = np.zeros_like(lex_scores)

        # Reciprocal Rank Fusion (k=60)
        n = len(self.docs)
        lex_ranks = np.argsort(np.argsort(-lex_scores)) + 1
        if self.dense_matrix is not None:
            dense_ranks = np.argsort(np.argsort(-dense_scores)) + 1
            rrf = (1.0 / (60.0 + lex_ranks)) + (1.0 / (60.0 + dense_ranks))
            # Combined display/support score in [0, 1]
            combined = 0.65 * np.clip(dense_scores, 0.0, 1.0) + 0.35 * np.clip(lex_scores, 0.0, 1.0)
            order = np.argsort(-rrf)
        else:
            combined = np.clip(lex_scores, 0.0, 1.0)
            order = np.argsort(-lex_scores)

        k = min(top_k, n)
        results: list[RetrievedDoc] = []
        for idx in order[:k]:
            i = int(idx)
            doc_id, title, content = self.docs[i]
            results.append(
                RetrievedDoc(
                    doc_id=doc_id,
                    title=title,
                    content=content,
                    score=float(combined[i]),
                    dense_score=float(max(0.0, dense_scores[i])),
                    lexical_score=float(max(0.0, lex_scores[i])),
                )
            )
        lat = round(max(12.0, (time.perf_counter() - t0) * 1000.0), 2)
        return results, lat


# Backward-compatible alias
KnowledgeRetriever = HybridKnowledgeRetriever


class VisionInspector:
    """Extracts verified image properties using Pillow before Vision LLM routing."""

    def inspect(self, image_bytes: bytes) -> ToolResult:
        t0 = time.perf_counter()
        try:
            from PIL import Image

            with Image.open(io.BytesIO(image_bytes)) as img:
                w, h = img.size
                fmt = img.format or "PNG"
                mode = img.mode
            lat = round((time.perf_counter() - t0) * 1000.0, 2)
            meta = f"format={fmt}, size={w}x{h}, mode={mode}, bytes={len(image_bytes)}"
            return ToolResult("vision_inspector", True, meta, raw_value={"width": w, "height": h, "format": fmt}, latency_ms=lat)
        except Exception as exc:
            lat = round((time.perf_counter() - t0) * 1000.0, 2)
            return ToolResult("vision_inspector", False, f"Invalid image: {exc}", latency_ms=lat)
