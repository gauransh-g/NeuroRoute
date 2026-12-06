# NeuroRoute V2: Self-Optimizing AI Inference Architecture

**NeuroRoute dynamically compiles a per-query Model/Tool execution DAG—combining Hybrid Dense+Lexical RRF retrieval, an AST-sandboxed Python executor, multi-provider LLM tiers, vision modality routing, and critique-guided escalation.**

Built for **SPECTOV National Hackathon (SNH-AI-02)**.

---

## Headline Benchmark Results (Live Multi-LLM Run, Held-Out n = 64)

Measured live under `profile=hybrid_cloud` (**Groq `qwen/qwen3.8-27b` [Tier 1] -> `openai/gpt-oss-20b` [Tier 2] -> `openai/gpt-oss-120b` + `qwen/qwen3.8-27b` cross-family verifier [Tier 3]**) with local `all-MiniLM-L6-v2` + TF-IDF Hybrid RRF retrieval (`results/results.json`):

| System | Strict Accuracy | Avg Cost / Query | Avg Latency | P95 Latency | Escalation Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| B1: Fixed Small (`qwen/qwen3.8-27b`) | 62.5% | $0.00002 | 859.6 ms | 1071.2 ms | 0.0% |
| B2: Fixed Large (`openai/gpt-oss-120b`) | 67.2% | $0.00073 | 1383.0 ms | 1797.1 ms | 0.0% |
| B3: Fixed Large + Verify | 89.1% | $0.00118 | 2001.1 ms | 2870.4 ms | 0.0% |
| **NeuroRoute (Rule)** | **93.8%** | **$0.00056** | **1753.3 ms** | **5352.4 ms** | 14.1% |
| **NeuroRoute (LogReg)** | **93.8%** | **$0.00057** | **1539.0 ms** | **2956.6 ms** | 6.2% |
| **NeuroRoute (GBDT)** | **92.2%** | **$0.00055** | **1583.7 ms** | **3870.8 ms** | 7.8% |

> **Key Takeaway:** On 64 held-out queries across Easy, Tool/Multi-Step, RAG/Multi-Hop, and High-Risk buckets, **NeuroRoute (LogReg)** achieves **93.8% strict accuracy** (**100%** on Easy, Tool/Multi-Step, and RAG/Multi-Hop)—beating **B3 (Fixed Large + Verify)** by **+4.7 pp** and **B2 (Fixed Large)** by **+26.6 pp** while cutting average cost by **51.7%** (`$0.00057` vs. `$0.00118`) and average latency by **23.1%** (`1539.0 ms` vs. `2001.1 ms`) vs. B3.

### Per-Bucket Live Accuracy Breakdown

| System | Easy | Tool / Multi-Step | RAG / Multi-Hop | High-Risk |
| :--- | :---: | :---: | :---: | :---: |
| B1: Fixed Small | 100.0% | 100.0% | 18.8% | 31.2% |
| B2: Fixed Large | 100.0% | 81.2% | 43.8% | 43.8% |
| B3: Fixed Large + Verify | 100.0% | 93.8% | 87.5% | 75.0% |
| **NeuroRoute (LogReg)** | **100.0%** | **100.0%** | **100.0%** | **75.0%** |

### 4-Router Ablation (Held-Out Tier Routing, n = 64)

| Router | Tier Accuracy | Macro-F1 |
| :--- | :---: | :---: |
| Rule Baseline | 75.0% | 0.743 |
| GBDT | 92.2% | 0.920 |
| Logistic Regression (Dense MiniLM + TF-IDF + Features) | 95.3% | 0.955 |
| **MLP (Dense MiniLM + TF-IDF + Features)** | **98.4%** | **0.985** |

---

## Architecture

![NeuroRoute V2 Architecture](docs/architecture.png)

1. **Multi-Head Feature & Complexity Estimator** (`neuroroute/features.py`, `neuroroute/estimator.py`): Combines 384-d `all-MiniLM-L6-v2` embeddings, TF-IDF n-grams, and 13 structural signals to jointly predict `tier`, `needs_retrieval`, `tool_choice` (`none | calculator | python_sandbox`), and `modality` (`text | vision | audio`).
2. **Dynamic DAG Planner & Budget Clamping** (`neuroroute/planner.py`): Builds sequential execution graphs (e.g., `retriever_kb -> tool_python -> llm_medium` for multi-hop policy/pricing traps) and enforces latency/cost/step budgets.
3. **Hybrid Retriever, AST Python Sandbox & Vision Inspector** (`neuroroute/tools.py`):
   - **Hybrid RAG**: Reciprocal Rank Fusion (RRF) over local dense `all-MiniLM-L6-v2` embeddings and TF-IDF cosine similarity (`data/kb/`).
   - **Restricted Python Sandbox**: AST-validated isolated subprocess (`python -I`) blocking unsafe imports/builtins (`os`, `open`, `eval`, etc.).
   - **Vision Inspector**: Extracts verified image metadata via Pillow and routes to multimodal Gemini Vision (`gemini-3.7-flash`).
4. **Cross-Family Tiers & Critique-Guided Escalation** (`neuroroute/providers.py`, `neuroroute/pipeline.py`): Supports `hybrid_cloud`, `groq`, `gemini`, `openai`, `ollama`, and offline `mock` mode with SHA-256 disk caching and `Retry-After` rate-limit backoff.

---

## Quickstart

```bash
pip install -r requirements.txt
python -m pytest -v
streamlit run app/streamlit_app.py
```

Optional REST API microservice:

```bash
uvicorn api.server:app --reload --port 8000
```

### Reproducing the Benchmark

```bash
python -m benchmark.train_router   # 60/40 stratified split -> results/learned_router.pkl
python -m benchmark.run            # Evaluates B1, B2, B3, and NeuroRoute variants -> results/
python -m benchmark.analyze        # Generates Pareto, Latency, Bucket, and Reliability charts
```

---

## Honest Limitations & Failure Analysis

- **High-Risk Prose Paraphrasing (`risk_04`, `risk_14`, `risk_25`)**: In 3 of 4 logged failures (`results/failures.json`), the Tier 3 model synthesized concise high-level architectural trade-offs without explicitly quoting exact KB figures (`99.95%`, `365 days`, `auto-scaling`). Enforcing explicit numeric citation instructions in the Tier 3 prompt mitigates this.
- **Max-Tier Ceiling (`risk_18`)**: The verifier flagged low confidence (`0.47`), but because Tier 3 has no higher tier (`max_tier_reached`), NeuroRoute terminated cleanly within budget rather than looping.
- **Audio Modality**: Vision image uploads run end-to-end; audio inputs are currently handled as modality-detection stubs.
