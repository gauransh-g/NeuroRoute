# Official SNH'26 PPT Slide Deck Outline (Exact Official Format)

Follows `https://snh.hiringspectov.com/submission/format/` slide order verbatim.

---

## Slide 1 — 01 Basic Information
- **Full Name:** `<Your Full Name>`
- **Track Name:** AI Track
- **Project ID:** `SNH-AI-02`
- **Project Title:** NeuroRoute: Self-Optimizing AI Inference Architecture

---

## Slide 2 — 02 Problem & Context
- **Problem Statement:** Modern AI systems rely on rigid pipelines (`Input -> Fixed Model -> Output`), wasting expensive large-model compute on simple queries while still failing on math, private-KB, or high-risk queries that require tools, retrieval, or verification.
- **Target Users / Stakeholders:** AI infrastructure engineers, enterprise SaaS teams, healthcare/legal/FinTech compliance teams running mixed-difficulty LLM workloads.
- **Why This Matters:** Fixed large + verification pipelines inflate latency (~2.0 s avg) and cost (`$0.00118`/query) on trivial requests while remaining blind to private policies or arithmetic edge cases without tools.
- **Mapped Hackathon Challenge:** `SNH-AI-02` — Dynamic per-input model/tool graph generation, confidence estimation, cost/latency tracking, and automatic bounded escalation.

---

## Slide 3 — 03 Solution Overview (Headline Result + Architecture)
- **Headline Result (Live Multi-LLM Benchmark, n = 64 Held-Out Queries):**
  - **93.8% strict accuracy** (100% on Easy, Tool/Multi-Step, and RAG/Multi-Hop) vs. **89.1%** for Fixed Large + Verify and **67.2%** for Fixed Large
  - **51.7% lower cost** (`$0.00057` vs. `$0.00118`) and **23.1% lower avg latency** (`1539.0 ms` vs. `2001.1 ms`) vs. Fixed Large + Verify
- **Solution Architecture Diagram:** Embed `docs/architecture.png`
- **Key Technologies Leveraged:** Python 3.13, `all-MiniLM-L6-v2` (PyTorch/Transformers), scikit-learn (LogReg, GBDT, MLP, TF-IDF), Groq (`qwen/qwen3.8-27b`, `openai/gpt-oss-20b`, `openai/gpt-oss-120b`), Google GenAI (`gemini-3.7-flash` Vision), AST Python Sandbox, FastAPI, Streamlit, Graphviz.
- **What Was Built During the Hackathon:** Complete multi-head router, Hybrid RRF RAG, AST-sandboxed Python executor, critique-guided escalation engine, 160-query benchmark, FastAPI microservice (`/v1/infer`), and 3-tab Streamlit dashboard.

---

## Slide 4 — 04 Track-Specific Guidance (AI)
- **AI Approach:** Adaptive Inference DAG + Hybrid Dense/Lexical RAG + Tool-Use Agents (AST Calculator & Isolated Python Sandbox) + Cross-Family Multi-Model Verification + Multimodal Vision Routing.
- **AI-Powered Components:**
  1. **Multi-Head Learned Router** (`95.3%` LogReg / `98.4%` MLP held-out tier accuracy, `95.3%` retrieval head, `96.9%` tool head) combining 384-d `all-MiniLM-L6-v2` embeddings, TF-IDF, and 13 structural features.
  2. **Dynamic DAG Executor:** Supports sequential tool-after-RAG flows (`retriever_kb -> tool_python -> llm_medium`) for policy traps (e.g., refund eligibility under 14-day & 100k-token rules).
  3. **Multi-Signal Confidence & Critique-Guided Escalation:** Combines containment self-consistency, hybrid retrieval support, tool grounding, and cross-family verifier verdict (`ECE = 0.146`); rescued `100%` of escalated queries (`0` unrescued).
- **Embed Charts:** `results/pareto_cost_accuracy.png` and `results/bucket_accuracy.png`.

---

## Slide 5 — 05 Impact & Demo Summary
- **Expected Impact:** Cuts inference cost by **51.7%** and avg latency by **23.1%** while raising accuracy by **+4.7 pp** over Fixed Large + Verify (and **+31.3 pp** over Fixed Small).
- **Key Differentiators:**
  - Multi-head learned router ablation (`Rule 75.0% -> GBDT 92.2% -> LogReg 95.3% -> MLP 98.4%`)
  - True Model/Tool DAGs (sequential RAG -> Python Sandbox) + Vision upload routing
  - Cross-family verification (`gpt-oss-120b` verified by `qwen3.8-27b`) + live budget clamping slider
  - Honest failure analysis (`results/failures.json`: 4 high-risk cases analyzed transparently)
- **Demo Flow Overview:**
  1. Show Pareto & Per-Bucket charts (Tab 2).
  2. Run Easy (`170 tokens`, Tier 1), Math (`858 ms`, `calculator`), Multi-Hop RAG+Python (`2176 ms`, `retriever_kb -> tool_python`), High-Risk (`4311 ms`, `gpt-oss-120b + verifier`), and Vision upload.
  3. Drag Budget Slider to `300 ms` to show live graph clamping + inspect Tab 3 Escalation Proof.

---

## Slide 6 — Track Checklist (AI Track — Mandatory Details)
- **Models used:** `qwen/qwen3.8-27b` (Tier 1 & Cross-Family Verifier), `openai/gpt-oss-20b` (Tier 2), `openai/gpt-oss-120b` (Tier 3), `gemini-3.7-flash` (Vision), `sentence-transformers/all-MiniLM-L6-v2` (Dense Embeddings), `LogisticRegression` / `GBDT` / `MLP` (Learned Routers)
- **Model / Provider:** Groq API (`qwen/qwen3.8-27b`, `openai/gpt-oss-20b`, `openai/gpt-oss-120b`), Google Gemini API (`gemini-3.7-flash`), HuggingFace local CPU (`all-MiniLM-L6-v2`)
- **Dataset(s):** Curated 160-query multi-hop benchmark (`data/benchmark.jsonl`: 40 Easy, 40 Tool/Multi-Step, 40 RAG/Multi-Hop, 40 High-Risk) + 24 internal policy/SLA KB docs (`data/kb/`), evaluated on a 60/40 stratified split (96 train / 64 held-out test).
- **Fine-tuning details:** No LLM fine-tuning; trained multi-head supervised complexity/retrieval/tool classifiers (`LogReg`, `GBDT`, `MLP`) on 96 queries using 384-d MiniLM embeddings + TF-IDF + 13 structural features.
- **Training time:** `48.11 seconds` on CPU (including local `all-MiniLM-L6-v2` encoding + training all 3 tier classifiers and 2 auxiliary heads).
- **Token usage for 3 representative scenarios (live measured):**
  - *Easy Factual* (`"What is the capital of France?"`): **170 tokens** (`140` in, `30` out, `$0.00002`) vs. `679` tokens Fixed Large+Verify
  - *Moderate Math/Tool* (`"What is 18.5% of 2400?"`): **229 tokens** (`153` in, `76` out, `$0.00007`) vs. `1,138` tokens Fixed Large+Verify
  - *High-Risk + Verify* (`"Compare HIPAA compliance and security trade-offs..."`): **1,065 tokens** (`688` in, `377` out, `$0.00169`)
- **End-to-end latency:** Easy: `~1.9 s` (Tier 1 with parallel SC) / Math: `858.5 ms` / Multi-Hop RAG+Py: `2,176 ms` / High-Risk: `4,311 ms`; Benchmark avg: **`1,539.0 ms`** (`P95 = 2,956.6 ms`) vs. **`2,001.1 ms`** for Fixed Large + Verify.
- **GPU used + VRAM/memory:** CPU-only execution (`CUDA: False`), Intel 8-core CPU, `15.74 GB` system RAM (`all-MiniLM-L6-v2` ~90 MB footprint).
- **Embedding / Vector DB details:** Hybrid Reciprocal Rank Fusion (RRF, `k=60`) over L2-normalized 384-d `all-MiniLM-L6-v2` embeddings and TF-IDF bi-grams (`top_k=3`, cosine similarity via NumPy).
- **RAG / Agent / Multimodal pipeline details:** Multi-head estimator builds sequential DAGs (`retriever_kb -> tool_python -> llm -> verifier_judge`), AST-validated `python -I` sandbox, Pillow + Gemini Vision branch, and critique-guided escalation bounded by cost/latency sliders.
