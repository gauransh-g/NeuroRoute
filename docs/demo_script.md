# NeuroRoute V2 Demo Video Script (<= 4.5 Minutes)

## 0:00 – 0:30 | Hook & Headline Live Results
- Open directly on **Tab 2: Benchmark & Router Ablation** in `streamlit run app/streamlit_app.py`.
- Show the live multi-LLM Pareto chart and headline table: **NeuroRoute (LogReg) achieves 93.8% accuracy (100% on Easy, Tool, and RAG/Multi-Hop) vs. 89.1% for Fixed Large + Verify and 67.2% for Fixed Large—at 45.8% lower cost and 19.1% lower latency than Fixed Large + Verify.**
- Highlight the **4-Router Ablation** (`Rule 75.0% -> GBDT 92.2% -> LogReg 95.3% -> MLP 98.4%`).

## 0:30 – 2:15 | Live Dynamic Model/Tool DAG Walkthrough (`hybrid_cloud`)
Switch to **Tab 1: Live Adaptive DAG**:
1. **Easy Factual** ("What is the capital of France?") -> Tier 1 (`groq:qwen/qwen3.8-27b`), skipping RAG and tools cleanly.
2. **Multi-Hop RAG + Python Sandbox Trap** ("I bought an annual Growth plan 10 days ago and used 150,000 tokens. Am I eligible for a refund?"):
   - Show the sequential DAG edge `retriever_kb -> tool_python -> llm_medium`!
   - Expand **Inspect Confidence Signals, Sandbox Code & Full Trace** to show the exact AST-validated Python code checking `days <= 14 and tokens < 100000 -> False` grounded in `07_refund_policy.md`.
3. **High-Risk Cross-Family Verification** ("Compare the HIPAA compliance and security trade-offs..."):
   - Show Tier 3 DAG (`retriever_kb -> llm_large -> verifier_judge`), routing generation (`openai/gpt-oss-120b`) + independent cross-family verification (`qwen/qwen3.8-27b`).
4. **Vision Modality Routing**: Upload a quick PNG/screenshot in the sidebar to show `vision_inspector -> llm_vision` (`gemini:gemini-3.7-flash`) dynamically lighting up in the DAG!

## 2:15 – 3:15 | Budget Clamping & FastAPI Microservice
- Drag the **Max Latency Budget** slider down to `300 ms` on the High-Risk query and show the planner clamping Tier 3 -> Tier 1.
- Show `uvicorn api.server:app` `/docs` Swagger UI (`/v1/infer`) to prove NeuroRoute runs as a deployable inference gateway.

## 3:15 – 4:15 | Escalation Proof & Honest Failure Analysis
- Open **Tab 3: Escalation Proof & Failures**.
- Show `7` escalated queries with `0` unrescued escalations (`2` rescued vs. Fixed-Small baseline, ECE = `0.1604`), and walk through the 4 logged failures in `results/failures.json`.
