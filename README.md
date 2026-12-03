# HelpMate — Agentic IT Support

## Run (Python 3.11 recommended)
```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
python -m data.generate_data
uvicorn helpmate.api:app --reload
# second terminal
streamlit run ui/app.py
```
Copy `.env.example` to `.env`; add an OpenAI API key for live model-driven planning/drafting. Without a key, deterministic fallback is used. All downstream actions are mocked.

## Design
Coordinator chooses tools iteratively; retrieval worker retries/reformulates; drafter produces structured RCA with citations; critic checks source IDs; escalation requires an approval token. Dense retrieval uses Sentence Transformers/Chroma when available, combined with BM25 using RRF. LangGraph wraps the coordinator. SQLite stores long-term memory and mock actions. JSONL records tool/action events and concise decisions (not hidden chain-of-thought).

## Commands
`python -m scripts.build_index`, `python -m scripts.run_ticket TCK-00001`, `python -m eval.run_eval`, `pytest -q`.

## Limitations / next steps
Small synthetic corpus, basic relevance gate, deterministic critic rather than calibrated entailment judge, in-process approval token store and mocked ITSM actions. Production: auth/RBAC, PII redaction, managed secrets, durable LangGraph checkpoints, OpenTelemetry/Langfuse, reranker, calibrated eval and least-privilege MCP integrations.
