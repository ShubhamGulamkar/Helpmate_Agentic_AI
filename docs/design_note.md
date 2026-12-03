# HelpMate design note

Coordinator-led adaptive ReAct-style orchestration; retrieval worker handles reformulation and corpus switching; drafter creates Pydantic RCA with source IDs; critic verifies citations; SQLite memory records prior case summaries. LangGraph wraps the coordinator node, not a rigid business pipeline.

Hybrid retrieval combines Sentence Transformers/Chroma dense search with BM25 and reciprocal-rank fusion. Exact identifiers and error terms benefit from lexical search. Held-out tickets are excluded. Empty retrieval leads to query reformulation and KB fallback; unsupported claims must be caveated.

Guardrails: ticket text is untrusted; injection patterns are logged; output is schema validated; escalation uses one-time approval token; external actions are mocked. JSONL captures concise decisions, observations and tool events, not hidden chain-of-thought.

Assumptions: seeded synthetic distributions; 130 development tickets, 20 held-out, 20 resolution notes, 8 KB articles. More time: heading-aware chunking, metadata filters, cross-encoder reranker, LLM entailment critic, durable checkpointer, RBAC, PII redaction, secrets vault, OpenTelemetry/Langfuse and real least-privilege ITSM/MCP integrations.
