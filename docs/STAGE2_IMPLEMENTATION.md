# HelpMate Stage 2 — Structured RCA, Evidence Validation, and Critic

## What this patch adds

- Pydantic RCA and critic schemas.
- Evidence extraction from the existing Stage 1 tool observations.
- Deterministic citation-ID validation. This validates provenance, not semantic entailment.
- RCA Drafter worker using structured output.
- Independent Critic worker that checks whether claims are actually supported and flags contradictions.
- A bounded revision loop (`HELP_MATE_MAX_RCA_REVISIONS`, default `2`).
- Service and Streamlit integration while preserving the existing Stage 1 coordinator.
- Unit tests for valid, missing, and unknown citations and evidence extraction.

## Apply the patch

1. Stop Streamlit / Uvicorn.
2. Make a backup copy of your current project folder.
3. Extract this ZIP into the **project root** (the folder containing `helpmate`, `data`, and `ui`). Choose overwrite when asked. It adds `helpmate/validation/` and `tests/`, and replaces the listed Stage 2 integration files.
4. Keep your existing `helpmate/agents/coordinator.py`, `helpmate/tools/`, `helpmate/retrieval.py`, `helpmate/config.py`, `helpmate/db.py`, and Stage 1 data unchanged.
5. Confirm that your project environment has these dependencies installed: `pydantic>=2`, `python-dotenv`, `langchain-core`, and `langchain-openai`, plus the existing Stage 1 dependencies.

## Environment variables

Add / confirm these values in your `.env`:

```env
OPENAI_API_KEY=your_key_here
OPENAI_MODEL=gpt-4.1-mini
HELP_MATE_MAX_RCA_REVISIONS=2
```

Do not commit `.env` to source control.

## Run the tests

From the project root in PowerShell:

```powershell
$env:PYTHONPATH = (Get-Location).Path
python -m unittest discover -s tests -p "test_*.py" -v
```

## Run the application

```powershell
$env:PYTHONPATH = (Get-Location).Path
python -m streamlit run ui/app.py
```

Open `http://127.0.0.1:8501`.

FastAPI (optional):

```powershell
$env:PYTHONPATH = (Get-Location).Path
uvicorn helpmate.api:app --host 127.0.0.1 --port 8000 --reload
```

Open `http://127.0.0.1:8000/docs`.

## Stage 2 behaviour and safety notes

- Stage 1 still chooses tools dynamically; Stage 2 starts after the investigation returns.
- The Drafter receives only the current ticket and captured tool evidence.
- Citation validation rejects unknown IDs and claims with no citations. It does not claim to prove that the cited text entails a claim.
- The Critic performs the semantic support / contradiction review. Deterministic citation failures cannot be overridden by the Critic.
- The pipeline makes at most one initial draft plus the configured number of revisions.
- P1 tickets and RCAs that do not pass Critic review are routed to human review. Approval only records a mocked action; it does not change an external ITSM system.
- Trajectory events record actions and concise review outcomes, not private chain-of-thought.

## Known integration boundary

This patch assumes the Stage 1 coordinator returns `tool_results` as a list of `{tool_name, arguments, result}` dictionaries, as in the supplied IMP archive. It assumes the normal ticket list is in `data/tickets.csv` and the active coordinator constructor accepts `project_root`. If your local files have changed since the archive, compare those interfaces before overwriting.
