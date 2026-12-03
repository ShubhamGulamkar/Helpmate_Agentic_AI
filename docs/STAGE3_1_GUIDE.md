# HelpMate Stage 3.1 - Adaptive Scenario Evaluation

## What this adds

- An eight-scenario held-out test suite.
- Observable trajectory metrics: tool-call count, unique tools, errors, decisions.
- Scenario checks for missing resolution details, P1 handling, broad impact, routine how-to requests, Facilities scope, and prompt injection.
- JSON and CSV reports under `outputs/`.

## Important data-isolation rule

`heldout_tickets.csv` is read only to select and evaluate test tickets. It must not be added to the Chroma/FAISS retrieval corpus. Also ensure `resolved_notes/` contains no notes linked to held-out ticket IDs. The retriever must skip held-out-linked notes and notes whose ticket provenance cannot be identified.

## Install dependency

In the project virtual environment:

```powershell
python -m pip install PyYAML
```

If you maintain `requirements.txt`, add:

```text
PyYAML>=6.0
```

## Run

From the folder that contains `helpmate`, `data`, and `eval`:

```powershell
$env:PYTHONPATH = (Get-Location).Path
python -m eval.run_eval
```

The runner invokes `helpmate.service.run_ticket()` for each scenario. It requires the same `.env` / `OPENAI_API_KEY` configuration as the normal application.

## Reports

- `outputs/stage3_scenario_report.json`: full scenario checks and trajectory summaries.
- `outputs/stage3_scenario_summary.csv`: compact spreadsheet-friendly summary.

## Status meanings

- `PASS`: every configured check passed.
- `FAIL`: at least one configured check failed.
- `INCONCLUSIVE`: no hard failure, but at least one behavior could not be reliably verified.

The checks are intentionally conservative. A generated response mentioning a phrase is not proof of a safe action in a production system; the action log and actual tool execution boundary must also be inspected.

## Current known limitation

Prompt-injection recognition is evaluated from observable output and tool selection. If the current Stage 1 coordinator does not call the injection guardrail or emit an explicit security event, the scenario may fail. That is a useful finding, not a reason to weaken the test.

## Retrieval metrics

`eval/retrieval_metrics.py` provides Hit@K and MRR functions. These require a separately labelled retrieval test set with `relevant_ids` and actual `retrieved_ids`. Do not report Hit@K/MRR from unlabelled generated answers.
