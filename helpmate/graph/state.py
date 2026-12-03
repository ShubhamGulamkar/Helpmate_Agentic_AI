from __future__ import annotations

import operator

from typing import Any, Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class HelpMateState(TypedDict, total=False):

    # -------------------------------------------------
    # TICKET INFORMATION
    # -------------------------------------------------

    ticket_id: str

    ticket: dict[str, Any]

    problem_description: str

    # -------------------------------------------------
    # AGENT MESSAGES
    # -------------------------------------------------

    messages: Annotated[
        list[AnyMessage],
        add_messages
    ]

    # -------------------------------------------------
    # INVESTIGATION STATE
    # -------------------------------------------------

    iteration_count: int

    max_iterations: int

    selected_tools: Annotated[
        list[dict[str, Any]],
        operator.add
    ]

    tool_results: Annotated[
        list[dict[str, Any]],
        operator.add
    ]

    # -------------------------------------------------
    # SECURITY
    # -------------------------------------------------

    injection_detected: bool

    security_reasons: list[str]

    # -------------------------------------------------
    # RCA
    # -------------------------------------------------

    investigation_summary: str

    evidence: list[dict[str, Any]]

    rca_note: dict[str, Any]

    critic_review: dict[str, Any]

    citation_validation: dict[str, Any]

    revision_count: int

    rca_requires_review: bool

    # -------------------------------------------------
    # HUMAN APPROVAL
    # -------------------------------------------------

    needs_human: bool

    human_review_reasons: list[str]

    approval_status: str

    approval_decision: dict[str, Any]

    # -------------------------------------------------
    # EXECUTION
    # -------------------------------------------------

    final_response: str

    status: str

    success: bool

    errors: Annotated[
        list[str],
        operator.add
    ]

    # -------------------------------------------------
    # OBSERVABILITY
    # -------------------------------------------------

    trajectory: Annotated[
        list[dict[str, Any]],
        operator.add
    ]