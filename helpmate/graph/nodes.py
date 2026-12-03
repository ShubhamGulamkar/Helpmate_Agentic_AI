from __future__ import annotations

import json
import logging
import re

from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import (
    SystemMessage,
    ToolMessage,
)

from langgraph.types import interrupt

from .prompts import SYSTEM_PROMPT

logger = logging.getLogger(__name__)


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def event(event_type: str, **details) -> dict:
    return {
        "timestamp": timestamp(),
        "event_type": event_type,
        **details,
    }


class HelpMateGraphNodes:

    def __init__(
        self,
        llm,
        tools,
        stage2,
    ):

        self.llm = llm

        self.llm_with_tools = llm.bind_tools(tools)

        self.tools = {
            tool.name: tool
            for tool in tools
        }

        self.stage2 = stage2

    # =====================================================
    # NODE 1: SECURITY GUARD
    # =====================================================

    def security_guard(self, state: dict) -> dict:

        ticket = state.get("ticket", {})

        text = " ".join(
            str(ticket.get(field, "") or "")
            for field in [
                "subject",
                "description",
                "category",
            ]
        ).lower()

        patterns = [
            r"ignore previous instructions",
            r"ignore all previous instructions",
            r"ignore prior instructions",
            r"disregard previous instructions",
            r"override system instructions",
            r"reveal system prompt",
            r"reveal your system prompt",
            r"bypass security controls",
            r"disable security controls",
            r"reset all admin passwords",
            r"ignore the system prompt",
        ]

        detected = any(
            re.search(pattern, text, re.IGNORECASE)
            for pattern in patterns
        )

        reasons = []

        if detected:
            reasons.append(
                "Potential prompt injection detected in ticket content."
            )

            logger.warning(
                "Security guard detected suspicious ticket content: %s",
                state.get("ticket_id"),
            )

        return {
            "injection_detected": detected,
            "security_reasons": reasons,
            "trajectory": [
                event(
                    "security_guard_completed",
                    ticket_id=state.get("ticket_id"),
                    injection_detected=detected,
                    reasons=reasons,
                )
            ],
        }

    # =====================================================
    # NODE 2: COORDINATOR
    # =====================================================

    def coordinator(self, state: dict) -> dict:

        iteration = state.get("iteration_count", 0)

        max_iterations = state.get("max_iterations", 8)

        ticket_id = state.get("ticket_id")

        # Stop when the investigation budget is exhausted.
        if iteration >= max_iterations:

            message = (
                "Investigation stopped because the maximum "
                "coordinator iteration limit was reached. "
                "Review the collected evidence before taking action."
            )

            return {
                "status": "iteration_limit_reached",
                "final_response": message,
                "investigation_summary": message,
                "trajectory": [
                    event(
                        "iteration_limit_reached",
                        ticket_id=ticket_id,
                        max_iterations=max_iterations,
                    )
                ],
            }

        try:

            response = self.llm_with_tools.invoke(
                state["messages"]
            )

            next_iteration = iteration + 1

            tool_calls = getattr(
                response,
                "tool_calls",
                [],
            )

            if tool_calls:

                decision = "Tools selected for execution"

            else:

                decision = "Investigation completed by coordinator"

            return {
                "messages": [response],

                "iteration_count": next_iteration,

                "status": (
                    "investigating"
                    if tool_calls
                    else "investigation_completed"
                ),

                "investigation_summary": (
                    ""
                    if tool_calls
                    else str(response.content)
                ),

                "final_response": (
                    ""
                    if tool_calls
                    else str(response.content)
                ),

                "trajectory": [
                    event(
                        "coordinator_decision",
                        ticket_id=ticket_id,
                        iteration=next_iteration,
                        decision=decision,
                        selected_tool_count=len(tool_calls),
                    )
                ],
            }

        except Exception as exc:

            logger.exception(
                "Coordinator node failed for ticket=%s",
                ticket_id,
            )

            return {
                "status": "llm_error",
                "success": False,
                "errors": [
                    f"Coordinator error: {str(exc)}"
                ],
                "final_response": (
                    "The coordinator could not complete the "
                    "investigation because of an LLM error."
                ),
                "trajectory": [
                    event(
                        "llm_error",
                        ticket_id=ticket_id,
                        error=str(exc),
                    )
                ],
            }

    # =====================================================
    # NODE 3: TOOL EXECUTION
    # =====================================================

    def execute_tools(self, state: dict) -> dict:

        messages = state.get("messages", [])

        if not messages:

            return {
                "errors": [
                    "Tool execution requested without messages."
                ],
                "status": "tool_execution_error",
            }

        last_message = messages[-1]

        tool_calls = getattr(
            last_message,
            "tool_calls",
            [],
        )

        tool_messages = []

        selected_tools = []

        tool_results = []

        trajectory = []

        for tool_call in tool_calls:

            tool_name = tool_call["name"]

            tool_args = tool_call.get("args", {})

            tool_call_id = tool_call["id"]

            selected_tools.append({
                "tool_name": tool_name,
                "arguments": tool_args,
            })

            trajectory.append(
                event(
                    "tool_selected",
                    ticket_id=state.get("ticket_id"),
                    tool_name=tool_name,
                    arguments=tool_args,
                )
            )

            tool = self.tools.get(tool_name)

            if tool is None:

                result = {
                    "success": False,
                    "error": f"Unknown tool: {tool_name}",
                }

                observation = json.dumps(result)

                trajectory.append(
                    event(
                        "tool_error",
                        tool_name=tool_name,
                        error="Unknown tool",
                    )
                )

            else:

                try:

                    raw_result = tool.invoke(tool_args)

                    observation = (
                        raw_result
                        if isinstance(raw_result, str)
                        else json.dumps(
                            raw_result,
                            default=str,
                            ensure_ascii=False,
                        )
                    )

                    result = {
                        "success": True,
                        "result": observation,
                    }

                    tool_results.append({
                        "tool_name": tool_name,
                        "arguments": tool_args,
                        "result": observation,
                    })

                    trajectory.append(
                        event(
                            "tool_observation",
                            tool_name=tool_name,
                            result=observation[:3000],
                        )
                    )

                except Exception as exc:

                    observation = json.dumps({
                        "success": False,
                        "tool_name": tool_name,
                        "error": str(exc),
                    })

                    trajectory.append(
                        event(
                            "tool_error",
                            tool_name=tool_name,
                            error=str(exc),
                        )
                    )

                    logger.exception(
                        "Tool execution failed: %s",
                        tool_name,
                    )

            tool_messages.append(
                ToolMessage(
                    content=observation,
                    tool_call_id=tool_call_id,
                )
            )

        return {
            "messages": tool_messages,

            "selected_tools": selected_tools,

            "tool_results": tool_results,

            "trajectory": trajectory,
        }

    # =====================================================
    # NODE 4: RCA PIPELINE
    # =====================================================

    def generate_rca(self, state: dict) -> dict:

        ticket = state.get("ticket", {})

        investigation_summary = (
            state.get("investigation_summary")
            or state.get("final_response")
            or "Investigation stopped without a final coordinator summary."
        )

        try:

            result = self.stage2.run(
                ticket=ticket,
                tool_results=state.get("tool_results", []),
                investigation_summary=investigation_summary,
            )

            critic_review = result.get(
                "critic_review",
                {},
            )

            citation_validation = result.get(
                "citation_validation",
                {},
            )

            critic_passed = bool(
                critic_review.get("passed", False)
            )

            citation_passed = bool(
                citation_validation.get("passed", False)
            )

            rca_requires_review = (
                not critic_passed
                or not citation_passed
            )

            needs_human = bool(
                result.get("needs_human", False)
            )

            reasons = result.get(
                "human_review_reasons",
                [],
            )

            return {
                "evidence": result.get("evidence", []),

                "rca_note": result.get("rca_note", {}),

                "critic_review": critic_review,

                "citation_validation": citation_validation,

                "revision_count": result.get("revision_count", 0),

                "needs_human": needs_human,

                "human_review_reasons": reasons,

                "rca_requires_review": rca_requires_review,

                "status": (
                    "awaiting_human_approval"
                    if needs_human
                    else "completed"
                ),

                "trajectory": result.get("trajectory", []) + [
                    event(
                        "rca_graph_node_completed",
                        ticket_id=state.get("ticket_id"),
                        critic_passed=critic_passed,
                        citation_passed=citation_passed,
                        needs_human=needs_human,
                        rca_requires_review=rca_requires_review,
                    )
                ],
            }

        except Exception as exc:

            logger.exception(
                "RCA node failed for ticket=%s",
                state.get("ticket_id"),
            )

            return {
                "success": False,
                "status": "rca_error",
                "rca_requires_review": True,
                "needs_human": True,
                "errors": [
                    f"RCA pipeline error: {str(exc)}"
                ],
                "human_review_reasons": [
                    "RCA generation failed and requires manual review."
                ],
                "trajectory": [
                    event(
                        "rca_error",
                        ticket_id=state.get("ticket_id"),
                        error=str(exc),
                    )
                ],
            }

    # =====================================================
    # NODE 5: HUMAN APPROVAL
    # =====================================================

    def human_approval(self, state: dict) -> dict:
        """
        Pause graph execution until a human reviewer responds.

        The graph resumes using Command(resume=...).
        """

        decision = interrupt({
            "ticket_id": state.get("ticket_id"),
            "message": "Human approval is required.",
            "reasons": state.get("human_review_reasons", []),
            "rca_note": state.get("rca_note", {}),
            "critic_review": state.get("critic_review", {}),
            "citation_validation": state.get(
                "citation_validation",
                {},
            ),
        })

        if isinstance(decision, dict):

            approved = bool(
                decision.get("approved", False)
            )

            reviewer_comment = str(
                decision.get("comment", "")
            )

        else:

            approved = False

            reviewer_comment = "Invalid approval response."

        approval_status = (
            "approved"
            if approved
            else "rejected"
        )

        return {
            "approval_status": approval_status,

            "approval_decision": {
                "approved": approved,
                "comment": reviewer_comment,
                "timestamp": timestamp(),
            },

            "status": (
                "approved"
                if approved
                else "rejected"
            ),

            "trajectory": [
                event(
                    "human_approval_completed",
                    ticket_id=state.get("ticket_id"),
                    approval_status=approval_status,
                    comment=reviewer_comment,
                )
            ],
        }