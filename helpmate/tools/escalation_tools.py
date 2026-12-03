
import uuid

from langchain_core.tools import StructuredTool

from helpmate.tools.common import ToolContext, to_json


def create_escalation_tools(ctx: ToolContext) -> list[StructuredTool]:

    def escalate_ticket(
        ticket_id: str,
        reason: str,
        priority: str = "P2",
        suggested_problem_summary: str = ""
    ) -> str:
        """
        Create a simulated problem-ticket escalation record.
        """

        if not ticket_id.strip():
            return to_json({"error": "ticket_id is required"})

        if not reason.strip():
            return to_json({"error": "reason is required"})

        escalation_id = f"PRB-{uuid.uuid4().hex[:8].upper()}"

        event = ctx.log_action({
            "action": "mock_escalation",
            "escalation_id": escalation_id,
            "ticket_id": ticket_id,
            "reason": reason,
            "priority": priority,
            "suggested_problem_summary": suggested_problem_summary,
            "status": "PENDING_REVIEW"
        })

        return to_json({
            "success": True,
            "message": "Mock escalation record created",
            "escalation_id": escalation_id,
            "status": "PENDING_REVIEW",
            "event": event
        })

    return [
        StructuredTool.from_function(
            func=escalate_ticket,
            name="escalate_ticket",
            description=(
                "Create a simulated problem-management escalation "
                "record for an IT incident that requires specialist "
                "investigation. This creates a mock record only."
            )
        )
    ]
