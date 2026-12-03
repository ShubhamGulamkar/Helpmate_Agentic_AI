
from helpmate.tools.common import ToolContext

from helpmate.tools.ticket_tools import create_ticket_tools
from helpmate.tools.search_tools import create_search_tools
from helpmate.tools.kb_tools import create_kb_tools
from helpmate.tools.cmdb_tools import create_cmdb_tools
from helpmate.tools.notification_tools import create_notification_tools
from helpmate.tools.escalation_tools import create_escalation_tools
from helpmate.tools.approval_tools import create_approval_tools


def build_toolset(ctx: ToolContext):

    tools = []

    tools.extend(create_ticket_tools(ctx))
    tools.extend(create_search_tools(ctx))
    tools.extend(create_kb_tools(ctx))
    tools.extend(create_cmdb_tools(ctx))
    tools.extend(create_notification_tools(ctx))
    tools.extend(create_escalation_tools(ctx))
    tools.extend(create_approval_tools(ctx))

    return tools


__all__ = [
    "ToolContext",
    "build_toolset"
]
