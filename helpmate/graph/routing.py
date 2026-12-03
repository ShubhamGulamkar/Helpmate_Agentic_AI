from langgraph.graph import END


def route_after_coordinator(state: dict) -> str:

    if state.get("status") in {
        "llm_error",
        "iteration_limit_reached",
    }:
        return "generate_rca"

    messages = state.get("messages", [])

    if not messages:
        return "generate_rca"

    last_message = messages[-1]

    tool_calls = getattr(
        last_message,
        "tool_calls",
        [],
    )

    if tool_calls:
        return "execute_tools"

    return "generate_rca"


def route_after_tools(state: dict) -> str:

    return "coordinator"


def route_after_rca(state: dict) -> str:

    if state.get("needs_human"):
        return "human_approval"

    return END


def route_after_approval(state: dict) -> str:

    return END

def route_after_security(state: dict) -> str:

    if state.get("injection_detected", False):
        return "generate_rca"

    return "coordinator"