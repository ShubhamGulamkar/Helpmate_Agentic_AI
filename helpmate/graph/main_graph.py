from __future__ import annotations

import os
import sqlite3

from pathlib import Path

from dotenv import load_dotenv

from langchain_openai import ChatOpenAI

from langgraph.graph import (
    StateGraph,
    START,
    END,
)

from langgraph.checkpoint.sqlite import SqliteSaver

from .state import HelpMateState

from .nodes import HelpMateGraphNodes

from .routing import (
    route_after_security,
    route_after_coordinator,
    route_after_tools,
    route_after_rca,
)

from .prompts import SYSTEM_PROMPT

from langchain_core.messages import SystemMessage


load_dotenv()


def build_help_mate_graph(
    project_root,
    tools,
    stage2,
):

    project_root = Path(project_root)

    model_name = os.getenv(
        "OPENAI_MODEL",
        "gpt-4.1-mini",
    )

    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY is missing."
        )

    max_iterations = int(
        os.getenv(
            "HELP_MATE_MAX_TOOL_ITERATIONS",
            "8",
        )
    )

    llm = ChatOpenAI(
        model=model_name,
        temperature=float(
            os.getenv(
                "HELP_MATE_TOOL_TEMPERATURE",
                "0",
            )
        ),
        api_key=api_key,
    )

    nodes = HelpMateGraphNodes(
        llm=llm,
        tools=tools,
        stage2=stage2,
    )

    # -------------------------------------------------
    # GRAPH DEFINITION
    # -------------------------------------------------

    builder = StateGraph(HelpMateState)

    builder.add_node(
        "security_guard",
        nodes.security_guard,
    )

    builder.add_node(
        "coordinator",
        nodes.coordinator,
    )

    builder.add_node(
        "execute_tools",
        nodes.execute_tools,
    )

    builder.add_node(
        "generate_rca",
        nodes.generate_rca,
    )

    builder.add_node(
        "human_approval",
        nodes.human_approval,
    )

    # -------------------------------------------------
    # GRAPH EDGES
    # -------------------------------------------------

    builder.add_edge(
        START,
        "security_guard",
    )

    # builder.add_edge(
    #     "security_guard",
    #     "coordinator",
    # )

    builder.add_conditional_edges(
        "security_guard",
        route_after_security,
        {
            "coordinator": "coordinator",
            "generate_rca": "generate_rca",
        },
    )

    builder.add_conditional_edges(
        "coordinator",
        route_after_coordinator,
        {
            "execute_tools": "execute_tools",
            "generate_rca": "generate_rca",
        },
    )

    builder.add_conditional_edges(
        "execute_tools",
        route_after_tools,
        {
            "coordinator": "coordinator",
        },
    )

    builder.add_conditional_edges(
        "generate_rca",
        route_after_rca,
        {
            "human_approval": "human_approval",
            END: END,
        },
    )

    builder.add_edge(
        "human_approval",
        END,
    )

    # -------------------------------------------------
    # SQLITE CHECKPOINTING
    # -------------------------------------------------

    checkpoint_directory = project_root / "outputs"

    checkpoint_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_path = (
        checkpoint_directory
        / "helpmate_checkpoints.sqlite"
    )

    connection = sqlite3.connect(
        str(checkpoint_path),
        check_same_thread=False,
    )

    checkpointer = SqliteSaver(connection)

    checkpointer.setup()

    graph = builder.compile(
        checkpointer=checkpointer,
    )

    # Keep the connection alive for the lifetime
    # of the application runtime.
    return graph, connection