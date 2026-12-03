from __future__ import annotations

import logging
import uuid

import pandas as pd

from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
)

from langgraph.types import Command

from .config import DATA

from .tools import ToolContext, build_toolset

from .agents.stage2_pipeline import Stage2Pipeline

from .graph.main_graph import build_help_mate_graph

from .graph.prompts import SYSTEM_PROMPT


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

log = logging.getLogger(__name__)

runtime = None


def get():

    global runtime

    if runtime is not None:
        return runtime

    # -------------------------------------------------
    # LOAD DATA
    # -------------------------------------------------

    if not (DATA / "tickets.csv").exists():

        from data.generate_data import generate

        generate()

    tickets = pd.read_csv(
        DATA / "tickets.csv",
        dtype=str,
    ).fillna("")

    heldout_path = DATA / "heldout_tickets.csv"

    heldout = (
        pd.read_csv(
            heldout_path,
            dtype=str,
        ).fillna("")
        if heldout_path.exists()
        else pd.DataFrame(columns=tickets.columns)
    )

    all_tickets = pd.concat(
        [tickets, heldout],
        ignore_index=True,
    ).drop_duplicates(
        subset=["ticket_id"],
        keep="first",
    )

    # -------------------------------------------------
    # TOOL CONTEXT
    # -------------------------------------------------

    context = ToolContext(
        project_root=DATA.parent,
    )

    tools = build_toolset(context)

    # -------------------------------------------------
    # STAGE 2 PIPELINE
    # -------------------------------------------------

    stage2 = Stage2Pipeline()

    # -------------------------------------------------
    # LANGGRAPH
    # -------------------------------------------------

    graph, checkpoint_connection = build_help_mate_graph(
        project_root=DATA.parent,
        tools=tools,
        stage2=stage2,
    )

    runtime = {
        "tickets": tickets,
        "all_tickets": all_tickets,
        "context": context,
        "tools": tools,
        "stage2": stage2,
        "graph": graph,
        "checkpoint_connection": checkpoint_connection,
    }

    log.info(
        "HelpMate LangGraph runtime initialized."
    )

    return runtime


def run_ticket(
    tid: str,
    thread_id: str | None = None,
) -> dict:

    rt = get()

    # -------------------------------------------------
    # FIND TICKET
    # -------------------------------------------------

    matched = rt["all_tickets"][
        rt["all_tickets"]["ticket_id"].astype(str)
        == str(tid)
    ]

    if matched.empty:

        raise ValueError(
            f"Ticket {tid} was not found in "
            "tickets.csv or heldout_tickets.csv."
        )

    ticket = matched.iloc[0].to_dict()

    # -------------------------------------------------
    # THREAD ID
    # -------------------------------------------------

    thread_id = thread_id or (
        f"helpmate-{tid}-{uuid.uuid4().hex[:10]}"
    )

    config = {
        "configurable": {
            "thread_id": thread_id,
        },
        "recursion_limit": 100,
    }

    # -------------------------------------------------
    # INITIAL GRAPH STATE
    # -------------------------------------------------

    problem_description = (
        f"Investigate ticket ID: {tid}"
    )

    initial_state = {

        "ticket_id": str(tid),

        "ticket": ticket,

        "problem_description": problem_description,

        "messages": [
            SystemMessage(
                content=SYSTEM_PROMPT
            ),
            HumanMessage(
                content=problem_description
            ),
        ],

        "iteration_count": 0,

        "max_iterations": 8,

        "selected_tools": [],

        "tool_results": [],

        "injection_detected": False,

        "security_reasons": [],

        "investigation_summary": "",

        "evidence": [],

        "revision_count": 0,

        "needs_human": False,

        "human_review_reasons": [],

        "approval_status": "not_required",

        "trajectory": [],

        "errors": [],

        "status": "started",

        "success": True,
    }

    log.info(
        "Starting LangGraph investigation for ticket=%s thread=%s",
        tid,
        thread_id,
    )

    # -------------------------------------------------
    # EXECUTE GRAPH
    # -------------------------------------------------

    result = rt["graph"].invoke(
        initial_state,
        config=config,
    )

    # -------------------------------------------------
    # DETECT INTERRUPT
    # -------------------------------------------------

    interrupts = result.get(
        "__interrupt__",
        [],
    )

    is_interrupted = bool(interrupts)

    if is_interrupted:

        status = "awaiting_human_approval"

    else:

        status = result.get(
            "status",
            "completed",
        )

    critic_review = result.get(
        "critic_review",
        {},
    )

    citation_validation = result.get(
        "citation_validation",
        {},
    )

    # -------------------------------------------------
    # FINAL RESPONSE
    # -------------------------------------------------

    return {

        "success": result.get(
            "success",
            True,
        ),

        "ticket_id": tid,

        "thread_id": thread_id,

        "status": status,

        "decision_summary": result.get(
            "investigation_summary",
            result.get("final_response", ""),
        ),

        "final_response": result.get(
            "final_response",
            "",
        ),

        "rca_note": result.get(
            "rca_note",
        ),

        "critic_review": critic_review,

        "citation_validation": citation_validation,

        "evidence": result.get(
            "evidence",
            [],
        ),

        "revision_count": result.get(
            "revision_count",
            0,
        ),

        "needs_human": result.get(
            "needs_human",
            False,
        ),

        "rca_requires_review": result.get(
            "rca_requires_review",
            False,
        ),

        "human_review_reasons": result.get(
            "human_review_reasons",
            [],
        ),

        # "approval_status": result.get(
        #     "approval_status",
        #     "not_required",
        # ),
        "approval_status": (
            "pending"
            if is_interrupted
            else result.get(
                "approval_status",
                "not_required",
            )
        ),

        "approval_interrupt": (
            str(interrupts)
            if is_interrupted
            else None
        ),

        "iterations": result.get(
            "iteration_count",
            0,
        ),

        "selected_tools": result.get(
            "selected_tools",
            [],
        ),

        "tool_results": result.get(
            "tool_results",
            [],
        ),

        "trajectory": result.get(
            "trajectory",
            [],
        ),

        "errors": result.get(
            "errors",
            [],
        ),
    }


def resume_ticket(
    thread_id: str,
    approved: bool,
    comment: str = "",
) -> dict:

    rt = get()

    config = {
        "configurable": {
            "thread_id": thread_id,
        },
        "recursion_limit": 100,
    }

    result = rt["graph"].invoke(
        Command(
            resume={
                "approved": approved,
                "comment": comment,
            }
        ),
        config=config,
    )

    return {
        "thread_id": thread_id,

        "status": result.get(
            "status",
            "completed",
        ),

        "approval_status": result.get(
            "approval_status",
        ),

        "approval_decision": result.get(
            "approval_decision",
        ),

        "rca_note": result.get(
            "rca_note",
        ),

        "trajectory": result.get(
            "trajectory",
            [],
        ),
    }


# STAGE 3.1 Working

# """Application service that connects Stage 1 investigation and Stage 2 RCA."""
# import logging

# import pandas as pd

# from .config import DATA
# from .trace import Tracer
# from .llm import LLM
# from .guardrails import Approval
# from .agents import HelpMateCoordinator, Stage2Pipeline
# from .tools.common import ToolContext

# logging.basicConfig(
#     level=logging.INFO,
#     format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
# )
# log = logging.getLogger(__name__)
# runtime = None


# def get():
#     global runtime
#     if runtime is not None:
#         return runtime

#     if not (DATA / "tickets.csv").exists():
#         from data.generate_data import generate
#         generate()

#     tickets = pd.read_csv(DATA / "tickets.csv", dtype=str).fillna("")
#     heldout_path = DATA / "heldout_tickets.csv"
#     heldout = (
#         pd.read_csv(heldout_path, dtype=str).fillna("")
#         if heldout_path.exists()
#         else pd.DataFrame(columns=tickets.columns)
#     )
#     all_tickets = pd.concat([tickets, heldout], ignore_index=True).drop_duplicates(
#         subset=["ticket_id"], keep="first"
#     )
#     context = ToolContext(project_root=DATA.parent)
#     retriever = context.get_retriever()
#     tracer = Tracer()
#     llm = LLM()
#     approval = Approval()

#     coordinator = HelpMateCoordinator(project_root=DATA.parent)
#     stage2 = Stage2Pipeline()

#     runtime = {
#         "tickets": tickets,
#         "all_tickets": all_tickets,
#         "tracer": tracer,
#         "retriever": retriever,
#         "llm": llm,
#         "approval": approval,
#         "coordinator": coordinator,
#         "stage2": stage2,
#     }
#     log.info("Runtime ready. LLM enabled=%s", llm.enabled)
#     return runtime


# def run_ticket(tid: str) -> dict:
#     rt = get()
#     # Held-out tickets are allowed for direct evaluation, but the Stage 1
#     # historical retriever continues to exclude the held-out dataset.
#     matched = rt["all_tickets"][rt["all_tickets"]["ticket_id"].astype(str) == str(tid)]
#     if matched.empty:
#         raise ValueError(f"Ticket {tid} was not found in tickets.csv""or heldout_tickets.csv")
#     ticket = matched.iloc[0].to_dict()

#     investigation = rt["coordinator"].run(ticket_id=tid)
#     if not investigation.get("success"):
#         return {
#             "success": False,
#             "ticket_id": tid,
#             "status": investigation.get("status", "investigation_failed"),
#             "decision_summary": investigation.get("final_response") or investigation.get("error", "Investigation failed."),
#             "rca_note": None,
#             "critic_review": None,
#             "citation_validation": None,
#             "needs_human": True,
#             "approval_token": rt["approval"].issue(tid),
#             "iterations": investigation.get("iterations", 0),
#             "tool_results": investigation.get("tool_results", []),
#             "trajectory": investigation.get("trajectory", []),
#         }

#     stage2_result = rt["stage2"].run(
#         ticket=ticket,
#         tool_results=investigation.get("tool_results", []),
#         investigation_summary=str(investigation.get("final_response", "")),
#     )

#     needs_human = bool(stage2_result["needs_human"])
#     approval_token = rt["approval"].issue(tid) if needs_human else None
#     trajectory = investigation.get("trajectory", []) + stage2_result.get("trajectory", [])

#     return {
#         "success": True,
#         "ticket_id": tid,
#         "status": "needs_human_review" if needs_human else "completed",
#         "decision_summary": investigation.get("final_response", ""),
#         "rca_note": stage2_result["rca_note"],
#         "critic_review": stage2_result["critic_review"],
#         "citation_validation": stage2_result["citation_validation"],
#         "evidence": stage2_result["evidence"],
#         "revision_count": stage2_result["revision_count"],
#         "needs_human": needs_human,
#         "approval_token": approval_token,
#         "iterations": investigation.get("iterations", 0),
#         "tool_results": investigation.get("tool_results", []),
#         "trajectory": trajectory,
#     }




# STAGE1 Working


# import logging
# import pandas as pd

# from .config import DATA
# from .trace import Tracer
# from .llm import LLM
# from .guardrails import Approval
# from .agents import HelpMateCoordinator
# from .tools.common import ToolContext

# logging.basicConfig(
#     level=logging.INFO,
#     format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
# )

# log = logging.getLogger(__name__)

# runtime = None


# def get():
#     global runtime

#     if runtime is not None:
#         return runtime

#     # Generate synthetic data if it does not exist.
#     if not (DATA / "tickets.csv").exists():
#         from data.generate_data import generate
#         generate()

#     tickets = pd.read_csv(
#         DATA / "tickets.csv",
#         dtype=str
#     ).fillna("")

#     # Shared retrieval context.
#     context = ToolContext(project_root=DATA.parent)
#     retriever = context.get_retriever()

#     # Existing project components retained for UI compatibility.
#     tracer = Tracer()
#     llm = LLM()
#     approval = Approval()

#     # Initialize the actual dynamic coordinator.
#     coordinator = HelpMateCoordinator(
#         project_root=DATA.parent
#     )

#     runtime = {
#         "tickets": tickets,
#         "tracer": tracer,
#         "retriever": retriever,
#         "llm": llm,
#         "approval": approval,
#         "coordinator": coordinator
#     }

#     log.info(
#         "Runtime ready. LLM enabled=%s",
#         llm.enabled
#     )

#     return runtime


# def run_ticket(tid):
#     rt = get()

#     # Run the dynamic coordinator.
#     result = rt["coordinator"].run(
#         ticket_id=tid
#     )

#     # Adapt the coordinator response to the current Streamlit UI.
#     return {
#         "success": result.get("success", False),
#         "ticket_id": tid,
#         "status": result.get("status", "unknown"),

#         "decision_summary": result.get(
#             "final_response",
#             "No final response was generated."
#         ),

#         # Stage 1 does not yet generate structured RCA.
#         "rca_note": None,

#         # Stage 1 does not yet implement graph-based HITL.
#         "needs_human": False,
#         "approval_token": None,

#         "iterations": result.get("iterations", 0),
#         "tool_results": result.get("tool_results", []),
#         "trajectory": result.get("trajectory", [])
#     }




# import pandas as pd,logging
# from .config import DATA,MAX_STEPS
# from .trace import Tracer
# from .retrieval import Retriever
# from .llm import LLM
# from .agents import HelpMateCoordinator
# from .guardrails import Approval
# from .graph import build
# import logging

# logging.basicConfig(
#     level=logging.DEBUG,
#     format=(
#         "%(asctime)s | "
#         "%(levelname)s | "
#         "%(name)s | "
#         "%(message)s"
#     )
# )

# log = logging.getLogger(__name__)

# log=logging.getLogger(__name__);runtime=None

# def get():
#  global runtime
#  if runtime:return runtime
#  if not (DATA/"tickets.csv").exists():
#   from data.generate_data import generate;generate()
#  tickets=pd.read_csv(DATA/"tickets.csv").fillna("")
#  tracer=Tracer();r=Retriever();llm=LLM();approval=Approval()
#  c=HelpMateCoordinator(tickets,r,llm,tracer,approval)
#  runtime={"tickets":tickets,"tracer":tracer,"retriever":r,"llm":llm,"approval":approval,"coordinator":c,"graph":build(c)}
#  log.info("Runtime ready. LLM enabled=%s",llm.enabled);return runtime
# def run_ticket(tid):
#  rt=get();return rt["graph"].invoke({"ticket":{"ticket_id":tid},"response":{}})["response"]
