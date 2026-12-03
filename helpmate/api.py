
"""FastAPI endpoints for HelpMate."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .service import get, run_ticket


app = FastAPI(
    title="HelpMate Agent API",
    version="1.1",
)


class RunRequest(BaseModel):
    ticket_id: str = Field(min_length=1, max_length=100)


class ApprovalRequest(BaseModel):
    approval_token: str = Field(min_length=1, max_length=100)


@app.get("/health")
def health():
    runtime = get()

    return {
        "status": "ok",
        "llm_enabled": runtime["llm"].enabled,
    }


@app.get("/tickets")
def tickets():
    return get()["tickets"].to_dict(orient="records")


@app.post("/run")
def run(req: RunRequest):
    try:
        return run_ticket(req.ticket_id.strip())

    except ValueError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc


@app.post("/approve/{ticket_id}")
def approve(ticket_id: str, req: ApprovalRequest):
    """
    Approve and record a simulated escalation.

    A valid token must belong to this ticket, be unexpired,
    and have never been used before.
    """
    ticket_id = ticket_id.strip()

    if not ticket_id:
        raise HTTPException(
            status_code=400,
            detail="ticket_id is required",
        )

    runtime = get()
    approval = runtime["approval"]

    result = approval.approve_and_record(
        tid=ticket_id,
        token=req.approval_token,
    )

    if result is None:
        raise HTTPException(
            status_code=403,
            detail=(
                "Invalid, expired, already-used, or ticket-mismatched "
                "approval token."
            ),
        )

    return {
        "success": True,
        "ticket_id": ticket_id,
        "status": "escalated",
        "escalation_id": result["escalation_id"],
        "action_id": result["action_id"],
        "message": "Human approval recorded. Simulated escalation created.",
    }



# from fastapi import FastAPI,HTTPException
# from pydantic import BaseModel
# from .service import get,run_ticket
# from .db import action
# app=FastAPI(title="HelpMate Agent API",version="1.0")
# class RunRequest(BaseModel):ticket_id:str
# @app.get("/health")
# def health():return {"status":"ok","llm_enabled":get()["llm"].enabled}
# @app.get("/tickets")
# def tickets():return get()["tickets"].to_dict(orient="records")
# @app.post("/run")
# def run(req:RunRequest):
#  try:return run_ticket(req.ticket_id)
#  except ValueError as e:raise HTTPException(404,str(e))
# @app.post("/approve/{ticket_id}")
# def approve(ticket_id:str,approval_token:str):
#  rt=get()
#  if not rt["approval"].validate(ticket_id,approval_token):raise HTTPException(403,"Invalid approval token")
#  action(ticket_id,"create_escalation",{"approved":True})
#  return {"status":"escalated","escalation_id":"ESC-"+ticket_id[-6:]}
