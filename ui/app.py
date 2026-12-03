import pandas as pd
import streamlit as st

from helpmate.service import get, run_ticket
from helpmate.db import action

st.set_page_config(page_title="HelpMate", page_icon="🛠️", layout="wide")
st.title("🛠️ HelpMate — Agentic IT Support")
rt = get()
st.sidebar.metric("Indexed docs", len(rt["retriever"].docs))
st.sidebar.write("LLM:", "Live" if rt["llm"].enabled else "Offline fallback")

tab1, tab2, tab3 = st.tabs(["Ticket Agent", "Scenario Battery", "Architecture & Traces"])

with tab1:
    df = rt["tickets"]
    tid = st.selectbox("Choose ticket", df.ticket_id.tolist())
    row = df[df.ticket_id == tid].iloc[0]
    st.subheader(row.get("subject", ""))
    st.write(row.get("description", ""))
    a, b, c = st.columns(3)
    a.metric("Priority", row.get("priority", "N/A"))
    b.metric("Category", row.get("category", "N/A"))
    c.metric("System", row.get("affected_system", "N/A"))

    if st.button("Run HelpMate", type="primary"):
        with st.spinner("Coordinator, RCA Drafter, and Critic are processing the ticket..."):
            st.session_state.result = run_ticket(tid)

    result = st.session_state.get("result")
    if result and result["ticket_id"] == tid:
        st.info(result.get("decision_summary", "No investigation summary."))
        st.write("Status:", result.get("status"))
        note = result.get("rca_note")
        if note:
            st.subheader("Structured Root Cause Analysis")
            sections = [
                ("Summary", "summary"),
                ("Affected Scope & Environment", "affected_scope_environment"),
                ("Diagnosis & Root Cause", "diagnosis_root_cause"),
                ("Resolution / Recommended Fix", "resolution_recommended_fix"),
                ("Verification", "verification"),
                ("Preventive Action / KB Update", "preventive_action_kb_update"),
            ]
            for label, key in sections:
                st.markdown(f"**{label}**")
                st.write(note.get(key, ""))
            st.markdown("**References**")
            st.write(note.get("references", []))
            st.markdown("**Caveats / Uncertainties**")
            st.write(note.get("caveats", []))
            st.markdown("**Claim-level evidence review**")
            st.dataframe(pd.DataFrame(note.get("claims", [])), use_container_width=True)

        review = result.get("critic_review")
        if review:
            if review.get("passed"):
                st.success("Critic review passed: cited claims were assessed as supported.")
            else:
                st.warning("Critic review did not pass. Human review is required before relying on this RCA.")
            with st.expander("Critic feedback and validation"):
                st.json({
                    "critic_review": review,
                    "citation_validation": result.get("citation_validation"),
                    "revision_count": result.get("revision_count"),
                })

        if result.get("needs_human"):
            st.warning("Human approval required before any mocked escalation action.")
            st.code(result.get("approval_token") or "No approval token generated")
            if st.button("Approve mocked escalation"):
                token = result.get("approval_token")
                if token and rt["approval"].validate(tid, token):
                    action(tid, "create_escalation", {"approved": True, "simulated": True})
                    st.success("Mock escalation approved and recorded. No external system was changed.")
                else:
                    st.error("Approval token is invalid or has already been used.")

        with st.expander("Evidence used by RCA"):
            st.json(result.get("evidence", []))
        with st.expander("Full agent trajectory"):
            st.json(result.get("trajectory", []))

with tab2:
    heldout_path = "data/heldout_tickets.csv"
    try:
        held = pd.read_csv(heldout_path, dtype=str).fillna("")
        st.dataframe(held[[c for c in ["ticket_id", "priority", "category", "subject"] if c in held.columns]], use_container_width=True)
        if st.button("Run held-out scenario battery"):
            output = []
            progress = st.progress(0)
            for index, ticket_row in held.iterrows():
                item = run_ticket(ticket_row.ticket_id)
                output.append({
                    "ticket": ticket_row.ticket_id,
                    "status": item["status"],
                    "critic_passed": (item.get("critic_review") or {}).get("passed", False),
                    "human_review": item["needs_human"],
                    "revisions": item.get("revision_count", 0),
                    "events": len(item["trajectory"]),
                })
                progress.progress((index + 1) / max(len(held), 1))
            st.dataframe(pd.DataFrame(output), use_container_width=True)
    except FileNotFoundError:
        st.warning("data/heldout_tickets.csv was not found. Check your Stage 1 data folder.")

with tab3:
    st.graphviz_chart("digraph G {rankdir=LR;Ticket->Coordinator;Coordinator->Tools;Tools->Coordinator;Coordinator->Evidence;Evidence->Drafter;Drafter->Validator;Validator->Critic;Critic->Drafter[label=revision];Critic->HumanReview;Critic->RCA}")
    st.caption("Stage 1 dynamically investigates. Stage 2 drafts, validates citations, critiques, and revises the RCA.")
    try:
        with open("storage/traces.jsonl", encoding="utf8") as file:
            st.code(file.read()[-12000:], language="json")
    except FileNotFoundError:
        st.info("Run a ticket to create traces.")




# import streamlit as st,pandas as pd
# from helpmate.service import get,run_ticket
# from helpmate.db import action
# st.set_page_config(page_title="HelpMate",page_icon="🛠️",layout="wide")
# st.title("🛠️ HelpMate — Agentic IT Support")
# rt=get()
# st.sidebar.metric("Indexed docs",len(rt["retriever"].docs))
# st.sidebar.write("LLM:", "Live" if rt["llm"].enabled else "Offline fallback")
# tab1,tab2,tab3=st.tabs(["Ticket Agent","Scenario Battery","Architecture & Traces"])
# with tab1:
#  df=rt["tickets"];tid=st.selectbox("Choose ticket",df.ticket_id.tolist())
#  row=df[df.ticket_id==tid].iloc[0]
#  st.subheader(row.subject);st.write(row.description)
#  a,b,c=st.columns(3);a.metric("Priority",row.priority);b.metric("Category",row.category);c.metric("System",row.affected_system)
#  if st.button("Run HelpMate",type="primary"):
#   with st.spinner("Coordinator is selecting tools and reviewing evidence..."):st.session_state.result=run_ticket(tid)
#  r=st.session_state.get("result")
#  if r and r["ticket_id"]==tid:
#   st.info(r["decision_summary"]);st.write("Status:",r["status"])
#   n=r.get("rca_note")
#   if n:
#    for label,key in [("Summary","summary"),("Affected Scope","affected_scope_environment"),("Diagnosis","diagnosis_root_cause"),("Recommended Fix","resolution_recommended_fix"),("Verification","verification"),("Prevention","preventive_action_kb_update")]:
#     st.markdown("**"+label+"**");st.write(n[key])
#    st.write("References:",n["references"]);st.write("Caveats:",n["caveats"]);st.write("Claims:",n["claims"])
#   if r["needs_human"]:
#    st.warning("Human approval required before escalation.")
#    st.code(r.get("approval_token",""))
#    if st.button("Approve mocked escalation"):
#     token=r.get("approval_token")
#     if rt["approval"].validate(tid,token):
#      action(tid,"create_escalation",{"approved":True});st.success("Mock escalation approved and recorded.")
#   with st.expander("Full trajectory"):st.json(r["trajectory"])
# with tab2:
#  held = pd.read_csv(
#     "data/heldout_tickets.csv",
#     dtype=str
# ).fillna("")
#  st.dataframe(held[["ticket_id","priority","category","subject"]],width="stretch")
#  if st.button("Run held-out scenario battery"):
#   out=[];bar=st.progress(0)
#   for i,(_,t) in enumerate(held.iterrows()):
#    x=run_ticket(t.ticket_id);out.append({"ticket":t.ticket_id,"status":x["status"],"human":x["needs_human"],"events":len(x["trajectory"])});bar.progress((i+1)/len(held))
#   st.dataframe(pd.DataFrame(out),width="stretch")
# with tab3:
#  st.graphviz_chart("digraph G {rankdir=LR;Ticket->Coordinator;Coordinator->Retriever;Retriever->Coordinator;Coordinator->Drafter;Drafter->Critic;Critic->Coordinator;Coordinator->Approval;Coordinator->MockActions;Memory->Coordinator}")
#  st.caption("Adaptive coordinator; workers; critic; approval gate; mocked external actions.")
#  try:st.code(open("storage/traces.jsonl",encoding="utf8").read()[-12000:],language="json")
#  except FileNotFoundError:st.info("Run a ticket to create traces.")
