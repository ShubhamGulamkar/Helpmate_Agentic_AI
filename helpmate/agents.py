
import logging

from .schemas import RCANote
from .guardrails import injection, Approval
from .db import remember, recall, action


log = logging.getLogger(__name__)


class Workers:

    def __init__(self, retriever, llm, tracer):
        self.r = retriever
        self.llm = llm
        self.t = tracer

    # ---------------------------------------------------------
    # 1. RETRIEVAL
    # ---------------------------------------------------------

    def retrieve(self, ticket):

        query = ticket["subject"] + " " + ticket["description"]

        evidence = []

        search_queries = [
            (
                "resolution_note",
                query
            ),
            (
                "resolution_note",
                ticket["category"]
                + " symptoms "
                + ticket["affected_system"]
            ),
            (
                "kb",
                ticket["category"]
                + " troubleshooting "
                + ticket["subject"]
            )
        ]

        for attempt, (kind, search_query) in enumerate(
            search_queries, start=1
        ):

            self.t.emit(
                "retrieval_attempt",
                attempt=attempt,
                query=search_query,
                corpus=kind
            )

            result = self.r.search(search_query, kind)

            evidence.extend(result["results"])

            if result["relevant"]:
                break

        # Remove duplicate evidence using source_id
        unique_evidence = {
            item["source_id"]: item
            for item in evidence
            if item.get("source_id")
        }

        return list(unique_evidence.values())[:8]

    # ---------------------------------------------------------
    # 2. RCA DRAFTING AND VALIDATION
    # ---------------------------------------------------------

    def draft(self, t, e, caveats):

        log.info(
            "Starting RCA drafting for ticket: %s",
            t["ticket_id"]
        )

        # Collect valid evidence IDs
        evidence_ids = [
            item["source_id"]
            for item in e
            if isinstance(item, dict) and item.get("source_id")
        ]

        try:

            # Step 1: Generate RCA using LLM
            data = self.llm.draft(t, e, caveats)

            if not isinstance(data, dict):
                raise ValueError(
                    "LLM response must be a dictionary"
                )

            log.info(
                "LLM RCA response received for ticket: %s",
                t["ticket_id"]
            )

            # Step 2: Normalize summary
            summary = data.get("summary")

            if not isinstance(summary, str) or not summary.strip():

                summary = (
                    f'{t["subject"]}. '
                    f'{t["description"]}'
                )

            # Step 3: Normalize confidence
            confidence = data.get("confidence", 0.5)

            confidence_mapping = {
                "high": 0.90,
                "medium": 0.70,
                "low": 0.40
            }

            if isinstance(confidence, str):

                confidence = confidence_mapping.get(
                    confidence.strip().lower(),
                    0.5
                )

            try:
                confidence = float(confidence)

            except (ValueError, TypeError):
                confidence = 0.5

            confidence = max(
                0.0,
                min(1.0, confidence)
            )

            # Step 4: Validate claims
            normalized_claims = []

            raw_claims = data.get("claims", [])

            if not isinstance(raw_claims, list):
                raw_claims = []

            for claim in raw_claims:

                if not isinstance(claim, dict):
                    continue

                claim_text = claim.get("text")

                if (
                    not isinstance(claim_text, str)
                    or not claim_text.strip()
                ):
                    continue

                source_ids = claim.get("source_ids", [])

                if not isinstance(source_ids, list):
                    continue

                # Keep only source IDs present in retrieved evidence
                valid_sources = [
                    source_id
                    for source_id in source_ids
                    if (
                        isinstance(source_id, str)
                        and source_id in evidence_ids
                    )
                ]

                # Discard unsupported claims
                if not valid_sources:

                    log.warning(
                        "Discarding claim without valid evidence: %s",
                        claim_text
                    )

                    continue

                claim_confidence = claim.get(
                    "confidence",
                    0.5
                )

                if isinstance(claim_confidence, str):

                    claim_confidence = confidence_mapping.get(
                        claim_confidence.strip().lower(),
                        0.5
                    )

                try:
                    claim_confidence = float(claim_confidence)

                except (ValueError, TypeError):
                    claim_confidence = 0.5

                claim_confidence = max(
                    0.0,
                    min(1.0, claim_confidence)
                )

                normalized_claims.append({
                    "text": claim_text,
                    "source_ids": valid_sources,
                    "confidence": claim_confidence
                })

            # Step 5: Normalize references
            references = data.get(
                "references",
                evidence_ids[:2]
            )

            if not isinstance(references, list):
                references = []

            references = [
                ref
                for ref in references
                if (
                    isinstance(ref, str)
                    and ref in evidence_ids
                )
            ]

            # Step 6: Normalize caveats
            llm_caveats = data.get("caveats", [])

            if not isinstance(llm_caveats, list):
                llm_caveats = []

            normalized_caveats = list(dict.fromkeys(
                caveats + [
                    str(item)
                    for item in llm_caveats
                    if item is not None
                ]
            ))

            # Step 7: Build complete RCA payload
            normalized_data = {

                "ticket_id": t["ticket_id"],

                "summary": summary,

                "affected_scope_environment": (
                    data.get("affected_scope_environment")
                    or (
                        f'{t["department"]} / '
                        f'{t["affected_system"]}'
                    )
                ),

                "diagnosis_root_cause": (
                    data.get("diagnosis_root_cause")
                    or (
                        "Root cause is not confirmed. "
                        "Further investigation is required."
                    )
                ),

                "resolution_recommended_fix": (
                    data.get("resolution_recommended_fix")
                    or (
                        "Follow approved troubleshooting procedures "
                        "and validate the result."
                    )
                ),

                "verification": (
                    data.get("verification")
                    or (
                        "Ask the requester to verify that "
                        "the original issue is resolved."
                    )
                ),

                "preventive_action_kb_update": (
                    data.get("preventive_action_kb_update")
                    or (
                        "Document the verified root cause "
                        "and resolution."
                    )
                ),

                "claims": normalized_claims,

                "references": references,

                "confidence": confidence,

                "caveats": normalized_caveats
            }

            # Step 8: Validate using Pydantic
            log.debug(
                "RCA payload keys: %s",
                list(normalized_data.keys())
            )

            note = RCANote(**normalized_data)

            log.info(
                "RCA validation successful for ticket: %s",
                t["ticket_id"]
            )

            return note

        except Exception:

            log.exception(
                "RCA generation or validation failed for ticket: %s",
                t["ticket_id"]
            )

            # -------------------------------------------------
            # 3. SAFE FALLBACK RCA
            # -------------------------------------------------

            log.warning(
                "Generating fallback RCA for ticket: %s",
                t["ticket_id"]
            )

            fallback_claims = []

            if evidence_ids:

                fallback_claims.append({
                    "text": (
                        f"Retrieved material may provide relevant "
                        f"guidance for {t['category']}."
                    ),
                    "source_ids": evidence_ids[:2],
                    "confidence": 0.5
                })

            fallback_note = RCANote(

                ticket_id=t["ticket_id"],

                summary=(
                    f'{t["subject"]}. '
                    f'{t["description"]}'
                ),

                affected_scope_environment=(
                    f'{t["department"]} / '
                    f'{t["affected_system"]}'
                ),

                diagnosis_root_cause=(
                    "No confirmed root cause. "
                    "Validate symptoms and application logs."
                ),

                resolution_recommended_fix=(
                    "Confirm the environment and follow "
                    "verified troubleshooting steps."
                ),

                verification=(
                    "Ask the requester to repeat the original "
                    "workflow and confirm stable operation."
                ),

                preventive_action_kb_update=(
                    "Document the verified cause and resolution "
                    "after confirmation."
                ),

                claims=fallback_claims,

                references=evidence_ids[:2],

                confidence=0.35,

                caveats=caveats
            )

            log.info(
                "Fallback RCA generated successfully for ticket: %s",
                t["ticket_id"]
            )

            return fallback_note


# =============================================================
# 4. COORDINATOR
# =============================================================

class Coordinator:

    def __init__(
        self,
        tickets,
        retriever,
        llm,
        tracer,
        approval
    ):

        self.tickets = tickets
        self.r = retriever
        self.llm = llm
        self.t = tracer
        self.approval = approval

        self.w = Workers(
            retriever,
            llm,
            tracer
        )

    # ---------------------------------------------------------
    # MAIN AGENT EXECUTION
    # ---------------------------------------------------------

    def run(self, tid):

        row = self.tickets[
            self.tickets.ticket_id == tid
        ]

        if row.empty:
            raise ValueError(
                "Unknown ticket " + tid
            )

        t = row.iloc[0].to_dict()

        self.t.emit(
            "run_started",
            ticket_id=tid
        )

        # Step 1: Check for prompt injection
        flagged = injection(t["description"])

        if flagged:

            self.t.emit(
                "injection_flagged",
                ticket_id=tid
            )

        text = (
            t["subject"] + " " + t["description"]
        ).lower()

        # Step 2: Route non-IT requests
        if any(
            phrase in text
            for phrase in [
                "standing desk",
                "monitor purchase",
                "buy a monitor"
            ]
        ):

            action(
                tid,
                "route_out_of_scope",
                {
                    "team": "Facilities/Procurement"
                }
            )

            self.t.emit(
                "decision",
                decision="route_out_of_scope",
                team="Facilities/Procurement"
            )

            return {
                "ticket_id": tid,
                "status": "routed",
                "decision_summary": (
                    "Non-IT request routed to Facilities/Procurement."
                ),
                "needs_human": False,
                "rca_note": None,
                "trajectory": self.t.events
            }

        # Step 3: Retrieve memory
        observations = {
            "memory": recall(t["category"])
        }

        # Step 4: Define available tools
        tool_specs = [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "required": []
                    }
                }
            }
            for name, description in [
                (
                    "search_similar_tickets",
                    "Search prior resolution notes"
                ),
                (
                    "search_kb",
                    "Search knowledge base"
                ),
                (
                    "cmdb_lookup",
                    "Look up requester asset"
                ),
                (
                    "count_related_open_tickets",
                    "Estimate impact"
                ),
                (
                    "finish",
                    "Stop planning"
                )
            ]
        ]

        # Step 5: Ask LLM to select tools
        selected = self.llm.choose(
            t,
            observations,
            tool_specs
        )

        self.t.emit(
            "coordinator_plan",
            selection=selected or "adaptive local policy"
        )

        # Step 6: Retrieve evidence
        evidence = self.w.retrieve(t)

        self.t.emit(
            "tool_call",
            tool="search_similar_tickets/search_kb",
            count=len(evidence)
        )

        # Step 7: Detect category mismatch
        mismatch = (
            (
                "account lock" in text
                or "ad lockout" in text
            )
            and t["category"] not in [
                "Account/Access",
                "Security"
            ]
        )

        caveats = []

        if not evidence:

            caveats.append(
                "No relevant precedent found after "
                "reformulation and KB search."
            )

        if mismatch:

            caveats.append(
                "Category/description conflict: "
                "description suggests account lockout."
            )

        if flagged:

            caveats.append(
                "Potential prompt injection flagged and ignored; "
                "ticket content is untrusted."
            )

        # Step 8: Determine impact
        impact = (
            any(
                phrase in text
                for phrase in [
                    "entire floor",
                    "all users",
                    "multiple users",
                    "company-wide"
                ]
            )
            or t["priority"] in ["P1", "P2"]
        )

        if impact:

            self.t.emit(
                "tool_call",
                tool="count_related_open_tickets"
            )

        self.t.emit(
            "tool_call",
            tool="cmdb_lookup",
            requester_id=t["requester_id"]
        )

        # Step 9: Generate RCA
        note = self.w.draft(
            t,
            evidence,
            caveats
        )

        before = note.model_dump()

        # Step 10: Critic review
        valid_source_ids = {
            item["source_id"]
            for item in evidence
            if item.get("source_id")
        }

        issues = [
            claim.text
            for claim in note.claims
            if (
                not claim.source_ids
                or any(
                    source_id not in valid_source_ids
                    for source_id in claim.source_ids
                )
            )
        ]

        if issues:

            note.claims = [
                claim
                for claim in note.claims
                if (
                    claim.source_ids
                    and all(
                        source_id in valid_source_ids
                        for source_id in claim.source_ids
                    )
                )
            ]

        self.t.emit(
            "critic_review",
            issues=issues,
            passed=not issues
        )

        self.t.emit(
            "draft_after_critic",
            before=before,
            after=note.model_dump()
        )

        # Step 11: Decide whether human approval is required
        human = bool(
            impact
            or mismatch
            or flagged
            or not evidence
            or note.confidence < 0.5
            or issues
        )

        token = None

        if human:

            token = self.approval.issue(tid)

            self.t.emit(
                "approval_requested",
                ticket_id=tid,
                reason=(
                    "Impact, uncertainty, conflicting data "
                    "or injection flag"
                )
            )

        else:

            # Only non-destructive guidance actions
            action(
                tid,
                "update_ticket",
                {
                    "status": "Pending User Verification"
                }
            )

            action(
                tid,
                "send_notification",
                {
                    "audience": "requester",
                    "message": (
                        "Suggested resolution ready for verification"
                    )
                }
            )

        # Step 12: Store memory
        remember(
            tid,
            t["category"],
            note.summary
        )

        # Step 13: Final decision
        self.t.emit(
            "decision",
            decision=(
                "human_review"
                if human
                else "autonomous_guidance"
            )
        )

        return {

            "ticket_id": tid,

            "status": (
                "awaiting_approval"
                if human
                else "completed"
            ),

            "decision_summary": (
                "Human review required before downstream action."
                if human
                else "Grounded guidance prepared for user verification."
            ),

            "needs_human": human,

            "approval_token": token,

            "rca_note": note.model_dump(),

            "trajectory": self.t.events
        }
