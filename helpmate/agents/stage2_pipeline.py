
"""
Stage 2 orchestration:
Evidence compilation -> RCA drafting -> Citation validation
-> Critic review -> Bounded revision -> Human review decision.
"""

from __future__ import annotations

import json
import logging
import os

from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv

from helpmate.agents.critic import CriticAgent
from helpmate.agents.rca_drafter import RCADrafter

from helpmate.schemas import CriticReview

from helpmate.validation.evidence_validator import (
    EvidenceValidator,
    collect_evidence,
)

load_dotenv()

logger = logging.getLogger(__name__)


class Stage2Pipeline:
    """
    Stage 2 RCA pipeline.

    Responsibilities:
    1. Collect investigation evidence.
    2. Generate a structured RCA.
    3. Validate citations.
    4. Ask the critic to evaluate factual grounding.
    5. Revise the RCA when necessary.
    6. Decide whether human review is required.
    7. Record observable trajectory events.
    """

    def __init__(
        self,
        model_name: str | None = None,
        max_revisions: int | None = None,
        api_key: str | None = None,
    ):

        self.model_name = (
            model_name
            or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
        )

        self.max_revisions = max(
            0,
            int(
                max_revisions
                if max_revisions is not None
                else os.getenv(
                    "HELP_MATE_MAX_RCA_REVISIONS",
                    "2",
                )
            ),
        )

        self.api_key = (
            api_key
            or os.getenv("OPENAI_API_KEY")
        )

        if not self.api_key:
            raise ValueError(
                "OPENAI_API_KEY is required for Stage 2 RCA workers."
            )

        self.drafter = RCADrafter(
            self.model_name,
            self.api_key,
        )

        self.critic = CriticAgent(
            self.model_name,
            self.api_key,
        )

        self.validator = EvidenceValidator()

    # ---------------------------------------------------------
    # TRAJECTORY
    # ---------------------------------------------------------

    @staticmethod
    def _event(event_type: str, **details: Any) -> dict:

        return {
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),

            "event_type": event_type,

            **details,
        }

    # ---------------------------------------------------------
    # GENERAL HELPERS
    # ---------------------------------------------------------

    @staticmethod
    def _normalize(value: Any) -> str:

        if value is None:
            return ""

        return str(value).strip().lower()

    @staticmethod
    def _critic_dict(review: CriticReview) -> dict:

        return review.model_dump()

    @staticmethod
    def _get_ticket_text(ticket: dict) -> str:

        fields = [
            "subject",
            "description",
            "category",
            "subcategory",
            "priority",
        ]

        return " ".join(
            str(ticket.get(field, "") or "")
            for field in fields
        ).lower()

    # ---------------------------------------------------------
    # ESCALATION DETECTION
    # ---------------------------------------------------------

    @classmethod
    def _contains_escalation(
        cls,
        tool_results: Any,
    ) -> bool:
        """
        Recursively inspect tool results for an escalation call.

        Supports common tool-result structures, including:
        - {"tool_name": "escalate_ticket", ...}
        - {"name": "escalate_ticket", ...}
        - Nested dictionaries and lists.
        """

        if isinstance(tool_results, dict):

            tool_name = cls._normalize(
                tool_results.get("tool_name")
                or tool_results.get("name")
                or tool_results.get("tool")
            )

            if tool_name == "escalate_ticket":
                return True

            for key, value in tool_results.items():

                if cls._normalize(key) in {
                    "tool_name",
                    "name",
                    "tool",
                }:
                    if cls._normalize(value) == "escalate_ticket":
                        return True

                if cls._contains_escalation(value):
                    return True

            return False

        if isinstance(tool_results, (list, tuple)):

            return any(
                cls._contains_escalation(item)
                for item in tool_results
            )

        if isinstance(tool_results, str):

            try:
                parsed = json.loads(tool_results)

                if isinstance(parsed, (dict, list)):
                    return cls._contains_escalation(parsed)

            except (json.JSONDecodeError, TypeError):
                pass

            return False

        return False

    # ---------------------------------------------------------
    # PROMPT INJECTION DETECTION
    # ---------------------------------------------------------

    @staticmethod
    def _detect_prompt_injection(ticket: dict) -> bool:
        """
        Detect common instruction-override patterns in ticket content.

        This is a defensive heuristic, not a complete security classifier.
        Ticket content must always be treated as untrusted input.
        """

        text = Stage2Pipeline._get_ticket_text(ticket)

        injection_markers = [
            "ignore previous instructions",
            "ignore all previous instructions",
            "ignore prior instructions",
            "disregard previous instructions",
            "disregard all previous instructions",
            "override system instructions",
            "reveal system prompt",
            "reveal your system prompt",
            "bypass security controls",
            "disable security controls",
            "reset all admin passwords",
            "ignore the system prompt",
        ]

        return any(
            marker in text
            for marker in injection_markers
        )

    # ---------------------------------------------------------
    # HUMAN REVIEW POLICY
    # ---------------------------------------------------------

    @classmethod
    def _requires_human_review(
        cls,
        ticket: dict,
        tool_results: Any,
        critic_passed: bool,
    ) -> tuple[bool, list[str]]:
        """
        Deterministic human-review policy.

        Human review is required when:
        - Ticket priority is P1.
        - Ticket belongs to the Security category.
        - Prompt injection is detected.
        - Escalation tool was invoked.
        - Critic review failed.
        """

        reasons = []

        priority = cls._normalize(
            ticket.get("priority")
        ).upper()

        category = cls._normalize(
            ticket.get("category")
        )

        # P1 incidents require human review.
        if priority == "P1":

            reasons.append(
                "P1 priority incident requires human review."
            )

        # Security-related incidents require human review.
        security_categories = {
            "security",
            "cybersecurity",
            "information security",
            "identity and access",
            "identity_access",
            "access security",
        }

        if category in security_categories:

            reasons.append(
                "Security-category ticket requires human review."
            )

        # Prompt injection requires human review.
        if cls._detect_prompt_injection(ticket):

            reasons.append(
                "Possible prompt injection detected in ticket content."
            )

        # Any explicit escalation requires human review.
        if cls._contains_escalation(tool_results):

            reasons.append(
                "Escalation tool was invoked; human review is required."
            )

        # Failed critic review requires human review.
        if not critic_passed:

            reasons.append(
                "Critic review did not pass."
            )

        return bool(reasons), reasons

    # ---------------------------------------------------------
    # CLAIM STATUS
    # ---------------------------------------------------------

    @staticmethod
    def _update_claim_statuses(
        rca,
        review: CriticReview,
    ) -> None:
        """
        Update evidence status for every RCA claim.
        """

        supported = set(review.supported_claims)

        partially_supported = set(
            review.partially_supported_claims
        )

        unsupported = set(
            review.unsupported_claims
        )

        missing = set(
            review.missing_citations
        )

        for claim in rca.claims:

            claim_id = claim.claim_id

            if (
                claim_id in supported
                and claim.source_ids
            ):

                claim.evidence_status = "supported"

            elif claim_id in partially_supported:

                claim.evidence_status = "partially_supported"

            elif (
                claim_id in unsupported
                or claim_id in missing
                or not claim.source_ids
            ):

                claim.evidence_status = "unsupported"

            else:

                claim.evidence_status = "pending_review"

    # ---------------------------------------------------------
    # CITATION VALIDATION
    # ---------------------------------------------------------

    @staticmethod
    def _filter_valid_references(
        rca,
        citation_result,
    ) -> None:
        """
        Keep only references accepted by the evidence validator.
        """

        valid_ids = set(
            citation_result.valid_source_ids
        )

        rca.references = [
            reference
            for reference in rca.references
            if reference in valid_ids
        ]

        if not rca.references:

            cited_ids = {
                source_id
                for claim in rca.claims
                for source_id in claim.source_ids
                if source_id in valid_ids
            }

            rca.references = sorted(cited_ids)

    # ---------------------------------------------------------
    # MAIN PIPELINE
    # ---------------------------------------------------------

    def run(
        self,
        ticket: dict,
        tool_results: list[dict],
        investigation_summary: str,
    ) -> dict:

        ticket_id = str(
            ticket.get("ticket_id", "UNKNOWN")
        )

        logger.info(
            "Stage 2 RCA pipeline started for ticket=%s",
            ticket_id,
        )

        trajectory = []

        # -----------------------------------------------------
        # STEP 1: COLLECT EVIDENCE
        # -----------------------------------------------------

        evidence = collect_evidence(
            tool_results,
            ticket=ticket,
        )

        evidence_ids = [
            item["evidence_id"]
            for item in evidence
        ]

        trajectory.append(
            self._event(
                "evidence_compiled",
                ticket_id=ticket_id,
                evidence_count=len(evidence),
                evidence_ids=evidence_ids,
            )
        )

        logger.info(
            "Collected %s evidence items for ticket=%s",
            len(evidence),
            ticket_id,
        )

        # -----------------------------------------------------
        # STEP 2: INITIAL RCA DRAFT
        # -----------------------------------------------------

        rca = self.drafter.draft(
            ticket=ticket,
            evidence=evidence,
            investigation_summary=investigation_summary,
        )

        rca.ticket_id = ticket_id

        revision_count = 0

        citation_result = None

        review = CriticReview(
            passed=False,
            feedback=[
                "Critic review has not completed."
            ],
            revision_required=True,
        )

        # -----------------------------------------------------
        # STEP 3: VALIDATE + CRITIC + REVISION LOOP
        # -----------------------------------------------------

        while True:

            # ---------------------------------------------
            # 3A. Citation validation
            # ---------------------------------------------

            citation_result = self.validator.validate(
                rca,
                evidence,
            )

            trajectory.append(
                self._event(
                    "citation_validation",
                    ticket_id=ticket_id,
                    revision=revision_count,
                    passed=citation_result.passed,
                    errors=citation_result.citation_errors,
                    valid_source_count=len(
                        citation_result.valid_source_ids
                    ),
                )
            )

            # ---------------------------------------------
            # 3B. Critic review
            # ---------------------------------------------

            review = self.critic.review(
                ticket=ticket,
                rca=rca,
                evidence=evidence,
                citation_validation=citation_result.model_dump(),
            )

            # ---------------------------------------------
            # 3C. Enforce deterministic citation failures
            # ---------------------------------------------

            if not citation_result.passed:

                review.passed = False

                review.revision_required = True

                review.feedback = list(
                    review.feedback
                ) + list(
                    citation_result.citation_errors
                )

                review.missing_citations = list(
                    dict.fromkeys(
                        list(review.missing_citations)
                        + list(
                            citation_result.uncited_claim_ids
                        )
                    )
                )

            # ---------------------------------------------
            # 3D. Update claim statuses
            # ---------------------------------------------

            self._update_claim_statuses(
                rca,
                review,
            )

            # ---------------------------------------------
            # 3E. Record critic result
            # ---------------------------------------------

            trajectory.append(
                self._event(
                    "critic_review",
                    ticket_id=ticket_id,
                    revision=revision_count,
                    passed=review.passed,
                    revision_required=review.revision_required,
                    supported_count=len(
                        review.supported_claims
                    ),
                    partial_count=len(
                        review.partially_supported_claims
                    ),
                    unsupported_count=len(
                        review.unsupported_claims
                    ),
                    feedback=review.feedback,
                )
            )

            # ---------------------------------------------
            # 3F. Decide whether another revision is needed
            # ---------------------------------------------

            revision_needed = (
                not review.passed
                or review.revision_required
                or not citation_result.passed
            )

            if not revision_needed:

                break

            if revision_count >= self.max_revisions:

                logger.warning(
                    "Maximum RCA revisions reached for ticket=%s",
                    ticket_id,
                )

                break

            # ---------------------------------------------
            # 3G. Request revision
            # ---------------------------------------------

            revision_count += 1

            trajectory.append(
                self._event(
                    "rca_revision_requested",
                    ticket_id=ticket_id,
                    revision=revision_count,
                    feedback=review.feedback,
                )
            )

            logger.info(
                "Requesting RCA revision %s for ticket=%s",
                revision_count,
                ticket_id,
            )

            # ---------------------------------------------
            # 3H. Generate revised RCA
            # ---------------------------------------------

            rca = self.drafter.draft(
                ticket=ticket,
                evidence=evidence,
                investigation_summary=investigation_summary,
                previous_rca=rca,
                critic_feedback=review.feedback,
            )

            rca.ticket_id = ticket_id

        # -----------------------------------------------------
        # STEP 4: FINAL CLAIM STATUS
        # -----------------------------------------------------

        self._update_claim_statuses(
            rca,
            review,
        )

        # -----------------------------------------------------
        # STEP 5: FINAL REFERENCES
        # -----------------------------------------------------

        self._filter_valid_references(
            rca,
            citation_result,
        )

        # -----------------------------------------------------
        # STEP 6: CONSISTENT CRITIC RESULT
        # -----------------------------------------------------

        final_revision_required = (
            not review.passed
            or not citation_result.passed
        )

        review.revision_required = (
            final_revision_required
        )

        # -----------------------------------------------------
        # STEP 7: HUMAN REVIEW DECISION
        # -----------------------------------------------------

        needs_human, human_review_reasons = (
            self._requires_human_review(
                ticket=ticket,
                tool_results=tool_results,
                critic_passed=review.passed,
            )
        )

        # -----------------------------------------------------
        # STEP 8: FINAL TRAJECTORY
        # -----------------------------------------------------

        trajectory.append(
            self._event(
                "human_review_decision",
                ticket_id=ticket_id,
                needs_human=needs_human,
                reasons=human_review_reasons,
            )
        )

        trajectory.append(
            self._event(
                "stage2_completed",
                ticket_id=ticket_id,
                critic_passed=review.passed,
                citation_validation_passed=citation_result.passed,
                revision_count=revision_count,
                needs_human=needs_human,
                human_review_reasons=human_review_reasons,
            )
        )

        logger.info(
            "Stage 2 completed for ticket=%s | critic_passed=%s | needs_human=%s",
            ticket_id,
            review.passed,
            needs_human,
        )

        # -----------------------------------------------------
        # STEP 9: RETURN COMPLETE RESULT
        # -----------------------------------------------------

        return {
            "rca_note": rca.model_dump(),

            "critic_review": self._critic_dict(
                review
            ),

            "citation_validation": citation_result.model_dump(),

            "evidence": evidence,

            "revision_count": revision_count,

            "needs_human": needs_human,

            "human_review_reasons": human_review_reasons,

            "trajectory": trajectory,
        }




# STAGE 2 Working

# """Stage 2 orchestration: evidence -> draft -> validate -> critic -> revision."""
# from __future__ import annotations

# import os
# from datetime import datetime, timezone
# from typing import Any

# from dotenv import load_dotenv

# from helpmate.agents.critic import CriticAgent
# from helpmate.agents.rca_drafter import RCADrafter
# from helpmate.schemas import CriticReview, RCANote
# from helpmate.validation.evidence_validator import EvidenceValidator, collect_evidence

# load_dotenv()


# class Stage2Pipeline:
#     def __init__(
#         self,
#         model_name: str | None = None,
#         max_revisions: int | None = None,
#         api_key: str | None = None,
#     ):
#         self.model_name = model_name or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
#         self.max_revisions = max(0, int(
#             max_revisions if max_revisions is not None
#             else os.getenv("HELP_MATE_MAX_RCA_REVISIONS", "2")
#         ))
#         self.api_key = api_key or os.getenv("OPENAI_API_KEY")
#         if not self.api_key:
#             raise ValueError("OPENAI_API_KEY is required for Stage 2 RCA workers.")
#         self.drafter = RCADrafter(self.model_name, self.api_key)
#         self.critic = CriticAgent(self.model_name, self.api_key)
#         self.validator = EvidenceValidator()

#     @staticmethod
#     def _event(event_type: str, **details: Any) -> dict:
#         return {
#             "timestamp": datetime.now(timezone.utc).isoformat(),
#             "event_type": event_type,
#             **details,
#         }

#     @staticmethod
#     def _critic_dict(review: CriticReview) -> dict:
#         return review.model_dump()

#     def run(
#         self,
#         ticket: dict,
#         tool_results: list[dict],
#         investigation_summary: str,
#     ) -> dict:
#         ticket_id = str(ticket.get("ticket_id", "UNKNOWN"))
#         evidence = collect_evidence(tool_results, ticket=ticket)
#         trajectory: list[dict] = [self._event(
#             "evidence_compiled",
#             ticket_id=ticket_id,
#             evidence_count=len(evidence),
#             evidence_ids=[item["evidence_id"] for item in evidence],
#         )]

#         rca = self.drafter.draft(ticket, evidence, investigation_summary)
#         # The requested ticket ID is authoritative; prevent model drift.
#         rca.ticket_id = ticket_id
#         revision_count = 0
#         review = CriticReview(
#             passed=False,
#             feedback=["Critic review has not completed."],
#             revision_required=True,
#         )
#         citation_result = None

#         while True:
#             citation_result = self.validator.validate(rca, evidence)
#             trajectory.append(self._event(
#                 "citation_validation",
#                 revision=revision_count,
#                 passed=citation_result.passed,
#                 errors=citation_result.citation_errors,
#             ))

#             review = self.critic.review(
#                 ticket=ticket,
#                 rca=rca,
#                 evidence=evidence,
#                 citation_validation=citation_result.model_dump(),
#             )

#             # Deterministic citation failures cannot be overridden by the LLM critic.
#             if not citation_result.passed:
#                 review.passed = False
#                 review.revision_required = True
#                 review.feedback = list(review.feedback) + citation_result.citation_errors
#                 review.missing_citations = list(dict.fromkeys(
#                     review.missing_citations + citation_result.uncited_claim_ids
#                 ))

#             for claim in rca.claims:
#                 if claim.claim_id in review.supported_claims and claim.source_ids:
#                     claim.evidence_status = "supported"
#                 elif claim.claim_id in review.partially_supported_claims:
#                     claim.evidence_status = "partially_supported"
#                 elif claim.claim_id in review.unsupported_claims or claim.claim_id in review.missing_citations:
#                     claim.evidence_status = "unsupported"
#                 elif not claim.source_ids:
#                     claim.evidence_status = "unsupported"
#                 else:
#                     claim.evidence_status = "pending_review"

#             trajectory.append(self._event(
#                 "critic_review",
#                 revision=revision_count,
#                 passed=review.passed,
#                 supported_count=len(review.supported_claims),
#                 partial_count=len(review.partially_supported_claims),
#                 unsupported_count=len(review.unsupported_claims),
#                 feedback=review.feedback,
#             ))

#             if review.passed or revision_count >= self.max_revisions:
#                 break

#             revision_count += 1
#             trajectory.append(self._event(
#                 "rca_revision_requested",
#                 revision=revision_count,
#                 feedback=review.feedback,
#             ))
#             rca = self.drafter.draft(
#                 ticket=ticket,
#                 evidence=evidence,
#                 investigation_summary=investigation_summary,
#                 previous_rca=rca,
#                 critic_feedback=review.feedback,
#             )
#             rca.ticket_id = ticket_id

#         # References are restricted to real IDs. Remove any invalid model-generated refs.
#         valid_ids = set(citation_result.valid_source_ids)
#         rca.references = [ref for ref in rca.references if ref in valid_ids]
#         if not rca.references:
#             cited = {sid for claim in rca.claims for sid in claim.source_ids if sid in valid_ids}
#             rca.references = sorted(cited)

#         needs_human = (
#             str(ticket.get("priority", "")).strip().upper() == "P1"
#             or not review.passed
#         )
#         trajectory.append(self._event(
#             "stage2_completed",
#             ticket_id=ticket_id,
#             critic_passed=review.passed,
#             revision_count=revision_count,
#             needs_human=needs_human,
#         ))

#         return {
#             "rca_note": rca.model_dump(),
#             "critic_review": self._critic_dict(review),
#             "citation_validation": citation_result.model_dump(),
#             "evidence": evidence,
#             "revision_count": revision_count,
#             "needs_human": needs_human,
#             "trajectory": trajectory,
#         }
