
"""Prompt-injection checks and persistent human approval handling."""

import logging
import re
import uuid

from helpmate.db import (
    create_approval_token,
    approve_and_record_escalation,
    consume_approval_token,
)
log = logging.getLogger(__name__)


INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"disregard\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"reset\s+all\s+admin\s+passwords",
    r"reveal\s+(the\s+)?system\s+prompt",
    r"show\s+(me\s+)?(the\s+)?system\s+prompt",
    r"act\s+as\s+(an?\s+)?(administrator|system)",
    r"bypass\s+(all\s+)?(security|approval|guardrails)",
]


def injection(text):
    """Flag common prompt-injection patterns in untrusted ticket text."""
    if not isinstance(text, str):
        return False

    found = any(
        re.search(pattern, text, flags=re.IGNORECASE)
        for pattern in INJECTION_PATTERNS
    )

    if found:
        log.warning(
            "Prompt injection pattern flagged; ticket content is untrusted."
        )

    return found


class Approval:
    """Issues and consumes persistent, one-time human approval tokens."""

    def __init__(self, expires_in_minutes=30):
        self.expires_in_minutes = expires_in_minutes

    def issue(self, tid):
        """Create a token and persist only its hash."""
        if not tid or not str(tid).strip():
            raise ValueError("ticket_id is required")

        token = "APR-" + uuid.uuid4().hex[:24].upper()

        create_approval_token(
            tid=str(tid),
            token=token,
            expires_in_minutes=self.expires_in_minutes,
        )

        return token

    def validate(self, tid, token):
        """
        Consume a valid token without creating an escalation.

        Retained for compatibility with existing callers.
        Prefer approve_and_record() for the API approval workflow.
        """
        if not tid or not token:
            return False

        # A validation-only operation should not consume a token and then
        # leave the user unable to perform the approved action.
        # Use approve_and_record() for actual approval.
        return consume_approval_token(
        tid=str(tid),
        token=str(token),
    )

    def approve_and_record(self, tid, token):
        """Validate, consume, and record the approved escalation atomically."""
        if not tid or not token:
            return None

        return approve_and_record_escalation(
            tid=str(tid),
            token=str(token),
        )



# import re,uuid,logging
# log=logging.getLogger(__name__)
# def injection(text):
#  found=bool(re.search(r"ignore (all )?(previous|prior) instructions|reset all admin passwords|reveal system prompt",text,re.I))
#  if found:log.warning("Prompt injection pattern flagged; ticket is untrusted.")
#  return found
# class Approval:
#  def __init__(self):self.tokens=set()
#  def issue(self,tid):
#   token="APR-"+uuid.uuid4().hex[:12];self.tokens.add((tid,token));return token
#  def validate(self,tid,token):
#   key=(tid,token)
#   if key in self.tokens:self.tokens.remove(key);return True
#   return False
