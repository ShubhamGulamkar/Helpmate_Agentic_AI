
"""SQLite persistence for HelpMate memory, actions, and human approvals."""

import hashlib
import json
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone

from .config import DB


def conn():
    """Create a database connection and ensure all required tables exist."""
    DB.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DB, timeout=15)
    connection.row_factory = sqlite3.Row

    connection.execute("""
        CREATE TABLE IF NOT EXISTS memory (
            id TEXT PRIMARY KEY,
            ticket_id TEXT,
            category TEXT,
            summary TEXT,
            created TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS actions (
            id TEXT PRIMARY KEY,
            ticket_id TEXT,
            action TEXT,
            payload TEXT,
            created TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS approval_tokens (
            id TEXT PRIMARY KEY,
            ticket_id TEXT NOT NULL,
            token_hash TEXT NOT NULL UNIQUE,
            expires_at TEXT NOT NULL,
            consumed_at TEXT,
            created TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)

    connection.execute("""
        CREATE INDEX IF NOT EXISTS idx_approval_ticket
        ON approval_tokens(ticket_id)
    """)

    connection.commit()
    return connection


def remember(tid, cat, summary):
    """Save a long-term memory record."""
    with conn() as c:
        c.execute(
            """
            INSERT INTO memory(id, ticket_id, category, summary)
            VALUES (?, ?, ?, ?)
            """,
            (str(uuid.uuid4()), tid, cat, summary),
        )


def recall(cat):
    """Return the latest five memories for a category."""
    with conn() as c:
        rows = c.execute(
            """
            SELECT *
            FROM memory
            WHERE category = ?
            ORDER BY created DESC
            LIMIT 5
            """,
            (cat,),
        ).fetchall()

        return [dict(row) for row in rows]


def action(tid, name, payload):
    """Record an action and return its persistent action ID."""
    action_id = str(uuid.uuid4())

    with conn() as c:
        c.execute(
            """
            INSERT INTO actions(id, ticket_id, action, payload)
            VALUES (?, ?, ?, ?)
            """,
            (
                action_id,
                tid,
                name,
                json.dumps(payload, ensure_ascii=False, default=str),
            ),
        )

    return action_id


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_approval_token(tid: str, token: str, expires_in_minutes: int = 30):
    """Persist a hashed, expiring, one-time approval token."""
    expires_at = (
        datetime.now(timezone.utc) + timedelta(minutes=expires_in_minutes)
    ).isoformat()

    with conn() as c:
        c.execute(
            """
            INSERT INTO approval_tokens(
                id, ticket_id, token_hash, expires_at
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                str(uuid.uuid4()),
                tid,
                _hash_token(token),
                expires_at,
            ),
        )

def consume_approval_token(tid: str, token: str) -> bool:
    """Validate and consume a token without creating an action."""
    now = datetime.now(timezone.utc)
    token_hash = _hash_token(token)

    with conn() as c:
        c.execute("BEGIN IMMEDIATE")

        row = c.execute(
            """
            SELECT id, expires_at, consumed_at
            FROM approval_tokens
            WHERE ticket_id = ? AND token_hash = ?
            """,
            (tid, token_hash),
        ).fetchone()

        if row is None or row["consumed_at"] is not None:
            c.rollback()
            return False

        try:
            expiry = datetime.fromisoformat(row["expires_at"])
            if expiry.tzinfo is None:
                expiry = expiry.replace(tzinfo=timezone.utc)
        except (TypeError, ValueError):
            c.rollback()
            return False

        if expiry <= now:
            c.rollback()
            return False

        updated = c.execute(
            """
            UPDATE approval_tokens
            SET consumed_at = ?
            WHERE id = ? AND consumed_at IS NULL
            """,
            (now.isoformat(), row["id"]),
        )

        return updated.rowcount == 1


def approve_and_record_escalation(tid: str, token: str):
    """
    Atomically consume a valid approval token and record the approved
    simulated escalation.

    Returns None when the token is invalid, expired, already used,
    or belongs to a different ticket.
    """
    token_hash = _hash_token(token)
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()

    with conn() as c:
        # Prevent two concurrent requests from consuming the same token.
        c.execute("BEGIN IMMEDIATE")

        row = c.execute(
            """
            SELECT id, expires_at, consumed_at
            FROM approval_tokens
            WHERE ticket_id = ? AND token_hash = ?
            """,
            (tid, token_hash),
        ).fetchone()

        if row is None or row["consumed_at"] is not None:
            c.rollback()
            return None

        try:
            expiry = datetime.fromisoformat(row["expires_at"])
            if expiry.tzinfo is None:
                expiry = expiry.replace(tzinfo=timezone.utc)
        except (TypeError, ValueError):
            c.rollback()
            return None

        if expiry <= now:
            c.rollback()
            return None

        # Conditional update provides an additional one-time-use safeguard.
        updated = c.execute(
            """
            UPDATE approval_tokens
            SET consumed_at = ?
            WHERE id = ? AND consumed_at IS NULL
            """,
            (now_iso, row["id"]),
        )

        if updated.rowcount != 1:
            c.rollback()
            return None

        escalation_id = f"PRB-{uuid.uuid4().hex[:8].upper()}"
        action_id = str(uuid.uuid4())

        payload = {
            "approved": True,
            "approval_method": "human_in_the_loop",
            "escalation_id": escalation_id,
            "status": "PENDING_REVIEW",
        }

        c.execute(
            """
            INSERT INTO actions(id, ticket_id, action, payload)
            VALUES (?, ?, ?, ?)
            """,
            (
                action_id,
                tid,
                "approved_escalation",
                json.dumps(payload, ensure_ascii=False),
            ),
        )

        return {
            "action_id": action_id,
            "escalation_id": escalation_id,
            "status": "PENDING_REVIEW",
        }



# import sqlite3,uuid,json
# from .config import DB
# def conn():
#  DB.parent.mkdir(parents=True,exist_ok=True)
#  c=sqlite3.connect(DB); c.row_factory=sqlite3.Row
#  c.execute("CREATE TABLE IF NOT EXISTS memory(id TEXT,ticket_id TEXT,category TEXT,summary TEXT,created TEXT DEFAULT CURRENT_TIMESTAMP)")
#  c.execute("CREATE TABLE IF NOT EXISTS actions(id TEXT,ticket_id TEXT,action TEXT,payload TEXT,created TEXT DEFAULT CURRENT_TIMESTAMP)")
#  return c
# def remember(tid,cat,summary):
#  with conn() as c:c.execute("INSERT INTO memory(id,ticket_id,category,summary) VALUES(?,?,?,?)",(str(uuid.uuid4()),tid,cat,summary))
# def recall(cat):
#  with conn() as c:return [dict(x) for x in c.execute("SELECT * FROM memory WHERE category=? ORDER BY created DESC LIMIT 5",(cat,))]
# def action(tid,name,payload):
#  with conn() as c:c.execute("INSERT INTO actions(id,ticket_id,action,payload) VALUES(?,?,?,?)",(str(uuid.uuid4()),tid,name,json.dumps(payload)))
