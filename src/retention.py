"""
How long FoodChat keeps conversations (FC-11).

Nothing deleted chat data: every session kept its messages, its plans and a
frozen copy of the member's health profile (allergies, conditions, goals, the
memory log with quoted evidence) for ever — after the member changed or
removed an allergy, after they stopped using the service. Only full account
erasure removed it, and the review router's docstring claimed sessions "are
pruned" when nothing pruned them.

`FOODCHAT_RETENTION_DAYS` sets a retention period. **Off by default (0)**:
the team's privacy documents set no period for chat data, and deleting
people's conversations is not a default to pick on their behalf. When set:

* a session whose last activity (its newest message or plan, or its creation)
  is older than that many days is deleted with its messages, plans and
  ratings;
* a session that holds a plan the member SAVED is kept: saving is the member
  asking for the plan to outlive the conversation, and the saved plan cannot
  exist without its session row. Those are still removed by account erasure.

A background sweep runs at startup and every `FOODCHAT_RETENTION_SWEEP_HOURS`
(24), deleting in small batches so a first run on a large table does not hold
long locks. With several replicas each runs the sweep; deletes are idempotent.
`scripts/apply_retention.py` runs one sweep by hand (or from a CronJob).
"""

from __future__ import annotations

import logging
import os
import threading
from datetime import datetime, timedelta, timezone
from typing import Optional

logger = logging.getLogger(__name__)

#: Sessions deleted per transaction.
BATCH_SIZE = 200


def _env_int(name: str, default: int) -> int:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning("%s=%r is not a whole number; using %d", name, raw, default)
        return default


def retention_days() -> int:
    """Days to keep an inactive, unsaved conversation; 0 means for ever."""
    return _env_int("FOODCHAT_RETENTION_DAYS", 0)


def sweep_hours() -> int:
    return max(1, _env_int("FOODCHAT_RETENTION_SWEEP_HOURS", 24))


def expired_session_ids(db, cutoff: datetime, limit: int = BATCH_SIZE) -> list[str]:
    """Unsaved sessions with no activity since `cutoff`, oldest first."""
    from sqlalchemy import func

    from db import MealPlanRow, MessageRow, SessionRow

    last_message = (
        db.query(MessageRow.session_id, func.max(MessageRow.timestamp).label("at"))
        .group_by(MessageRow.session_id)
        .subquery()
    )
    last_plan = (
        db.query(MealPlanRow.session_id, func.max(MealPlanRow.created_at).label("at"))
        .group_by(MealPlanRow.session_id)
        .subquery()
    )
    saved = (
        db.query(MealPlanRow.session_id)
        .filter(MealPlanRow.saved == 1)
        .subquery()
    )
    rows = (
        db.query(SessionRow.session_id)
        .outerjoin(last_message, last_message.c.session_id == SessionRow.session_id)
        .outerjoin(last_plan, last_plan.c.session_id == SessionRow.session_id)
        .filter(SessionRow.created_at < cutoff)
        .filter((last_message.c.at.is_(None)) | (last_message.c.at < cutoff))
        .filter((last_plan.c.at.is_(None)) | (last_plan.c.at < cutoff))
        .filter(~SessionRow.session_id.in_(db.query(saved.c.session_id)))
        .order_by(SessionRow.created_at.asc())
        .limit(limit)
        .all()
    )
    return [row[0] for row in rows]


def _delete_sessions(db, session_ids: list[str]) -> None:
    """Children first, explicitly: correct whether or not the database
    enforces the ON DELETE CASCADE the models declare."""
    from db import FeedbackRow, MealPlanRow, MessageRow, SessionRow

    for model in (FeedbackRow, MessageRow, MealPlanRow):
        db.query(model).filter(model.session_id.in_(session_ids)).delete(
            synchronize_session=False
        )
    db.query(SessionRow).filter(SessionRow.session_id.in_(session_ids)).delete(
        synchronize_session=False
    )
    db.commit()


def apply_retention(days: Optional[int] = None, *, now: Optional[datetime] = None,
                    max_batches: int = 1000) -> int:
    """Delete expired conversations. Returns how many sessions were deleted."""
    days = retention_days() if days is None else days
    if not days:
        return 0
    from db import SessionLocal

    cutoff = (now or datetime.now(timezone.utc)) - timedelta(days=days)
    deleted = 0
    for _ in range(max_batches):
        db = SessionLocal()
        try:
            batch = expired_session_ids(db, cutoff)
            if not batch:
                break
            _delete_sessions(db, batch)
        finally:
            db.close()
        deleted += len(batch)
        _forget(batch)
    if deleted:
        # A count, never ids or members: this line is about the policy running.
        logger.info("Retention: deleted %d conversation(s) inactive for %d+ days", deleted, days)
    return deleted


def _forget(session_ids: list[str]) -> None:
    """Drop deleted sessions from this process's cache."""
    try:
        import services

        cache = getattr(services.session_service, "_sessions", None)
        for session_id in session_ids:
            if cache is not None:
                cache.pop(session_id, None)
    except Exception:  # noqa: BLE001 — the rows are gone either way
        logger.debug("Retention cache eviction failed", exc_info=True)


_sweeper: Optional[threading.Thread] = None


def start_sweeper() -> bool:
    """Run the sweep now and then every few hours, in a daemon thread.

    Returns False (and starts nothing) when retention is off.
    """
    global _sweeper
    days = retention_days()
    if not days:
        logger.info("Chat retention: off (FOODCHAT_RETENTION_DAYS not set)")
        return False
    if _sweeper is not None and _sweeper.is_alive():
        return True
    interval = sweep_hours() * 3600
    stop = threading.Event()

    def loop() -> None:
        while True:
            try:
                apply_retention(days)
            except Exception as exc:  # noqa: BLE001 — retry on the next sweep
                logger.warning("Retention sweep failed: %s", exc)
            if stop.wait(interval):
                return

    _sweeper = threading.Thread(target=loop, name="chat-retention", daemon=True)
    _sweeper.start()
    logger.info("Chat retention: %d days, swept every %d h", days, sweep_hours())
    return True
