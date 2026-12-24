"""
SQLite persistence layer for FoodChat sessions.

Uses SQLAlchemy (sync) with a single-file SQLite database.
Designed to be a drop-in replacement for the in-memory store, with
an easy path to PostgreSQL by swapping DATABASE_URL.

Tables
------
sessions   — one row per chat session
messages   — one row per conversation turn, linked to a session
meal_plans — full plan payload (daily or weekly) linked to a session
feedback   — thumbs up/down + optional comment per assistant message
"""

import json
import os
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (
    Column,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    event,
)
from sqlalchemy.orm import DeclarativeBase, Session as DBSession, sessionmaker

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./foodchat.db")
# Name the driver instead of taking SQLAlchemy's default for a bare
# postgresql:// URL: 2.0 defaults to psycopg2, 2.1 to psycopg (3), and the
# deployment manifest cannot know which one the image happens to install.
# The installed driver is psycopg2-binary (requirements.txt).
if DATABASE_URL.startswith("postgresql://"):
    DATABASE_URL = "postgresql+psycopg2://" + DATABASE_URL[len("postgresql://"):]
_IS_SQLITE = DATABASE_URL.startswith("sqlite")


def utcnow() -> datetime:
    """Timezone-aware UTC now — ALL timestamps in this service are aware.

    Naive datetimes from pre-M5 rows are coerced on load (session_service),
    never written anymore.
    """
    return datetime.now(timezone.utc)


if _IS_SQLITE:
    engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
else:
    # PostgreSQL (M5): verified connections + bounded pool, tunable via env.
    engine = create_engine(
        DATABASE_URL,
        pool_pre_ping=True,
        pool_size=int(os.getenv("DB_POOL_SIZE", "5")),
        max_overflow=int(os.getenv("DB_MAX_OVERFLOW", "10")),
        pool_recycle=int(os.getenv("DB_POOL_RECYCLE", "1800")),
    )

# Enable foreign keys for SQLite
if _IS_SQLITE:
    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_conn, _):
        dbapi_conn.execute("PRAGMA foreign_keys=ON")

SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)


class Base(DeclarativeBase):
    pass


class SessionRow(Base):
    __tablename__ = "sessions"

    session_id = Column(String, primary_key=True)
    member_id = Column(String, nullable=False, index=True)
    # Member-facing name. NULL means never titled: the UI then falls back to
    # the first user message, so a rename is a choice, not a chore.
    title = Column(Text, nullable=True)
    user_profile = Column(Text, nullable=False)           # JSON blob
    # Two independent canvas contexts (JSON blobs or NULL)
    daily_canvas = Column(Text, nullable=True)
    weekly_canvas = Column(Text, nullable=True)
    state = Column(String, default="ready")
    # Serialized ClarificationState (JSON) while state == "clarifying" — makes
    # the clarification flow restart-safe (see services/clarification.py).
    clarification_state = Column(Text, nullable=True)
    max_messages = Column(Integer, default=200)
    created_at = Column(DateTime(timezone=True), default=utcnow)


class MessageRow(Base):
    __tablename__ = "messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String, ForeignKey("sessions.session_id", ondelete="CASCADE"), nullable=False, index=True)
    role = Column(String, nullable=False)
    content = Column(Text, nullable=False)
    intent = Column(String, nullable=True)
    plan_id = Column(String, nullable=True)
    timestamp = Column(DateTime(timezone=True), default=utcnow)
    attribution = Column(Text, nullable=True)  # JSON Attribution (FoodScholar provenance) or NULL
    plan_score = Column(Text, nullable=True)   # JSON plan-scorer payload (score_plan replies) or NULL
    # What the turn produced besides its text: memory nudges, slot-edit proofs,
    # the plan-parameter card. Same precedent as `attribution` — the UI used to
    # graft these onto the last assistant message client-side, so a reload
    # silently erased every one of them.
    extras = Column(Text, nullable=True)       # JSON {memory_suggestions, changed_slots, plan_parameters}


class MealPlanRow(Base):
    __tablename__ = "meal_plans"

    id = Column(String, primary_key=True)
    session_id = Column(String, ForeignKey("sessions.session_id", ondelete="CASCADE"), nullable=False, index=True)
    plan_type = Column(String, nullable=False)       # "daily" | "weekly"
    # Saved by the member. Plans are session-scoped and die with their
    # conversation; saving is the member saying "this one outlives the chat".
    saved = Column(Integer, nullable=False, default=0)
    saved_title = Column(Text, nullable=True)
    saved_at = Column(DateTime(timezone=True), nullable=True)
    version = Column(Integer, nullable=False, default=1)
    parent_id = Column(String, nullable=True)        # id of previous version, NULL for v1
    payload = Column(Text, nullable=False)           # full plan as JSON
    # What the plan was asked for: the member's message, how FoodChat read it,
    # and the profile it planned around (JSON). Kept apart from `payload` so a
    # shared plan can never carry what somebody typed; read only by the review
    # routes, which the gateway restricts to admins and experts.
    request = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow)


class FeedbackRow(Base):
    __tablename__ = "feedback"

    id = Column(Integer, primary_key=True, autoincrement=True)
    message_id = Column(Integer, ForeignKey("messages.id", ondelete="CASCADE"), nullable=False, index=True)
    session_id = Column(String, ForeignKey("sessions.session_id", ondelete="CASCADE"), nullable=False, index=True)
    member_id = Column(String, nullable=False, index=True)
    rating = Column(String, nullable=False)          # "up" | "down"
    comment = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow)


class MemberDailyUsageRow(Base):
    """How many model-backed turns a member started on one UTC day (FC-4).

    In the database rather than in memory so the cap survives a pod restart
    and holds across replicas. One small row per member per active day;
    rows older than a few days are pruned as the day rolls over.
    """
    __tablename__ = "member_daily_usage"

    member_id = Column(String, primary_key=True)
    day = Column(String(10), primary_key=True)        # YYYY-MM-DD, UTC
    turns = Column(Integer, nullable=False, default=0)


def init_db() -> None:
    """Create all tables if they don't exist. Called at app startup."""
    Base.metadata.create_all(bind=engine)
    _migrate_existing_db()


def _migrate_existing_db() -> None:
    """
    Idempotent column migrations for databases created before this version.
    Adds any missing columns without touching existing data.
    """
    import sqlalchemy as sa
    with engine.connect() as conn:
        inspector = sa.inspect(engine)

        # sessions table migrations
        existing_session_cols = {c["name"] for c in inspector.get_columns("sessions")}
        session_migrations = [
            ("daily_canvas", "TEXT"),
            ("weekly_canvas", "TEXT"),
            ("clarification_state", "TEXT"),
            ("title", "TEXT"),
        ]
        for col_name, col_type in session_migrations:
            if col_name not in existing_session_cols:
                conn.execute(sa.text(f"ALTER TABLE sessions ADD COLUMN {col_name} {col_type}"))

        # messages table migrations
        existing_message_cols = {c["name"] for c in inspector.get_columns("messages")}
        for col_name, col_type in [("attribution", "TEXT"), ("extras", "TEXT"), ("plan_score", "TEXT")]:
            if col_name not in existing_message_cols:
                conn.execute(sa.text(f"ALTER TABLE messages ADD COLUMN {col_name} {col_type}"))

        # sessions backward compat: drop active_context if it exists (no data needed)
        # — we leave it in place to avoid destructive migration; it's simply ignored

        # meal_plans table migrations
        existing_plan_cols = {c["name"] for c in inspector.get_columns("meal_plans")}
        plan_migrations = [
            ("version", "INTEGER NOT NULL DEFAULT 1"),
            ("parent_id", "TEXT"),
        ]
        for col_name, col_type in plan_migrations:
            if col_name not in existing_plan_cols:
                conn.execute(sa.text(f"ALTER TABLE meal_plans ADD COLUMN {col_name} {col_type}"))
        for col_name, col_type in [
            ("saved", "INTEGER NOT NULL DEFAULT 0"),
            ("saved_title", "TEXT"),
            ("saved_at", "TIMESTAMP"),
            ("request", "TEXT"),
        ]:
            if col_name not in existing_plan_cols:
                conn.execute(sa.text(f"ALTER TABLE meal_plans ADD COLUMN {col_name} {col_type}"))

        conn.commit()


def get_db() -> DBSession:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ------------------------------------------------------------------ #
# Session helpers                                                      #
# ------------------------------------------------------------------ #

def db_create_session(db: DBSession, session_id: str, member_id: str, user_profile: dict) -> SessionRow:
    row = SessionRow(
        session_id=session_id,
        member_id=member_id,
        user_profile=json.dumps(user_profile),
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def db_get_session(db: DBSession, session_id: str) -> Optional[SessionRow]:
    return db.query(SessionRow).filter(SessionRow.session_id == session_id).first()


def db_get_session_scoped(db: DBSession, session_id: str, member_id: str) -> Optional[SessionRow]:
    return (
        db.query(SessionRow)
        .filter(SessionRow.session_id == session_id, SessionRow.member_id == member_id)
        .first()
    )


def db_delete_session(db: DBSession, session_id: str, member_id: str) -> bool:
    row = db_get_session_scoped(db, session_id, member_id)
    if not row:
        return False
    db.delete(row)
    db.commit()
    return True


def db_get_member_sessions(db: DBSession, member_id: str) -> list[SessionRow]:
    return db.query(SessionRow).filter(SessionRow.member_id == member_id).all()


def db_list_member_sessions(
    db: DBSession, member_id: str, limit: Optional[int] = None, offset: int = 0,
) -> list:
    """(SessionRow, message_count) for the member, oldest first — metadata
    only: no plan payloads, no message bodies. `limit=None` is every session
    (the gateway's erasure lists them all to delete them)."""
    from sqlalchemy import func

    counts = (
        db.query(MessageRow.session_id, func.count(MessageRow.id).label("n"))
        .group_by(MessageRow.session_id)
        .subquery()
    )
    query = (
        db.query(SessionRow, counts.c.n)
        .outerjoin(counts, counts.c.session_id == SessionRow.session_id)
        .filter(SessionRow.member_id == member_id)
        .order_by(SessionRow.created_at.asc(), SessionRow.session_id.asc())
    )
    if offset:
        query = query.offset(offset)
    if limit is not None:
        query = query.limit(limit)
    return query.all()


def db_member_canvas_pointers(db: DBSession, member_id: str) -> list:
    """(session_id, daily_canvas, weekly_canvas) for each of the member's sessions."""
    return (
        db.query(SessionRow.session_id, SessionRow.daily_canvas, SessionRow.weekly_canvas)
        .filter(SessionRow.member_id == member_id)
        .all()
    )


def db_plan_created_at(db: DBSession, plan_ids: list) -> list:
    """(plan_id, session_id, created_at) for these plans — no payloads."""
    if not plan_ids:
        return []
    return (
        db.query(MealPlanRow.id, MealPlanRow.session_id, MealPlanRow.created_at)
        .filter(MealPlanRow.id.in_(plan_ids))
        .all()
    )


def db_update_canvases(
    db: DBSession,
    session_id: str,
    daily_canvas: Optional[dict],
    weekly_canvas: Optional[dict],
) -> None:
    """Persist BOTH canvas pointers — None clears the column (the in-memory
    session is the source of truth; pre-M5 this skipped None and a cleared
    canvas could resurrect after a restart)."""
    row = db.query(SessionRow).filter(SessionRow.session_id == session_id).first()
    if row:
        row.daily_canvas = json.dumps(daily_canvas) if daily_canvas is not None else None
        row.weekly_canvas = json.dumps(weekly_canvas) if weekly_canvas is not None else None
        db.commit()


def db_update_state(
    db: DBSession,
    session_id: str,
    state: str,
    clarification_state: Optional[str] = None,
) -> None:
    """Update the session state and its clarification payload atomically.

    ``clarification_state`` is the serialized JSON while clarifying and must
    be explicitly None when returning to "ready" (the two always change together).
    """
    row = db.query(SessionRow).filter(SessionRow.session_id == session_id).first()
    if row:
        row.state = state
        row.clarification_state = clarification_state
        db.commit()


def db_update_session_title(db: DBSession, session_id: str, member_id: str, title: str) -> bool:
    """Rename a session. Member-scoped: a session id is guessable enough that
    renaming must prove ownership the same way delete does."""
    row = (
        db.query(SessionRow)
        .filter(SessionRow.session_id == session_id, SessionRow.member_id == member_id)
        .first()
    )
    if not row:
        return False
    row.title = title.strip()[:120] or None
    db.commit()
    return True


def db_set_plan_saved(
    db: DBSession, session_id: str, plan_id: str, saved: bool, title: str | None = None
) -> bool:
    """Mark a plan as saved (or unsave it). Session-scoped by the caller."""
    row = (
        db.query(MealPlanRow)
        .filter(MealPlanRow.id == plan_id, MealPlanRow.session_id == session_id)
        .first()
    )
    if not row:
        return False
    row.saved = 1 if saved else 0
    row.saved_title = (title or "").strip()[:120] or None if saved else None
    row.saved_at = utcnow() if saved else None
    db.commit()
    return True


def db_get_member_saved_plans(db: DBSession, member_id: str) -> list[MealPlanRow]:
    """Every saved plan across the member's sessions, newest saved first.

    Joined through sessions because plans carry no member_id of their own —
    ownership is the session's, and filtering there is what keeps one
    member's saved list from ever showing another's plans.
    """
    return (
        db.query(MealPlanRow)
        .join(SessionRow, SessionRow.session_id == MealPlanRow.session_id)
        .filter(SessionRow.member_id == member_id, MealPlanRow.saved == 1)
        .order_by(MealPlanRow.saved_at.desc())
        .all()
    )


def db_update_user_profile(db: DBSession, session_id: str, user_profile: str) -> None:
    """Replace the session's stored profile JSON.

    The profile row carries the durable planning state (`PlanningState`), which
    has to survive the turn that set it — that is the whole point of it. Written
    as a whole document rather than a patch because it is one JSON column and a
    read-modify-write inside one request is the only writer.
    """
    row = db.query(SessionRow).filter(SessionRow.session_id == session_id).first()
    if row:
        row.user_profile = user_profile
        db.commit()


# ------------------------------------------------------------------ #
# Message helpers                                                      #
# ------------------------------------------------------------------ #

def db_add_message(
    db: DBSession,
    session_id: str,
    role: str,
    content: str,
    intent: Optional[str] = None,
    plan_id: Optional[str] = None,
    attribution: Optional[str] = None,
    extras: Optional[str] = None,
    plan_score: Optional[str] = None,
) -> MessageRow:
    row = MessageRow(
        session_id=session_id,
        role=role,
        content=content,
        intent=intent,
        plan_id=plan_id,
        attribution=attribution,
        extras=extras,
        plan_score=plan_score,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def db_set_last_assistant_extras(
    db: DBSession, session_id: str, extras: Optional[str],
) -> bool:
    """Attach a turn's extras to the assistant message it belongs to.

    Written after the fact rather than at insert: the extras are assembled by
    the orchestrator from what the handlers produced, and by then the message
    row already exists. The newest assistant row of the session IS that message
    — handlers add exactly one per turn, and the turn has not returned yet, so
    nothing can have been appended after it.
    """
    row = (
        db.query(MessageRow)
        .filter(MessageRow.session_id == session_id, MessageRow.role == "assistant")
        .order_by(MessageRow.id.desc())
        .first()
    )
    if row is None:
        return False
    row.extras = extras
    db.commit()
    return True


def db_stamp_last_turn(
    db: DBSession, session_id: str, intent: Optional[str], plan_id: Optional[str],
) -> bool:
    """Write the turn's intent and plan onto the messages it produced.

    The columns existed from the start and every handler left them empty, so a
    reviewer reading a conversation back could not tell which message asked
    for which plan. Stamped here, once per turn, for the same reason as
    `db_set_last_assistant_extras`: the newest assistant row IS this turn's
    reply. The member's message before it gets the intent too: how FoodChat
    read what they typed. A value already set is never overwritten.
    """
    reply = (
        db.query(MessageRow)
        .filter(MessageRow.session_id == session_id, MessageRow.role == "assistant")
        .order_by(MessageRow.id.desc())
        .first()
    )
    if reply is None:
        return False
    if intent and not reply.intent:
        reply.intent = intent
    if plan_id and not reply.plan_id:
        reply.plan_id = plan_id
    asked = (
        db.query(MessageRow)
        .filter(
            MessageRow.session_id == session_id,
            MessageRow.role == "user",
            MessageRow.id < reply.id,
        )
        .order_by(MessageRow.id.desc())
        .first()
    )
    if asked is not None and intent and not asked.intent:
        asked.intent = intent
    db.commit()
    return True


def db_get_messages(
    db: DBSession,
    session_id: str,
    before_id: Optional[int] = None,
    limit: int = 20,
) -> list[MessageRow]:
    """
    Cursor-based pagination — returns `limit` messages before `before_id`,
    ordered oldest-first so the caller can prepend to the top of the chat UI.
    """
    q = db.query(MessageRow).filter(MessageRow.session_id == session_id)
    if before_id is not None:
        q = q.filter(MessageRow.id < before_id)
    rows = q.order_by(MessageRow.id.desc()).limit(limit).all()
    return list(reversed(rows))


def db_get_message_by_id(db: DBSession, message_id: int) -> Optional[MessageRow]:
    return db.query(MessageRow).filter(MessageRow.id == message_id).first()


# ------------------------------------------------------------------ #
# Meal plan helpers                                                    #
# ------------------------------------------------------------------ #

def db_save_meal_plan(
    db: DBSession,
    plan_id: str,
    session_id: str,
    plan_type: str,
    payload: dict,
    version: int = 1,
    parent_id: Optional[str] = None,
    request: Optional[str] = None,
) -> MealPlanRow:
    row = MealPlanRow(
        id=plan_id,
        session_id=session_id,
        plan_type=plan_type,
        version=version,
        parent_id=parent_id,
        payload=json.dumps(payload),
        request=request,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def db_get_meal_plan(db: DBSession, plan_id: str) -> Optional[MealPlanRow]:
    return db.query(MealPlanRow).filter(MealPlanRow.id == plan_id).first()


def db_update_meal_plan_payload(db: DBSession, plan_id: str, payload: dict) -> None:
    """Rewrite a stored plan payload (post-storage enrichment/transparency)."""
    row = db.query(MealPlanRow).filter(MealPlanRow.id == plan_id).first()
    if row:
        row.payload = json.dumps(payload)
        db.commit()


def db_get_session_meal_plans(
    db: DBSession,
    session_id: str,
    plan_type: Optional[str] = None,
) -> list[MealPlanRow]:
    q = db.query(MealPlanRow).filter(MealPlanRow.session_id == session_id)
    if plan_type:
        q = q.filter(MealPlanRow.plan_type == plan_type)
    return q.order_by(MealPlanRow.created_at.asc()).all()


def db_get_plan_lineage(
    db: DBSession,
    session_id: str,
    root_id: str,
    plan_type: str,
) -> list[MealPlanRow]:
    """
    Return all versions in a plan's lineage (same root), ordered oldest-first.
    Walks the parent_id chain via a recursive CTE for SQLite 3.35+ / Postgres.
    Falls back to a Python-side walk on older SQLite.
    """
    import sqlalchemy as sa
    try:
        # Recursive CTE — works on SQLite ≥ 3.35 and PostgreSQL
        cte = sa.text("""
            WITH RECURSIVE lineage(id) AS (
                SELECT :root_id
                UNION ALL
                SELECT mp.id
                FROM meal_plans mp
                JOIN lineage l ON mp.parent_id = l.id
                WHERE mp.session_id = :session_id AND mp.plan_type = :plan_type
            )
            SELECT mp.* FROM meal_plans mp
            JOIN lineage l ON mp.id = l.id
            ORDER BY mp.created_at ASC
        """)
        result = db.execute(cte, {"root_id": root_id, "session_id": session_id, "plan_type": plan_type})
        rows = result.fetchall()
        # Map to MealPlanRow-like objects via ORM
        plan_ids = [r[0] for r in rows]
        return (
            db.query(MealPlanRow)
            .filter(MealPlanRow.id.in_(plan_ids))
            .order_by(MealPlanRow.created_at.asc())
            .all()
        )
    except Exception:
        # Python-side fallback: fetch all plans for session and walk manually
        all_plans = db_get_session_meal_plans(db, session_id, plan_type)
        id_map = {p.id: p for p in all_plans}
        result_ids: list[str] = []
        # Forward walk from root
        current_id: Optional[str] = root_id
        while current_id and current_id in id_map:
            result_ids.append(current_id)
            # Find child
            child = next((p for p in all_plans if p.parent_id == current_id), None)
            current_id = child.id if child else None
        return [id_map[i] for i in result_ids if i in id_map]


# ------------------------------------------------------------------ #
# Feedback helpers                                                     #
# ------------------------------------------------------------------ #

def db_upsert_feedback(
    db: DBSession,
    message_id: int,
    session_id: str,
    member_id: str,
    rating: str,
    comment: Optional[str] = None,
) -> FeedbackRow:
    existing = (
        db.query(FeedbackRow)
        .filter(FeedbackRow.message_id == message_id, FeedbackRow.member_id == member_id)
        .first()
    )
    if existing:
        existing.rating = rating
        existing.comment = comment
        db.commit()
        db.refresh(existing)
        return existing

    row = FeedbackRow(
        message_id=message_id,
        session_id=session_id,
        member_id=member_id,
        rating=rating,
        comment=comment,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def db_get_feedback(db: DBSession, message_id: int) -> list[FeedbackRow]:
    return db.query(FeedbackRow).filter(FeedbackRow.message_id == message_id).all()


def db_list_feedback(
    db: DBSession,
    *,
    limit: int = 50,
    offset: int = 0,
    member_id: str | None = None,
    rating: str | None = None,
) -> tuple[int, list[dict]]:
    """A page of feedback with the message it rates, newest first.

    The table has been written since it was added and read only by the
    personalisation loop — there was no listing, no export and no endpoint, so
    a thumbs-down was invisible to anyone without a database shell. Returns
    ``(total, rows)`` so a console can page without a second count query.
    """
    query = (
        db.query(FeedbackRow, MessageRow)
        .outerjoin(MessageRow, FeedbackRow.message_id == MessageRow.id)
    )
    if member_id:
        query = query.filter(FeedbackRow.member_id == member_id)
    if rating in ("up", "down"):
        query = query.filter(FeedbackRow.rating == rating)

    total = query.count()
    rows = (
        query.order_by(FeedbackRow.created_at.desc())
        .limit(max(1, min(int(limit or 50), 200)))
        .offset(max(0, int(offset or 0)))
        .all()
    )
    return total, [
        {
            "message_id": fb.message_id,
            "session_id": fb.session_id,
            "member_id": fb.member_id,
            "rating": fb.rating,
            "comment": fb.comment,
            "created_at": fb.created_at,
            "intent": getattr(msg, "intent", None),
            "plan_id": getattr(msg, "plan_id", None),
            # Enough of the rated message to recognise it, not the whole thing.
            "message_preview": (
                " ".join((getattr(msg, "content", "") or "").split())[:240] or None
            ),
        }
        for fb, msg in rows
    ]


def db_get_member_feedback_with_plans(db: DBSession, member_id: str, limit: int = 100) -> list[dict]:
    """A member's feedback joined to the plans it rated, newest first.

    feedback → messages (plan_id) → meal_plans: only feedback on assistant
    messages that carried a plan contributes recommendation signals.
    """
    rows = (
        db.query(FeedbackRow, MessageRow, MealPlanRow)
        .join(MessageRow, FeedbackRow.message_id == MessageRow.id)
        .join(MealPlanRow, MessageRow.plan_id == MealPlanRow.id)
        .filter(FeedbackRow.member_id == member_id)
        .order_by(FeedbackRow.created_at.desc())
        .limit(limit)
        .all()
    )
    return [
        {
            "rating": fb.rating,
            "comment": fb.comment,
            "created_at": fb.created_at,
            "plan_type": plan.plan_type,
            "payload": plan.payload,
        }
        for fb, _msg, plan in rows
    ]


def db_update_profile(db: DBSession, session_id: str, user_profile: dict) -> None:
    """Persist an updated profile snapshot (accepted memories, diner merges)."""
    row = db.query(SessionRow).filter(SessionRow.session_id == session_id).first()
    if row:
        row.user_profile = json.dumps(user_profile)
        db.commit()


# ------------------------------------------------------------------ #
# Per-member daily usage (FC-4)                                        #
# ------------------------------------------------------------------ #

def db_charge_member_turn(db: DBSession, member_id: str, day: str) -> int:
    """Count one turn for this member today and return the new total.

    One atomic upsert, so two concurrent turns cannot both read the same
    count and write the same increment — on PostgreSQL (prod) and SQLite.
    """
    table = MemberDailyUsageRow.__table__
    if engine.dialect.name == "postgresql":
        from sqlalchemy.dialects.postgresql import insert
    else:
        from sqlalchemy.dialects.sqlite import insert
    stmt = (
        insert(table)
        .values(member_id=member_id, day=day, turns=1)
        .on_conflict_do_update(
            index_elements=[table.c.member_id, table.c.day],
            set_={"turns": table.c.turns + 1},
        )
        .returning(table.c.turns)
    )
    turns = db.execute(stmt).scalar_one()
    db.commit()
    return int(turns)


def db_prune_member_usage(db: DBSession, before_day: str) -> int:
    """Delete usage rows for days before `before_day` (YYYY-MM-DD)."""
    deleted = (
        db.query(MemberDailyUsageRow)
        .filter(MemberDailyUsageRow.day < before_day)
        .delete(synchronize_session=False)
    )
    db.commit()
    return int(deleted or 0)
