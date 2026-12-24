"""
SessionService — session/message/plan persistence via db.py.

Conversation messages are written to the DB immediately on creation.
MealPlan / WeeklyMealPlan objects are kept in-memory and also persisted
as JSON blobs in the meal_plans table. The in-memory dict is a cache in
front of the DB (``_load_from_db`` repopulates it on demand); the DB row is
the source of truth, including the serialized clarification state.

Each plan type maintains an independent "canvas": a versioned lineage of
plans generated and refined within a session.  When the user asks to
switch plan types (e.g. "forget daily, let's do weekly"), the old canvas
is frozen and a fresh canvas for the new type is started.
"""

import copy
import json
import logging
import os
import threading
import time
import uuid
from collections import OrderedDict
from datetime import datetime as dt, timezone as _tz
from typing import Dict, List, Optional

from db import (
    db_update_session_title,
    db_set_plan_saved,
    db_get_member_saved_plans,
    SessionLocal,
    db_create_session,
    db_get_session,
    db_delete_session,
    db_get_member_sessions,
    db_list_member_sessions,
    db_member_canvas_pointers,
    db_plan_created_at,
    db_add_message,
    db_get_messages,
    db_update_canvases,
    db_update_state,
    db_update_user_profile,
    db_update_profile,
    db_save_meal_plan,
    db_get_session_meal_plans,
    db_get_meal_plan,
    db_set_last_assistant_extras,
    db_stamp_last_turn,
    db_update_meal_plan_payload,
)
from models.recipe import CandidateRecipe
from models.session import (
    Message,
    Meal,
    MealPlan,
    MealCourse,
    DayPlan,
    PlanCanvas,
    Session,
    WeeklyMealPlan,
    MAX_MESSAGES_PER_SESSION,
)


def _aware(value):
    """Coerce pre-M5 naive timestamps (assumed UTC) to aware — mixing naive
    and aware datetimes in sort keys raises TypeError."""
    if value is not None and value.tzinfo is None:
        return value.replace(tzinfo=_tz.utc)
    return value


logger = logging.getLogger(__name__)


class MessageLimitReached(RuntimeError):
    """The conversation hit its message cap. The ONLY thing that is a 429.

    The routers used to map every RuntimeError to "429 message limit", so an
    httpx, anyio or LangChain RuntimeError from deep in a turn reached the
    member as a fake rate limit. Subclassing RuntimeError keeps every existing
    `except RuntimeError` that relied on the old type working.
    """

    def __init__(self, limit: int):
        self.limit = int(limit)
        super().__init__(
            f"This conversation has reached the {self.limit}-message limit. "
            "Please start a new session to continue."
        )


def _report_plan_generated(
    session_id: str,
    plan_id: str,
    plan_type: str,
    version: int,
    parent_id: Optional[str],
    item_count: Optional[int] = None,
) -> None:
    """Report that a plan came out of a turn. Never raises, never blocks.

    The console counts generated plans against saved ones — how many of the
    plans FoodChat produces a member actually keeps is the one number that says
    whether planning is working — and that tile read zero because nothing ever
    emitted the event. Reported here rather than at the pipeline, because six
    entry points (daily, weekly, structured, and a refinement of each) converge
    on these methods and reporting from the pipeline missed the other five.

    Ids, counts and a version number only. The plan's reasoning, its titles and
    the constraints behind it are the member's own dietary situation and stay
    out of analytics.
    """
    try:
        import activity

        activity.report_event(
            "chat.plan_generated",
            props={
                "session_id": session_id,
                "plan_id": plan_id,
                "plan_type": plan_type,
                "version": version,
                # A refinement, not a first plan. Derived rather than reported
                # as a version test, because a structured plan can arrive
                # already versioned.
                "refinement": bool(parent_id),
                "item_count": item_count,
            },
        )
    except Exception:  # pragma: no cover - defensive
        logger.debug("Plan reporting failed", exc_info=True)


def _report_plan_saved(session_id: str, plan_id: str) -> None:
    """Report that a member kept a plan. Never raises, never blocks.

    "Saved" is the member's explicit act of keeping a plan past its
    conversation, not the row write that every generated plan already gets —
    reporting the latter would make the saved count identical to the generated
    one and tell nobody anything.
    """
    try:
        import activity

        activity.report_event(
            "chat.plan_saved",
            props={"session_id": session_id, "plan_id": plan_id},
        )
    except Exception:  # pragma: no cover - defensive
        logger.debug("Plan reporting failed", exc_info=True)


def _daily_plan_size(meal_plan) -> Optional[int]:
    """How many plates a daily plan holds, across every day it covers."""
    try:
        return sum(
            len(getattr(meal, "plates", None) or [])
            for day in meal_plan.day_plans
            for meal in getattr(day, "meals", None) or []
        )
    except Exception:  # pragma: no cover - defensive
        return None


def _env_number(name: str, default: float) -> float:
    try:
        return max(0.0, float((os.getenv(name) or "").strip() or default))
    except ValueError:
        return default


class SessionCache:
    """A bounded, dict-shaped cache of hydrated sessions (FC-7).

    The cache in front of the database was a plain dict that nothing ever
    evicted: every session anyone opened stayed in memory, with every plan
    version and up to 200 messages, until the pod hit its 1 GiB limit and
    was OOM-killed — losing every turn in flight, exactly like a probe
    failure. The database is the source of truth (the replica-safety tests
    prove a cold load is complete), so dropping a cold entry costs one reload.

    * **Idle TTL** (`FOODCHAT_SESSION_CACHE_TTL`, 30 min): an entry untouched
      that long is dropped.
    * **Size** (`FOODCHAT_SESSION_CACHE_SIZE`, 500): past it, the least
      recently used entries go — except ones touched in the last few minutes.
      A turn holds a reference to its `Session` and writes through
      `get_session`; evicting it mid-turn would hand the next lookup a fresh
      copy and split the session in two. So recently used entries are kept
      past the soft size, up to a hard ceiling (4x) that only sessions with a
      turn in flight survive.

    Implements the slice of the dict API the service (and its tests) use.
    """

    #: Kept regardless of size for this long after their last use: more than
    #: a turn's whole life (the turn guard expires after 120 s).
    PROTECT_SECONDS = 180.0

    def __init__(self, maxsize: Optional[int] = None, ttl: Optional[float] = None):
        self.maxsize = int(_env_number("FOODCHAT_SESSION_CACHE_SIZE", 500) if maxsize is None else maxsize)
        self.ttl = float(_env_number("FOODCHAT_SESSION_CACHE_TTL", 1800) if ttl is None else ttl)
        self._data: "OrderedDict[str, Session]" = OrderedDict()
        self._touched: Dict[str, float] = {}
        self._lock = threading.RLock()

    # -- dict surface ------------------------------------------------------ #

    def get(self, key, default=None):
        with self._lock:
            if key not in self._data:
                return default
            if self.ttl and time.monotonic() - self._touched.get(key, 0.0) > self.ttl:
                self._drop(key)
                return default
            self._data.move_to_end(key)
            self._touched[key] = time.monotonic()
            return self._data[key]

    def __getitem__(self, key):
        value = self.get(key, _MISSING)
        if value is _MISSING:
            raise KeyError(key)
        return value

    def __setitem__(self, key, value) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            self._touched[key] = time.monotonic()
            self._evict()

    def __contains__(self, key) -> bool:
        return self.get(key, _MISSING) is not _MISSING

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def pop(self, key, default=None):
        with self._lock:
            self._touched.pop(key, None)
            return self._data.pop(key, default)

    def values(self):
        with self._lock:
            return list(self._data.values())

    def keys(self):
        with self._lock:
            return list(self._data.keys())

    def items(self):
        with self._lock:
            return list(self._data.items())

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self._touched.clear()

    # -- eviction ---------------------------------------------------------- #

    def _drop(self, key) -> None:
        self._data.pop(key, None)
        self._touched.pop(key, None)

    def _evict(self) -> None:
        now = time.monotonic()
        # LRU order is touch order, so the expired entries are at the front.
        while self._data and self.ttl:
            oldest = next(iter(self._data))
            if now - self._touched.get(oldest, 0.0) <= self.ttl:
                break
            self._drop(oldest)
        if not self.maxsize:
            return
        hard_cap = self.maxsize * 4
        busy = None
        for key in list(self._data):
            if len(self._data) <= self.maxsize:
                break
            recent = now - self._touched.get(key, 0.0) < self.PROTECT_SECONDS
            if recent and len(self._data) <= hard_cap:
                break   # everything after this one is more recent still
            if busy is None:
                busy = _sessions_with_a_turn_in_flight()
            if key in busy:
                continue
            self._drop(key)


_MISSING = object()


def _sessions_with_a_turn_in_flight() -> set:
    """Session ids a turn is running on right now — never evicted."""
    try:
        from services.orchestrator_service import OrchestratorService

        with OrchestratorService._turn_lock:
            return set(OrchestratorService._turns_in_flight)
    except Exception:  # noqa: BLE001 — eviction must never fail a request
        return set()


class SessionService:
    """Hybrid session store: metadata + messages → SQLite; plan objects → in-memory + SQLite."""

    def __init__(self):
        self._sessions = SessionCache()

    # ------------------------------------------------------------------ #
    # Session lifecycle                                                    #
    # ------------------------------------------------------------------ #

    def create_session(self, member_id: str, user_profile: dict) -> Session:
        session = Session.create(member_id=member_id, user_profile=user_profile)
        self._sessions[session.session_id] = session

        db = SessionLocal()
        try:
            db_create_session(db, session.session_id, member_id, user_profile)
        finally:
            db.close()

        return session

    def get_session(self, session_id: str, member_id: Optional[str] = None) -> Optional[Session]:
        session = self._sessions.get(session_id)

        if session is None:
            # Owner checked on the bare row first: a non-owner probing ids must
            # not make this process hydrate and cache someone else's session.
            session = self._load_from_db(session_id, owner=member_id)

        if session is None:
            return None

        # `is not None`, not truthiness: an empty member id is a claim to be
        # nobody, and it used to skip this check and read anyone's session.
        if member_id is not None and session.member_id != member_id:
            logger.warning(
                "Session %s belongs to %s, not %s — access denied",
                session_id, session.member_id, member_id,
            )
            return None

        return session

    def _load_from_db(self, session_id: str, owner: Optional[str] = None) -> Optional[Session]:
        db = SessionLocal()
        try:
            row = db_get_session(db, session_id)
            if not row:
                return None
            if owner is not None and row.member_id != owner:
                return None

            user_profile = json.loads(row.user_profile)

            clarification = None
            if getattr(row, "clarification_state", None):
                clarification = json.loads(row.clarification_state)

            session = Session(
                session_id=row.session_id,
                member_id=row.member_id,
                title=getattr(row, "title", None),
                user_profile=user_profile,
                state=row.state,
                clarification=clarification,
                max_messages=row.max_messages,
                created_at=_aware(row.created_at),
            )

            # Restore canvases
            if getattr(row, "daily_canvas", None):
                d = json.loads(row.daily_canvas)
                session.daily_canvas = PlanCanvas(
                    plan_type="daily",
                    current_id=d["current_id"],
                    root_id=d["root_id"],
                )
            if getattr(row, "weekly_canvas", None):
                w = json.loads(row.weekly_canvas)
                session.weekly_canvas = PlanCanvas(
                    plan_type="weekly",
                    current_id=w["current_id"],
                    root_id=w["root_id"],
                )

            # Reload persisted plans
            plan_rows = db_get_session_meal_plans(db, session_id)
            for pr in plan_rows:
                payload = json.loads(pr.payload)
                if pr.plan_type == "daily":
                    session.meal_plans.append(_deserialize_meal_plan(pr.id, payload))
                else:
                    session.weekly_meal_plans.append(_deserialize_weekly_plan(pr.id, payload))

            # Load recent messages
            msg_rows = db_get_messages(db, session_id, before_id=None, limit=MAX_MESSAGES_PER_SESSION)
            for m in msg_rows:
                session.conversation.append(
                    Message(
                        role=m.role,
                        content=m.content,
                        timestamp=_aware(m.timestamp),
                        intent=m.intent,
                        plan_id=m.plan_id,
                        attribution=json.loads(m.attribution) if getattr(m, "attribution", None) else None,
                        plan_score=json.loads(m.plan_score) if getattr(m, "plan_score", None) else None,
                    )
                )

            self._sessions[session_id] = session
            return session
        finally:
            db.close()

    def delete_session(self, session_id: str, member_id: str) -> bool:
        db = SessionLocal()
        try:
            deleted = db_delete_session(db, session_id, member_id)
        finally:
            db.close()

        if deleted:
            self._sessions.pop(session_id, None)
        return deleted

    def rename_session(self, session_id: str, member_id: str, title: str) -> bool:
        """Set the member-facing session name. Owner-scoped like delete."""
        db = SessionLocal()
        try:
            ok = db_update_session_title(db, session_id, member_id, title)
        finally:
            db.close()
        if ok:
            cached = self._sessions.get(session_id)
            if cached:
                cached.title = title.strip()[:120] or None
        return ok

    def set_plan_saved(
        self, session_id: str, member_id: str, plan_id: str,
        saved: bool, title: Optional[str] = None,
    ) -> bool:
        """Mark a plan as saved. The session check runs first so a plan id
        can never be toggled through someone else's session."""
        if not self.get_session(session_id, member_id=member_id):
            return False
        db = SessionLocal()
        try:
            updated = db_set_plan_saved(db, session_id, plan_id, saved, title)
        finally:
            db.close()
        if updated and saved:
            # Only the keeping, not the unkeeping: the console tile compares
            # plans generated with plans kept, and counting an unsave as a save
            # would make a member who changed their mind look twice as
            # satisfied. The title the member typed is never reported.
            _report_plan_saved(session_id, plan_id)
        return updated

    def get_member_saved_plans(self, member_id: str) -> list[dict]:
        """Saved plans across the member's sessions, newest saved first.
        Returned as plain dicts (payload already parsed): the router shapes
        them, and no Session object needs hydrating for a listing."""
        db = SessionLocal()
        try:
            rows = db_get_member_saved_plans(db, member_id)
            out = []
            for row in rows:
                try:
                    payload = json.loads(row.payload)
                except (TypeError, ValueError):
                    continue  # an unreadable saved plan is not worth a 500
                out.append({
                    "plan_id": row.id,
                    "session_id": row.session_id,
                    "plan_type": row.plan_type,
                    "saved_title": row.saved_title,
                    "saved_at": row.saved_at,
                    "created_at": row.created_at,
                    "plan": payload,
                })
            return out
        finally:
            db.close()

    def list_member_sessions(
        self, member_id: str, limit: Optional[int] = None, offset: int = 0,
    ) -> list[dict]:
        """The member's sessions as listing rows, from one metadata query.

        What `/members/{id}/sessions` (the sidebar, the dashboard and the
        gateway's erasure) needs is a title, a state and a message count. It
        used to hydrate EVERY session — all plan versions, up to 200 messages
        each — into the cache to read those, which is how listing one busy
        member's history could grow memory without bound (FC-7).
        """
        db = SessionLocal()
        try:
            rows = db_list_member_sessions(db, member_id, limit=limit, offset=offset)
        finally:
            db.close()
        return [
            {
                "session_id": row.session_id,
                "member_id": row.member_id,
                "title": row.title,
                "state": row.state or "ready",
                "message_count": int(count or 0),
                "created_at": _aware(row.created_at),
            }
            for row, count in rows
        ]

    def get_member_sessions(self, member_id: str) -> list[Session]:
        """Every session of the member, fully hydrated. Prefer
        `list_member_sessions` for anything that only lists them."""
        db = SessionLocal()
        try:
            rows = db_get_member_sessions(db, member_id)
        finally:
            db.close()

        sessions = []
        for row in rows:
            s = self._sessions.get(row.session_id) or self._load_from_db(row.session_id)
            if s:
                sessions.append(s)
        return sessions

    def get_member_current_plans(self, member_id: str) -> Optional[Session]:
        """The member's session with the most recently updated plan canvas.

        Powers the dashboard's "Recent Meal Plans" widget: FoodChat plans are
        saved canvases (daily/weekly), not date-scheduled entries, so "what
        should this member cook today" means "their newest canvas". Returns
        None when no session has a plan yet.
        """
        # Two light queries — the canvas pointers, then the created_at of the
        # plans they point at — and ONE session hydrated: the winner. This used
        # to hydrate every session the member ever had on each dashboard load.
        db = SessionLocal()
        try:
            pointers = db_member_canvas_pointers(db, member_id)
            current: dict[str, str] = {}
            for session_id, daily, weekly in pointers:
                for blob in (daily, weekly):
                    try:
                        plan_id = (json.loads(blob) or {}).get("current_id") if blob else None
                    except (TypeError, ValueError):
                        plan_id = None
                    if plan_id:
                        current[str(plan_id)] = session_id
            stamps = db_plan_created_at(db, list(current))
        finally:
            db.close()

        best_session, best_ts = None, None
        for plan_id, plan_session, created_at in stamps:
            if current.get(plan_id) != plan_session or created_at is None:
                continue
            ts = _aware(created_at)
            if best_ts is None or ts > best_ts:
                best_session, best_ts = plan_session, ts
        if best_session is None:
            return None
        return self.get_session(best_session, member_id=member_id)

    def list_sessions(self) -> list[Session]:
        return list(self._sessions.values())

    def persist_profile(self, session_id: str) -> None:
        """Write the session's (mutated) profile snapshot back to the DB.

        Called after accepted memories or diner changes so the snapshot a
        restarted replica loads matches what the conversation already knows.
        """
        session = self.get_session(session_id)  # load-through (replica-safe)
        if not session:
            raise ValueError(f"Session {session_id} not found")
        db = SessionLocal()
        try:
            db_update_profile(db, session_id, session.user_profile)
        finally:
            db.close()

    # ------------------------------------------------------------------ #
    # Message management                                                   #
    # ------------------------------------------------------------------ #

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        intent: Optional[str] = None,
        plan_id: Optional[str] = None,
        attribution: Optional[dict] = None,
        plan_score: Optional[dict] = None,
    ) -> Message:
        session = self.get_session(session_id)  # load-through (replica-safe)
        if not session:
            raise ValueError(f"Session {session_id} not found")

        if session.is_at_message_limit:
            raise MessageLimitReached(session.max_messages)

        message = Message(role=role, content=content, intent=intent, plan_id=plan_id,
                          attribution=attribution, plan_score=plan_score)
        session.conversation.append(message)

        db = SessionLocal()
        try:
            db_add_message(db, session_id, role, content, intent, plan_id,
                           attribution=json.dumps(attribution) if attribution else None,
                           plan_score=json.dumps(plan_score) if plan_score else None)
        finally:
            db.close()

        return message

    def attach_turn_extras(self, session_id: str, extras: Optional[dict]) -> bool:
        """Persist what a turn produced besides its text, on its own message.

        Best-effort by design: the turn has already happened and its plan is
        already stored, so failing to record the nudge that went with it must
        not turn a successful turn into an error. It costs the nudge on reload,
        which is what happened on every turn before this existed.
        """
        if not extras:
            return False
        db = SessionLocal()
        try:
            ok = db_set_last_assistant_extras(db, session_id, json.dumps(extras))
        except Exception as exc:  # noqa: BLE001
            logger.warning("[%s] Could not persist turn extras: %s", session_id, exc)
            return False
        finally:
            db.close()

        # Mirror onto the in-memory message so a caller reading the session
        # without a round trip sees the same thing the database now holds.
        session = self._sessions.get(session_id)
        if session:
            for message in reversed(session.conversation):
                if message.role == "assistant":
                    message.extras = extras
                    break
        return ok

    def stamp_turn(self, session_id: str, intent: Optional[str], plan_id: Optional[str]) -> bool:
        """Record which intent a turn had and which plan it produced, on its
        messages. Best-effort like `attach_turn_extras`: a reviewer losing the
        link is a pity, a member losing a turn over it would be a bug."""
        if not intent and not plan_id:
            return False
        db = SessionLocal()
        try:
            ok = db_stamp_last_turn(db, session_id, intent, plan_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[%s] Could not stamp the turn: %s", session_id, exc)
            return False
        finally:
            db.close()
        session = self._sessions.get(session_id)
        if session:
            for message in reversed(session.conversation):
                if message.role == "assistant":
                    message.intent = message.intent or intent
                    message.plan_id = message.plan_id or plan_id
                    break
        return ok

    #: The profile fields a plan is built around, kept with each plan so a
    #: reviewer can set what was asked beside what came out.
    _REQUEST_PROFILE_FIELDS = (
        "diet", "allergies", "calorie_target", "dietary_goals", "min_nutri_score",
        "food_likes", "food_dislikes", "preferences", "age_group",
    )

    _REQUEST_MAX_MESSAGES = 6

    def _plan_request(self, session_id: str) -> Optional[str]:
        """What this plan was asked for, as JSON, or None if unknowable.

        The member's latest message, FoodChat's reading of the request (the
        planning state: days, meals, anchors, pantry, tags, time limit), and the
        profile fields planned around. Saved with the plan because the planning
        state is overwritten by the next turn: without a copy, "asked for" and
        "got" can only be compared for the newest plan. Never raises.
        """
        try:
            session = self._sessions.get(session_id)
            # Everything the member wrote since the previous plan: a request
            # is often two messages ("Plan my day", then the answer to
            # FoodChat's question), and the answer alone says little.
            asked: list[str] = []
            if session:
                for item in reversed(session.conversation):
                    if item.role == "assistant" and getattr(item, "plan_id", None):
                        break
                    if item.role == "user":
                        asked.insert(0, item.content)
                        if len(asked) >= self._REQUEST_MAX_MESSAGES:
                            break
            profile = dict((session.user_profile if session else None) or {})
            state = profile.get(self.PLANNING_STATE_KEY)
            return json.dumps({
                "message": asked[-1] if asked else None,
                "messages": asked,
                "reading": state if isinstance(state, dict) else None,
                "profile": {k: profile.get(k) for k in self._REQUEST_PROFILE_FIELDS if k in profile},
            }, default=str)
        except Exception:  # noqa: BLE001
            logger.debug("[%s] No request snapshot for the plan", session_id, exc_info=True)
            return None

    def get_messages_page(
        self,
        session_id: str,
        before_id: Optional[int] = None,
        limit: int = 20,
    ) -> list[dict]:
        db = SessionLocal()
        try:
            rows = db_get_messages(db, session_id, before_id=before_id, limit=limit)
        finally:
            db.close()

        return [
            {
                "id": r.id,
                "role": r.role,
                "content": r.content,
                "intent": r.intent,
                "plan_id": r.plan_id,
                "attribution": json.loads(r.attribution) if getattr(r, "attribution", None) else None,
                "extras": json.loads(r.extras) if getattr(r, "extras", None) else None,
                "plan_score": json.loads(r.plan_score) if getattr(r, "plan_score", None) else None,
                "timestamp": r.timestamp,
            }
            for r in rows
        ]

    # ------------------------------------------------------------------ #
    # Plan management                                                      #
    # ------------------------------------------------------------------ #

    def add_meal_plan(
        self,
        session_id: str,
        courses: List[CandidateRecipe],
        reasoning: str,
        metrics: dict | None = None,
    ) -> MealPlan:
        """Create a brand-new daily plan (version 1, no parent)."""
        session = self.get_session(session_id)  # load-through (replica-safe)
        if not session:
            raise ValueError(f"Session {session_id} not found")

        meal_plan = MealPlan.from_courses(courses, reasoning, metrics, version=1, parent_id=None)
        session.meal_plans.append(meal_plan)

        db = SessionLocal()
        try:
            db_save_meal_plan(
                db, meal_plan.id, session_id, "daily",
                _serialize_meal_plan(meal_plan),
                version=1, parent_id=None,
                request=self._plan_request(session_id),
            )
        finally:
            db.close()

        # Start a fresh canvas for this plan
        session.daily_canvas = PlanCanvas(
            plan_type="daily",
            current_id=meal_plan.id,
            root_id=meal_plan.id,
        )
        self._persist_canvases(session_id, session)

        _report_plan_generated(
            session_id, meal_plan.id, "daily", 1, None,
            _daily_plan_size(meal_plan),
        )
        return meal_plan

    def add_prepared_meal_plan(self, session_id: str, meal_plan: MealPlan) -> MealPlan:
        """Store a plan that arrives already assembled.

        The structured (multi-plate / multi-day) path builds a complete
        `MealPlan` with `days` populated — `from_courses` would flatten it
        back into three single-plate slots, which is the exact shape it exists
        to escape. Same persistence and canvas lifecycle as `add_meal_plan`.
        """
        session = self.get_session(session_id)
        if not session:
            raise ValueError(f"Session {session_id} not found")

        session.meal_plans.append(meal_plan)

        db = SessionLocal()
        try:
            db_save_meal_plan(
                db, meal_plan.id, session_id, "daily",
                _serialize_meal_plan(meal_plan),
                version=meal_plan.version, parent_id=meal_plan.parent_id,
                request=self._plan_request(session_id),
            )
        finally:
            db.close()

        session.daily_canvas = PlanCanvas(
            plan_type="daily",
            current_id=meal_plan.id,
            root_id=meal_plan.id,
        )
        self._persist_canvases(session_id, session)
        _report_plan_generated(
            session_id, meal_plan.id, "daily",
            meal_plan.version, meal_plan.parent_id,
            _daily_plan_size(meal_plan),
        )
        return meal_plan

    def refine_prepared_meal_plan(
        self, session_id: str, meal_plan: MealPlan
    ) -> MealPlan:
        """Store an already-assembled plan as the NEXT version of the canvas.

        `refine_meal_plan` rebuilds from three courses, which flattens `days`
        back into single-plate slots — the exact shape the structured path
        exists to escape. So a refinement on that path had no lossless option
        and used `add_prepared_meal_plan` instead, which starts a fresh canvas:
        every "make it lighter" on a multi-day plan silently became version 1
        of a new lineage, and the history the member could scroll back through
        was gone.
        """
        session = self.get_session(session_id)
        if not session:
            raise ValueError(f"Session {session_id} not found")

        canvas = session.daily_canvas
        current = session.get_current_daily_plan()
        if canvas is None or current is None:
            # Nothing to refine from — this is a first plan by any other name.
            return self.add_prepared_meal_plan(session_id, meal_plan)

        meal_plan.version = self._next_version(session_id, "daily", current)
        meal_plan.parent_id = current.id
        session.meal_plans.append(meal_plan)

        db = SessionLocal()
        try:
            db_save_meal_plan(
                db, meal_plan.id, session_id, "daily",
                _serialize_meal_plan(meal_plan),
                version=meal_plan.version, parent_id=meal_plan.parent_id,
                request=self._plan_request(session_id),
            )
        finally:
            db.close()

        # Same canvas, new head: the root is preserved so version history
        # stays walkable.
        session.daily_canvas = PlanCanvas(
            plan_type="daily",
            current_id=meal_plan.id,
            root_id=canvas.root_id,
        )
        self._persist_canvases(session_id, session)
        _report_plan_generated(
            session_id, meal_plan.id, "daily",
            meal_plan.version, meal_plan.parent_id,
            _daily_plan_size(meal_plan),
        )
        return meal_plan

    def refine_meal_plan(
        self,
        session_id: str,
        courses: List[CandidateRecipe],
        reasoning: str,
        metrics: dict | None = None,
    ) -> MealPlan:
        """Create a refined version of the current daily canvas plan."""
        session = self.get_session(session_id)  # load-through (replica-safe)
        if not session:
            raise ValueError(f"Session {session_id} not found")

        if session.daily_canvas is None:
            # No existing canvas — treat as a fresh plan
            return self.add_meal_plan(session_id, courses, reasoning, metrics)

        parent = session.get_current_daily_plan()
        parent_id = parent.id if parent else None
        next_version = self._next_version(session_id, "daily", parent)

        meal_plan = MealPlan.from_courses(
            courses, reasoning, metrics,
            version=next_version, parent_id=parent_id,
        )
        session.meal_plans.append(meal_plan)

        db = SessionLocal()
        try:
            db_save_meal_plan(
                db, meal_plan.id, session_id, "daily",
                _serialize_meal_plan(meal_plan),
                version=next_version, parent_id=parent_id,
                request=self._plan_request(session_id),
            )
        finally:
            db.close()

        # Advance canvas current pointer; root stays the same
        session.daily_canvas = PlanCanvas(
            plan_type="daily",
            current_id=meal_plan.id,
            root_id=session.daily_canvas.root_id,
        )
        self._persist_canvases(session_id, session)

        _report_plan_generated(
            session_id, meal_plan.id, "daily", next_version, parent_id,
            _daily_plan_size(meal_plan),
        )
        return meal_plan

    def add_weekly_meal_plan(
        self, session_id: str, plan_entries: List[dict],
        day_summaries: Optional[dict] = None,
        explainability: Optional[dict] = None,
    ) -> WeeklyMealPlan:
        """Create a brand-new weekly plan (version 1, no parent)."""
        session = self.get_session(session_id)  # load-through (replica-safe)
        if not session:
            raise ValueError(f"Session {session_id} not found")

        explainability = explainability or {}
        weekly_plan = WeeklyMealPlan(
            id=str(uuid.uuid4()),
            created_at=dt.now(_tz.utc),
            entries=plan_entries,
            version=1,
            parent_id=None,
            day_summaries=day_summaries or {},
            constraints_applied=explainability.get("constraints_applied") or [],
            personalization_summary=explainability.get("personalization_summary"),
            metrics=explainability.get("metrics") or {},
            reasoning=explainability.get("reasoning") or "",
        )
        session.weekly_meal_plans.append(weekly_plan)

        db = SessionLocal()
        try:
            db_save_meal_plan(
                db, weekly_plan.id, session_id, "weekly",
                _serialize_weekly_plan(weekly_plan),
                version=1, parent_id=None,
                request=self._plan_request(session_id),
            )
        finally:
            db.close()

        session.weekly_canvas = PlanCanvas(
            plan_type="weekly",
            current_id=weekly_plan.id,
            root_id=weekly_plan.id,
        )
        self._persist_canvases(session_id, session)

        _report_plan_generated(
            session_id, weekly_plan.id, "weekly", 1, None, len(plan_entries or []),
        )
        return weekly_plan

    def refine_weekly_meal_plan(
        self, session_id: str, plan_entries: List[dict],
        day_summaries: Optional[dict] = None,
        explainability: Optional[dict] = None,
    ) -> WeeklyMealPlan:
        """Create a refined version of the current weekly canvas plan."""
        session = self.get_session(session_id)  # load-through (replica-safe)
        if not session:
            raise ValueError(f"Session {session_id} not found")

        if session.weekly_canvas is None:
            return self.add_weekly_meal_plan(
                session_id, plan_entries, day_summaries=day_summaries,
                explainability=explainability,
            )

        parent = session.get_current_weekly_plan()
        parent_id = parent.id if parent else None
        next_version = self._next_version(session_id, "weekly", parent)

        explainability = explainability or {}
        weekly_plan = WeeklyMealPlan(
            id=str(uuid.uuid4()),
            created_at=dt.now(_tz.utc),
            entries=plan_entries,
            version=next_version,
            parent_id=parent_id,
            day_summaries=day_summaries or {},
            constraints_applied=explainability.get("constraints_applied") or [],
            personalization_summary=explainability.get("personalization_summary"),
            metrics=explainability.get("metrics") or {},
            reasoning=explainability.get("reasoning") or "",
        )
        session.weekly_meal_plans.append(weekly_plan)

        db = SessionLocal()
        try:
            db_save_meal_plan(
                db, weekly_plan.id, session_id, "weekly",
                _serialize_weekly_plan(weekly_plan),
                version=next_version, parent_id=parent_id,
                request=self._plan_request(session_id),
            )
        finally:
            db.close()

        session.weekly_canvas = PlanCanvas(
            plan_type="weekly",
            current_id=weekly_plan.id,
            root_id=session.weekly_canvas.root_id,
        )
        self._persist_canvases(session_id, session)

        _report_plan_generated(
            session_id, weekly_plan.id, "weekly", next_version, parent_id,
            len(plan_entries or []),
        )
        return weekly_plan

    # ------------------------------------------------------------------ #
    # Plan history                                                         #
    # ------------------------------------------------------------------ #

    def get_daily_plan_history(self, session_id: str) -> list[MealPlan]:
        """All daily plan versions for this session, oldest first."""
        session = self._sessions.get(session_id) or self._load_from_db(session_id)
        if not session:
            return []
        return sorted(session.meal_plans, key=lambda p: p.created_at)

    def get_weekly_plan_history(self, session_id: str) -> list[WeeklyMealPlan]:
        """All weekly plan versions for this session, oldest first."""
        session = self._sessions.get(session_id) or self._load_from_db(session_id)
        if not session:
            return []
        return sorted(session.weekly_meal_plans, key=lambda p: p.created_at)

    def resave_meal_plan(self, meal_plan: MealPlan) -> None:
        """Re-persist a daily plan after in-place enrichment/transparency."""
        db = SessionLocal()
        try:
            db_update_meal_plan_payload(db, meal_plan.id, _serialize_meal_plan(meal_plan))
        finally:
            db.close()

    def get_meal_plan_payload(self, plan_id: str) -> Optional[dict]:
        db = SessionLocal()
        try:
            row = db_get_meal_plan(db, plan_id)
            if not row:
                return None
            return {"plan_type": row.plan_type, "payload": json.loads(row.payload)}
        finally:
            db.close()

    # ------------------------------------------------------------------ #
    # Canvas persistence                                                   #
    # ------------------------------------------------------------------ #

    # ------------------------------------------------------------------ #
    # Version lineage: going back to one the member liked                  #
    # ------------------------------------------------------------------ #

    def _next_version(self, session_id: str, plan_type: str, parent) -> int:
        """The next version number on this canvas — unique, and monotonic.

        `parent.version + 1` was right while a canvas was a straight line. It
        stopped being one the moment a member could go BACK: restoring v1 and
        then changing something produced "version 2" a second time, so a
        session ended up with two v2s and "go back to v2" had no single answer.

        The highest number on the canvas plus one, so a number is only ever
        used once. The parent link still records which version it grew from,
        which is what makes the lineage a tree rather than a list.
        """
        versions = [v for v, _id, _cur in self.plan_versions(session_id, plan_type)]
        if versions:
            return max(versions) + 1
        return (int(getattr(parent, "version", 0) or 0) + 1) if parent else 1

    def _canvas_and_plans(self, session, plan_type: str):
        if plan_type == "weekly":
            return session.weekly_canvas, session.weekly_meal_plans
        return session.daily_canvas, session.meal_plans

    def plan_versions(self, session_id: str, plan_type: str = "daily") -> list:
        """Every version on this canvas, oldest first: `[(version, id, is_current)]`.

        A canvas has always BEEN a versioned lineage — `version`, `parent_id`,
        `root_id`, `current_id` — and nothing could read it back. "Go back to
        the first version" therefore fell through to the edit path and produced
        a NEW plan, which is precisely what the member was asking not to happen.

        Walked from the current plan to the root rather than filtered by
        `version`: restoring an earlier version and editing from there branches
        the canvas, so two plans can wear the same number and only one of them
        is on the line the member is actually looking at.
        """
        session = self.get_session(session_id)
        if session is None:
            return []
        canvas, plans = self._canvas_and_plans(session, plan_type)
        if canvas is None:
            return []

        by_id = {p.id: p for p in plans}

        def in_lineage(plan) -> bool:
            """Whether this plan descends from the canvas's root."""
            node, seen = plan, set()
            while node is not None and node.id not in seen:
                if node.id == canvas.root_id:
                    return True
                seen.add(node.id)
                node = by_id.get(str(getattr(node, "parent_id", "") or ""))
            return False

        # From the ROOT outward, not backwards from the current plan. Walking
        # ancestors would mean that restoring v1 made v2 and v3 unreachable —
        # a member who went back and wanted to change their mind again would
        # find the versions gone, which is a worse trap than the one this fixes.
        chain = sorted(
            (p for p in plans if in_lineage(p)),
            key=lambda p: int(getattr(p, "version", 1) or 1),
        )
        return [
            (int(getattr(p, "version", i + 1) or i + 1), p.id, p.id == canvas.current_id)
            for i, p in enumerate(chain)
        ]

    def restore_plan_version(self, session_id: str, version: int,
                             plan_type: str = "daily"):
        """Point the canvas back at an earlier version. The plan, or None.

        A pointer move, not a regeneration — which is the entire point of the
        request. Nothing is deleted: the later versions stay in the lineage, so
        restoring v1 and then changing something branches from v1 instead of
        erasing what came after it.
        """
        session = self.get_session(session_id)
        if session is None:
            return None
        canvas, plans = self._canvas_and_plans(session, plan_type)
        if canvas is None:
            return None

        wanted = int(version)
        ids = {v: pid for v, pid, _current in self.plan_versions(session_id, plan_type)}
        plan_id = ids.get(wanted)
        if plan_id is None:
            return None
        plan = next((p for p in plans if p.id == plan_id), None)
        if plan is None:
            return None

        canvas.current_id = plan.id
        self._persist_canvases(session_id, session)
        logger.info(
            "[%s] Restored %s plan v%d (%s)", session_id, plan_type, wanted, plan.id,
        )
        return plan

    def reorder_current_plan(self, session_id: str, order, plan_type: str = "daily"):
        """Re-arrange the meals of the current plan into `order`. The new version.

        A patch, not a regeneration: the member likes the food and wants it at
        a different time of day, so re-planning would answer a question they
        did not ask and lose the dishes they just approved.

        Meals the order does not mention keep their relative places at the end,
        so a partial order ("snack before lunch") cannot drop a meal.
        """
        from models.session import MealPlan

        session = self.get_session(session_id)
        if session is None or plan_type != "daily":
            return None
        plan = session.get_current_daily_plan()
        if plan is None:
            return None

        wanted = [str(s).strip().lower() for s in (order or []) if str(s).strip()]
        if not wanted:
            return None

        days = copy.deepcopy(plan.day_plans)
        moved = False
        for day in days:
            def rank(meal, _wanted=wanted):
                name = str(getattr(meal, "meal_type", "")).lower()
                return (wanted.index(name) if name in _wanted else len(_wanted))
            before = [getattr(m, "meal_type", "") for m in day.meals]
            day.meals = sorted(day.meals, key=rank)
            if [getattr(m, "meal_type", "") for m in day.meals] != before:
                moved = True
        if not moved:
            return plan

        new_plan = MealPlan.from_days(
            days, plan.reasoning,
            metrics={
                "llm_score": plan.llm_score, "llm_reasoning": plan.llm_reasoning,
                "fvs_count": plan.fvs_count, "fvs_reasoning": plan.fvs_reasoning,
                "diversity_llm_score": plan.diversity_llm_score,
                "diversity_llm_reasoning": plan.diversity_llm_reasoning,
                "guideline_adherence_score": plan.guideline_adherence_score,
                "guideline_adherence_reasoning": plan.guideline_adherence_reasoning,
            },
        )
        new_plan.constraints_applied = plan.constraints_applied
        new_plan.personalization_summary = plan.personalization_summary
        return self.refine_prepared_meal_plan(session_id, new_plan)

    def _persist_canvases(self, session_id: str, session: Session) -> None:
        daily_data = None
        if session.daily_canvas:
            daily_data = {
                "current_id": session.daily_canvas.current_id,
                "root_id": session.daily_canvas.root_id,
            }
        weekly_data = None
        if session.weekly_canvas:
            weekly_data = {
                "current_id": session.weekly_canvas.current_id,
                "root_id": session.weekly_canvas.root_id,
            }

        db = SessionLocal()
        try:
            db_update_canvases(db, session_id, daily_data, weekly_data)
        finally:
            db.close()

    # ------------------------------------------------------------------ #
    # Clarification state (serialized dict — persisted, restart-safe)     #
    # ------------------------------------------------------------------ #

    def set_clarification_state(self, session_id: str, state_dict: dict) -> None:
        """Persist an in-progress clarification (serialized ClarificationState)."""
        session = self.get_session(session_id)  # load-through (replica-safe)
        if not session:
            raise ValueError(f"Session {session_id} not found")
        session.state = "clarifying"
        session.clarification = state_dict

        db = SessionLocal()
        try:
            db_update_state(db, session_id, "clarifying", clarification_state=json.dumps(state_dict))
        finally:
            db.close()

    # Reserved key inside `user_profile` holding the durable planning state.
    # Namespaced with an underscore so it cannot collide with a profile field
    # coming from the member service.
    PLANNING_STATE_KEY = "_planning_state"

    def get_planning_state(self, session_id: str):
        """The member's standing plan constraints for this session."""
        from models.planning_state import PlanningState

        session = self.get_session(session_id)
        if not session:
            return PlanningState()
        return PlanningState.from_dict(
            (session.user_profile or {}).get(self.PLANNING_STATE_KEY)
        )

    def set_planning_state(self, session_id: str, state) -> None:
        """Persist the standing constraints so the next turn still has them.

        Written on the session's profile rather than a new column: it is
        session-scoped state, `user_profile` is already a JSON document on the
        session row, and a migration to store four small fields would be a
        migration to maintain forever.
        """
        session = self.get_session(session_id)
        if not session:
            raise ValueError(f"Session {session_id} not found")

        profile = dict(session.user_profile or {})
        profile[self.PLANNING_STATE_KEY] = state.to_dict()
        session.user_profile = profile

        db = SessionLocal()
        try:
            db_update_user_profile(db, session_id, json.dumps(profile))
        finally:
            db.close()

    def clear_clarification_state(self, session_id: str) -> None:
        session = self.get_session(session_id)  # load-through (replica-safe)
        if not session:
            raise ValueError(f"Session {session_id} not found")
        session.state = "ready"
        session.clarification = None

        db = SessionLocal()
        try:
            db_update_state(db, session_id, "ready", clarification_state=None)
        finally:
            db.close()


# ------------------------------------------------------------------ #
# Serialization helpers                                                #
# ------------------------------------------------------------------ #

def _serialize_course(course: MealCourse) -> dict:
    payload = {
        "recipe_id": course.recipe_id,
        "title": course.title,
        "ingredients": course.ingredients,
        "directions": course.directions,
        "nutrition": course.nutrition,
        "image_url": course.image_url,
        "match_reasons": course.match_reasons,
    }
    # Additive: only non-default roles are written, so a legacy single-plate
    # course serializes byte-identically to before (golden fence).
    if getattr(course, "role", "main") != "main":
        payload["role"] = course.role
    # Additive for the same reason, and written only when the recipe carried
    # any: a plan that survives a reload must still be measurable against a
    # food-based guideline, and re-fetching every plate to find out what food
    # groups it had is a round trip for data the card already gave us.
    if getattr(course, "food_groups", ()):
        payload["food_groups"] = list(course.food_groups)
    # Additive, and only for a plate that is not the whole table's.
    if getattr(course, "eaten_by", ()):
        payload["eaten_by"] = list(course.eaten_by)
    return payload


def _serialize_day(day) -> dict:
    return {
        "day": day.day,
        "meals": [
            {"meal_type": m.meal_type, "plates": [_serialize_course(p) for p in m.plates]}
            for m in day.meals
        ],
    }


def _serialize_meal_plan(mp: MealPlan) -> dict:
    base = {
        "id": mp.id,
        "created_at": mp.created_at.isoformat(),
        "version": mp.version,
        "parent_id": mp.parent_id,
        "reasoning": mp.reasoning,
        "llm_score": mp.llm_score,
        "llm_reasoning": mp.llm_reasoning,
        "fvs_count": mp.fvs_count,
        "fvs_reasoning": mp.fvs_reasoning,
        "diversity_llm_score": mp.diversity_llm_score,
        "diversity_llm_reasoning": mp.diversity_llm_reasoning,
        "guideline_adherence_score": mp.guideline_adherence_score,
        "guideline_adherence_reasoning": mp.guideline_adherence_reasoning,
        "constraints_applied": mp.constraints_applied,
        "personalization_summary": mp.personalization_summary,
        "breakfast": _serialize_course(mp.breakfast),
        "lunch": _serialize_course(mp.lunch),
        "dinner": _serialize_course(mp.dinner),
    }
    # Additive: only multi-plate / N-day plans carry `days`. Legacy plans omit
    # it, so their payload is unchanged (golden fence).
    if getattr(mp, "days", None) is not None:
        base["days"] = [_serialize_day(d) for d in mp.days]
    return base


def _serialize_weekly_plan(wp: WeeklyMealPlan) -> dict:
    return {
        "id": wp.id,
        "created_at": wp.created_at.isoformat(),
        "version": wp.version,
        "parent_id": wp.parent_id,
        "entries": wp.entries,
        "day_summaries": wp.day_summaries,
        "constraints_applied": wp.constraints_applied,
        "personalization_summary": wp.personalization_summary,
        "metrics": wp.metrics,
        "reasoning": wp.reasoning,
    }


def _deserialize_meal_plan(plan_id: str, payload: dict) -> MealPlan:
    def _course(d: dict) -> MealCourse:
        return MealCourse(
            recipe_id=d.get("recipe_id", ""),
            title=d.get("title", ""),
            ingredients=d.get("ingredients", ""),
            directions=d.get("directions", ""),
            nutrition=d.get("nutrition"),
            image_url=d.get("image_url"),
            match_reasons=d.get("match_reasons", []) or [],
            role=d.get("role", "main"),
            food_groups=tuple(d.get("food_groups") or ()),
            eaten_by=tuple(str(m) for m in (d.get("eaten_by") or ())),
        )

    days = None
    if payload.get("days") is not None:
        days = [
            DayPlan(
                day=int(d.get("day", 1)),
                meals=[
                    Meal(meal_type=m.get("meal_type", ""),
                         plates=[_course(p) for p in (m.get("plates") or [])])
                    for m in (d.get("meals") or [])
                ],
            )
            for d in payload["days"]
        ]

    return MealPlan(
        days=days,
        id=plan_id,
        created_at=_aware(dt.fromisoformat(payload["created_at"])),
        version=payload.get("version", 1),
        parent_id=payload.get("parent_id"),
        constraints_applied=payload.get("constraints_applied", []) or [],
        personalization_summary=payload.get("personalization_summary"),
        breakfast=_course(payload.get("breakfast", {})),
        lunch=_course(payload.get("lunch", {})),
        dinner=_course(payload.get("dinner", {})),
        reasoning=payload.get("reasoning", ""),
        llm_score=payload.get("llm_score", 0),
        llm_reasoning=payload.get("llm_reasoning", ""),
        fvs_count=payload.get("fvs_count", 0),
        fvs_reasoning=payload.get("fvs_reasoning", ""),
        diversity_llm_score=payload.get("diversity_llm_score", 0),
        diversity_llm_reasoning=payload.get("diversity_llm_reasoning", ""),
        guideline_adherence_score=payload.get("guideline_adherence_score", 0),
        guideline_adherence_reasoning=payload.get("guideline_adherence_reasoning", ""),
    )


def _deserialize_weekly_plan(plan_id: str, payload: dict) -> WeeklyMealPlan:
    # JSON round-trips dict keys as strings — restore the 1-7 day ints.
    day_summaries = {}
    for key, value in (payload.get("day_summaries") or {}).items():
        try:
            day_summaries[int(key)] = str(value)
        except (TypeError, ValueError):
            continue
    return WeeklyMealPlan(
        id=plan_id,
        created_at=_aware(dt.fromisoformat(payload["created_at"])),
        version=payload.get("version", 1),
        parent_id=payload.get("parent_id"),
        entries=payload.get("entries", []),
        day_summaries=day_summaries,
        constraints_applied=payload.get("constraints_applied") or [],
        personalization_summary=payload.get("personalization_summary"),
        metrics=payload.get("metrics") or {},
        reasoning=payload.get("reasoning") or "",
    )
