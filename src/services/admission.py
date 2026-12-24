"""
How many model-backed turns may run at once (FC-5), and how many each member
may start in a day (FC-4).

FoodChat runs one uvicorn worker, and every handler is a sync `def`, so all of
them share anyio's thread pool (40 threads by default). A planning turn holds
its thread for up to 70–90 seconds. Nothing bounded how many of those could be
in flight, so about forty slow requests — one guest firing parallel tool calls,
or ordinary peak traffic while Groq is slow — took every thread, the liveness
probe queued behind them past its 5-second timeout, and kubelet restarted the
pod, dropping every turn in flight.

Three bounds, checked together when a turn is admitted:

* **global**: at most `FOODCHAT_MAX_CONCURRENT_TURNS` turns at once (16 by
  default), which leaves the rest of the pool for reads;
* **per member**: at most `FOODCHAT_MAX_TURNS_PER_MEMBER` (2), so one member
  with several sessions or tabs cannot take the whole allowance;
* **per session**: one, which `OrchestratorService` has always enforced.

Refused, never queued — the same choice the per-session guard made: queueing
holds a thread while waiting, which is the resource being protected. A refusal
is a 429 with `Retry-After`, which the gateway passes through as a rate limit.

Per process, like the per-session guard. With N replicas the global bound is N
times this, which is the point of adding replicas.
"""

from __future__ import annotations

import datetime as _dt
import logging
import os
import threading
from typing import Callable, Optional

logger = logging.getLogger(__name__)


def _env_int(name: str, default: int) -> int:
    """A non-negative integer from the environment; 0 means "no bound".

    A typo must not stop the pod from booting, so an unreadable value falls
    back to the default with a warning rather than raising.
    """
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning("%s=%r is not a whole number; using %d", name, raw, default)
        return default


DEFAULT_MAX_CONCURRENT_TURNS = 16
DEFAULT_MAX_TURNS_PER_MEMBER = 2

#: How long a refused caller is told to wait. Short: a slot frees as soon as
#: any turn ends, and a turn rarely runs past a minute.
OVERLOAD_RETRY_AFTER_SECONDS = 10


class TurnRefused(Exception):
    """A turn was not admitted. Carries what the caller is told."""

    def __init__(self, detail: str, *, retry_after: int, scope: str):
        super().__init__(detail)
        self.detail = detail
        self.retry_after = int(retry_after)
        self.scope = scope


class TurnLimiter:
    """Counts turns in flight, globally and per member, under one lock."""

    def __init__(self, max_global: Optional[int] = None,
                 max_per_member: Optional[int] = None):
        self.max_global = (
            _env_int("FOODCHAT_MAX_CONCURRENT_TURNS", DEFAULT_MAX_CONCURRENT_TURNS)
            if max_global is None else max_global
        )
        self.max_per_member = (
            _env_int("FOODCHAT_MAX_TURNS_PER_MEMBER", DEFAULT_MAX_TURNS_PER_MEMBER)
            if max_per_member is None else max_per_member
        )
        self._lock = threading.Lock()
        self._total = 0
        self._by_member: dict[str, int] = {}

    def acquire(self, member_id: str) -> Callable[[], None]:
        """Take a slot for this member, or raise `TurnRefused`.

        Returns the release function. Check and take happen under one lock,
        so two racing requests cannot both see the last free slot.
        """
        with self._lock:
            if self.max_global and self._total >= self.max_global:
                logger.warning(
                    "Turn refused: %d turns already running (limit %d)",
                    self._total, self.max_global,
                )
                raise TurnRefused(
                    "FoodChat is very busy right now. Please try again in a moment.",
                    retry_after=OVERLOAD_RETRY_AFTER_SECONDS, scope="global",
                )
            mine = self._by_member.get(member_id, 0)
            if self.max_per_member and mine >= self.max_per_member:
                logger.info(
                    "Turn refused: member already has %d running (limit %d)",
                    mine, self.max_per_member,
                )
                raise TurnRefused(
                    "You already have requests in progress. Please wait for "
                    "them to finish and try again.",
                    retry_after=OVERLOAD_RETRY_AFTER_SECONDS, scope="member",
                )
            self._total += 1
            self._by_member[member_id] = mine + 1

        released = False

        def release() -> None:
            nonlocal released
            with self._lock:
                if released:
                    return
                released = True
                self._total = max(0, self._total - 1)
                left = self._by_member.get(member_id, 1) - 1
                if left > 0:
                    self._by_member[member_id] = left
                else:
                    self._by_member.pop(member_id, None)

        return release

    def in_flight(self) -> dict:
        """Counts for `/ready` and for tests."""
        with self._lock:
            return {
                "turns": self._total,
                "members": len(self._by_member),
                "limit": self.max_global,
                "per_member_limit": self.max_per_member,
            }


#: The process-wide limiter the router admits turns through.
TURNS = TurnLimiter()


# --------------------------------------------------------------------------- #
# Per-member daily cap (FC-4)
# --------------------------------------------------------------------------- #
#
# The gateway budgets only `/chat` and `/sessions`, and only for guests.
# `/replan`, `/compose`, `/plan-parameters`, `/score-plan` and `/tools/*` were
# unmetered, and registered members had no cap at all — so one account could
# loop replans (several gpt-oss-120b calls each) indefinitely, spending money
# and, worse, the shared Groq rate limit every other member depends on.
#
# FoodChat now counts every model-backed turn per member per UTC day, on its
# own and independent of any gateway budget, and refuses past
# `FOODCHAT_DAILY_TURNS_PER_MEMBER` (200 by default; 0 turns the cap off).
# 200 is far above an honest day of planning — the gateway's guest budget is
# 30 chats — and far below what a loop does in an hour.

DEFAULT_DAILY_TURNS_PER_MEMBER = 200
_PRUNE_KEEP_DAYS = 3


def _utc_day(now: Optional[_dt.datetime] = None) -> str:
    return (now or _dt.datetime.now(_dt.timezone.utc)).strftime("%Y-%m-%d")


def seconds_until_utc_midnight(now: Optional[_dt.datetime] = None) -> int:
    now = now or _dt.datetime.now(_dt.timezone.utc)
    tomorrow = (now + _dt.timedelta(days=1)).replace(
        hour=0, minute=0, second=0, microsecond=0,
    )
    return max(1, int((tomorrow - now).total_seconds()))


class DailyQuota:
    """Counts model-backed turns per member per UTC day, in the database."""

    def __init__(self, limit: Optional[int] = None):
        self.limit = (
            _env_int("FOODCHAT_DAILY_TURNS_PER_MEMBER", DEFAULT_DAILY_TURNS_PER_MEMBER)
            if limit is None else limit
        )
        self._pruned_day: Optional[str] = None

    def charge(self, member_id: str) -> Optional[int]:
        """Count one turn, or raise `TurnRefused` when today's cap is spent.

        Returns today's count, or None when the cap is off or the count could
        not be recorded. A database failure here fails OPEN: the turn itself
        needs the same database and will fail on its own if it is really down,
        and a metering hiccup must not refuse members who are within budget.
        """
        if not self.limit:
            return None
        from db import SessionLocal, db_charge_member_turn

        day = _utc_day()
        db = SessionLocal()
        try:
            count = db_charge_member_turn(db, member_id, day)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Daily turn count not recorded: %s", exc)
            return None
        finally:
            db.close()
        self._maybe_prune(day)
        if count > self.limit:
            logger.info("Turn refused: member is over today's cap (%d)", self.limit)
            raise TurnRefused(
                "You've reached today's limit for FoodChat requests. "
                "It resets at midnight (UTC).",
                retry_after=seconds_until_utc_midnight(), scope="daily",
            )
        return count

    def _maybe_prune(self, day: str) -> None:
        """Once per process per day, drop rows nobody will read again."""
        if self._pruned_day == day:
            return
        self._pruned_day = day
        from db import SessionLocal, db_prune_member_usage

        cutoff = _utc_day(
            _dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(days=_PRUNE_KEEP_DAYS)
        )
        db = SessionLocal()
        try:
            db_prune_member_usage(db, cutoff)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Usage prune failed: %s", exc)
        finally:
            db.close()


#: The process-wide daily cap. The count itself lives in the database.
DAILY = DailyQuota()
