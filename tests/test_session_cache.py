"""
The session cache is bounded, and listings do not hydrate sessions (FC-7).

The cache in front of the database was a plain dict nothing ever evicted:
every session anyone opened stayed in memory with every plan version and up to
200 messages, and listing a member's sessions (sidebar, dashboard, the
gateway's erasure) hydrated ALL of them to read a title and a count. Memory
only grew, until the 1 GiB pod was OOM-killed with every turn in flight.
"""

from __future__ import annotations

import sys
import time
import uuid

import pytest

sys.path.insert(0, "src")

import services                                              # noqa: E402
from conftest import make_candidates                          # noqa: E402
from routers import foodchat_router as api                    # noqa: E402
from services.orchestrator_service import OrchestratorService  # noqa: E402
from services.session_service import SessionCache, SessionService  # noqa: E402


@pytest.fixture
def unprotected(monkeypatch):
    """No grace window, so size eviction is immediate."""
    monkeypatch.setattr(SessionCache, "PROTECT_SECONDS", 0.0)


class TestTheCache:
    def test_it_keeps_the_most_recently_used(self, unprotected):
        cache = SessionCache(maxsize=3, ttl=0)
        for key in "abcde":
            cache[key] = key
        assert sorted(cache.keys()) == ["c", "d", "e"]

    def test_reading_counts_as_use(self, unprotected):
        cache = SessionCache(maxsize=2, ttl=0)
        cache["a"], cache["b"] = "a", "b"
        cache.get("a")
        cache["c"] = "c"
        assert sorted(cache.keys()) == ["a", "c"]

    def test_idle_entries_expire(self):
        cache = SessionCache(maxsize=10, ttl=0.05)
        cache["a"] = "a"
        time.sleep(0.1)
        assert cache.get("a") is None and "a" not in cache

    def test_a_recently_used_session_is_not_evicted_for_size(self):
        """A turn holds a reference to its Session; evicting it mid-turn would
        hand the next lookup a second copy and split the session in two."""
        cache = SessionCache(maxsize=2, ttl=0)
        for key in "abc":
            cache[key] = key
        assert len(cache) == 3, "soft cap: all three were used moments ago"

    def test_but_there_is_a_hard_ceiling(self):
        cache = SessionCache(maxsize=2, ttl=0)
        for i in range(20):
            cache[str(i)] = i
        assert len(cache) == 8, "4x the soft size"

    def test_a_session_with_a_turn_in_flight_survives_even_the_ceiling(self):
        OrchestratorService._turns_in_flight.clear()
        cache = SessionCache(maxsize=1, ttl=0)
        cache["busy"] = "busy"
        OrchestratorService._turns_in_flight["busy"] = time.monotonic()
        try:
            for i in range(10):
                cache[str(i)] = i
            assert "busy" in cache
        finally:
            OrchestratorService._turns_in_flight.clear()

    def test_settings_come_from_the_environment(self, monkeypatch):
        monkeypatch.setenv("FOODCHAT_SESSION_CACHE_SIZE", "42")
        monkeypatch.setenv("FOODCHAT_SESSION_CACHE_TTL", "60")
        cache = SessionCache()
        assert (cache.maxsize, cache.ttl) == (42, 60.0)

    def test_the_service_uses_it(self):
        assert isinstance(SessionService()._sessions, SessionCache)


class TestEvictionLosesNothing:
    def test_an_evicted_session_reloads_whole(self, sample_profile, unprotected):
        service = SessionService()
        service._sessions = SessionCache(maxsize=1, ttl=0)
        member = f"m-{uuid.uuid4()}"
        first = service.create_session(member, sample_profile)
        service.add_message(first.session_id, "user", "plan my day")
        service.add_meal_plan(first.session_id, make_candidates(), "r", {})
        service.create_session(member, sample_profile)          # evicts the first
        assert first.session_id not in service._sessions.keys()
        again = service.get_session(first.session_id, member_id=member)
        assert [m.content for m in again.conversation] == ["plan my day"]
        assert again.get_current_daily_plan() is not None


class TestANonOwnerDoesNotFillTheCache:
    def test_a_probe_for_someone_elses_session_hydrates_nothing(self, sample_profile):
        writer = SessionService()
        session = writer.create_session(f"m-{uuid.uuid4()}", sample_profile)
        reader = SessionService()
        assert reader.get_session(session.session_id, member_id="intruder") is None
        assert len(reader._sessions) == 0


class TestListingsAreMetadataOnly:
    def test_listing_counts_messages_without_hydrating(self, sample_profile):
        writer = SessionService()
        member = f"m-{uuid.uuid4()}"
        a = writer.create_session(member, sample_profile)
        writer.add_message(a.session_id, "user", "one")
        writer.add_message(a.session_id, "assistant", "two")
        b = writer.create_session(member, sample_profile)

        reader = SessionService()
        rows = reader.list_member_sessions(member)
        assert [(r["session_id"], r["message_count"]) for r in rows] == [
            (a.session_id, 2), (b.session_id, 0),
        ]
        assert len(reader._sessions) == 0, "nothing was hydrated to list them"

    def test_the_route_pages_and_still_lists_everything_by_default(self, sample_profile, monkeypatch):
        member = f"m-{uuid.uuid4()}"
        made = [services.session_service.create_session(member, sample_profile).session_id
                for _ in range(3)]
        everything = api.get_member_sessions(member_id=member)
        assert [s.session_id for s in everything] == made, "erasure lists them all"
        page = api.get_member_sessions(member_id=member, limit=2, offset=1)
        assert [s.session_id for s in page] == made[1:]
        assert all(s.member_id == member and s.state == "ready" for s in page)

    def test_the_dashboard_hydrates_only_the_winner(self, sample_profile):
        writer = SessionService()
        member = f"m-{uuid.uuid4()}"
        for _ in range(3):
            writer.create_session(member, sample_profile)
        older = writer.create_session(member, sample_profile)
        writer.add_meal_plan(older.session_id, make_candidates("old"), "r", {})
        newer = writer.create_session(member, sample_profile)
        writer.add_weekly_meal_plan(newer.session_id, [
            {"day": 1, "meal_idx": 0, "meal_type": "breakfast", "recipe": {}, "reward": 1.0},
        ])

        reader = SessionService()
        best = reader.get_member_current_plans(member)
        assert best.session_id == newer.session_id
        assert reader._sessions.keys() == [newer.session_id]

    def test_a_restored_older_version_still_counts_by_its_own_date(self, sample_profile):
        """The current pointer, not the newest row, decides recency."""
        writer = SessionService()
        member = f"m-{uuid.uuid4()}"
        first = writer.create_session(member, sample_profile)
        writer.add_meal_plan(first.session_id, make_candidates("a"), "r", {})
        second = writer.create_session(member, sample_profile)
        writer.add_meal_plan(second.session_id, make_candidates("b"), "r", {})
        writer.refine_meal_plan(first.session_id, make_candidates("c"), "r", {})
        writer.restore_plan_version(first.session_id, 1)
        assert SessionService().get_member_current_plans(member).session_id == second.session_id
