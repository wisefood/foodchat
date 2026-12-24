"""
A per-member daily cap on model-backed work, owned by FoodChat (FC-4).

The gateway budgets `/chat` and `/sessions` for guests only. `/replan`,
`/compose`, `/plan-parameters`, `/score-plan` and `/tools/*` were unmetered,
registered members had no cap at all, and `/tools/replace_day` skipped the
message cap and stored a new plan version on every call.
"""

from __future__ import annotations

import sys
import time
import uuid

import pytest
from fastapi import HTTPException

sys.path.insert(0, "src")

import services                                              # noqa: E402
from routers import foodchat_router as api                    # noqa: E402
from services import admission                                # noqa: E402
from services.orchestrator_service import ChatTurn, OrchestratorService  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_guard():
    OrchestratorService._turns_in_flight.clear()
    yield
    OrchestratorService._turns_in_flight.clear()


@pytest.fixture
def member():
    return f"m-{uuid.uuid4()}"


@pytest.fixture
def owned(member):
    session = services.session_service.create_session(member, {"diet": []})
    return member, session.session_id


@pytest.fixture
def cap(monkeypatch):
    def install(limit):
        quota = admission.DailyQuota(limit=limit)
        monkeypatch.setattr(admission, "DAILY", quota)
        return quota
    return install


class TestTheQuota:
    def test_counts_up_to_the_cap_then_refuses(self, member):
        quota = admission.DailyQuota(limit=3)
        assert [quota.charge(member) for _ in range(3)] == [1, 2, 3]
        with pytest.raises(admission.TurnRefused) as e:
            quota.charge(member)
        assert e.value.scope == "daily"
        assert 0 < e.value.retry_after <= 86400

    def test_members_are_counted_apart(self, member):
        quota = admission.DailyQuota(limit=1)
        quota.charge(member)
        quota.charge(f"{member}-other")  # must not raise

    def test_it_survives_a_restart(self, member):
        """In the database, so a new process (or another replica) continues
        the count instead of starting every member from zero."""
        admission.DailyQuota(limit=2).charge(member)
        admission.DailyQuota(limit=2).charge(member)
        with pytest.raises(admission.TurnRefused):
            admission.DailyQuota(limit=2).charge(member)

    def test_a_new_day_starts_fresh(self, member, monkeypatch):
        quota = admission.DailyQuota(limit=1)
        monkeypatch.setattr(admission, "_utc_day", lambda now=None: "2026-01-01")
        quota.charge(member)
        monkeypatch.setattr(admission, "_utc_day", lambda now=None: "2026-01-02")
        assert quota.charge(member) == 1

    def test_zero_means_no_cap(self, member):
        quota = admission.DailyQuota(limit=0)
        assert all(quota.charge(member) is None for _ in range(5))

    def test_the_default_comes_from_the_environment(self, monkeypatch):
        monkeypatch.setenv("FOODCHAT_DAILY_TURNS_PER_MEMBER", "12")
        assert admission.DailyQuota().limit == 12
        monkeypatch.delenv("FOODCHAT_DAILY_TURNS_PER_MEMBER")
        assert admission.DailyQuota().limit == admission.DEFAULT_DAILY_TURNS_PER_MEMBER

    def test_a_metering_failure_does_not_refuse_the_member(self, member, monkeypatch):
        import db

        def broken(*_a, **_k):
            raise RuntimeError("database blip")

        monkeypatch.setattr(db, "db_charge_member_turn", broken)
        assert admission.DailyQuota(limit=1).charge(member) is None

    def test_old_days_are_pruned(self, member):
        import db

        session = db.SessionLocal()
        try:
            db.db_charge_member_turn(session, member, "2020-01-01")
            assert db.db_prune_member_usage(session, "2020-01-02") >= 1
            left = session.query(db.MemberDailyUsageRow).filter_by(
                member_id=member, day="2020-01-01").count()
        finally:
            session.close()
        assert left == 0

    def test_seconds_until_midnight(self):
        import datetime as dt

        noon = dt.datetime(2026, 12, 24, 12, 0, tzinfo=dt.timezone.utc)
        assert admission.seconds_until_utc_midnight(noon) == 12 * 3600


class _Orch:
    def __init__(self):
        self.ran = 0

    def _turn(self, *a, **k):
        self.ran += 1
        return ChatTurn(role="assistant", content="ok", intent="chat")

    process = compose_plan = score_plan = apply_plan_parameters = regenerate = _turn


def _routes(member, session_id):
    return {
        "chat": lambda: api.unified_chat(session_id, api.ChatRequest(
            member_id=member, content="hello")),
        "compose": lambda: api.compose_plan(session_id, api.ComposeRequest(
            member_id=member, picks=[api.ComposePick(meal_type="dinner", recipe_id="r1")])),
        "score": lambda: api.score_plan(session_id, api.ScorePlanRequest(
            member_id=member, plan_text="breakfast: oats")),
        "params": lambda: api.apply_plan_parameters(session_id, api.PlanParametersRequest(
            member_id=member, values={"goal": "balanced"})),
        "replan": lambda: api.replan(session_id, api.RegenerateRequest(member_id=member)),
    }


class TestEveryModelBackedRouteIsMetered:
    @pytest.mark.parametrize("route", ["chat", "compose", "score", "params", "replan"])
    def test_past_the_cap_is_a_429_until_midnight(self, route, owned, cap, monkeypatch):
        member, session_id = owned
        orch = _Orch()
        monkeypatch.setattr(services, "orchestrator_service", orch)
        cap(1)
        _routes(member, session_id)[route]()
        with pytest.raises(HTTPException) as e:
            _routes(member, session_id)[route]()
        assert e.value.status_code == 429
        assert int(e.value.headers["Retry-After"]) > 0
        assert orch.ran == 1, "the refused turn did no work"

    def test_the_routes_share_one_budget(self, owned, cap, monkeypatch):
        member, session_id = owned
        monkeypatch.setattr(services, "orchestrator_service", _Orch())
        cap(2)
        _routes(member, session_id)["chat"]()
        _routes(member, session_id)["replan"]()
        with pytest.raises(HTTPException):
            _routes(member, session_id)["compose"]()

    def test_a_busy_session_is_not_charged(self, owned, cap, monkeypatch):
        """The orchestrator answers "still working" for free; so does the cap."""
        member, session_id = owned
        monkeypatch.setattr(services, "orchestrator_service", _Orch())
        quota = cap(5)
        OrchestratorService._turns_in_flight[session_id] = time.monotonic()
        _routes(member, session_id)["chat"]()
        OrchestratorService._turns_in_flight.clear()
        assert quota.charge(member) == 1


class TestTheTools:
    def _fake(self, monkeypatch):
        import tools

        calls = []
        monkeypatch.setattr(tools, "invoke", lambda name, args=None: calls.append(name) or {})
        return calls

    def test_a_heavy_tool_is_metered(self, owned, cap, monkeypatch):
        member, session_id = owned
        self._fake(monkeypatch)
        cap(1)
        args = {"session_id": session_id, "meal_type": "lunch", "directive": "lighter"}
        api.invoke_tool("swap_meal", api.ToolInvokeRequest(member_id=member, arguments=args))
        with pytest.raises(HTTPException) as e:
            api.invoke_tool("swap_meal", api.ToolInvokeRequest(member_id=member, arguments=args))
        assert e.value.status_code == 429

    def test_a_read_only_tool_is_free(self, owned, cap, monkeypatch):
        member, session_id = owned
        self._fake(monkeypatch)
        cap(1)
        for _ in range(3):
            api.invoke_tool("summarize_week", api.ToolInvokeRequest(
                member_id=member, arguments={"session_id": session_id}))

    def test_replace_day_obeys_the_message_cap(self, owned, monkeypatch):
        member, session_id = owned
        calls = self._fake(monkeypatch)
        session = services.session_service.get_session(session_id)
        session.max_messages = 1
        services.session_service.add_message(session_id, "user", "plan my week")
        with pytest.raises(HTTPException) as e:
            api.invoke_tool("replace_day", api.ToolInvokeRequest(
                member_id=member, arguments={"session_id": session_id, "day": 2}))
        assert e.value.status_code == 429 and "message limit" in e.value.detail
        assert calls == []

    def test_replace_day_stops_adding_versions(self, owned, monkeypatch):
        """No unbounded plan history from a loop of replace_day calls."""
        import tools
        from tools import plan_tools

        member, session_id = owned
        services.session_service.add_weekly_meal_plan(session_id, [
            {"day": d, "meal_idx": i, "meal_type": m, "recipe": {"recipe_id": f"r{d}{i}"},
             "reward": 0.0}
            for d in (1, 2) for i, m in enumerate(("breakfast", "lunch", "dinner"))
        ])
        monkeypatch.setattr(plan_tools, "MAX_PLAN_VERSIONS", 1)
        with pytest.raises(tools.ToolError) as e:
            tools.invoke("replace_day", {"session_id": session_id, "day": 2})
        assert "new conversation" in str(e.value)
