"""
One member cannot make kubelet restart FoodChat (FC-5), and nothing changes a
session while a turn is planning from it (FC-16).

Every handler was a sync `def` sharing anyio's 40-thread pool — the liveness
probe included — and turns hold a thread for up to 70–90 seconds. `/tools/*`
had no per-session guard, so ~40 parallel tool calls from one guest starved
the probe and the pod was restarted, losing every turn in flight. Pantry,
facet, diner and memory writes ran outside the guard, so a diner change could
land under a turn that was planning for the old diners.
"""

from __future__ import annotations

import asyncio
import inspect
import sys
import threading
import time
import uuid

import pytest
from fastapi import HTTPException

sys.path.insert(0, "src")

import services                                              # noqa: E402
from routers import foodchat_router as api                    # noqa: E402
from services import admission                                # noqa: E402
from services.orchestrator_service import OrchestratorService  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_guard():
    OrchestratorService._turns_in_flight.clear()
    yield
    OrchestratorService._turns_in_flight.clear()


@pytest.fixture
def owned():
    member = f"m-{uuid.uuid4()}"
    session = services.session_service.create_session(member, {"diet": []})
    return member, session.session_id


@pytest.fixture
def limiter(monkeypatch):
    def install(**kw):
        lim = admission.TurnLimiter(**kw)
        monkeypatch.setattr(admission, "TURNS", lim)
        return lim
    return install


# ── the limiter itself ────────────────────────────────────────────────────

class TestTheLimiter:
    def test_the_global_bound(self):
        lim = admission.TurnLimiter(max_global=2, max_per_member=0)
        a, b = lim.acquire("m1"), lim.acquire("m2")
        with pytest.raises(admission.TurnRefused) as e:
            lim.acquire("m3")
        assert e.value.scope == "global" and e.value.retry_after > 0
        a()
        lim.acquire("m3")
        b()

    def test_the_per_member_bound(self):
        lim = admission.TurnLimiter(max_global=0, max_per_member=1)
        release = lim.acquire("m1")
        with pytest.raises(admission.TurnRefused) as e:
            lim.acquire("m1")
        assert e.value.scope == "member"
        lim.acquire("m2")  # someone else is unaffected
        release()
        lim.acquire("m1")

    def test_releasing_twice_does_not_free_someone_elses_slot(self):
        lim = admission.TurnLimiter(max_global=1, max_per_member=0)
        release = lim.acquire("m1")
        release()
        release()
        lim.acquire("m2")
        with pytest.raises(admission.TurnRefused):
            lim.acquire("m3")

    def test_racing_threads_never_exceed_the_bound(self):
        lim = admission.TurnLimiter(max_global=5, max_per_member=0)
        got, refused, peak = [], [], []
        start = threading.Barrier(40)
        lock = threading.Lock()

        def worker(i):
            start.wait()
            try:
                release = lim.acquire(f"m{i}")
            except admission.TurnRefused:
                refused.append(i)
                return
            with lock:
                got.append(i)
                peak.append(lim.in_flight()["turns"])
            time.sleep(0.05)
            release()

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(40)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert max(peak) <= 5 and len(got) + len(refused) == 40 and refused
        assert lim.in_flight()["turns"] == 0

    def test_bounds_come_from_the_environment(self, monkeypatch):
        monkeypatch.setenv("FOODCHAT_MAX_CONCURRENT_TURNS", "7")
        monkeypatch.setenv("FOODCHAT_MAX_TURNS_PER_MEMBER", "nonsense")
        lim = admission.TurnLimiter()
        assert lim.max_global == 7
        assert lim.max_per_member == admission.DEFAULT_MAX_TURNS_PER_MEMBER


# ── turn endpoints ────────────────────────────────────────────────────────

class _Orch:
    """Answers like a turn, records that it ran."""

    def __init__(self):
        self.ran = 0

    def process(self, *a, **k):
        self.ran += 1
        from services.orchestrator_service import ChatTurn
        return ChatTurn(role="assistant", content="ok", intent="chat")


class TestTurnsAreAdmitted:
    def test_a_full_house_is_a_429_with_retry_after(self, owned, limiter, monkeypatch):
        member, session_id = owned
        orch = _Orch()
        monkeypatch.setattr(services, "orchestrator_service", orch)
        lim = limiter(max_global=1, max_per_member=0)
        held = lim.acquire("someone-else")
        try:
            with pytest.raises(HTTPException) as e:
                api.unified_chat(session_id, api.ChatRequest(member_id=member, content="hi"))
        finally:
            held()
        assert e.value.status_code == 429
        assert int(e.value.headers["Retry-After"]) > 0
        assert orch.ran == 0, "refused before any work"

    def test_one_member_cannot_take_every_slot(self, owned, limiter, monkeypatch):
        member, session_id = owned
        monkeypatch.setattr(services, "orchestrator_service", _Orch())
        lim = limiter(max_global=10, max_per_member=1)
        held = lim.acquire(member)
        try:
            with pytest.raises(HTTPException) as e:
                api.unified_chat(session_id, api.ChatRequest(member_id=member, content="hi"))
        finally:
            held()
        assert e.value.status_code == 429

    def test_the_slot_is_released_after_the_turn(self, owned, limiter, monkeypatch):
        member, session_id = owned
        monkeypatch.setattr(services, "orchestrator_service", _Orch())
        lim = limiter(max_global=1, max_per_member=1)
        api.unified_chat(session_id, api.ChatRequest(member_id=member, content="hi"))
        api.unified_chat(session_id, api.ChatRequest(member_id=member, content="again"))
        assert lim.in_flight()["turns"] == 0

    def test_and_after_a_failed_turn(self, owned, limiter, monkeypatch):
        member, session_id = owned

        class _Boom:
            def process(self, *a, **k):
                raise ValueError("planner blew up")

        monkeypatch.setattr(services, "orchestrator_service", _Boom())
        lim = limiter(max_global=1, max_per_member=1)
        with pytest.raises(HTTPException):
            api.unified_chat(session_id, api.ChatRequest(member_id=member, content="hi"))
        assert lim.in_flight()["turns"] == 0

    def test_a_non_owner_gets_a_404_not_a_busy(self, owned, monkeypatch):
        """Ownership first: "busy" or a rate limit would confirm the session."""
        _, session_id = owned
        monkeypatch.setattr(services, "orchestrator_service", _Orch())
        OrchestratorService._turns_in_flight[session_id] = time.monotonic()
        with pytest.raises(HTTPException) as e:
            api.unified_chat(session_id, api.ChatRequest(member_id="intruder", content="hi"))
        assert e.value.status_code == 404


# ── the probes ────────────────────────────────────────────────────────────

class TestTheProbesDoNotNeedAThread:
    def test_both_probes_are_coroutines(self):
        assert inspect.iscoroutinefunction(api.health_check)
        assert inspect.iscoroutinefunction(api.readiness_check)

    def test_health_answers_while_every_worker_thread_is_busy(self):
        """The actual failure: a starved pool made liveness time out."""
        import anyio
        import httpx
        from fastapi import FastAPI

        release = threading.Event()
        app = FastAPI()
        app.include_router(api.router)

        @app.get("/block")
        def block():  # a sync handler, like every turn
            release.wait(10)
            return {}

        async def scenario():
            anyio.to_thread.current_default_thread_limiter().total_tokens = 2
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
                async with anyio.create_task_group() as tg:
                    tg.start_soon(client.get, "/block")
                    tg.start_soon(client.get, "/block")
                    await anyio.sleep(0.3)
                    try:
                        with anyio.fail_after(2):
                            response = await client.get("/foodchat/health")
                    finally:
                        release.set()
            return response

        assert asyncio.run(scenario()).status_code == 200

    def test_a_hung_database_answers_not_ready_within_the_deadline(self, monkeypatch):
        from fastapi import Response

        monkeypatch.setattr(api, "READY_DB_TIMEOUT_SECONDS", 0.2)
        monkeypatch.setattr(api, "_database_ok", lambda: time.sleep(3))
        response = Response()
        started = time.monotonic()
        body = asyncio.run(api.readiness_check(response))
        assert time.monotonic() - started < 2
        assert body["checks"]["database"] == "unavailable"
        assert response.status_code == 503


# ── the tool surface ──────────────────────────────────────────────────────

class TestToolsAreGuarded:
    def _calls(self, monkeypatch):
        import tools

        calls = []

        def fake_invoke(name, arguments=None):
            calls.append(name)
            return {"ok": True}

        monkeypatch.setattr(tools, "invoke", fake_invoke)
        return calls

    def test_a_mutating_tool_waits_for_the_running_turn(self, owned, monkeypatch):
        member, session_id = owned
        calls = self._calls(monkeypatch)
        OrchestratorService._turns_in_flight[session_id] = time.monotonic()
        with pytest.raises(HTTPException) as e:
            api.invoke_tool("replace_day", api.ToolInvokeRequest(
                member_id=member, arguments={"session_id": session_id, "day": 2}))
        assert e.value.status_code == 429 and "Retry-After" in e.value.headers
        assert calls == []

    def test_parallel_mutating_tools_on_one_session_run_one_at_a_time(self, owned, monkeypatch):
        """The audit's starvation recipe: many replace_day calls at once."""
        import tools

        member, session_id = owned
        running, peak, outcomes = [0], [0], []
        lock = threading.Lock()
        start = threading.Barrier(8)

        def slow_invoke(name, arguments=None):
            with lock:
                running[0] += 1
                peak[0] = max(peak[0], running[0])
            time.sleep(0.2)
            with lock:
                running[0] -= 1
            return {}

        monkeypatch.setattr(tools, "invoke", slow_invoke)

        def call():
            start.wait()
            try:
                api.invoke_tool("swap_meal", api.ToolInvokeRequest(
                    member_id=member, arguments={
                        "session_id": session_id, "meal_type": "lunch", "directive": "lighter"}))
                outcomes.append(200)
            except HTTPException as exc:
                outcomes.append(exc.status_code)

        threads = [threading.Thread(target=call) for _ in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert peak[0] == 1, "only one heavy tool per session at a time"
        assert outcomes.count(200) >= 1 and set(outcomes) <= {200, 429}

    def test_a_heavy_tool_needs_an_admission_slot(self, owned, limiter, monkeypatch):
        member, session_id = owned
        calls = self._calls(monkeypatch)
        lim = limiter(max_global=1, max_per_member=0)
        held = lim.acquire("someone-else")
        try:
            with pytest.raises(HTTPException) as e:
                api.invoke_tool("swap_meal", api.ToolInvokeRequest(
                    member_id=member, arguments={
                        "session_id": session_id, "meal_type": "lunch", "directive": "lighter"}))
        finally:
            held()
        assert e.value.status_code == 429 and calls == []

    def test_a_read_only_tool_still_answers_during_a_turn(self, owned, monkeypatch):
        member, session_id = owned
        calls = self._calls(monkeypatch)
        OrchestratorService._turns_in_flight[session_id] = time.monotonic()
        out = api.invoke_tool("summarize_week", api.ToolInvokeRequest(
            member_id=member, arguments={"session_id": session_id}))
        assert out["tool"] == "summarize_week" and calls == ["summarize_week"]

    def test_the_guard_is_released_after_the_tool(self, owned, monkeypatch):
        member, session_id = owned
        self._calls(monkeypatch)
        api.invoke_tool("replace_day", api.ToolInvokeRequest(
            member_id=member, arguments={"session_id": session_id, "day": 2}))
        assert not OrchestratorService.session_busy(session_id)


# ── state changes (FC-16) ─────────────────────────────────────────────────

class TestStateChangesWaitForTheTurn:
    def _writes(self, member, session_id):
        return {
            "set_pantry": lambda: api.set_pantry(session_id, api.PantryRequest(
                member_id=member, items=["rice"])),
            "add_pantry_items": lambda: api.add_pantry_items(session_id, api.PantryRequest(
                member_id=member, items=["rice"])),
            "remove_pantry_item": lambda: api.remove_pantry_item(
                session_id, "rice", member_id=member),
            "remove_facet": lambda: api.remove_facet(session_id, "light", member_id=member),
            "set_diners": lambda: api.set_diners(session_id, api.SetDinersRequest(
                member_id=member, cooking_for=[])),
            "decide_memory": lambda: api.decide_memory(session_id, api.MemoryDecisionRequest(
                member_id=member, decision="decline",
                suggestion=api.MemorySuggestionModel(
                    id="s1", kind="like", value="tofu", statement="likes tofu"))),
        }

    @pytest.mark.parametrize("name", [
        "set_pantry", "add_pantry_items", "remove_pantry_item", "remove_facet",
        "set_diners", "decide_memory",
    ])
    def test_refused_while_a_turn_runs(self, name, owned, monkeypatch):
        member, session_id = owned
        before = services.session_service.get_planning_state(session_id).pantry
        profile_before = dict(services.session_service.get_session(session_id).user_profile)

        class _NoNetwork:
            def __getattr__(self, attr):
                raise AssertionError(f"{name} reached the profile service while busy")

        monkeypatch.setattr(services, "profile_service", _NoNetwork())
        monkeypatch.setattr(services, "memory_service", _NoNetwork())
        OrchestratorService._turns_in_flight[session_id] = time.monotonic()
        with pytest.raises(HTTPException) as e:
            self._writes(member, session_id)[name]()
        assert e.value.status_code == 429
        assert services.session_service.get_planning_state(session_id).pantry == before
        assert services.session_service.get_session(session_id).user_profile == profile_before

    def test_a_write_goes_through_when_nothing_runs(self, owned):
        member, session_id = owned
        out = api.add_pantry_items(session_id, api.PantryRequest(member_id=member, items=["rice"]))
        assert "rice" in out.pantry
        assert not OrchestratorService.session_busy(session_id), "and lets go afterwards"

    def test_reads_are_never_refused(self, owned):
        member, session_id = owned
        OrchestratorService._turns_in_flight[session_id] = time.monotonic()
        api.get_planning_state(session_id, member_id=member)  # must not raise


class TestTheGuardItself:
    def test_a_taken_over_stale_claim_is_not_released_by_its_old_owner(self):
        """A turn that outlived the TTL must not, on finishing, free the
        session out from under the turn that took it over."""
        from services.orchestrator_service import _TURN_GUARD_TTL

        claimed, old_stamp = OrchestratorService._claim_session("s1")
        assert claimed
        OrchestratorService._turns_in_flight["s1"] = time.monotonic() - (_TURN_GUARD_TTL + 1)
        stale_stamp = OrchestratorService._turns_in_flight["s1"]
        with OrchestratorService.hold_session("s1") as held:
            assert held, "the stale claim is taken over"
            OrchestratorService._release_session("s1", stale_stamp)
            assert OrchestratorService.session_busy("s1"), "the old owner freed the new claim"
        assert not OrchestratorService.session_busy("s1")
