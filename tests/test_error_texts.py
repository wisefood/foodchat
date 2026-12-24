"""
What a member is told when something breaks (FC-12).

Every turn endpoint answered a failure with `HTTPException(500, detail=str(e))`
and the gateway forwards `detail` to the browser. So SQLAlchemy, psycopg2,
httpx and Groq error strings — internal hostnames and ports, SQL with bound
parameters, provider details — reached the member's screen. And every
`RuntimeError` from anywhere in the stack was reported as "429 message limit".

Now: the real error goes to the log with the request id, the caller gets a
fixed sentence carrying that id, and only the actual message cap is a 429.
"""

from __future__ import annotations

import sys
import uuid

import pytest
from fastapi import HTTPException

sys.path.insert(0, "src")

import obs_context                                           # noqa: E402
import services                                              # noqa: E402
from routers import foodchat_router as api                    # noqa: E402
from services.orchestrator_service import SessionAccessError  # noqa: E402
from services.session_service import MessageLimitReached       # noqa: E402

LEAKY = (
    "(psycopg2.OperationalError) could not connect to server: "
    "wisefood-db.wf-prod.svc:5432 [SQL: SELECT * FROM sessions WHERE member_id = 'm-1']"
)


@pytest.fixture
def owned():
    member = f"m-{uuid.uuid4()}"
    session = services.session_service.create_session(member, {"diet": []})
    return member, session.session_id


class _Raising:
    def __init__(self, exc):
        self.exc = exc

    def __getattr__(self, _name):
        def call(*_a, **_k):
            raise self.exc
        return call


def _turn_routes(member, session_id):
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


@pytest.fixture
def raising(monkeypatch):
    def install(exc):
        monkeypatch.setattr(services, "orchestrator_service", _Raising(exc))
    return install


class TestInternalsStayInTheLog:
    @pytest.mark.parametrize("route", ["chat", "compose", "score", "params", "replan"])
    def test_a_database_error_is_a_generic_500(self, route, owned, raising, caplog):
        raising(Exception(LEAKY))
        obs_context.set_request_id("req-1234")
        try:
            with pytest.raises(HTTPException) as e:
                _turn_routes(*owned)[route]()
        finally:
            obs_context.set_request_id(None)
        assert e.value.status_code == 500
        assert "wisefood-db" not in e.value.detail and "SQL" not in e.value.detail
        assert "req-1234" in e.value.detail, "the member can quote the reference"
        assert any("wisefood-db" in r.getMessage() or "wisefood-db" in str(r.exc_info)
                   for r in caplog.records), "and the operator still has the real error"

    def test_create_session_does_not_leak_either(self, monkeypatch):
        class _Broken:
            def build_session_profile(self, *_a, **_k):
                raise Exception(LEAKY)

        monkeypatch.setattr(services, "profile_service", _Broken())
        with pytest.raises(HTTPException) as e:
            api.create_session(api.CreateSessionRequest(member_id="m-1"))
        assert e.value.status_code == 500 and "wisefood-db" not in e.value.detail

    def test_a_404_does_not_echo_the_session_id(self, owned, raising):
        member, session_id = owned
        raising(SessionAccessError(f"Session {session_id} not found or access denied"))
        with pytest.raises(HTTPException) as e:
            _turn_routes(member, session_id)["replan"]()
        assert e.value.status_code == 404 and session_id not in e.value.detail


class TestOnlyTheMessageCapIsA429:
    @pytest.mark.parametrize("route", ["chat", "compose", "score", "params", "replan"])
    def test_a_stray_runtime_error_is_a_500(self, route, owned, raising):
        raising(RuntimeError("Event loop is closed"))
        with pytest.raises(HTTPException) as e:
            _turn_routes(*owned)[route]()
        assert e.value.status_code == 500, "a RuntimeError is not a rate limit"

    @pytest.mark.parametrize("route", ["chat", "compose", "score", "params", "replan"])
    def test_the_real_cap_is_a_429(self, route, owned, raising):
        raising(MessageLimitReached(200))
        with pytest.raises(HTTPException) as e:
            _turn_routes(*owned)[route]()
        assert e.value.status_code == 429
        assert "200-message limit" in e.value.detail

    def test_add_message_raises_the_dedicated_type(self, owned):
        _, session_id = owned
        session = services.session_service.get_session(session_id)
        session.max_messages = 1
        services.session_service.add_message(session_id, "user", "one")
        with pytest.raises(MessageLimitReached) as e:
            services.session_service.add_message(session_id, "user", "two")
        assert isinstance(e.value, RuntimeError), "old `except RuntimeError` still catches it"
        assert session_id not in str(e.value)
