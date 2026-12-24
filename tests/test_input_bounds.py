"""
Input sizes are bounded (FC-13) and client recipe ids cannot steer requests
to other RecipeWrangler paths (FC-14).
"""

from __future__ import annotations

import sys
import uuid

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

sys.path.insert(0, "src")

import services                                              # noqa: E402
import tools                                                 # noqa: E402
from models.planning_state import (                          # noqa: E402
    MAX_PANTRY_ITEMS, PlanningState, PlanningStateDelta,
)
from routers import foodchat_router as api                    # noqa: E402
from services import candidates_client as cc                  # noqa: E402
from services.orchestrator_service import OrchestratorService  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_guard():
    OrchestratorService._turns_in_flight.clear()
    yield


@pytest.fixture
def owned():
    member = f"m-{uuid.uuid4()}"
    session = services.session_service.create_session(member, {"diet": []})
    return member, session.session_id


class TestToolArguments:
    @pytest.mark.parametrize("tool,key,extra", [
        ("swap_meal", "directive", {"meal_type": "lunch"}),
        ("replace_day", "note", {"day": 2}),
        ("save_plan", "title", {}),
    ])
    def test_a_long_string_is_refused_before_the_tool_runs(self, tool, key, extra):
        args = {"session_id": "s", key: "x" * 5000, **extra}
        with pytest.raises(tools.ToolError) as e:
            tools.invoke(tool, args)
        assert key in str(e.value) and "characters" in str(e.value)

    def test_an_ordinary_directive_still_passes_validation(self):
        spec = tools.get("swap_meal")
        args = tools._validate(spec, {
            "session_id": "s", "meal_type": "lunch",
            "directive": "something with the leftover rice and no dairy",
        })
        assert args["directive"].startswith("something")

    def test_every_string_parameter_is_bounded(self):
        for tool in tools.all_tools():
            for name, spec in (tool.parameters.get("properties") or {}).items():
                if spec.get("type") == "string" and not spec.get("enum"):
                    limit = spec.get("maxLength") or tools.DEFAULT_MAX_STRING_CHARS
                    assert limit <= tools.DEFAULT_MAX_STRING_CHARS, (tool.name, name)

    def test_the_request_bounds_the_argument_count(self):
        with pytest.raises(ValidationError):
            api.ToolInvokeRequest(member_id="m", arguments={f"k{i}": i for i in range(50)})


class TestThePantry:
    def test_a_request_is_bounded(self):
        with pytest.raises(ValidationError):
            api.PantryRequest(member_id="m", items=["rice"] * (MAX_PANTRY_ITEMS + 1))
        with pytest.raises(ValidationError):
            api.PantryRequest(member_id="m", items=["x" * 500])

    def test_adding_cannot_grow_it_past_the_cap(self, owned):
        member, session_id = owned
        api.set_pantry(session_id, api.PantryRequest(
            member_id=member, items=[f"item {i}" for i in range(MAX_PANTRY_ITEMS)]))
        with pytest.raises(HTTPException) as e:
            api.add_pantry_items(session_id, api.PantryRequest(member_id=member, items=["one more"]))
        assert e.value.status_code == 400
        assert len(services.session_service.get_planning_state(session_id).pantry) == MAX_PANTRY_ITEMS

    def test_items_heard_in_chat_are_capped_too(self):
        state = PlanningState().merge(PlanningStateDelta(
            pantry_add=tuple(f"thing {i}" for i in range(80)) + ("y" * 300,)))
        assert len(state.pantry) == MAX_PANTRY_ITEMS
        assert all(len(item) <= 80 for item in state.pantry)


class TestMemoryAndDiners:
    def test_a_memory_suggestion_is_bounded(self):
        with pytest.raises(ValidationError):
            api.MemorySuggestionModel(id="1", kind="like", value="v" * 500, statement="s")
        with pytest.raises(ValidationError):
            api.MemorySuggestionModel(id="1", kind="like", value="tofu", statement="s" * 5000)
        api.MemorySuggestionModel(  # what FoodChat itself produces still fits
            id=str(uuid.uuid4()), kind="allergy_hint", value="tree nuts",
            statement="It seems “tree nuts” matters to you — want me to remember this?",
            evidence="e" * 240,
        )

    def test_the_diner_list_is_bounded(self):
        with pytest.raises(ValidationError):
            api.SetDinersRequest(member_id="m", cooking_for=[f"d{i}" for i in range(50)])
        with pytest.raises(ValidationError):
            api.CreateSessionRequest(member_id="m", cooking_for=[""])

    def test_a_compose_pick_is_bounded(self):
        with pytest.raises(ValidationError):
            api.ComposePick(meal_type="dinner", recipe_id="r" * 1000)


class TestRecipeIds:
    @pytest.mark.parametrize("bad", [
        "../../v2/tools", "abc?x=1#y", "a/b", "a%2Fb", "..", "a..b", "",
        " leading", "Leftover Turkey Casserole", "x" * 300, None, 42, "a\\b",
    ])
    def test_unsafe_ids_are_refused_without_a_request(self, bad, monkeypatch):
        calls = []

        class _Client:
            def __init__(self, *a, **k):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def get(self, url, **kw):
                calls.append(url)
                raise AssertionError("no request may be made")

        monkeypatch.setattr(cc.httpx, "Client", _Client)
        assert cc.RecipeCandidatesClient("http://rw.test").fetch_recipe(bad) is None
        assert calls == []

    @pytest.mark.parametrize("good", [
        "3f2b9c1e-7a4d-4e8f-9b1c-0a2d3e4f5a6b", "urn:recipe:abc123", "r1", "a.b-c_d",
    ])
    def test_real_ids_reach_one_path_segment(self, good, monkeypatch):
        seen = []

        class _Response:
            def raise_for_status(self):
                pass

            def json(self):
                return {"recipe_id": good, "title": "Ragu", "ingredients": [], "instructions": []}

        class _Client:
            def __init__(self, *a, **k):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def get(self, url, **kw):
                seen.append(url)
                return _Response()

        monkeypatch.setattr(cc.httpx, "Client", _Client)
        resolved = cc.RecipeCandidatesClient("http://rw.test").fetch_recipe(good)
        assert resolved is not None and resolved.recipe.title == "Ragu"
        prefix = "http://rw.test/api/v1/recipes/"
        assert seen[0].startswith(prefix) and "/" not in seen[0][len(prefix):]
