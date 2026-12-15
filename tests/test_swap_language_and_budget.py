"""
The meal card's Swap button: what the conversation shows, and how long it may take.

Two things went wrong on the live demo.

* The button's English sentence ("swap dinner for lighter") was stored as the
  member's own line, so a Hungarian conversation showed an English request
  nobody typed. The edit still reads that sentence; the conversation now shows
  the request in the reader's language.
* A swap had no time limit of its own. It asked a model to parse a sentence
  built from arguments it already had, then made two calls to RecipeWrangler
  of up to 60 seconds each, behind a gateway that gives up at 90. The model
  call is gone and the remote calls share one budget; when it runs out the
  meal is kept and the reply says so.

LLM-free. RecipeWrangler is a stand-in that replaces the edit service's module
global, never the shared CANDIDATES instance.
"""

from __future__ import annotations

import importlib
import uuid

import httpx
import pytest

import reply_language
import tools
from conftest import make_candidates
from models.recipe import CandidateRecipe, RecipeEnrichment

edit_module = importlib.import_module("services.edit_service")


def _rich(recipe_id, title, kcal):
    return RecipeEnrichment(
        recipe_id=recipe_id, title=title, kcal=kcal, protein_g=None,
        duration=None, tags=[], dish_types=[], allergens=[],
    )


LIGHT = CandidateRecipe("new-1", "Grilled fish", "fish, lemon", "Grill it.")
ENRICHMENT = {
    "cur-d": _rich("cur-d", "Veggie stew", 700),
    "new-1": _rich("new-1", "Grilled fish", 420),
}


class _Client:
    """RecipeWrangler for one dinner swap; records the timeouts it was given."""

    def __init__(self, *, slow: bool = False):
        self.slow = slow
        self.timeouts: list = []
        self.calls = 0

    def split_cuisines(self, likes):
        return [], list(likes or [])

    def slot_candidates(self, profile, meal_type, exclude_ids, limit=8, timeout=None):
        self.calls += 1
        self.timeouts.append(timeout)
        if self.slow:
            raise httpx.ReadTimeout("RecipeWrangler did not answer in time")
        return [LIGHT] if meal_type == "dinner" else []

    def fetch_details(self, recipe_ids, timeout=None):
        self.calls += 1
        self.timeouts.append(timeout)
        return {rid: ENRICHMENT[rid] for rid in recipe_ids if rid in ENRICHMENT}


class _NoModel:
    """The swap is structured already; reading it back costs a model call."""

    def __init__(self, *_a, **_k):
        pass

    def extract(self, message, plan_type):
        raise AssertionError(f"swap_meal asked a model to parse {message!r}")


@pytest.fixture
def swap_env(monkeypatch):
    import services

    client = _Client()
    monkeypatch.setattr(edit_module, "CANDIDATES", client)
    monkeypatch.setattr(edit_module, "EditCommandExtractor", _NoModel)
    svc = services.session_service
    session = svc.create_session(f"member-{uuid.uuid4()}", {"diet": [], "allergies": []})
    svc.add_meal_plan(session.session_id, make_candidates("cur"), "r", {"llm_score": 4})
    return svc, session.session_id, client


def _swap(session_id, lang="en", **args):
    token = reply_language.use(lang)
    try:
        return tools.invoke("swap_meal", {
            "session_id": session_id, "meal_type": "dinner",
            "directive": "lighter", **args,
        })
    finally:
        reply_language.reset(token)


def _conversation(svc, session_id):
    return [(m.role, m.content) for m in svc.get_session(session_id).conversation]


class TestTheConversationSpeaksTheReadersLanguage:
    def test_a_hungarian_swap_shows_a_hungarian_request(self, swap_env):
        svc, session_id, _ = swap_env

        result = _swap(session_id, "hu")

        assert result["changed"] is True
        user_lines = [c for r, c in _conversation(svc, session_id) if r == "user"]
        assert user_lines[-1] == "Csere: vacsora — könnyebb"
        assert "swap" not in user_lines[-1].lower()
        # The reply was already Hungarian; it still is.
        assert _conversation(svc, session_id)[-1][1].startswith("Kész")

    def test_slovenian_names_every_card_option(self, swap_env):
        svc, session_id, _ = swap_env
        # Every directive the meal card sends has a Slovenian word, so the line
        # never falls back to an English word inside a Slovenian sentence.
        from tools.plan_tools import _swap_request_line

        token = reply_language.use("sl")
        try:
            lines = {
                d: _swap_request_line("lunch", d, None, weekdays=False)
                for d in ("lighter", "quicker", "vegetarian", "more protein",
                          "something different")
            }
        finally:
            reply_language.reset(token)
        assert lines == {
            "lighter": "Zamenjaj: kosilo — lažje",
            "quicker": "Zamenjaj: kosilo — hitreje",
            "vegetarian": "Zamenjaj: kosilo — vegetarijansko",
            "more protein": "Zamenjaj: kosilo — več beljakovin",
            "something different": "Zamenjaj: kosilo — nekaj drugega",
        }

    def test_the_line_names_the_day_the_way_the_plan_does(self):
        from tools.plan_tools import _swap_request_line

        token = reply_language.use("hu")
        try:
            weekly = _swap_request_line("dinner", "lighter", 2, weekdays=True)
            daily = _swap_request_line("dinner", "lighter", 2, weekdays=False)
        finally:
            reply_language.reset(token)
        assert weekly == "Csere: vacsora (kedd) — könnyebb"
        assert daily == "Csere: vacsora (2. nap) — könnyebb"

    def test_english_keeps_the_sentence_it_always_had(self, swap_env):
        svc, session_id, _ = swap_env

        _swap(session_id, "en")

        user_lines = [c for r, c in _conversation(svc, session_id) if r == "user"]
        assert user_lines[-1] == "swap dinner for lighter"


class TestASwapIsBoundedInTime:
    def test_no_model_reads_back_what_the_tool_already_knows(self, swap_env):
        _svc, session_id, _ = swap_env
        # `_NoModel.extract` raises; reaching it fails the test.
        assert _swap(session_id)["changed"] is True

    def test_every_remote_call_gets_what_is_left_of_the_budget(self, swap_env):
        _svc, session_id, client = swap_env

        _swap(session_id)

        assert client.calls == 2
        assert all(t is not None for t in client.timeouts)
        assert all(0 < t <= edit_module.SWAP_BUDGET_SECONDS for t in client.timeouts)
        # The budget is shared, not handed out afresh per call.
        assert client.timeouts[1] <= client.timeouts[0]
        # And it fits inside the gateway's 90 seconds for a tool call.
        assert edit_module.SWAP_BUDGET_SECONDS < 90

    def test_a_slow_recipe_service_keeps_the_meal_and_says_so(self, swap_env):
        svc, session_id, client = swap_env
        client.slow = True
        before = svc.get_session(session_id).get_current_daily_plan()

        result = _swap(session_id)

        assert result["changed"] is False
        assert "in time" in result["text"]
        assert "kept the meal" in result["text"]
        # Not the "nothing passes the bar" sentence: no requirement needs relaxing.
        assert "relax" not in result["text"]
        after = svc.get_session(session_id).get_current_daily_plan()
        assert after.version == before.version
        assert after.dinner.title == "Veggie stew"

    def test_out_of_time_reads_in_the_readers_language(self, swap_env):
        _svc, session_id, client = swap_env
        client.slow = True

        result = _swap(session_id, "sl")

        assert result["changed"] is False
        assert result["text"].startswith("Pravočasno nisem našel zamenjave za: večerja")

    def test_a_spent_budget_starts_no_call_at_all(self, swap_env):
        svc, session_id, client = swap_env
        service = edit_module.EditService(svc)

        outcome = service.process(
            session_id, "swap dinner for lighter",
            command={"meal_type": "dinner", "day": None, "directive": "lighter"},
            time_budget=0.5,
        )

        assert client.calls == 0
        assert not outcome.changed_slots
        assert outcome.facts.get("failure") == "out_of_time"

    def test_a_chat_edit_is_left_as_it_was(self, swap_env):
        """No budget, no `timeout` argument: a chat turn's edit, and every
        client stand-in that takes no timeout, call exactly as before."""
        svc, session_id, client = swap_env
        service = edit_module.EditService(svc)

        outcome = service.process(
            session_id, "swap dinner for lighter",
            command={"meal_type": "dinner", "day": None, "directive": "lighter"},
        )

        assert outcome.changed_slots
        assert client.timeouts == [None, None]
