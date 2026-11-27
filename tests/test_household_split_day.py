"""A daily plan where part of the table has its own dish.

The daily counterpart of `test_household_split_meals.py`
(`HOUSEHOLD_SPLIT_SLOTS_PLAN.md`, trigger A). When the table's combined
restrictions leave a slot with no recipe at all, `PlanningPipeline.generate`
used to return `[]` and the member read "I couldn't find enough recipes…".
For a household that can be divided by diet or dislikes, that slot now gets
one dish per group.

Guarded here, as for the week:

* **the split** — who eats what, each dish safe for its eaters and for the
  kitchen, the session member's plate first, no recipe twice;
* **every reader that sums a day** counts what the session member eats
  (verifier, reply facts, plan tools, guideline coverage), and the quality
  judges see both dishes;
* **the explanation** — chips, ledger row, reply facts;
* **nothing else changed** — a day the table can share never reaches the
  split; a solo member, a table that cannot be divided, a table nothing can
  feed and a RecipeWrangler outage all get the answer they got before.

The real pipeline and chat service run against a fake RecipeWrangler that
honours diet, dislikes and allergens. No LLM: the grader, strategist and
reply writer are fakes.
"""

from __future__ import annotations

import importlib
import sys
import uuid
from types import SimpleNamespace

import pytest

sys.path.insert(0, "src")

from models.household import HouseholdContext  # noqa: E402
from models.recipe import CandidateRecipe, RecipeEnrichment  # noqa: E402
from models.session import DayPlan, Meal, MealCourse, MealPlan  # noqa: E402
from services import planning_pipeline  # noqa: E402
from services.candidates_client import (  # noqa: E402
    allergen_conflict, effective_diet, screening_allergens,
)
from services.planning_pipeline import (  # noqa: E402
    NoSharedDish, PlanningPipeline, _assemble_split_day,
)
from services.profile_service import ProfileService  # noqa: E402

LIZA, JOHN, MIRANDA, AUDIT = "m-liza", "m-john", "m-miranda", "m-audit"
EVERYONE_ELSE = [JOHN, MIRANDA, AUDIT]

# (id, title, ingredients, tags, kcal). Every vegetarian dinner has lentils,
# chickpeas or tofu; Liza dislikes all three; audit-base is vegetarian.
CORPUS = {
    "breakfast": [(f"b{i}", f"Porridge {i}", "oats, banana, water",
                   ["vegan", "vegetarian"], 350) for i in range(4)],
    "lunch": [(f"l{i}", f"Rice bowl {i}", "rice, peppers, spinach",
               ["vegan", "vegetarian"], 550) for i in range(4)],
    "dinner": (
        [("m0", "Lamb roast", "lamb, rosemary, potato", [], 700),
         ("m1", "Chicken stew", "chicken, carrot, potato", [], 650)]
        + [(f"v{i}", f"Lentil dal {i}", "red lentils, onion, tomato", ["vegetarian"], 450)
           for i in range(3)]
        + [("x0", "Buttered greens", "spinach, butter, garlic", ["vegetarian"], 300)]
    ),
}
BY_ID = {row[0]: row for rows in CORPUS.values() for row in rows}


def _candidate(row):
    return CandidateRecipe(
        recipe_id=row[0], title=row[1], ingredients=row[2], directions="cook",
        nutrition={"kcal": float(row[4]), "protein_g": 20.0, "carbs_g": 40.0, "fat_g": 10.0},
    )


def _admits(row, *, diet, dislikes, allergens, excluded):
    rid, _t, ingredients, tags, _k = row
    if rid in excluded:
        return False
    if {"vegetarian", "vegan"} & set(diet) and not ({"vegetarian", "vegan"} & set(tags)):
        return False
    if "vegan" in diet and "vegan" not in tags:
        return False
    if any(str(d).lower() in ingredients for d in dislikes):
        return False
    return not (allergens and allergen_conflict(ingredients, list(allergens)))


@pytest.fixture
def offline(monkeypatch):
    """The daily candidate fetch, faked. Reads the profile exactly as the
    real one does (`effective_diet`, `screening_allergens`, dislikes)."""
    calls = []

    def fake_pool(*, profile, cuisines, liked_ingredients, max_minutes, offset=0,
                  exclude_recipe_ids, favorite_recipe_ids=None, limit_per_slot,
                  slots=("breakfast", "lunch", "dinner")):
        diet = effective_diet(profile)
        allergens = screening_allergens(profile)
        dislikes = list(profile.get("food_dislikes") or [])
        calls.append({"slots": tuple(slots), "diet": list(diet), "dislikes": dislikes,
                      "allergens": [str(a) for a in allergens], "offset": offset})
        if profile.get("_outage"):
            return {}
        excluded = set(exclude_recipe_ids or [])
        return {
            slot: [_candidate(r) for r in CORPUS[slot]
                   if _admits(r, diet=diet, dislikes=dislikes,
                              allergens=allergens, excluded=excluded)][:limit_per_slot]
            for slot in slots
        }

    monkeypatch.setattr(planning_pipeline, "_fetch_candidate_pool", fake_pool)
    monkeypatch.setattr(planning_pipeline.CANDIDATES, "split_cuisines",
                        lambda likes: ([], list(likes or [])))
    return calls


class _Grader:
    """Returns nothing, so a shareable day takes the existing unranked
    fallback; counts calls, so the split path can be shown never to grade."""

    def __init__(self):
        self.calls = 0

    def grade_daily_plans(self, *args, **kwargs):
        self.calls += 1
        return []


def _pipeline():
    pipeline = PlanningPipeline.__new__(PlanningPipeline)
    pipeline.grader = _Grader()
    return pipeline


def _household(*diners, **extra):
    names = [n for n, _i, _p in diners]
    ids = [i for _n, i, _p in diners]
    profiles = [{"member_id": i, "preferences": [], **p} for _n, i, p in diners]
    merged = ProfileService.merge_profiles(profiles[0], profiles[1:], names, member_ids=ids)
    merged.setdefault("plan_parameters", {})
    merged.update(extra)
    return merged


LIZA_P = ("Liza", LIZA, {"food_likes": ["lamb"],
                         "food_dislikes": ["lentils", "chickpeas", "tofu"]})
JOHN_P = ("John", JOHN, {})
MIRANDA_P = ("Miranda", MIRANDA, {"allergies": ["milk"]})
AUDIT_P = ("audit-base", AUDIT, {"diet": ["vegetarian"]})


def _study_table(**extra):
    return _household(LIZA_P, JOHN_P, MIRANDA_P, AUDIT_P, **extra)


def _split(profile):
    pipeline = _pipeline()
    shortfall = pipeline.generate("plan our day", dict(profile))
    return pipeline, shortfall, pipeline.split_day(dict(profile), shortfall)


def _meals(plan):
    return {meal.meal_type: meal for meal in plan.days[0].meals}


# ═════════════════════════════════════════════════════════════════════════
# What `generate` hands back when a slot is empty
# ═════════════════════════════════════════════════════════════════════════

class TestTheEmptyResultRemembersWhy:

    def test_it_is_still_an_empty_list(self, offline):
        result = _pipeline().generate("plan our day", _study_table())

        assert isinstance(result, NoSharedDish)
        assert result == [] and not result and len(result) == 0

    def test_it_names_the_empty_slot_and_keeps_the_rest_of_the_pool(self, offline):
        result = _pipeline().generate("plan our day", _study_table())

        assert result.empty_slots == ("dinner",)
        assert [c.recipe_id for c in result.candidates["breakfast"]][:1] == ["b0"]
        assert result.candidates["dinner"] == []

    def test_an_outage_is_not_a_missing_dish(self, offline):
        result = _pipeline().generate("plan our day", _study_table(_outage=True))

        assert result == [] and not isinstance(result, NoSharedDish)

    def test_a_shareable_day_is_planned_as_before(self, offline):
        table = _household(("Liza", LIZA, {}), JOHN_P, MIRANDA_P, AUDIT_P)
        pipeline = _pipeline()
        plans = pipeline.generate("plan our day", table)

        assert plans and not isinstance(plans, NoSharedDish)
        assert pipeline.grader.calls == 1


# ═════════════════════════════════════════════════════════════════════════
# The split day
# ═════════════════════════════════════════════════════════════════════════

class TestTheSplitDay:

    def test_dinner_is_split_and_the_rest_of_the_day_is_shared(self, offline):
        _p, _s, plan = _split(_study_table())
        meals = _meals(plan)

        assert [len(meals[s].plates) for s in ("breakfast", "lunch", "dinner")] == [1, 1, 2]
        assert meals["breakfast"].plates[0].eaten_by == ()
        assert meals["lunch"].plates[0].eaten_by == ()

    def test_liza_has_lamb_and_the_others_have_dal_the_session_member_first(self, offline):
        _p, _s, plan = _split(_study_table())
        mine, theirs = _meals(plan)["dinner"].plates

        assert (mine.title, mine.eaten_by) == ("Lamb roast", (LIZA,))
        assert theirs.title.startswith("Lentil dal")
        assert theirs.eaten_by == tuple(EVERYONE_ELSE)
        assert plan.dinner.recipe_id == "m0", "the plan's scalar dinner is the session member's"

    def test_the_lamb_is_chosen_because_liza_likes_it(self, offline):
        """Chicken stew is also allowed for Liza's group; her own like decides."""
        _p, _s, plan = _split(_study_table())

        assert _meals(plan)["dinner"].plates[0].recipe_id == "m0"

    def test_the_milk_allergy_keeps_butter_off_every_plate(self, offline):
        _p, _s, plan = _split(_study_table())

        ids = {p.recipe_id for d in plan.day_plans for m in d.meals for p in m.plates}
        assert "x0" not in ids

    def test_no_recipe_appears_twice(self, offline):
        _p, _s, plan = _split(_study_table())

        ids = [p.recipe_id for d in plan.day_plans for m in d.meals for p in m.plates]
        assert len(ids) == len(set(ids)) == 4

    def test_only_the_empty_slot_is_fetched_again_once_per_group(self, offline):
        _split(_study_table())

        group_calls = [c for c in offline if c["slots"] == ("dinner",)]
        assert len(group_calls) == 2
        assert all("milk" in " ".join(c["allergens"]) for c in group_calls)
        assert all(c["offset"] == 0 for c in group_calls)
        by_diet = {tuple(c["diet"]): sorted(c["dislikes"]) for c in group_calls}
        assert by_diet == {(): ["chickpeas", "lentils", "tofu"], ("vegetarian",): []}

    def test_a_diet_stated_this_session_applies_to_every_group(self, offline):
        """A stated vegan diet is applied to the whole table's dishes: the
        split never serves anyone something looser than what was asked."""
        _split(_study_table(_diet_tags=["vegan"]))

        for call in [c for c in offline if c["slots"] == ("dinner",)]:
            assert "vegan" in call["diet"]

    def test_it_is_not_graded_and_says_so(self, offline):
        pipeline, _s, plan = _split(_study_table())

        assert pipeline.grader.calls == 0
        assert "not ranked" in plan.reasoning
        assert "dinner" in plan.reasoning

    def test_a_pinned_dish_keeps_its_slot(self, offline):
        anchor = CandidateRecipe(recipe_id="pin", title="My porridge",
                                 ingredients="oats", directions="")
        pipeline = _pipeline()
        shortfall = pipeline.generate("plan our day", _study_table(), pinned={"breakfast": anchor})
        plan = pipeline.split_day(_study_table(), shortfall)

        assert _meals(plan)["breakfast"].plates[0].recipe_id == "pin"


class TestWhenThereIsNoSplit:

    def test_a_solo_member_is_not_split(self, offline):
        # The milk allergy keeps the buttered greens out, so dinner is empty.
        solo = {"member_id": LIZA, "diet": ["vegetarian"], "preferences": [],
                "allergies": ["milk"], "food_dislikes": ["lentils", "chickpeas", "tofu"]}
        _p, shortfall, plan = _split(solo)

        assert isinstance(shortfall, NoSharedDish) and plan is None
        assert not [c for c in offline if c["slots"] == ("dinner",)]

    def test_a_table_that_differs_only_in_allergies_is_not_split(self, offline):
        same = {"diet": ["vegetarian"], "food_dislikes": ["lentils", "chickpeas", "tofu"]}
        _p, _s, plan = _split(_household(("Liza", LIZA, same),
                                         ("Sam", "m-sam", {**same, "allergies": ["milk"]})))

        assert plan is None
        assert not [c for c in offline if c["slots"] == ("dinner",)]

    def test_a_table_nothing_can_feed_is_not_split(self, offline):
        _p, _s, plan = _split(_household(("Liza", LIZA, {}), ("Sam", "m-sam", {"diet": ["vegan"]})))

        assert plan is None

    def test_split_day_ignores_anything_but_a_missing_dish(self):
        assert _pipeline().split_day(_study_table(), []) is None

    def test_a_group_with_nothing_left_to_choose_means_no_split(self):
        profile = _study_table()
        household = HouseholdContext.from_profile(profile)
        groups = household.split_partitions()[0]
        same = _candidate(CORPUS["dinner"][0])
        shortfall = NoSharedDish(
            empty_slots=["dinner"],
            candidates={"breakfast": [_candidate(CORPUS["breakfast"][0])],
                        "lunch": [_candidate(CORPUS["lunch"][0])], "dinner": []},
            fetch={},
        )

        assert _assemble_split_day(
            profile, household, shortfall,
            [(groups[0], {"dinner": [same]}), (groups[1], {"dinner": [same]})],
        ) is None


# ═════════════════════════════════════════════════════════════════════════
# Everything that sums a day counts the session member
# ═════════════════════════════════════════════════════════════════════════

def _course(rid, title, kcal, eaten_by=(), ingredients="x", food_groups=(), role="main"):
    return MealCourse(recipe_id=rid, title=title, ingredients=ingredients, directions="",
                      nutrition={"kcal": float(kcal), "protein_g": 10.0}, role=role,
                      eaten_by=tuple(eaten_by), food_groups=tuple(food_groups))


def _split_plan(dal_kcal=450):
    return MealPlan.from_days([DayPlan(day=1, meals=[
        Meal("breakfast", [_course("b", "Porridge", 350)]),
        Meal("lunch", [_course("l", "Rice bowl", 550)]),
        Meal("dinner", [_course("m", "Lamb roast", 700, (LIZA,)),
                        _course("v", "Lentil dal", dal_kcal, tuple(EVERYONE_ELSE))]),
    ])], "test")


def _unsplit_plan():
    return MealPlan.from_days([DayPlan(day=1, meals=[
        Meal("breakfast", [_course("b", "Porridge", 350)]),
        Meal("dinner", [_course("m", "Lamb roast", 700), _course("s", "Salad", 100, (), role="side")]),
    ])], "test")


class TestADayIsTheSessionMembersDay:

    def test_the_verifiers_calorie_check(self):
        from services.plan_verifier import verify

        report = verify(_split_plan(), {"kcal_target": 1600}, {})

        # Named "calories" because the target is the member's own.
        assert report.get("calories").status == "passed", "350 + 550 + 700, not + the dal"
        assert verify(_split_plan(dal_kcal=900), {"kcal_target": 1600}, {}).get(
            "calories").status == "passed", "the dal's calories are not the member's"

    def test_the_heaviest_plate_is_one_the_session_member_eats(self):
        from services.plan_verifier import _heaviest_plate

        assert _heaviest_plate(_split_plan(dal_kcal=900), {}, 1) == ("Lamb roast", 700.0)

    def test_the_replys_day_totals(self):
        from services.transparency import _day_totals

        assert _day_totals(_split_plan())["kcal"] == 1600.0
        assert _day_totals(_unsplit_plan())["kcal"] == 1150.0, "every plate, as before"

    def test_guideline_coverage(self):
        from services.guideline_coverage import _plates

        assert [p.recipe_id for _d, p in _plates(_split_plan())] == ["b", "l", "m"]
        assert [p.recipe_id for _d, p in _plates(_unsplit_plan())] == ["b", "m", "s"]

    def test_the_quality_judges_see_both_dishes(self):
        from services.plan_quality import scored_from_plan

        slots = scored_from_plan(_split_plan()).slots
        assert {c.recipe_id for c in slots.values()} == {"b", "l", "m", "v"}
        assert set(scored_from_plan(_unsplit_plan()).slots) == {
            "breakfast", "dinner (main)", "dinner (side)",
        }, "an unsplit meal is named as before"

    def test_the_plan_tools(self, monkeypatch):
        from tools import plan_tools

        day = _split_plan().days[0]
        assert sum(n["kcal"] for _t, n in plan_tools._plate_pairs(day)) == 1600.0
        dinner = next(r for r in plan_tools._meal_rows(day) if r["meal_type"] == "dinner")
        assert dinner["kcal"] == 700.0
        assert [p.get("eaten_by") for p in dinner["plates"]] == [[LIZA], EVERYONE_ELSE]

        monkeypatch.setattr(plan_tools, "_daily_plan", lambda sid: (None, _split_plan()))
        totals = plan_tools.plan_totals("s-1")
        assert totals["total"]["calories"] == 1600.0
        assert len(totals["plates"]) == 4, "every plate is still listed"

    def test_the_weekly_plan_tool_too(self, monkeypatch):
        from tools import plan_tools

        rows = [
            {"day": 1, "meal_idx": 0, "meal_type": "breakfast",
             "recipe": {"recipe_title": "Porridge", "nutrition": {"kcal": 350}}},
            {"day": 1, "meal_idx": 2, "meal_type": "dinner", "eaten_by": [LIZA],
             "recipe": {"recipe_title": "Lamb", "nutrition": {"kcal": 700}}},
            {"day": 1, "meal_idx": 2, "meal_type": "dinner", "eaten_by": EVERYONE_ELSE,
             "recipe": {"recipe_title": "Dal", "nutrition": {"kcal": 450}}},
        ]
        monkeypatch.setattr(plan_tools, "_weekly_plan",
                            lambda sid: (None, SimpleNamespace(entries=rows, version=1)))

        assert plan_tools.plan_totals("s-1", "weekly")["total"]["calories"] == 1050.0


class TestTheDayExplainsItsSplit:

    def test_chips_and_one_ledger_row(self):
        from services.transparency import SPLIT_LEDGER_KEY, apply_split_notes

        plan = _split_plan()
        sentences = apply_split_notes(plan, _study_table())

        mine, theirs = _meals(plan)["dinner"].plates
        assert mine.match_reasons[0] == {"kind": "diner", "label": "just for Liza"}
        assert theirs.match_reasons[0]["label"] == "just for John, Miranda and audit-base"
        [row] = [r for r in plan.constraints_applied if r.get("key") == SPLIT_LEDGER_KEY]
        assert row["status"] == "relaxed"
        assert "dinner (Liza: Lamb roast; John, Miranda and audit-base: Lentil dal)" in row["detail"]
        assert sentences == ["dinner: Liza — Lamb roast; John, Miranda and audit-base — Lentil dal"]

    def test_it_is_idempotent(self):
        from services.transparency import SPLIT_LEDGER_KEY, apply_split_notes

        plan = _split_plan()
        apply_split_notes(plan, _study_table())
        apply_split_notes(plan, _study_table())

        assert len([r for r in plan.constraints_applied if r.get("key") == SPLIT_LEDGER_KEY]) == 1
        assert [r["label"] for r in _meals(plan)["dinner"].plates[0].match_reasons].count(
            "just for Liza") == 1

    def test_an_unsplit_day_is_left_exactly_as_it_was(self):
        from services.transparency import apply_split_notes

        plan = _unsplit_plan()
        plan.constraints_applied = [{"constraint": "no peanuts", "status": "satisfied"}]
        before = (list(plan.constraints_applied),
                  [list(p.match_reasons) for d in plan.day_plans for m in d.meals for p in m.plates])

        assert apply_split_notes(plan, _study_table()) == []
        assert (plan.constraints_applied,
                [p.match_reasons for d in plan.day_plans for m in d.meals for p in m.plates]) == before


# ═════════════════════════════════════════════════════════════════════════
# The whole daily turn
# ═════════════════════════════════════════════════════════════════════════

class _Writer:
    def __init__(self):
        self.facts = None

    def write(self, facts, words, fallback=""):
        self.facts = facts
        return fallback or "ok"


class _Strategist:
    def propose(self, message, brief, vocab):
        return {}


@pytest.fixture
def turn(session_service, offline, monkeypatch):
    """`ChatService._generate_and_store` for real, with the real pipeline
    against the fake RecipeWrangler; no LLM anywhere."""
    chat_service = importlib.import_module("services.chat_service")
    ChatService = chat_service.ChatService

    def details(ids):
        out = {}
        for rid in ids:
            row = BY_ID.get(rid)
            if row:
                out[rid] = RecipeEnrichment(
                    recipe_id=rid, title=row[1], kcal=float(row[4]), protein_g=20.0,
                    carbs_g=40.0, fat_g=10.0, tags=list(row[3]), dish_types=[],
                    diet_tags=list(row[3]), allergens=[],
                )
        return out

    monkeypatch.setattr(chat_service, "CANDIDATES", SimpleNamespace(
        fetch_details=details, vocabularies=lambda: {},
    ))
    monkeypatch.setattr(
        chat_service, "household_signals",
        lambda *a, **k: SimpleNamespace(downvoted_recipe_ids=[], history_text=""),
    )
    monkeypatch.setattr(chat_service.guideline_coverage, "ledger_rows", lambda *a, **k: [])
    monkeypatch.setattr(ChatService, "_compute_metrics", lambda self, *a, **k: {})

    svc = ChatService.__new__(ChatService)
    svc.session_service = session_service
    svc.feedback_service = None
    svc.strategist = _Strategist()
    svc.response_writer = _Writer()
    svc.pipeline = _pipeline()

    def run(profile, is_refinement=False, session_id=None):
        if session_id is None:
            session_id = session_service.create_session(
                f"{LIZA}-{uuid.uuid4()}", profile,
            ).session_id
        text, _needs, plan = svc._generate_and_store(
            session_id, "plan our day", dict(profile), is_refinement,
        )
        return session_id, text, plan

    return svc, run


class TestTheWholeDailyTurn:

    def test_a_day_that_used_to_fail_is_planned(self, turn):
        svc, run = turn
        _sid, _text, plan = run(_study_table())

        assert plan is not None
        dinner = _meals(plan)["dinner"]
        assert [p.eaten_by for p in dinner.plates] == [(LIZA,), tuple(EVERYONE_ELSE)]
        assert svc.pipeline.grader.calls == 0

    def test_the_reply_is_told_who_eats_what(self, turn):
        svc, run = turn
        run(_study_table())
        facts = svc.response_writer.facts

        assert facts["action"] == "new_daily_plan"
        [sentence] = facts["split_meals"]
        assert sentence.startswith("dinner: Liza — Lamb roast; John, Miranda and audit-base — Lentil dal")
        assert facts["meals"]["dinner"].startswith("Lamb roast / Lentil dal")
        assert "one dish for the whole table" in facts["constraints_not_honored"]

    def test_the_fallback_reply_says_it_too(self, turn):
        _svc, run = turn
        _sid, text, _plan = run(_study_table())

        assert text.startswith("Here's your meal plan for today! No single dish suited "
                               "everyone at the table for dinner")

    def test_the_day_is_verified_for_each_eater(self, turn):
        _svc, run = turn
        _sid, _text, plan = run(_study_table())
        measured = {r.get("code"): r["status"] for r in plan.constraints_applied if r.get("code")}

        assert measured["allergens.clear"] == "satisfied"
        assert measured["diet.all"] == "satisfied"
        assert measured["dislikes.clear"] == "satisfied"

    def test_the_cards_say_whose_plate_it_is(self, turn):
        _svc, run = turn
        _sid, _text, plan = run(_study_table())
        mine, theirs = _meals(plan)["dinner"].plates

        assert mine.match_reasons[0]["label"] == "just for Liza"
        assert theirs.match_reasons[0]["label"] == "just for John, Miranda and audit-base"

    def test_it_survives_a_reload_and_reaches_the_api(self, turn):
        from routers.foodchat_router import MealPlanResponse
        from services.session_service import SessionService

        _svc, run = turn
        sid, _text, _plan = run(_study_table())
        restored = SessionService().get_session(sid).get_current_daily_plan()
        response = MealPlanResponse.from_meal_plan(restored)

        dinner = next(m for m in response.days[0].meals if m.meal_type == "dinner")
        assert [p.eaten_by for p in dinner.plates] == [[LIZA], EVERYONE_ELSE]
        assert response.dinner.recipe_id == "m0"

    def test_a_refinement_is_a_new_version_of_the_same_plan(self, turn):
        _svc, run = turn
        sid, _t, first = run(_study_table())
        _sid, _t, second = run(_study_table(), is_refinement=True, session_id=sid)

        assert second.version == first.version + 1
        assert second.parent_id == first.id


class TestTheWholeTurnIsOtherwiseUnchanged:

    def test_a_shareable_day_never_asks_for_a_split(self, turn, monkeypatch):
        def refuse(*a, **k):
            raise AssertionError("split_day must not be asked")

        monkeypatch.setattr(PlanningPipeline, "split_day", refuse)
        svc, run = turn
        _sid, _text, plan = run(_household(("Liza", LIZA, {}), JOHN_P, MIRANDA_P, AUDIT_P))

        assert plan is not None and plan.days is None, "the classic three-course plan"
        assert svc.response_writer.facts["action"] == "new_daily_plan"
        assert "split_meals" not in svc.response_writer.facts

    def test_a_solo_member_gets_the_same_apology(self, turn):
        from services.chat_service import no_plan_message

        # The milk allergy keeps the buttered greens out, so dinner is empty.
        solo = {"member_id": LIZA, "diet": ["vegetarian"], "preferences": [],
                "allergies": ["milk"], "food_dislikes": ["lentils", "chickpeas", "tofu"]}
        _svc, run = turn
        _sid, text, plan = run(solo)

        assert plan is None and text == no_plan_message(solo)

    def test_a_table_nothing_can_feed_gets_the_same_apology(self, turn):
        from services.chat_service import no_plan_message

        table = _household(("Liza", LIZA, {}), ("Sam", "m-sam", {"diet": ["vegan"]}))
        _svc, run = turn
        _sid, text, plan = run(table)

        assert plan is None and text == no_plan_message(table)

    def test_a_failing_split_falls_back_to_the_apology(self, turn, monkeypatch):
        from services.chat_service import no_plan_message

        def broken(self, profile, shortfall):
            raise RuntimeError("boom")

        monkeypatch.setattr(PlanningPipeline, "split_day", broken)
        _svc, run = turn
        table = _study_table()
        _sid, text, plan = run(table)

        assert plan is None and text == no_plan_message(table)

    def test_a_pipeline_without_splitting_answers_as_before(self, turn):
        from services.chat_service import no_plan_message

        class _Old:
            def generate(self, *a, **k):
                return []

        svc, run = turn
        svc.pipeline = _Old()
        table = _study_table()
        _sid, text, plan = run(table)

        assert plan is None and text == no_plan_message(table)
