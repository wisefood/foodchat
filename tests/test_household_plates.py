"""A plate can be for some of the table: `eaten_by`, end to end.

Phase 1 of `HOUSEHOLD_SPLIT_SLOTS_PLAN.md`. No planner produces a split meal
yet; these tests pin what every reader of a plan does when one exists:

* `eaten_by` survives storage, the API, the weekly entry rows and every place
  a plate is rebuilt (slot repair, the weekly-to-plan adapter);
* the session member's plates come first in a split meal, so every "first
  main" reader is theirs, and `Meal.main_for` finds anyone else's;
* calories count what the session member eats, not both halves of a split;
* the verifier checks a plate's diet and dislikes against the diners who eat
  it, while allergens stay table-wide;
* a plan with no marked plate is read exactly as before.

LLM-free.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace


sys.path.insert(0, "src")

from models.household import (  # noqa: E402
    HouseholdContext, eats, plate_eaten_by, session_member_entries,
    session_member_id, session_member_share,
)
from models.plan_brief import PlanBrief  # noqa: E402
from models.recipe import CandidateRecipe  # noqa: E402
from models.session import DayPlan, Meal, MealCourse, MealPlan  # noqa: E402
from services.profile_service import ProfileService  # noqa: E402

LIZA, JOHN, AUDIT, MIRANDA = "m-liza", "m-john", "m-audit", "m-miranda"
OTHERS = (LIZA, JOHN, MIRANDA)


def _table():
    """The study household: Liza (session member), John, Miranda (milk
    allergy), audit-base (vegetarian, dislikes olives)."""
    profiles = [
        {"member_id": LIZA, "food_likes": ["lamb"]},
        {"member_id": JOHN},
        {"member_id": MIRANDA, "allergies": ["milk"]},
        {"member_id": AUDIT, "diet": ["vegetarian"], "food_dislikes": ["olives"]},
    ]
    return ProfileService.merge_profiles(
        profiles[0], profiles[1:], ["Liza", "John", "Miranda", "audit-base"],
        member_ids=[LIZA, JOHN, MIRANDA, AUDIT],
    )


def _course(recipe_id, title="", ingredients="", eaten_by=(), role="main", kcal=None):
    return MealCourse(
        recipe_id=recipe_id, title=title, ingredients=ingredients, directions="",
        nutrition={"kcal": kcal} if kcal is not None else None,
        role=role, eaten_by=tuple(eaten_by),
    )


def _split_dinner(lamb_eaters=OTHERS, lamb_ingredients="lamb, rosemary"):
    """Liza's half first: the ordering contract."""
    return Meal("dinner", [
        _course("r-lamb", "Lamb roast", lamb_ingredients, eaten_by=lamb_eaters, kcal=700),
        _course("r-dal", "Lentil dal", "red lentils, onion", eaten_by=(AUDIT,), kcal=450),
    ])


def _plan(*meals):
    return MealPlan.from_days([DayPlan(day=1, meals=list(meals))], "test")


class TestWhoEatsAPlate:

    def test_an_unmarked_plate_is_the_whole_tables(self):
        plate = _course("r-1")

        assert plate_eaten_by(plate) == ()
        assert eats(plate, AUDIT) and eats(plate, LIZA)

    def test_a_marked_plate_is_only_its_eaters(self):
        plate = _course("r-1", eaten_by=(AUDIT,))

        assert eats(plate, AUDIT) and not eats(plate, LIZA)

    def test_dicts_and_entry_rows_are_read_too(self):
        assert plate_eaten_by({"eaten_by": [AUDIT]}) == (AUDIT,)
        assert plate_eaten_by({"eaten_by": AUDIT}) == (AUDIT,)
        assert plate_eaten_by({"recipe": {}}) == ()

    def test_the_household_names_a_plates_eaters(self):
        household = HouseholdContext.from_profile(_table())

        assert [d.name for d in household.eaters(_course("r-1", eaten_by=(AUDIT,)))] == ["audit-base"]
        assert len(household.eaters(_course("r-1"))) == 4

    def test_the_session_member_is_the_households_primary(self):
        assert session_member_id(_table()) == LIZA
        assert session_member_id({}) == ""


class TestTheSessionMembersShareOfAMeal:

    def test_by_id(self):
        plates = _split_dinner().plates

        assert [p.recipe_id for p in session_member_share(plates, LIZA)] == ["r-lamb"]
        assert [p.recipe_id for p in session_member_share(plates, AUDIT)] == ["r-dal"]

    def test_without_an_id_the_first_marked_group_is_theirs(self):
        side = _course("r-salad", role="side")
        plates = [side, *_split_dinner().plates]

        assert [p.recipe_id for p in session_member_share(plates)] == ["r-salad", "r-lamb"]

    def test_an_unsplit_meal_is_returned_whole(self):
        plates = [_course("r-1"), _course("r-2", role="side")]

        assert session_member_share(plates) == plates
        assert session_member_share(plates, LIZA) == plates

    def test_weekly_rows_are_grouped_by_meal(self):
        rows = [
            {"day": 1, "meal_idx": 2, "recipe": {"recipe_id": "r-lamb"}, "eaten_by": list(OTHERS)},
            {"day": 1, "meal_idx": 2, "recipe": {"recipe_id": "r-dal"}, "eaten_by": [AUDIT]},
            {"day": 1, "meal_idx": 0, "recipe": {"recipe_id": "r-oats"}},
            {"day": 2, "meal_idx": 2, "recipe": {"recipe_id": "r-dal2"}, "eaten_by": [AUDIT]},
            {"day": 2, "meal_idx": 2, "recipe": {"recipe_id": "r-lamb2"}, "eaten_by": list(OTHERS)},
        ]

        kept = [r["recipe"]["recipe_id"] for r in session_member_entries(rows, LIZA)]
        assert kept == ["r-lamb", "r-oats", "r-lamb2"]


class TestTheFirstMainIsTheSessionMembers:
    """Every existing reader takes the first main; the ordering contract makes
    that the session member's without changing any of them."""

    def test_main_is_the_session_members_half(self):
        assert _split_dinner().main.recipe_id == "r-lamb"

    def test_main_for_finds_anyone_elses(self):
        meal = _split_dinner()

        assert meal.main_for(AUDIT).recipe_id == "r-dal"
        assert meal.main_for(LIZA).recipe_id == "r-lamb"

    def test_main_for_someone_who_eats_no_main_falls_back_to_main(self):
        assert _split_dinner().main_for("m-nobody").recipe_id == "r-lamb"

    def test_the_plans_scalar_dinner_is_the_session_members(self):
        assert _plan(_split_dinner()).dinner.recipe_id == "r-lamb"


class TestEatenBySurvivesStorageAndTheApi:

    def test_a_stored_plan_keeps_it(self):
        from services.session_service import _deserialize_meal_plan, _serialize_meal_plan

        plan = _plan(_split_dinner())
        back = _deserialize_meal_plan(plan.id, _serialize_meal_plan(plan))

        assert [p.eaten_by for p in back.days[0].meals[0].plates] == [OTHERS, (AUDIT,)]

    def test_an_unmarked_plate_serializes_as_before(self):
        from services.session_service import _serialize_course

        assert "eaten_by" not in _serialize_course(_course("r-1"))

    def test_the_daily_response_carries_it(self):
        from routers.foodchat_router import MealCourseResponse

        assert MealCourseResponse.from_meal_course(_course("r-1", eaten_by=(AUDIT,))).eaten_by == [AUDIT]
        assert MealCourseResponse.from_meal_course(_course("r-1")).eaten_by == []

    def test_the_weekly_response_does_not_drop_it(self):
        from routers.foodchat_router import WeeklyMealPlanEntryResponse

        row = WeeklyMealPlanEntryResponse(
            day=1, meal_idx=2, meal_type="dinner", recipe={}, reward=0.0, eaten_by=[AUDIT],
        )
        assert row.eaten_by == [AUDIT]
        assert WeeklyMealPlanEntryResponse(
            day=1, meal_idx=2, meal_type="dinner", recipe={}, reward=0.0,
        ).eaten_by == []

    def test_the_weekly_adapter_hands_it_to_the_verifier(self):
        from services.weekly_plan_service import _as_meal_plan

        plan = _as_meal_plan([
            {"day": 1, "meal_idx": 2, "meal_type": "dinner", "eaten_by": list(OTHERS),
             "recipe": {"recipe_id": "r-lamb", "recipe_title": "Lamb"}},
            {"day": 1, "meal_idx": 2, "meal_type": "dinner", "eaten_by": [AUDIT],
             "recipe": {"recipe_id": "r-dal", "recipe_title": "Dal"}},
        ])

        assert [p.eaten_by for p in plan.days[0].meals[0].plates] == [OTHERS, (AUDIT,)]


def _env(profile):
    from services.weekly_planner.environment import WeeklyMealPlanEnv

    env = WeeklyMealPlanEnv.__new__(WeeklyMealPlanEnv)
    env.session_member_id = session_member_id(profile)
    env.current_day, env.current_meal_idx = 1, 2
    env.meal_types = ["breakfast", "lunch", "dinner"]
    return env


def _split_action():
    return {
        "recipe_id": "r-lamb", "recipe_title": "Lamb roast",
        "nutrition": {"kcal": 1150.0},  # both plates, as `_as_action` totals them
        "plates": [
            {"role": "main", "recipe_id": "r-lamb", "eaten_by": list(OTHERS),
             "nutrition": {"kcal": 700, "protein_g": 40}},
            {"role": "main", "recipe_id": "r-dal", "eaten_by": [AUDIT],
             "nutrition": {"kcal": 450, "protein_g": 20}},
        ],
    }


class TestTheWeeklyPlanCountsWhatTheSessionMemberEats:

    def test_the_tracker_is_charged_the_session_members_plate(self):
        nutrition = _env(_table())._session_member_nutrition(_split_action())

        assert nutrition == {"kcal": 700.0, "protein_g": 40.0, "complete": True}

    def test_an_unsplit_meal_is_charged_as_before(self):
        action = {"nutrition": {"kcal": 900}, "plates": [
            {"role": "main", "nutrition": {"kcal": 600}},
            {"role": "side", "nutrition": {"kcal": 300}},
        ]}

        assert _env(_table())._session_member_nutrition(action) == {"kcal": 900}

    def test_the_rows_say_who_each_plate_is_for(self):
        rows = _env(_table())._entries_for(_split_action(), _split_action()["plates"], -1.0)

        assert [r.get("eaten_by") for r in rows] == [list(OTHERS), [AUDIT]]
        assert all("eaten_by" not in r["recipe"] for r in rows)

    def test_an_unsplit_meals_rows_are_unchanged(self):
        plates = [{"role": "main", "recipe_id": "r-1"}]
        rows = _env(_table())._entries_for({"recipe_id": "r-1"}, plates, 0.0)

        assert rows == [{"day": 1, "meal_idx": 2, "meal_type": "dinner", "role": "main",
                         "recipe": {"recipe_id": "r-1"}, "reward": 0.0}]

    def test_the_weekly_totals_and_day_rows_count_the_session_member(self):
        from services.weekly_planner.explainability import day_breakdown, nutrition_metrics

        rows = [
            {"day": 1, "meal_idx": 0, "recipe": {"recipe_id": "r-oats", "nutrition": {"kcal": 300}}},
            {"day": 1, "meal_idx": 2, "eaten_by": list(OTHERS),
             "recipe": {"recipe_id": "r-lamb", "nutrition": {"kcal": 700}}},
            {"day": 1, "meal_idx": 2, "eaten_by": [AUDIT],
             "recipe": {"recipe_id": "r-dal", "nutrition": {"kcal": 450}}},
        ]

        assert nutrition_metrics(rows, {}, LIZA)["weekly_totals"]["kcal"] == 1000.0
        assert nutrition_metrics(rows, {})["weekly_totals"]["kcal"] == 1000.0, "ordering contract"
        assert day_breakdown(rows, {}, LIZA)[0]["kcal"] == 1000.0


def _rich(*diet_tags, allergens=()):
    return SimpleNamespace(diet_tags=list(diet_tags), allergens=list(allergens))


def _verify(plan, profile, enrichment):
    from services.plan_verifier import verify

    return verify(plan, PlanBrief.build(profile).to_requested(), enrichment)


class TestTheVerifierChecksEachPlateForItsEaters:

    ENRICHED = {"r-lamb": _rich("dairy_free"), "r-dal": _rich("vegetarian", "vegan")}

    def test_a_lamb_plate_for_the_others_does_not_break_the_vegetarians_diet(self):
        report = _verify(_plan(_split_dinner()), _table(), self.ENRICHED)

        assert report.get("diet").status == "passed"
        assert report.get("diet").of == 1, "only the vegetarian's plate has a diet to meet"

    def test_a_lamb_plate_the_vegetarian_eats_fails(self):
        meal = _split_dinner(lamb_eaters=(*OTHERS, AUDIT))
        report = _verify(_plan(meal), _table(), self.ENRICHED)

        assert report.get("diet").status == "failed"
        assert report.get("diet").offenders == ("r-lamb",)

    def test_an_unmarked_plate_is_checked_against_the_whole_table(self):
        meal = Meal("dinner", [_course("r-lamb", "Lamb roast", "lamb")])
        report = _verify(_plan(meal), _table(), {"r-lamb": _rich("dairy_free")})

        assert report.get("diet").status == "failed"

    def test_an_eater_the_brief_does_not_know_gets_the_stricter_reading(self):
        meal = _split_dinner(lamb_eaters=("m-stranger",))
        report = _verify(_plan(meal), _table(), self.ENRICHED)

        assert report.get("diet").status == "failed"

    def test_olives_on_a_plate_audit_base_does_not_eat_are_not_flagged(self):
        report = _verify(_plan(_split_dinner(lamb_ingredients="lamb, olives")), _table(), self.ENRICHED)

        assert report.get("dislikes").status == "passed"

    def test_olives_on_audit_bases_plate_are(self):
        meal = Meal("dinner", [
            _course("r-lamb", "Lamb roast", "lamb", eaten_by=OTHERS),
            _course("r-dal", "Dal", "lentils, olives", eaten_by=(AUDIT,)),
        ])
        report = _verify(_plan(meal), _table(), self.ENRICHED)

        assert report.get("dislikes").status == "failed"

    def test_allergens_stay_table_wide(self):
        """Miranda does not eat the dal, and its butter still fails: two
        dishes from one kitchen are a cross-contact risk."""
        meal = Meal("dinner", [
            _course("r-lamb", "Lamb roast", "lamb", eaten_by=OTHERS),
            _course("r-dal", "Dal", "lentils, butter", eaten_by=(AUDIT,)),
        ])
        report = _verify(_plan(meal), _table(), self.ENRICHED)

        assert report.get("allergens").status == "failed"
        assert report.get("allergens").offenders == ("r-dal",)

    def test_a_repaired_plate_stays_its_eaters(self):
        from services import plan_repair
        from services.plan_verifier import verify

        meal = Meal("dinner", [
            _course("r-lamb", "Lamb roast", "lamb", eaten_by=OTHERS),
            _course("r-dal", "Dal", "lentils, butter", eaten_by=(AUDIT,)),
        ])
        plan, profile = _plan(meal), _table()
        brief = PlanBrief.build(profile)
        report = verify(plan, brief.to_requested(), self.ENRICHED)

        class _Client:
            def slot_candidates(self, profile, slot, exclude_ids=(), limit=8):
                return [CandidateRecipe(recipe_id="r-chana", title="Chana masala",
                                        ingredients="chickpeas", directions="")]

        outcome = plan_repair.repair(plan, brief, report, profile, client=_Client())
        repaired = outcome.plan.days[0].meals[0].plates[1]

        assert (repaired.recipe_id, repaired.eaten_by) == ("r-chana", (AUDIT,))


class TestTheBriefKnowsEachDinersRules:

    def test_a_table_of_several_carries_each_diners_diet_and_dislikes(self):
        diners = PlanBrief.build(_table()).to_requested()["diners"]

        assert diners[AUDIT] == {"diet": ["vegetarian"], "dislikes": ["olives"]}
        assert diners[LIZA] == {"diet": [], "dislikes": []}

    def test_a_diet_stated_in_chat_is_the_session_members_only(self):
        profile = {**_table(), "_diet_tags": ["pescatarian"]}
        diners = PlanBrief.build(profile).to_requested()["diners"]

        assert diners[LIZA]["diet"] == ["pescatarian"]
        assert diners[JOHN]["diet"] == []

    def test_a_solo_brief_is_unchanged(self):
        profile = ProfileService.merge_profiles({"member_id": LIZA}, [], ["Liza"])

        assert "diners" not in PlanBrief.build(profile).to_requested()
