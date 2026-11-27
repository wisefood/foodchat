"""When no recipe suits the whole table, part of it gets its own dish.

`HOUSEHOLD_SPLIT_SLOTS_PLAN.md`, trigger A, in the weekly planner. A slot
whose shared pool is empty used to end the week with `PlanGenerationError`;
for a household whose diners differ in diet or dislikes it is now filled with
two dishes, each fetched under its own group's rules and every allergen at
the table.

The file guards two things equally:

* **the split itself** — who eats what, that every dish is safe for the
  people eating it and for the kitchen, that calories and the meat limit are
  counted for the right people, that the week says so;
* **that nothing else changed** — a slot the table can share never reaches
  any of this, a solo plan and a table that cannot be split still fail
  exactly as before, a multi-plate plan is untouched, and a split meal never
  comes back as a repeat or a leftover.

The real action space, planner and environment run; only RecipeWrangler is
faked, with a small corpus that honours diet, dislikes and allergens the way
the real fetch does. LLM-free.
"""

from __future__ import annotations

import random
import sys

import pytest

sys.path.insert(0, "src")

from models.household import (  # noqa: E402
    HouseholdContext, meat_limit_holders, plate_eaten_by,
)
from models.recipe import CandidateRecipe  # noqa: E402
from services.candidates_client import allergen_conflict  # noqa: E402
from services.profile_service import ProfileService  # noqa: E402
from services.weekly_planner import action_adapter  # noqa: E402
from services.weekly_planner.action_adapter import RecipeActionSpace  # noqa: E402
from services.weekly_planner.environment import WeeklyMealPlanEnv  # noqa: E402
from services.weekly_planner.explainability import (  # noqa: E402
    SPLIT_KEY, build_weekly_explainability, split_facts,
)
from services.weekly_planner.planner import (  # noqa: E402
    PlanGenerationError, WeeklyPlanner, build_preference_scorer,
)
from services.weekly_planner.reward_logic import RewardCalculator  # noqa: E402

LIZA, JOHN, MIRANDA, AUDIT = "m-liza", "m-john", "m-miranda", "m-audit"

# ── The corpus ───────────────────────────────────────────────────────────
# (id, title, ingredients, tags, kcal). Every vegetarian dinner has lentils,
# chickpeas or tofu, and Liza dislikes all three: with a vegetarian at the
# table there is no dinner for everyone.

# Tagged both ways, as the corpus tags a vegan dish that also suits a
# vegetarian; the verifier's vegetarian check reads the second tag.
BREAKFASTS = [(f"b{i}", f"Porridge {i}", "oats, banana, water", ["vegan", "vegetarian"], 350)
              for i in range(9)]
LUNCHES = [(f"l{i}", f"Rice bowl {i}", "rice, peppers, spinach", ["vegan", "vegetarian"], 550)
           for i in range(9)]
MEAT_DINNERS = [
    (f"m{i}", f"Lamb roast {i}", "lamb, rosemary, potato", [], 700) for i in range(9)
]
VEG_DINNERS = [
    (f"v{i}", f"Lentil dal {i}", "red lentils, onion, tomato", ["vegetarian"], 450)
    for i in range(9)
]
# Vegetarian and free of Liza's dislikes, but buttery: Miranda's milk allergy
# keeps it off the table whoever would eat it.
BUTTER_DINNERS = [
    ("x0", "Buttered greens", "spinach, butter, garlic", ["vegetarian"], 300),
]


def _rows(slot):
    return {
        "breakfast": BREAKFASTS, "lunch": LUNCHES,
        "dinner": MEAT_DINNERS + VEG_DINNERS + BUTTER_DINNERS,
    }[slot]


def _matches(row, *, diet, dislikes, allergens, excluded):
    rid, _title, ingredients, tags, _kcal = row
    if rid in excluded:
        return False
    if any(d in ("vegetarian", "vegan") for d in diet):
        if not ({"vegetarian", "vegan"} & set(tags)):
            return False
        if "vegan" in diet and "vegan" not in tags:
            return False
    if any(str(d).lower() in ingredients for d in dislikes):
        return False
    if allergens and allergen_conflict(ingredients, list(allergens)):
        return False
    return True


class _Rich:
    """What `fetch_details` returns: the fields the planner, the enrichment
    step and the verifier read."""

    def __init__(self, row):
        self.tags = list(row[3])
        self.diet_tags = list(row[3])
        self.allergens = []
        self.dish_types = []
        self.image_url = None
        self._kcal = row[4]

    def nutrition_dict(self):
        return {"kcal": float(self._kcal)}


@pytest.fixture
def offline(monkeypatch):
    """The real action space, with only RecipeWrangler faked. Every fetch is
    recorded: what was asked for, and for which slots."""
    calls = []
    by_id = {row[0]: row for slot in ("breakfast", "lunch", "dinner") for row in _rows(slot)}

    def fake_pool(*, profile, allergens, diet, cuisines, exclude_recipe_ids,
                  limit_per_slot, slots=None):
        slots = tuple(slots or ("breakfast", "lunch", "dinner"))
        dislikes = list(profile.get("food_dislikes") or [])
        calls.append({
            "slots": slots, "diet": list(diet), "dislikes": dislikes,
            "allergens": list(allergens or []),
        })
        excluded = set(exclude_recipe_ids or [])
        return {
            slot: [
                CandidateRecipe(recipe_id=r[0], title=r[1], ingredients=r[2], directions="cook")
                for r in _rows(slot)
                if _matches(r, diet=diet, dislikes=dislikes,
                            allergens=allergens, excluded=excluded)
            ][:limit_per_slot]
            for slot in slots
        }

    monkeypatch.setattr(action_adapter, "_fetch_candidate_pool", fake_pool)
    monkeypatch.setattr(
        action_adapter.CANDIDATES, "fetch_details",
        lambda ids: {i: _Rich(by_id[i]) for i in ids if i in by_id},
    )
    monkeypatch.setattr(
        action_adapter.CANDIDATES, "split_cuisines", lambda likes: ([], list(likes or [])),
    )
    return calls


# ── Households ───────────────────────────────────────────────────────────

def _household(*diners, **profile_extra):
    names = [name for name, _id, _p in diners]
    ids = [member_id for _name, member_id, _p in diners]
    profiles = [{"member_id": member_id, "preferences": [], **p} for _n, member_id, p in diners]
    merged = ProfileService.merge_profiles(profiles[0], profiles[1:], names, member_ids=ids)
    merged.setdefault("plan_parameters", {})
    merged.update(profile_extra)
    return merged


LIZA_P = ("Liza", LIZA, {"food_likes": ["lamb"],
                         "food_dislikes": ["lentils", "chickpeas", "tofu"]})
JOHN_P = ("John", JOHN, {})
MIRANDA_P = ("Miranda", MIRANDA, {"allergies": ["milk"]})
AUDIT_P = ("audit-base", AUDIT, {"diet": ["vegetarian"]})


def _study_table(**extra):
    return _household(LIZA_P, JOHN_P, MIRANDA_P, AUDIT_P, **extra)


def _week(profile, seed=7, spec=None):
    random.seed(seed)
    space = RecipeActionSpace(profile, additional_diet=[], pantry=(), spec=spec)
    env = WeeklyMealPlanEnv(profile, space, RewardCalculator(), spec=spec)
    entries = WeeklyPlanner(env).generate_full_plan(
        user_query="plan our week", scorer=build_preference_scorer(profile),
    )
    return entries, env


def _dinners(entries, day):
    return [e for e in entries if e["day"] == day and e["meal_type"] == "dinner"]


# ═════════════════════════════════════════════════════════════════════════
# The split
# ═════════════════════════════════════════════════════════════════════════

class TestAWeekNoDinnerSuitsEveryoneFor:
    """Liza dislikes lentils, chickpeas and tofu; audit-base is vegetarian;
    every vegetarian dinner has one of the three. Before: no plan at all."""

    def test_the_week_is_planned(self, offline):
        entries, _env = _week(_study_table())

        assert {e["day"] for e in entries} == set(range(1, 8))
        assert all(len(_dinners(entries, day)) == 2 for day in range(1, 8))

    def test_liza_eats_lamb_and_the_rest_of_the_table_eats_dal(self, offline):
        entries, _env = _week(_study_table())

        for day in range(1, 8):
            first, second = _dinners(entries, day)
            assert first["eaten_by"] == [LIZA], "the session member's plate comes first"
            assert second["eaten_by"] == [JOHN, MIRANDA, AUDIT]
            assert first["recipe"]["recipe_title"].startswith("Lamb roast")
            assert second["recipe"]["recipe_title"].startswith("Lentil dal")

    def test_meals_the_table_can_share_are_not_split(self, offline):
        entries, _env = _week(_study_table())

        shared = [e for e in entries if e["meal_type"] != "dinner"]
        assert len(shared) == 14
        assert all("eaten_by" not in e for e in shared)

    def test_no_dish_comes_back_during_the_week(self, offline):
        entries, _env = _week(_study_table())

        ids = [e["recipe"]["recipe_id"] for e in entries if e["meal_type"] == "dinner"]
        assert len(ids) == len(set(ids)) == 14

    def test_every_dish_is_safe_for_the_whole_kitchen(self, offline):
        """The buttered greens suit audit-base's diet and Liza's dislikes,
        and still never appear: Miranda is allergic to milk."""
        entries, _env = _week(_study_table())

        assert "x0" not in {e["recipe"]["recipe_id"] for e in entries}

    def test_each_group_was_searched_under_its_own_rules_and_every_allergen(self, offline):
        _week(_study_table())

        group_calls = [c for c in offline if c["slots"] == ("dinner",)]
        assert group_calls, "dinner was searched per group"
        for call in group_calls:
            assert "milk" in call["allergens"]
        by_diet = {tuple(c["diet"]): c["dislikes"] for c in group_calls}
        assert sorted(by_diet[()]) == ["chickpeas", "lentils", "tofu"], "Liza's own dislikes"
        assert by_diet[("vegetarian",)] == [], "the rest: vegetarian, no dislikes"

    def test_a_group_pool_is_fetched_once_per_day(self, offline):
        _week(_study_table())

        assert len([c for c in offline if c["slots"] == ("dinner",)]) == 14

    def test_each_split_is_recorded_when_it_is_decided(self, offline):
        _entries, env = _week(_study_table())

        splits = [e for e in env.selection_events if e["type"] == "split_slot"]
        assert [s["day"] for s in splits] == list(range(1, 8))
        assert splits[0]["reason"] == "no_shared_dish"
        assert [g["names"] for g in splits[0]["groups"]] == [
            ["Liza"], ["John", "Miranda", "audit-base"],
        ]


class TestWhoIsCountedForWhat:

    def test_calories_are_the_session_members_plate(self, offline):
        _entries, env = _week(_study_table())

        # 7 x (porridge 350 + rice bowl 550 + Liza's lamb 700), not + the dal.
        assert env.tracker.weekly_calories == pytest.approx(7 * (350 + 550 + 700))

    def test_the_others_lamb_is_not_meat_in_the_vegetarians_week(self, offline):
        _entries, env = _week(_study_table())

        assert env.tracker.targets["meat_limit_from_diet"] is True
        assert env.tracker.meat_meals_count == 0
        assert not [e for e in env.selection_events if e["type"] == "meat_limit_relaxed"]

    def test_a_limit_the_member_set_counts_every_plate(self, offline):
        """Not a diet: "at most 2 meat meals" is the member's own rule, and a
        split meal counts if anyone is served meat."""
        table = _household(
            ("Liza", LIZA, {"food_dislikes": ["lentils", "chickpeas", "tofu"],
                            "preferences": ["max 2 meat meals"]}),
            AUDIT_P,
        )
        entries, env = _week(table)

        assert env.tracker.targets["meat_limit_explicit"] is True
        meat_dinners = [d for d in range(1, 8) if _dinners(entries, d)[0]["recipe"]["recipe_title"].startswith("Lamb")]
        assert env.tracker.meat_meals_count == len(meat_dinners)

    def test_the_meat_limit_belongs_to_the_vegetarian(self):
        table = _study_table()
        everyone = {LIZA, JOHN, MIRANDA, AUDIT}
        diet = {"meat_limit_from_diet": True, "meat_limit_explicit": False}

        assert meat_limit_holders(table, diet) == {AUDIT}
        assert meat_limit_holders(table, {"meat_limit_from_diet": False}) == everyone
        assert meat_limit_holders(table, {**diet, "meat_limit_explicit": True}) == everyone
        assert meat_limit_holders(table, diet, stated_diet=["vegetarian"]) == everyone
        assert meat_limit_holders({}, diet) == set()


class TestTheWeekSaysSo:

    def _explained(self, offline):
        profile = _study_table()
        entries, env = _week(profile)
        return entries, build_weekly_explainability(
            entries, profile, selection_events=env.selection_events,
        )

    def test_the_ledger_says_one_dish_for_everyone_was_not_possible(self, offline):
        _entries, explained = self._explained(offline)

        [row] = [r for r in explained["constraints_applied"] if r.get("key") == SPLIT_KEY]
        assert row["status"] == "relaxed"
        assert "for 7 meal(s)" in row["detail"]
        assert "Monday dinner (Liza: Lamb roast" in row["detail"]
        assert "John, Miranda and audit-base: Lentil dal" in row["detail"]

    def test_the_reply_is_told_it_was_not_honoured(self, offline):
        from services.transparency import split_ledger

        _entries, explained = self._explained(offline)
        _honoured, not_honoured = split_ledger(explained["constraints_applied"], limit=20)

        assert "one dish for the whole table" in not_honoured

    def test_each_plate_says_whose_it_is(self, offline):
        entries, _explained = self._explained(offline)

        first, second = _dinners(entries, 1)
        assert first["recipe"]["match_reasons"][0] == {"kind": "diner", "label": "just for Liza"}
        assert second["recipe"]["match_reasons"][0] == {
            "kind": "diner", "label": "just for John, Miranda and audit-base",
        }
        breakfast = next(e for e in entries if e["meal_type"] == "breakfast")
        assert all(not r["label"].startswith("just for") for r in breakfast["recipe"]["match_reasons"])

    def test_the_chip_speaks_the_readers_language(self, offline):
        import reply_language

        entries, _env = _week(_study_table())
        token = reply_language.use("sl")
        try:
            build_weekly_explainability(entries, _study_table())
        finally:
            reply_language.reset(token)

        assert _dinners(entries, 1)[0]["recipe"]["match_reasons"][0]["label"] == "samo za: Liza"

    def test_no_meat_row_is_broken_by_the_others_lamb(self, offline):
        _entries, explained = self._explained(offline)

        assert not [
            r for r in explained["constraints_applied"]
            if "meat" in r["constraint"] and r["status"] != "satisfied"
        ]

    def test_the_weeks_summary_mentions_it(self, offline):
        _entries, explained = self._explained(offline)

        assert "No recipe suited everyone at the table for 7 meal(s)" in explained["reasoning"]

    def test_calories_in_the_metrics_are_the_session_members(self, offline):
        _entries, explained = self._explained(offline)

        totals = explained["metrics"]["nutrition"]["weekly_totals"]
        assert totals["kcal"] == pytest.approx(7 * (350 + 550 + 700))

    def test_a_reloaded_plan_explains_itself_without_the_events(self, offline):
        profile = _study_table()
        entries, _env = _week(profile)
        facts = split_facts(entries, profile)

        assert len(facts) == 7
        assert facts[0]["groups"][0] == {"names": ["Liza"], "titles": [facts[0]["groups"][0]["titles"][0]]}


class TestTheVerifierAgrees:

    def test_the_weekly_check_passes_the_split_week(self, offline):
        from models.plan_brief import PlanBrief
        from services.plan_verifier import verify
        from services.weekly_plan_service import _as_meal_plan

        profile = _study_table()
        entries, _env = _week(profile)
        enrichment = {
            e["recipe"]["recipe_id"]: type("R", (), {
                "diet_tags": e["recipe"].get("tags") or ["omnivore"], "allergens": [],
            })()
            for e in entries
        }
        report = verify(_as_meal_plan(entries), PlanBrief.build(profile).to_requested(), enrichment)

        assert report.get("allergens").status == "passed"
        assert report.get("diet").status == "passed"
        assert report.get("dislikes").status == "passed"

    def test_the_api_keeps_whose_plate_it_is(self, offline):
        from routers.foodchat_router import WeeklyMealPlanEntryResponse

        entries, _env = _week(_study_table())

        rows = [WeeklyMealPlanEntryResponse(**e) for e in _dinners(entries, 3)]
        assert [r.eaten_by for r in rows] == [[LIZA], [JOHN, MIRANDA, AUDIT]]


# ═════════════════════════════════════════════════════════════════════════
# How the table is divided
# ═════════════════════════════════════════════════════════════════════════

class TestHowTheTableIsDivided:

    def _parts(self, *diners):
        return HouseholdContext.from_profile(_household(*diners)).split_partitions()

    def test_the_diner_with_most_rules_is_moved_first(self):
        parts = self._parts(LIZA_P, JOHN_P, MIRANDA_P, AUDIT_P)

        assert [[g.names for g in p] for p in parts] == [
            [("Liza",), ("John", "Miranda", "audit-base")],
            [("Liza", "John", "Miranda"), ("audit-base",)],
            [("Liza", "audit-base"), ("John", "Miranda")],
        ]

    def test_the_session_members_group_is_always_first(self):
        for first, second in self._parts(LIZA_P, JOHN_P, MIRANDA_P, AUDIT_P):
            assert first.session_member and not second.session_member

    def test_a_group_carries_the_union_of_its_rules_but_no_allergies(self):
        first, second = self._parts(LIZA_P, JOHN_P, MIRANDA_P, AUDIT_P)[1]

        assert first.diet == () and first.dislikes == ("chickpeas", "lentils", "tofu")
        assert second.diet == ("vegetarian",) and second.dislikes == ()
        assert first.members == (LIZA, JOHN, MIRANDA)

    def test_two_kinds_of_diner_make_one_partition(self):
        assert len(self._parts(LIZA_P, AUDIT_P)) == 1

    def test_diners_who_differ_only_in_allergies_cannot_be_helped(self):
        assert self._parts(JOHN_P, MIRANDA_P) == []

    def test_a_label_that_filters_nothing_is_not_a_difference(self):
        assert self._parts(JOHN_P, ("Mo", "m-mo", {"diet": ["flexitarian"]})) == []

    def test_a_solo_table_has_none(self):
        assert HouseholdContext.build({"diet": ["vegan"]}).split_partitions() == []

    def test_a_diner_without_a_member_id_means_no_split(self):
        merged = ProfileService.merge_profiles(
            {"member_id": LIZA, "food_dislikes": ["tofu"]}, [{"diet": ["vegetarian"]}],
            ["Liza", "Sam"], member_ids=[LIZA, ""],
        )

        assert HouseholdContext.from_profile(merged).split_partitions() == []

    def test_at_most_the_limit(self):
        household = HouseholdContext.from_profile(_household(LIZA_P, JOHN_P, AUDIT_P))

        assert len(household.split_partitions(limit=1)) == 1


# ═════════════════════════════════════════════════════════════════════════
# The planner's choice inside a split
# ═════════════════════════════════════════════════════════════════════════

class TestHowEachGroupsDishIsChosen:

    def test_the_eaters_own_likes_decide(self, offline):
        """Two meat dinners for Liza, equal on everything the table's scorer
        sees; Liza's own like of rosemary picks one."""
        table = _household(
            ("Liza", LIZA, {"food_likes": ["rosemary"],
                            "food_dislikes": ["lentils", "chickpeas", "tofu"]}),
            AUDIT_P,
        )
        space = RecipeActionSpace(table, additional_diet=[], pantry=())
        groups = space.split_options("dinner", {"day": 1})
        lizas_pool = groups[0][1]
        lizas_pool[:] = [
            {"recipe_id": "a", "recipe_title": "Plain lamb", "recipe_ingredients": "lamb"},
            {"recipe_id": "b", "recipe_title": "Herb lamb", "recipe_ingredients": "lamb, rosemary"},
        ]
        env = WeeklyMealPlanEnv(table, space, RewardCalculator())
        env.reset()
        for seed in range(10):
            random.seed(seed)
            action = WeeklyPlanner(env)._split_meal(
                {"day": 1, "meal_type": "dinner"}, lambda c: 0.0, 21,
            )
            assert action["plates"][0]["recipe_id"] == "b"

    def test_the_two_dishes_are_never_the_same_recipe(self, offline):
        table = _household(LIZA_P, AUDIT_P)
        space = RecipeActionSpace(table, additional_diet=[], pantry=())
        env = WeeklyMealPlanEnv(table, space, RewardCalculator())
        env.reset()
        shared = {"recipe_id": "s", "recipe_title": "Rice", "recipe_ingredients": "rice"}
        groups = space.split_options("dinner", {"day": 1})
        groups[0][1][:] = [shared]
        groups[1][1][:] = [dict(shared)]

        assert WeeklyPlanner(env)._split_meal({"day": 1, "meal_type": "dinner"}, lambda c: 0.0, 21) is None

    def test_only_the_session_members_group_pays_the_calorie_budget(self, offline):
        """Fair share is 2000 kcal/7 days/3 meals... minus nothing yet; a
        4000 kcal dish is far over it. Liza's group avoids it, the others'
        group, whose calories are not tracked, is indifferent."""
        table = _household(LIZA_P, AUDIT_P)
        space = RecipeActionSpace(table, additional_diet=[], pantry=())
        env = WeeklyMealPlanEnv(table, space, RewardCalculator())
        env.reset()
        groups = space.split_options("dinner", {"day": 1})
        heavy = {"recipe_id": "h", "recipe_title": "Feast", "recipe_ingredients": "lamb",
                 "nutrition": {"kcal": 4000.0}}
        light = {"recipe_id": "l", "recipe_title": "Stew", "recipe_ingredients": "lamb",
                 "nutrition": {"kcal": 500.0}}
        groups[0][1][:] = [heavy, light]
        picks = set()
        for seed in range(12):
            random.seed(seed)
            action = WeeklyPlanner(env)._split_meal({"day": 1, "meal_type": "dinner"}, lambda c: 0.0, 21)
            picks.add(action["plates"][0]["recipe_id"])
        assert picks == {"l"}

    def test_the_split_action_is_the_session_members_meal_on_top(self):
        from models.household import DinerGroup

        mine = DinerGroup((LIZA,), ("Liza",), (), (), True)
        theirs = DinerGroup((AUDIT,), ("audit-base",), ("vegetarian",), (), False)
        action = RecipeActionSpace.split_action([
            (mine, {"recipe_id": "m1", "recipe_title": "Lamb", "recipe_ingredients": "lamb",
                    "nutrition": {"kcal": 700.0}, "tags": []}),
            (theirs, {"recipe_id": "v1", "recipe_title": "Dal", "recipe_ingredients": "lentils",
                      "nutrition": {"kcal": 450.0}, "tags": ["vegetarian"]}),
        ])

        assert (action["recipe_id"], action["nutrition"]) == ("m1", {"kcal": 700.0})
        assert action["meal_ingredients"] == "lamb ; lentils"
        assert [p["eaten_by"] for p in action["plates"]] == [[LIZA], [AUDIT]]
        assert [p["role"] for p in action["plates"]] == ["main", "main"]


# ═════════════════════════════════════════════════════════════════════════
# Nothing else changes
# ═════════════════════════════════════════════════════════════════════════

class TestNothingElseChanges:

    def test_a_slot_the_table_can_share_never_reaches_the_split(self, offline, monkeypatch):
        """Without Liza's dislikes there is a dinner for everyone."""
        def refuse(*args, **kwargs):
            raise AssertionError("split_options must not be asked")

        monkeypatch.setattr(RecipeActionSpace, "split_options", refuse)
        table = _household(("Liza", LIZA, {"food_likes": ["lamb"]}), JOHN_P, MIRANDA_P, AUDIT_P)
        entries, env = _week(table)

        assert len(entries) == 21
        assert all("eaten_by" not in e for e in entries)
        assert not [e for e in env.selection_events if e["type"].startswith("split")]

    def test_a_shared_week_is_the_same_week_as_before(self, offline, monkeypatch):
        """Same seed, same week, with the split path present or removed."""
        table = _household(("Liza", LIZA, {}), JOHN_P, AUDIT_P)
        with_split, _ = _week(table, seed=3)

        monkeypatch.delattr(RecipeActionSpace, "split_options")
        without_split, _ = _week(table, seed=3)

        assert with_split == without_split

    def test_a_solo_plan_still_fails_and_fetches_nothing_more(self, offline):
        solo = {"member_id": LIZA, "diet": ["vegetarian"], "preferences": [],
                "food_dislikes": ["lentils", "chickpeas", "tofu"], "plan_parameters": {}}

        with pytest.raises(PlanGenerationError) as failed:
            _week(solo)
        assert failed.value.meal_type == "dinner"
        assert not [c for c in offline if c["slots"] == ("dinner",)]

    def test_a_solo_session_with_a_household_of_one_still_fails(self, offline):
        solo = _household(("Liza", LIZA, {"diet": ["vegetarian"],
                                          "food_dislikes": ["lentils", "chickpeas", "tofu"]}))

        with pytest.raises(PlanGenerationError):
            _week(solo)

    def test_a_table_that_differs_only_in_allergies_still_fails(self, offline):
        table = _household(
            ("Liza", LIZA, {"diet": ["vegetarian"], "food_dislikes": ["lentils", "chickpeas", "tofu"]}),
            ("Sam", "m-sam", {"diet": ["vegetarian"], "food_dislikes": ["lentils", "chickpeas", "tofu"],
                              "allergies": ["milk"]}),
        )

        with pytest.raises(PlanGenerationError):
            _week(table)
        assert not [c for c in offline if c["slots"] == ("dinner",)]

    def test_a_table_no_partition_can_feed_still_fails(self, offline):
        """Sam is vegan, and the corpus has no vegan dinner at all."""
        table = _household(("Liza", LIZA, {}), ("Sam", "m-sam", {"diet": ["vegan"]}))

        with pytest.raises(PlanGenerationError):
            _week(table)

    def test_a_multi_plate_week_is_not_split(self, offline):
        from models.plan_spec import PlanSpec

        table = _study_table()
        spec = PlanSpec.from_spec({"num_days": 7, "meals": ["breakfast", "lunch", "dinner"],
                                   "plates": {"dinner": ["main", "side"]}})
        space = RecipeActionSpace(table, additional_diet=[], pantry=(), spec=spec)

        assert space.multi_plate
        assert space.split_options("dinner", {"day": 1}) is None

    def test_an_action_space_without_splitting_fails_as_before(self):
        class _Space:
            selection_events: list = []

            def get_candidate_actions(self, meal_type, state):
                return []

        env = WeeklyMealPlanEnv(_study_table(), _Space(), RewardCalculator())

        with pytest.raises(PlanGenerationError):
            WeeklyPlanner(env).generate_full_plan(user_query="x")

    def test_a_split_dinner_is_never_tomorrows_leftover_lunch(self, offline):
        table = _study_table(plan_parameters={"repeat_meals": "leftovers"})
        entries, _env = _week(table)

        dinner_ids = {e["recipe"]["recipe_id"] for e in entries if e["meal_type"] == "dinner"}
        lunches = [e for e in entries if e["meal_type"] == "lunch"]
        assert not [e for e in lunches if e["recipe"]["recipe_id"] in dinner_ids]
        assert not [e for e in lunches if e["recipe"].get("leftover_of")]

    def test_an_unsplit_weeks_explanation_has_no_split_in_it(self, offline):
        profile = _household(("Liza", LIZA, {}), JOHN_P, AUDIT_P)
        entries, env = _week(profile)
        explained = build_weekly_explainability(entries, profile, selection_events=env.selection_events)

        assert not [r for r in explained["constraints_applied"] if r.get("key") == SPLIT_KEY]
        assert "suited everyone" not in explained["reasoning"]
        assert all(
            not r["label"].startswith("just for")
            for e in entries for r in e["recipe"].get("match_reasons") or []
        )
        assert all(plate_eaten_by(e) == () for e in entries)


# ═════════════════════════════════════════════════════════════════════════
# The whole weekly turn
# ═════════════════════════════════════════════════════════════════════════

class TestTheWholeWeeklyTurn:
    """`WeeklyPlanService.process_message` end to end: planning, enrichment,
    verification, storage, the reply's facts and a reload — with the same
    fake RecipeWrangler, a fake reply writer and no feedback."""

    def _service(self, session_service):
        import importlib

        wps = importlib.import_module("services.weekly_plan_service")
        svc = wps.WeeklyPlanService.__new__(wps.WeeklyPlanService)
        svc.session_service = session_service
        svc.reward_calculator = RewardCalculator()

        class NoSignals:
            def get_signals(self, member_id):
                return type("S", (), {"downvoted_recipe_ids": [], "history_text": ""})()

        class EchoWriter:
            def write(self, facts, content, fallback=""):
                self.facts = facts
                return fallback or "ok"

        svc.seed_service = None
        svc.feedback_service = NoSignals()
        svc.response_writer = EchoWriter()
        return svc

    def _turn(self, session_service, profile):
        session = session_service.create_session(LIZA, profile)
        svc = self._service(session_service)
        random.seed(11)
        reply, plan = svc.process_message(session.session_id, "plan our week")
        return session, svc, reply, plan

    def test_a_week_that_used_to_fail_is_planned_stored_and_explained(
        self, offline, session_service,
    ):
        session, svc, _reply, plan = self._turn(session_service, _study_table())

        assert plan is not None
        assert len(plan.entries) == 28, "21 meals, 7 of them with a second dish"
        dinners = [e for e in plan.entries if e["meal_type"] == "dinner"]
        assert {tuple(e["eaten_by"]) for e in dinners} == {(LIZA,), (JOHN, MIRANDA, AUDIT)}

        facts = svc.response_writer.facts
        assert "one dish for the whole table" in facts["constraints_not_honored"]
        assert "No recipe suited everyone" in facts["week_summary"]
        assert facts["verified_problems"] == []
        # The verifier really ran, and passed each plate for its own eaters.
        measured = {r.get("code"): r["status"] for r in plan.constraints_applied if r.get("code")}
        assert measured["allergens.clear"] == "satisfied"
        assert measured["diet.all"] == "satisfied"
        assert measured["dislikes.clear"] == "satisfied"

    def test_the_split_survives_a_reload_and_reaches_the_api(self, offline, session_service):
        from routers.foodchat_router import WeeklyMealPlanResponse
        from services.session_service import SessionService

        session, _svc, _reply, plan = self._turn(session_service, _study_table())
        restored = SessionService().get_session(session.session_id).get_current_weekly_plan()

        assert [e.get("eaten_by") for e in restored.entries] == [
            e.get("eaten_by") for e in plan.entries
        ]
        response = WeeklyMealPlanResponse.from_weekly_meal_plan(restored)
        assert sum(1 for e in response.entries if e.eaten_by) == 14

    def test_a_table_that_can_share_gets_the_week_it_always_got(self, offline, session_service):
        _session, svc, _reply, plan = self._turn(
            session_service,
            _household(("Liza", LIZA, {"food_likes": ["lamb"]}), JOHN_P, MIRANDA_P, AUDIT_P),
        )

        assert len(plan.entries) == 21
        assert all("eaten_by" not in e for e in plan.entries)
        assert "one dish for the whole table" not in svc.response_writer.facts["constraints_not_honored"]

    def test_a_table_no_split_can_feed_gets_the_same_answer_as_before(
        self, offline, session_service,
    ):
        _session, _svc, reply, plan = self._turn(
            session_service, _household(("Liza", LIZA, {}), ("Sam", "m-sam", {"diet": ["vegan"]})),
        )

        assert plan is None
        assert reply.startswith("I couldn't build the full week — I found no recipes for dinner")
