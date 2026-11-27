"""How good a dish is for one diner, and who could be served something else.

Phase 0 of `HOUSEHOLD_SPLIT_SLOTS_PLAN.md`. Satisfy-all reads one merged
profile, which can say a dish is safe for the table but not whether it is any
good for Liza. These tests pin the per-diner pieces a split slot (and any
later fairness strategy) is built from:

* `diner_utility`: favourites, downvotes and likes from the diner's OWN
  record, with like credit that does not reward whoever lists the most likes;
* `sacrifice`: what the shared dish costs a diner;
* `candidate_subgroups`: who could eat something else, never on an allergy;
* `refresh_merged_tastes`: the merged likes and dislikes stay derived from the
  diners when a memory changes one of them mid-session.

LLM-free, like every unit test here.
"""

from __future__ import annotations

import sys

import pytest

sys.path.insert(0, "src")

from models.household import (  # noqa: E402
    HOUSEHOLD_FAVORITES_KEY, DinerProfile, DinerTaste, HouseholdContext,
    Subgroup, diner_utility, sacrifice,
)
from models.recipe import CandidateRecipe  # noqa: E402
from models.session import MealCourse  # noqa: E402
from services.profile_service import ProfileService  # noqa: E402

# The household of the 2026-11-12 study.
LIZA = {"member_id": "m-liza", "allergies": ["peanut"],
        "food_likes": ["lamb", "milk", "cheese", "yogurt", "greek"]}
JOHN = {"member_id": "m-john", "allergies": ["crustacean_shellfish", "molluscs"]}
MIRANDA = {"member_id": "m-miranda", "diet": ["flexitarian"], "allergies": ["milk"]}
AUDIT = {"member_id": "m-audit", "diet": ["vegetarian"], "allergies": ["peanut"],
         "food_likes": ["lentils"]}


def _table(*diners):
    names = [name for name, _ in diners]
    profiles = [dict(profile) for _, profile in diners]
    return ProfileService.merge_profiles(
        profiles[0], profiles[1:], names,
        member_ids=[p.get("member_id", "") for p in profiles],
    )


def _household(*diners) -> HouseholdContext:
    return HouseholdContext.from_profile(_table(*diners))


def _dish(recipe_id="r-1", title="", ingredients=""):
    return {"recipe_id": recipe_id, "recipe_title": title, "recipe_ingredients": ingredients}


def _diner(likes=(), **over):
    return DinerProfile(food_likes=list(likes), **over)


class TestHowGoodADishIsForOneDiner:

    def test_a_favourite_outweighs_any_number_of_liked_ingredients(self):
        diner = _diner(["lamb", "mint"])
        taste = DinerTaste(favorites=frozenset({"r-fav"}))

        favourite = diner_utility(diner, _dish("r-fav", "Plain rice"), taste)
        liked = diner_utility(diner, _dish("r-2", "Lamb with mint"), taste)

        assert favourite == pytest.approx(1.0)
        assert liked == pytest.approx(0.5)

    def test_a_downvote_cancels_a_favourite(self):
        taste = DinerTaste(favorites=frozenset({"r-1"}), downvoted=frozenset({"r-1"}))

        assert diner_utility(_diner(), _dish("r-1"), taste) == pytest.approx(0.0)

    def test_a_downvoted_dish_scores_below_an_unremarkable_one(self):
        taste = DinerTaste(downvoted=frozenset({"r-1"}))

        assert diner_utility(_diner(), _dish("r-1"), taste) < diner_utility(_diner(), _dish("r-2"), taste)

    def test_no_taste_means_no_favourite_or_downvote_signal(self):
        assert diner_utility(_diner(), _dish("r-1", "Toast")) == 0.0

    def test_a_diner_with_no_likes_is_indifferent_rather_than_unhappy(self):
        assert diner_utility(_diner(), _dish("r-1", "Lamb stew", "lamb")) == 0.0


class TestALongLikeListDoesNotCaptureThePlan:
    """The merged scorer adds +1 per matched like, so Liza (five likes) beat
    audit-base (one) on almost every slot. Per-diner credit saturates."""

    def test_one_match_is_full_credit_for_a_diner_with_one_like(self):
        diner = _diner(["lentils"])

        assert diner_utility(diner, _dish(ingredients="red lentils")) == pytest.approx(0.5)

    def test_one_match_is_half_credit_for_a_diner_with_many_likes(self):
        diner = _diner(["lamb", "mint", "cheese", "greek", "olives"])

        assert diner_utility(diner, _dish(ingredients="lamb")) == pytest.approx(0.25)

    def test_two_matches_are_full_credit_and_more_add_nothing(self):
        diner = _diner(["lamb", "mint", "cheese", "greek", "olives"])

        two = diner_utility(diner, _dish(ingredients="lamb, mint"))
        four = diner_utility(diner, _dish(ingredients="lamb, mint, cheese, olives"))

        assert two == pytest.approx(0.5) and four == pytest.approx(0.5)

    def test_the_most_any_like_list_can_earn_is_the_same(self):
        few = _diner(["lentils"])
        many = _diner(["lamb", "mint", "cheese", "greek", "olives"])

        assert diner_utility(few, _dish(ingredients="lentils")) == diner_utility(
            many, _dish(ingredients="lamb, mint, cheese")
        )


class TestALikeIsMatchedTheWayTheChipsMatchIt:

    def test_coconut_milk_is_not_milk(self):
        assert diner_utility(_diner(["milk"]), _dish(ingredients="coconut milk, chickpeas")) == 0.0

    def test_a_word_inside_another_word_is_not_a_match(self):
        assert diner_utility(_diner(["ham"]), _dish(ingredients="graham flour")) == 0.0

    def test_plural_and_singular_match(self):
        assert diner_utility(_diner(["lentil"]), _dish(ingredients="lentils")) == pytest.approx(0.5)

    def test_the_title_counts(self):
        """"Greek-style meatball tray bake" is evidence for a diner who likes greek."""
        assert diner_utility(_diner(["greek"]), _dish(title="Greek-style meatballs")) == pytest.approx(0.5)

    def test_the_chips_still_say_what_they_said(self):
        from services.transparency import match_reasons

        profile = {"food_likes": ["milk", "lentils"]}

        assert match_reasons("r-1", "coconut milk, red lentils", profile, set()) == [
            {"kind": "profile", "label": "you like lentils"},
        ]


class TestEveryCandidateShapeIsRead:

    def test_a_composed_weekly_action_is_read_across_every_plate(self):
        action = {"recipe_id": "r-1", "recipe_title": "Rice",
                  "recipe_ingredients": "rice", "meal_ingredients": "rice ; lentil salad"}

        assert diner_utility(_diner(["lentils"]), action) == pytest.approx(0.5)

    def test_a_candidate_recipe(self):
        recipe = CandidateRecipe(recipe_id="r-1", title="Dal", ingredients="lentils", directions="")

        assert diner_utility(_diner(["lentils"]), recipe) == pytest.approx(0.5)

    def test_a_meal_course(self):
        course = MealCourse(recipe_id="r-1", title="Dal", ingredients="lentils", directions="")
        taste = DinerTaste(favorites=frozenset({"r-1"}))

        assert diner_utility(_diner(), course, taste) == pytest.approx(1.0)


class TestALikeTheTableSetAsideStillCountsForItsOwner:

    def test_liza_still_wants_lamb_beside_a_vegetarian(self):
        household = _household(("Liza", LIZA), ("audit-base", AUDIT))
        merged_likes = household.table_likes()[0]

        assert "lamb" not in merged_likes
        assert diner_utility(household.primary, _dish(ingredients="lamb shoulder")) > 0


class TestWhatTheSharedDishCostsADiner:

    def test_the_best_alternative_minus_the_shared_dish(self):
        liza = _diner(["lamb", "greek"])
        shared = _dish("r-s", "Vegetable soup", "carrot")
        alternatives = [_dish("r-a", "Lamb stew", "lamb"), _dish("r-b", "Greek lamb", "lamb")]

        assert sacrifice(liza, shared, alternatives) == pytest.approx(0.5)

    def test_never_negative_when_the_shared_dish_is_the_best(self):
        liza = _diner(["lamb"])

        assert sacrifice(liza, _dish(ingredients="lamb"), [_dish(ingredients="rice")]) == 0.0

    def test_nothing_to_give_up_costs_nothing(self):
        assert sacrifice(_diner(["lamb"]), _dish(), []) == 0.0

    def test_favourites_count(self):
        taste = DinerTaste(favorites=frozenset({"r-fav"}))

        assert sacrifice(_diner(), _dish("r-s"), [_dish("r-fav")], taste) == pytest.approx(1.0)


class TestEachDinersOwnSignals:

    def _profile(self, **over):
        profile = _table(("Liza", LIZA), ("John", JOHN), ("Miranda", MIRANDA))
        profile["favorite_recipe_ids"] = ["r-liza"]
        profile[HOUSEHOLD_FAVORITES_KEY] = {"r-john": ["John"], "r-both": ["John", "Miranda"]}
        profile.update(over)
        return profile

    def test_favourites_are_kept_apart_per_diner(self):
        profile = self._profile()
        tastes = HouseholdContext.from_profile(profile).tastes(profile)

        assert tastes["m-liza"].favorites == {"r-liza"}
        assert tastes["m-john"].favorites == {"r-john", "r-both"}
        assert tastes["m-miranda"].favorites == {"r-both"}

    def test_a_declined_favourites_offer_carries_no_weight(self):
        """Declining empties `favorite_recipe_ids` on the session profile."""
        profile = self._profile(favorite_recipe_ids=[])
        tastes = HouseholdContext.from_profile(profile).tastes(profile)

        assert tastes["m-liza"].favorites == frozenset()

    def test_downvotes_are_whose_vote_it_was(self):
        profile = self._profile()
        tastes = HouseholdContext.from_profile(profile).tastes(
            profile, downvoted={"m-miranda": ["r-9"]},
        )

        assert tastes["m-miranda"].downvoted == {"r-9"}
        assert tastes["m-liza"].downvoted == frozenset()

    def test_downvotes_are_fetched_per_diner(self):
        from services.feedback_service import FeedbackSignals, downvotes_by_diner

        class _Feedback:
            def get_signals(self, member_id):
                return FeedbackSignals(downvoted_recipe_ids=[f"down-{member_id}"])

        votes = downvotes_by_diner(_Feedback(), self._profile())

        assert votes == {
            "m-liza": ["down-m-liza"], "m-john": ["down-m-john"],
            "m-miranda": ["down-m-miranda"],
        }

    def test_no_household_no_downvotes(self):
        from services.feedback_service import downvotes_by_diner

        assert downvotes_by_diner(object(), {"allergies": []}) == {}


class TestWhoCouldBeServedSomethingElse:

    def test_a_vegetarian_keeps_the_shared_dish_and_the_others_could_have_lamb(self):
        household = _household(
            ("Liza", LIZA), ("John", JOHN), ("Miranda", MIRANDA), ("audit-base", AUDIT),
        )

        assert household.candidate_subgroups() == [Subgroup(
            members=("m-liza", "m-john", "m-miranda"),
            names=("Liza", "John", "Miranda"),
            held_by=("audit-base",),
            restrictions=(("diet", "vegetarian"),),
            likes=("lamb",),
        )]

    def test_an_allergy_never_splits_the_table(self):
        """Liza's milk, cheese and yogurt are blocked by Miranda's allergy.
        Two dishes from one kitchen are a cross-contact risk."""
        household = _household(("Liza", LIZA), ("Miranda", MIRANDA))

        assert household.table_likes()[1], "the likes are set aside"
        assert household.candidate_subgroups() == []

    def test_a_dislike_can_split_the_table(self):
        household = _household(
            ("Liza", {"food_likes": ["mushrooms"]}), ("Tom", {"food_dislikes": ["mushrooms"]}),
            ("Anna", {}),
        )

        [group] = household.candidate_subgroups()
        assert group.names == ("Liza", "Anna")
        assert group.held_by == ("Tom",)
        assert group.restrictions == (("dislike", "mushrooms"),)

    def test_likes_needing_the_same_subgroup_are_pooled(self):
        household = _household(
            ("Liza", {"food_likes": ["lamb", "beef"]}), ("Sam", {"diet": ["vegetarian"]}),
        )

        [group] = household.candidate_subgroups()
        assert group.likes == ("lamb", "beef")

    def test_the_subgroup_recovering_the_most_likes_comes_first(self):
        household = _household(
            ("Liza", {"food_likes": ["mushrooms", "lamb", "beef"]}),
            ("Tom", {"food_dislikes": ["mushrooms"]}),
            ("Sam", {"diet": ["vegetarian"]}),
        )

        groups = household.candidate_subgroups()
        assert [g.likes for g in groups] == [("lamb", "beef"), ("mushrooms",)]
        assert len(household.candidate_subgroups(limit=1)) == 1

    def test_a_liker_whose_own_profile_rules_it_out_gets_no_subgroup(self):
        """Sam is vegetarian and likes salmon: their own profile disagrees with
        itself, and serving salmon to Liza would not serve Sam."""
        household = _household(
            ("Liza", {}), ("Sam", {"diet": ["vegetarian"], "food_likes": ["salmon"]}),
            ("Tom", {"food_dislikes": ["salmon"]}),
        )

        assert household.candidate_subgroups() == []

    def test_a_table_whose_restrictions_cost_nobody_a_like_has_none(self):
        household = _household(("Liza", {"food_likes": ["rice"]}), ("Sam", {"diet": ["vegetarian"]}))

        assert household.candidate_subgroups() == []

    def test_a_solo_table_has_none(self):
        household = HouseholdContext.build({"food_likes": ["lamb"]})

        assert household.candidate_subgroups() == []


class _Sessions:
    def persist_profile(self, session_id):
        pass


def _session(profile):
    return type("S", (), {"session_id": "s-1", "member_id": "m-liza", "user_profile": profile})()


def _memory_service(candidates=()):
    from services.memory_service import MemoryService

    class _Extractor:
        def extract(self, message):
            return [dict(c) for c in candidates]

    service = MemoryService.__new__(MemoryService)
    service.extractor = _Extractor()
    service.session_service = _Sessions()
    return service


class TestTheTablesTastesFollowAMidSessionChange:
    """`like_conflicts` used to be computed only when the diners were chosen
    (CHANGES.md 2026-11-12, "Not done here")."""

    def test_an_allergy_learned_about_another_diner_sets_a_like_aside(self):
        session = _session(_table(("Liza", {"food_likes": ["cheese", "rice"]}), ("Miranda", {})))
        _memory_service([{
            "kind": "allergy_hint", "value": "milk", "subject": "Miranda",
            "statement": "…", "evidence": "", "confidence": "high",
        }]).suggest(session, "Miranda is allergic to milk")
        profile = session.user_profile

        assert profile["food_likes"] == ["rice"]
        assert [(c["like"], c["blocked_by"], c["members"]) for c in profile["like_conflicts"]] == [
            ("cheese", "allergy", ["Miranda"]),
        ]

    def test_a_like_the_member_accepts_beside_a_vegetarian_is_set_aside(self):
        session = _session(_table(("Liza", {}), ("Sam", {"diet": ["vegetarian"]})))
        _memory_service()._apply_to_session_profile(session, "like", "lamb")
        profile = session.user_profile

        assert "lamb" not in profile["food_likes"]
        assert profile["like_conflicts"][0]["like"] == "lamb"
        assert "lamb" in HouseholdContext.from_profile(profile).primary.food_likes

    def test_liking_something_does_not_remove_another_diners_dislike(self):
        session = _session(_table(
            ("Liza", {"food_dislikes": ["olives"]}), ("Anna", {"food_dislikes": ["olives"]}),
        ))
        _memory_service()._apply_to_session_profile(session, "like", "olives")
        profile = session.user_profile

        assert "olives" in profile["food_dislikes"], "Anna still dislikes olives"
        assert "olives" not in HouseholdContext.from_profile(profile).primary.food_dislikes

    def test_a_dislike_the_member_accepts_is_still_applied(self):
        session = _session(_table(("Liza", {}), ("Anna", {})))
        _memory_service()._apply_to_session_profile(session, "dislike", "kale")

        assert "kale" in session.user_profile["food_dislikes"]

    def test_a_solo_session_is_left_as_the_memory_wrote_it(self):
        profile = ProfileService.merge_profiles({"food_likes": []}, [], ["Liza"])
        session = _session(profile)
        _memory_service()._apply_to_session_profile(session, "like", "lamb")

        assert session.user_profile["food_likes"] == ["lamb"]
