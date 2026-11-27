"""Who is at the table — the household behind a session, one member at a time.

Role
----
A session plans for one or more household members ("diners"). Until this
module existed the only record of them was the MERGED profile dict that
`ProfileService.merge_profiles` produced: one flat set of allergies, diets,
likes and dislikes. That flattening is lossy by construction — once it has
happened nothing downstream can ask "how good is this dish for Anna?", and a
group strategy other than satisfy-all cannot be expressed at all.

`HouseholdContext` keeps every diner's own profile (`DinerProfile`) beside the
strategy used to reconcile them. The merged dict is now a DERIVED VIEW
(`merged_view`), so every existing consumer — planner, weekly MDP, scorer,
ledger — keeps reading exactly the keys it read before.

Contracts
---------
* `DinerProfile.from_profile` reads the FoodChat profile dict that
  `ProfileService._map_profile` + `_attach_context` build. It copies only the
  planning-relevant fields; durable-memory bookkeeping (`memory_log`,
  `memory_optouts`), favorites and adapted recipes stay on the session
  member's profile and are NOT copied per diner.
* `diners[0]` is always the primary (session-owning) member.
* `merged_view(primary_profile)` returns a new dict; it never mutates its
  argument. Under `satisfy_all` it is byte-for-byte what `merge_profiles`
  returned before this module, plus the `household` snapshot key.
* The context is persisted INSIDE the session's profile snapshot under
  `HOUSEHOLD_KEY` (plain JSON via `model_dump`), so it is restart- and
  replica-safe with no schema change. `HouseholdContext.from_profile` reads it
  back and returns None — never raises — for sessions created before this
  existed or for a snapshot it cannot parse.
* `strategy` is a closed vocabulary (`STRATEGIES`). Only `satisfy_all` is
  implemented; the field exists so later strategies (least-misery, weekly
  fairness, split slots) are a new value and a new view, not a new model.
* `diner_utility(diner, dish, taste)` scores a dish for ONE diner from their
  own record (favourites, downvotes, likes, including likes the table set
  aside). Taste only: it assumes the dish already passed that diner's hard
  filters. `sacrifice` is what the shared dish costs a diner against the best
  dish they could have had. `candidate_subgroups` names the diners who could
  be served a separate dish, and never splits on an allergy.
  (`HOUSEHOLD_SPLIT_SLOTS_PLAN.md`, phase 0; no planner reads them yet.)
* `refresh_merged_tastes(merged)` re-derives the merged likes,
  `like_conflicts` and dislikes after a mid-session change to a diner.
* A plate may carry `eaten_by` (member ids); empty means the whole table. In
  a meal with marked plates the session member's plates come first, so every
  "first main" reader is the session member's. `session_member_share` /
  `session_member_entries` give the plates they eat, for anything that sums a
  meal for them (calories). (`HOUSEHOLD_SPLIT_SLOTS_PLAN.md`, phase 1.)

Introduced by the household-planning milestone, phase 0.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger(__name__)

# The key the context is stored under inside `session.user_profile`.
HOUSEHOLD_KEY = "household"

SATISFY_ALL = "satisfy_all"
STRATEGIES = (SATISFY_ALL,)

# Dietary-goal slug -> soft preference string. Imported lazily in
# `merged_view` to keep this model importable without the service layer.


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    return [str(v) for v in value if v is not None and str(v).strip()]


# What a food someone likes has to be free of for each diet RecipeWrangler
# filters on. Service imports are local: this model stays importable alone.

def _blocking_allergen(like: str, diner: "DinerProfile") -> Optional[str]:
    """The diner's allergen that a liked food names or contains, if any."""
    from services.candidates_client import allergen_conflict, screening_allergens

    for allergen in screening_allergens({"allergies": diner.allergies, "diet": diner.diet}):
        if allergen_conflict(like, [allergen]):
            return str(allergen)
    return None


def _blocking_diet(like: str, diner: "DinerProfile") -> Optional[str]:
    """The diner's diet that rules a liked food out, if any."""
    from services.candidates_client import DIET_FILTER, allergen_conflict, diet_tag_status
    from services.weekly_planner.day_summary import (
        FISH_KEYWORDS, POULTRY_KEYWORDS, RED_MEAT_KEYWORDS, _matches, says_meat_free,
    )

    text = str(like).lower()
    if says_meat_free(text):
        land_meat = fish = False
    else:
        land_meat = _matches(text, RED_MEAT_KEYWORDS | POULTRY_KEYWORDS)
        fish = _matches(text, FISH_KEYWORDS)
    for diet in diner.diet:
        status, tag = diet_tag_status(diet)
        if status != DIET_FILTER:
            continue
        if tag in ("vegetarian", "vegetarian_or_vegan", "vegan") and (land_meat or fish):
            return str(diet)
        if tag == "vegan" and allergen_conflict(text, ["dairy", "eggs"]):
            return str(diet)
        if tag in ("pescatarian", "pescatarian_safe") and land_meat:
            return str(diet)
        if tag == "dairy_free" and allergen_conflict(text, ["dairy"]):
            return str(diet)
        if tag == "gluten_free" and allergen_conflict(text, ["gluten"]):
            return str(diet)
        if tag == "nut_free" and allergen_conflict(text, ["nuts"]):
            return str(diet)
    return None


def _blocking_dislike(like: str, diner: "DinerProfile") -> Optional[str]:
    """The diner's dislike that a liked food names, if any ("salmon" blocks
    "smoked salmon"; "smoked salmon" does not block "salmon")."""
    from services.candidates_client import allergen_conflict

    for dislike in diner.food_dislikes:
        if allergen_conflict(like, [dislike]):
            return str(dislike)
    return None


HOUSEHOLD_FAVORITES_KEY = "household_favorites"


def table_favorites(profile: Optional[dict], own: bool = True) -> list[str]:
    """Recipe ids to float in candidate ranking: the session member's
    favourites, then the other diners'.

    ``own=False`` leaves the session member's out — they declined the
    favourites offer, and that has to keep meaning no. The other diners'
    favourites were never part of that offer: they are a ranking boost only,
    never pinned, and a boosted recipe still has to pass every hard filter.
    """
    profile = profile or {}
    ids = [str(r) for r in (profile.get("favorite_recipe_ids") or [])] if own else []
    for recipe_id in profile.get(HOUSEHOLD_FAVORITES_KEY) or {}:
        if str(recipe_id) not in ids:
            ids.append(str(recipe_id))
    return ids


class DinerProfile(BaseModel):
    """One household member's own planning profile, unmerged."""

    member_id: str = ""
    name: str = ""
    primary: bool = False

    # Identity / safety
    diet: list[str] = Field(default_factory=list)
    allergies: list[str] = Field(default_factory=list)
    # Taste
    food_likes: list[str] = Field(default_factory=list)
    food_dislikes: list[str] = Field(default_factory=list)
    # Goals and the soft strings derived from them
    dietary_goals: list[str] = Field(default_factory=list)
    preferences: list[str] = Field(default_factory=list)
    # Who they are — what an energy reference or a guideline scope needs
    calorie_target: Optional[float] = None
    sex: Optional[str] = None
    age_group: Optional[str] = None

    @field_validator(
        "diet", "allergies", "food_likes", "food_dislikes",
        "dietary_goals", "preferences", mode="before",
    )
    @classmethod
    def _listify(cls, value: Any) -> list[str]:
        return _as_list(value)

    @field_validator("calorie_target", mode="before")
    @classmethod
    def _numeric_or_none(cls, value: Any) -> Optional[float]:
        # The gateway's nutritional_preferences blob is free-form: a target
        # can arrive as 2000, "2000" or "about 2000". Unparseable is unknown.
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if number > 0 else None

    @property
    def key(self) -> str:
        """What per-diner maps are keyed by: the member id, or the lowercased
        name for a diner stored without one."""
        return self.member_id or self.name.lower()

    @classmethod
    def from_profile(
        cls, profile: dict, name: str = "", primary: bool = False,
        member_id: str = "",
    ) -> "DinerProfile":
        profile = profile or {}
        return cls(
            member_id=str(member_id or profile.get("member_id") or ""),
            name=str(name or ""),
            primary=primary,
            diet=profile.get("diet"),
            allergies=profile.get("allergies"),
            food_likes=profile.get("food_likes"),
            food_dislikes=profile.get("food_dislikes"),
            dietary_goals=profile.get("dietary_goals"),
            preferences=profile.get("preferences"),
            calorie_target=profile.get("calorie_target"),
            sex=profile.get("sex") or None,
            age_group=profile.get("age_group") or None,
        )


@dataclass(frozen=True)
class DinerTaste:
    """One diner's recipe-level signals: what they favourited and voted down."""

    favorites: frozenset = frozenset()
    downvoted: frozenset = frozenset()


@dataclass(frozen=True)
class Subgroup:
    """Diners who could be served a different dish from the rest of the table.

    ``members`` are `DinerProfile.key` values, ``names`` the same diners for
    display. ``held_by`` names the diners who would keep the shared dish.
    ``restrictions`` are the ``(blocked_by, value)`` pairs ("diet",
    "vegetarian") that took the likes away; ``likes`` are the set-aside likes
    a separate dish could bring back.
    """

    members: tuple
    names: tuple
    held_by: tuple
    restrictions: tuple
    likes: tuple


# Per-diner utility weights. A favourite outweighs any number of liked
# ingredients, and a downvote cancels a favourite: the member's own verdict on
# a recipe is stronger evidence than a word match on its ingredients.
FAVORITE_UTILITY = 1.0
LIKE_UTILITY = 0.5
DOWNVOTE_UTILITY = 1.0
# How many of a diner's likes a dish has to mention for the full like credit.
# Two, or all of them when the diner lists fewer. Dividing by the whole list
# would turn one bias into its opposite: a diner who lists ten likes would need
# five matches on one dish, and dishes rarely match more than two.
LIKES_FOR_FULL_CREDIT = 2


def _dish_text(dish: Any) -> tuple[str, str]:
    """(recipe id, title + ingredients) from a candidate in any of the shapes
    the planners pass around: a weekly action dict, a `CandidateRecipe`, a
    `MealCourse`."""
    if isinstance(dish, dict):
        recipe_id = dish.get("recipe_id", "")
        title = dish.get("recipe_title") or dish.get("title") or ""
        ingredients = (
            dish.get("meal_ingredients")
            or dish.get("recipe_ingredients")
            or dish.get("ingredients")
            or ""
        )
    else:
        recipe_id = getattr(dish, "recipe_id", "")
        title = getattr(dish, "title", "") or ""
        ingredients = getattr(dish, "ingredients", "") or ""
    return str(recipe_id or ""), f"{title} ; {ingredients}"


def diner_utility(
    diner: "DinerProfile", dish: Any, taste: Optional[DinerTaste] = None,
) -> float:
    """How good a dish is for ONE diner, from that diner's own profile.

    ``favourite (+1.0) + liked ingredients (up to +0.5) − downvoted (1.0)``.

    * Read from the diner's own record, not the merged view, so a like the
      table set aside (Liza's "lamb" beside a vegetarian) still counts for
      Liza. That is what lets a split slot see what it would give back.
    * Likes are matched with `transparency.mentions_like`, the matcher the
      like chips use, so a dish never scores as liked without a chip saying
      so (and coconut milk is still not milk).
    * Like credit saturates at `LIKES_FOR_FULL_CREDIT` matches, so whoever
      lists the most likes does not capture the plan.
    * Safety is not this function's job. It assumes the dish already passed
      the hard filters for this diner and scores taste only.
    """
    from services.transparency import mentions_like

    recipe_id, text = _dish_text(dish)
    score = 0.0
    if taste is not None and recipe_id:
        if recipe_id in taste.favorites:
            score += FAVORITE_UTILITY
        if recipe_id in taste.downvoted:
            score -= DOWNVOTE_UTILITY
    likes = [like for like in diner.food_likes if str(like).strip()]
    if likes:
        matched = sum(1 for like in likes if mentions_like(text, like))
        needed = min(len(likes), LIKES_FOR_FULL_CREDIT)
        score += LIKE_UTILITY * min(1.0, matched / needed)
    return score


def sacrifice(
    diner: "DinerProfile", shared: Any, alternatives: Iterable[Any],
    taste: Optional[DinerTaste] = None,
) -> float:
    """What eating the shared dish costs this diner, in utility.

    The best ``alternatives`` dish for them minus the shared dish, floored at
    zero. ``alternatives`` is the pool this diner could have been served from:
    the caller fetches it under the restrictions that apply to them. An empty
    pool costs nothing, since there was nothing better to give up.
    """
    best = max((diner_utility(diner, d, taste) for d in alternatives), default=None)
    if best is None:
        return 0.0
    return max(0.0, best - diner_utility(diner, shared, taste))


# --------------------------------------------------------------------------- #
# Who eats a plate (household split slots, phase 1)                           #
# --------------------------------------------------------------------------- #
#
# A plate can carry `eaten_by`: the member ids of the diners who eat it. EMPTY
# MEANS THE WHOLE TABLE, so every plan stored before this existed, and every
# plan that never splits, keeps its meaning.
#
# The ordering contract, which is what keeps every "first main" reader correct
# without passing a member id through it: in a meal some plates of which are
# not for everyone, the session member's plates come before any plate they do
# not eat. `Meal.main`, `MealPlan.from_days`, the edit service's slot lookup
# and the adapted-recipes overlay all take the first main, and by this rule
# that is the session member's.


def plate_eaten_by(plate: Any) -> tuple[str, ...]:
    """The member ids a plate is for; empty for the whole table. Reads a
    `MealCourse`, a plate dict or a weekly entry row."""
    raw = plate.get("eaten_by") if isinstance(plate, dict) else getattr(plate, "eaten_by", ())
    if isinstance(raw, str):
        raw = [raw]
    return tuple(str(m) for m in (raw or ()) if str(m).strip())


def eats(plate: Any, member_id: str) -> bool:
    """Whether this member eats this plate."""
    who = plate_eaten_by(plate)
    return not who or str(member_id) in who


def session_member_share(plates: list, member_id: str = "") -> list:
    """The plates of ONE meal that the session member eats.

    With ``member_id``, exactly the plates they eat. Without it, the ordering
    contract above decides: plates for the whole table, plus the plates of the
    first group a plate is marked for. A meal with no marked plate is returned
    whole, which is every meal today.
    """
    if member_id:
        return [p for p in plates if eats(p, member_id)]
    group = next((plate_eaten_by(p) for p in plates if plate_eaten_by(p)), ())
    return [p for p in plates if not plate_eaten_by(p) or plate_eaten_by(p) == group]


def session_member_entries(entries: list, member_id: str = "") -> list:
    """`session_member_share` over a weekly plan's flat entry rows.

    Rows are grouped into meals by ``(day, meal_idx)``, the pair every plate of
    one meal shares, and the order of the rows is kept.
    """
    meals: dict[tuple, list] = {}
    for entry in entries:
        meals.setdefault((entry.get("day"), entry.get("meal_idx")), []).append(entry)
    kept = {
        id(entry)
        for rows in meals.values()
        for entry in session_member_share(rows, member_id)
    }
    return [entry for entry in entries if id(entry) in kept]


# --------------------------------------------------------------------------- #
# Splitting a meal when no dish suits everyone (split slots, phase 2)         #
# --------------------------------------------------------------------------- #

# Partitions of the table tried for one unfillable slot. Each costs up to two
# candidate fetches, and only on a slot that would otherwise fail the plan.
MAX_SPLIT_PARTITIONS = 3

# Diets whose holders the weekly "no meat" limit belongs to.
MEAT_FREE_DIETS = frozenset({"vegetarian", "vegan"})


@dataclass(frozen=True)
class DinerGroup:
    """One side of a split meal: who eats it, and the restrictions their dish
    must meet. Allergies are not here on purpose: every dish on a household's
    plan keeps out every allergen at the table, whoever eats it."""

    members: tuple          # member ids, in diner order
    names: tuple
    diet: tuple             # normalised diet tags, the union of the members'
    dislikes: tuple         # the union of the members' dislikes
    session_member: bool    # whether the session member is in this group


def _diet_tags(diner: "DinerProfile") -> tuple:
    from services.candidates_client import normalize_diet_tags

    return tuple(sorted(str(t).lower() for t in normalize_diet_tags(list(diner.diet))))


def _signature(diner: "DinerProfile") -> tuple:
    """What a diner's own dish has to meet, allergies aside."""
    dislikes = tuple(sorted({str(d).strip().lower() for d in diner.food_dislikes if str(d).strip()}))
    return (_diet_tags(diner), dislikes)


def meat_limit_holders(profile: Optional[dict], targets: dict, stated_diet=()) -> set:
    """Member ids whose plates the weekly meat limit is counted on.

    ``targets`` are the tracker's (`WeeklyNutritionalTracker.targets`). A
    limit that comes from a vegetarian or vegan diet belongs to the diners
    who follow it: a lamb plate for the others in a split meal is not meat in
    the vegetarian's week. Any other limit (one the member set, or FoodChat's
    default) is counted on everyone's plates, as it always was. A limit the
    member set wins over the diet's, the same reading the weekly ledger
    takes. A meat-free diet stated in chat this session is taken as the
    whole table's, the way the planner applies it to every group's dish.

    Only split meals read this: a plate with no ``eaten_by`` is everyone's, so
    for an unsplit plan the answer makes no difference.
    """
    household = HouseholdContext.from_profile(profile)
    if household is None:
        return set()
    everyone = {d.key for d in household.diners}
    from_diet = bool(targets.get("meat_limit_from_diet")) and not targets.get("meat_limit_explicit")
    stated = {str(t).lower() for t in (stated_diet or ())}
    if not from_diet or stated & MEAT_FREE_DIETS:
        return everyone
    return {
        d.key for d in household.diners
        if {str(t).lower() for t in d.diet} & MEAT_FREE_DIETS
    }


def session_member_id(profile: Optional[dict]) -> str:
    """The session member's id from the household snapshot, or "" when the
    session has none (then callers fall back to the ordering contract)."""
    household = HouseholdContext.from_profile(profile)
    primary = household.primary if household is not None else None
    return primary.member_id if primary is not None else ""


class HouseholdContext(BaseModel):
    """Every diner of a session, plus how their needs are reconciled."""

    strategy: str = SATISFY_ALL
    diners: list[DinerProfile] = Field(default_factory=list)

    @field_validator("strategy")
    @classmethod
    def _known_strategy(cls, value: str) -> str:
        if value not in STRATEGIES:
            raise ValueError(
                f"Unknown household strategy {value!r}; expected one of {STRATEGIES}"
            )
        return value

    # ------------------------------------------------------------------ #
    # Construction / persistence                                          #
    # ------------------------------------------------------------------ #

    @classmethod
    def build(
        cls,
        primary: dict,
        others: Optional[list[dict]] = None,
        names: Optional[list[str]] = None,
        member_ids: Optional[list[str]] = None,
        strategy: str = SATISFY_ALL,
    ) -> "HouseholdContext":
        """Build from profile dicts. `names` / `member_ids` are
        ``[primary, *others]``; a short list yields empty values."""
        names = [str(n) for n in (names or [])]
        ids = [str(i) for i in (member_ids or [])]
        profiles = [primary, *(others or [])]
        diners = [
            DinerProfile.from_profile(
                profile,
                name=names[i] if i < len(names) else "",
                primary=(i == 0),
                member_id=ids[i] if i < len(ids) else "",
            )
            for i, profile in enumerate(profiles)
        ]
        return cls(strategy=strategy, diners=diners)

    @classmethod
    def from_profile(cls, profile: Optional[dict]) -> Optional["HouseholdContext"]:
        """The context stored on a session profile, or None when there is
        none (pre-existing sessions) or it cannot be read."""
        raw = (profile or {}).get(HOUSEHOLD_KEY)
        if not isinstance(raw, dict):
            return None
        try:
            return cls.model_validate(raw)
        except Exception as exc:  # noqa: BLE001 — a bad snapshot is "no context"
            logger.warning("Unreadable household snapshot ignored: %s", exc)
            return None

    def snapshot(self) -> dict:
        """Plain-JSON form for the session profile snapshot."""
        return self.model_dump()

    # ------------------------------------------------------------------ #
    # Reading                                                             #
    # ------------------------------------------------------------------ #

    @property
    def primary(self) -> Optional[DinerProfile]:
        return self.diners[0] if self.diners else None

    @property
    def others(self) -> list[DinerProfile]:
        return self.diners[1:]

    @property
    def names(self) -> list[str]:
        return [d.name for d in self.diners]

    @property
    def member_ids(self) -> list[str]:
        return [d.member_id for d in self.diners]

    @property
    def is_group(self) -> bool:
        """True when more than one person is eating."""
        return len(self.diners) > 1

    def eaters(self, plate: Any) -> list[DinerProfile]:
        """The diners who eat this plate: everyone, unless it is marked."""
        who = plate_eaten_by(plate)
        if not who:
            return list(self.diners)
        return [d for d in self.diners if d.key in who]

    def diner(self, key: str) -> Optional[DinerProfile]:
        """Look a diner up by member id or (case-insensitive) name."""
        needle = str(key or "").strip().lower()
        if not needle:
            return None
        for d in self.diners:
            if d.member_id.lower() == needle or d.name.lower() == needle:
                return d
        return None

    # ------------------------------------------------------------------ #
    # Mid-session changes                                                 #
    # ------------------------------------------------------------------ #

    def remember_for_primary(self, kind: str, value: str) -> bool:
        """Mirror a consented memory onto the primary diner's own profile.

        `MemoryService` writes an accepted memory to the durable profile and
        to the merged session profile. Without this the per-member record
        would go stale the moment a member said "I'm vegetarian" — the merged
        view would know and the member it is about would not. Returns whether
        anything changed. Kinds with no per-diner field are ignored.
        """
        return self.remember_for(self.primary, kind, value)

    def remember_for(self, diner: Optional[DinerProfile], kind: str, value: str) -> bool:
        """Apply one stated preference to one diner's own record.

        The general form of `remember_for_primary`: "Miranda hates mushrooms"
        is about Miranda, and belongs on her record, not the session member's.
        Returns whether anything changed.
        """
        primary = diner  # the diner being updated; name kept for the body below
        value = str(value or "").strip().lower()
        if primary is None or not value:
            return False

        def add(items: list[str]) -> bool:
            if value in [i.lower() for i in items]:
                return False
            items.append(value)
            return True

        def drop(items: list[str]) -> bool:
            kept = [i for i in items if i.lower() != value]
            changed = len(kept) != len(items)
            items[:] = kept
            return changed

        if kind in ("like", "cuisine"):
            # Both run: a like is added AND leaves the dislikes
            return any([add(primary.food_likes), drop(primary.food_dislikes)])
        if kind == "dislike":
            return any([add(primary.food_dislikes), drop(primary.food_likes)])
        if kind == "allergy_hint":
            return add(primary.allergies)
        if kind == "diet":
            # "omnivore" is the absence of a restriction, not one to keep
            # beside a real one — same rule as the durable write.
            dropped = False
            if value != "omnivore":
                before = len(primary.diet)
                primary.diet[:] = [d for d in primary.diet if d.lower() != "omnivore"]
                dropped = len(primary.diet) != before
            return any([add(primary.diet), dropped])
        if kind == "dietary_goal":
            return add(primary.dietary_goals)
        return False

    # ------------------------------------------------------------------ #
    # Derived views                                                       #
    # ------------------------------------------------------------------ #

    def _like_blocker(self, like: str, exclude: Optional[DinerProfile] = None) -> Optional[dict]:
        """What stops the table from being served something one diner likes.

        ``{"blocked_by": "allergy" | "diet" | "dislike", "value", "members"}``
        for the first reason found, strongest first, or None. ``exclude`` is
        the diner whose like it is: their own profile disagreeing with itself
        is theirs to sort out, and the solo path never comes through here.
        """
        others = [d for d in self.diners if d is not exclude]
        for reason, check in (
            ("allergy", _blocking_allergen),
            ("diet", _blocking_diet),
            ("dislike", _blocking_dislike),
        ):
            value, members = None, []
            for d in others:
                found = check(like, d)
                if found is None:
                    continue
                if value is None:
                    value = found
                if found == value and d.name and d.name not in members:
                    members.append(d.name)
            if value is not None:
                return {"blocked_by": reason, "value": value, "members": members}
        return None

    def table_likes(self) -> tuple[list[str], list[dict]]:
        """The likes the whole table can share, and the ones set aside.

        A like that somebody at the table cannot or will not eat is not a
        like of the TABLE. Left in, it steered retrieval towards dishes the
        hard filters then removed, was offered to the reconciler beside the
        allergy it contradicts (which asked the session member why "their"
        milk allergy disagreed with their liking for milk — the allergy was
        another diner's), and labelled a coconut-milk dish "you like milk".
        It stays on the diner's own record; only the merged view drops it,
        and the conflict says what was set aside and for whom:
        ``{like, liked_by, blocked_by, value, members}``.
        """
        likes: list[str] = []
        like_conflicts: list[dict] = []
        for d in self.diners:
            for like in d.food_likes:
                low = str(like).lower()
                if low in [str(seen).lower() for seen in likes]:
                    continue
                known = next((c for c in like_conflicts if c["like"].lower() == low), None)
                if known is not None:
                    if d.name and d.name not in known["liked_by"]:
                        known["liked_by"].append(d.name)
                    continue
                blocker = self._like_blocker(like, exclude=d)
                if blocker is None:
                    likes.append(like)
                    continue
                like_conflicts.append({
                    "like": like, "liked_by": [d.name] if d.name else [], **blocker,
                })
        return likes, like_conflicts

    def refresh_merged_tastes(self, merged: dict) -> None:
        """Bring a merged profile's likes and dislikes back in step with the
        diners, after a mid-session change to one of them.

        `MemoryService` edits the merged profile directly instead of
        re-running the merge, so two things went stale:

        * ``food_likes`` / ``like_conflicts`` were computed when the diners
          were chosen. "Miranda is allergic to milk", learned mid-session, left
          Liza's "milk" in the table's likes; Liza accepting "I like lamb" put
          lamb in the table's likes beside a vegetarian diner.
        * The session member saying they now like something removed it from
          the merged dislikes, which are a union. "I like olives now" took
          olives off the table's exclusions while Anna still dislikes them.

        Likes are recomputed from the diners. Dislikes only regain values a
        diner still holds: nothing else in the merged list is touched. A solo
        session is left alone; its merged profile IS the member's profile.
        """
        if not self.is_group:
            return
        merged["food_likes"], merged["like_conflicts"] = self.table_likes()
        dislikes = merged.get("food_dislikes") or []
        dislikes = [dislikes] if isinstance(dislikes, str) else list(dislikes)
        present = {str(v).lower() for v in dislikes}
        for d in self.diners:
            for value in d.food_dislikes:
                if str(value).lower() not in present:
                    dislikes.append(value)
                    present.add(str(value).lower())
        merged["food_dislikes"] = dislikes

    # ------------------------------------------------------------------ #
    # Per-diner taste (household split slots, phase 0)                    #
    # ------------------------------------------------------------------ #

    def tastes(
        self, profile: Optional[dict],
        downvoted: Optional[dict[str, Iterable[str]]] = None,
    ) -> dict[str, "DinerTaste"]:
        """Every diner's favourites and downvotes, keyed by `DinerProfile.key`.

        Favourites come from the session profile: the session member's own
        ``favorite_recipe_ids`` (emptied when they declined the favourites
        offer, so a declined favourite carries no weight here either), and
        the other diners' from ``household_favorites``, which is keyed by
        name. A diner with no name cannot be found there and gets none.

        ``downvoted`` is ``{member_id: recipe_ids}``, as
        `feedback_service.downvotes_by_diner` returns it. The merged
        downvote list cannot be used: it says a recipe is out, not whose vote
        put it out.
        """
        profile = profile or {}
        downvoted = downvoted or {}
        by_name: dict[str, set[str]] = {}
        for recipe_id, names in (profile.get(HOUSEHOLD_FAVORITES_KEY) or {}).items():
            for name in names or []:
                by_name.setdefault(str(name).lower(), set()).add(str(recipe_id))
        out: dict[str, DinerTaste] = {}
        for d in self.diners:
            if d.primary:
                favorites = {str(r) for r in (profile.get("favorite_recipe_ids") or [])}
            else:
                favorites = by_name.get(d.name.lower(), set()) if d.name else set()
            votes = downvoted.get(d.member_id, ()) if d.member_id else ()
            out[d.key] = DinerTaste(
                favorites=frozenset(favorites),
                downvoted=frozenset(str(r) for r in votes),
            )
        return out

    def candidate_subgroups(self, limit: int = 2) -> list["Subgroup"]:
        """Who could eat something else, and what they would get back.

        A subgroup exists where the union takes a like away from someone
        because of another diner's DIET or DISLIKE: the diners who can eat
        that liked food could be served a dish with it, while the diners
        whose restriction blocked it keep the shared dish. Likes that need
        the same subgroup are pooled into one `Subgroup`.

        An ALLERGY never yields a subgroup. Two dishes from one kitchen carry
        a cross-contact risk, and FoodChat cannot judge how severe an allergy
        is, so every dish on a household's plan keeps out every allergen at
        the table (`HOUSEHOLD_SPLIT_SLOTS_PLAN.md`, hard rule 3).

        Ordered by how many set-aside likes the subgroup recovers, most first;
        at most ``limit``. Empty for a solo table and for a table whose
        restrictions cost nobody a like, which is intended: without a like
        there is no evidence a different dish would be better for anyone.
        """
        if not self.is_group:
            return []
        _likes, conflicts = self.table_likes()
        groups: dict[tuple[str, ...], dict] = {}
        order: list[tuple[str, ...]] = []
        for conflict in conflicts:
            if conflict["blocked_by"] not in ("diet", "dislike"):
                continue
            like = conflict["like"]
            eaters = [d for d in self.diners if self._can_share(like, d)]
            likers = {str(n).lower() for n in conflict["liked_by"]}
            if not eaters or len(eaters) == len(self.diners):
                continue
            if likers and not any(d.name.lower() in likers for d in eaters):
                continue  # every liker is blocked by their own profile
            key = tuple(d.key for d in eaters)
            if key not in groups:
                order.append(key)
                groups[key] = {
                    "eaters": eaters,
                    "restrictions": [],
                    "likes": [],
                }
            group = groups[key]
            restriction = (conflict["blocked_by"], str(conflict["value"]))
            if restriction not in group["restrictions"]:
                group["restrictions"].append(restriction)
            if like not in group["likes"]:
                group["likes"].append(like)

        subgroups = []
        for key in order:
            group = groups[key]
            eater_keys = set(key)
            subgroups.append(Subgroup(
                members=key,
                names=tuple(d.name for d in group["eaters"]),
                held_by=tuple(d.name for d in self.diners if d.key not in eater_keys),
                restrictions=tuple(group["restrictions"]),
                likes=tuple(group["likes"]),
            ))
        # Stable: ties keep the order the conflicts were found in.
        subgroups.sort(key=lambda s: -len(s.likes))
        return subgroups[: max(int(limit), 0)]

    def split_partitions(self, limit: int = MAX_SPLIT_PARTITIONS) -> list[tuple]:
        """Ways to seat the table at two dishes, for a slot no dish suits.

        Only called when the shared pool for a slot is EMPTY, which today
        fails the whole plan. Diners are grouped by what their own dish has
        to meet: normalised diet tags and dislikes. Allergies do not count,
        because they apply to every dish at the table anyway, so diners who
        differ only in allergies can never be helped by a second dish.

        Each partition isolates one such class from the rest. The most
        restrictive class (most diet tags plus dislikes) is tried first:
        moving the diner with the most rules to their own dish leaves the
        widest choice for everyone else. Returns ``(first, second)`` pairs of
        `DinerGroup`, the session member's group first (the ordering
        contract). At most ``limit``, and none when:

        * one person is eating;
        * every diner has the same diet and dislikes (two pools would be
          the same pool);
        * a diner has no member id. A plate's eaters are recorded and
          verified by member id; a diner who cannot be named there could
          not be checked, so the slot fails as it did before.
        """
        if not self.is_group or any(not d.member_id for d in self.diners):
            return []
        classes: dict[tuple, list] = {}
        for d in self.diners:
            classes.setdefault(_signature(d), []).append(d)
        if len(classes) < 2:
            return []

        order = list(classes)
        ranked = sorted(
            order,
            key=lambda sig: (-(len(sig[0]) + len(sig[1])), order.index(sig)),
        )
        seen: set = set()
        partitions: list[tuple] = []
        for isolated in ranked:
            alone = classes[isolated]
            rest = [d for d in self.diners if d not in alone]
            key = frozenset({
                frozenset(d.key for d in alone), frozenset(d.key for d in rest),
            })
            if key in seen:
                continue
            seen.add(key)
            groups = [self._group(alone), self._group(rest)]
            groups.sort(key=lambda g: not g.session_member)
            partitions.append(tuple(groups))
            if len(partitions) >= max(int(limit), 0):
                break
        return partitions

    def _group(self, diners: list) -> DinerGroup:
        ordered = [d for d in self.diners if d in diners]
        diet: list[str] = []
        dislikes: list[str] = []
        for d in ordered:
            tags, disliked = _signature(d)
            diet += [t for t in tags if t not in diet]
            dislikes += [x for x in disliked if x not in dislikes]
        return DinerGroup(
            members=tuple(d.member_id for d in ordered),
            names=tuple(d.name for d in ordered),
            diet=tuple(diet),
            dislikes=tuple(dislikes),
            session_member=any(d.primary for d in ordered),
        )

    @staticmethod
    def _can_share(like: str, diner: "DinerProfile") -> bool:
        """Whether nothing in this diner's own profile rules the liked food out."""
        return all(
            check(like, diner) is None
            for check in (_blocking_allergen, _blocking_diet, _blocking_dislike)
        )

    def merged_view(self, primary_profile: dict) -> dict:
        """The single plan-generation profile every existing consumer reads.

        Dispatches on `strategy`; `satisfy_all` is the only one today.
        """
        merged = self._satisfy_all(primary_profile)
        merged[HOUSEHOLD_KEY] = self.snapshot()
        return merged

    def _satisfy_all(self, primary_profile: dict) -> dict:
        """One plan everybody can eat.

        Hard constraints (safety/identity) are the UNION across all diners:
        allergies, dietary groups, dislikes-as-exclusions. Soft preferences
        keep the primary member's weighting (their likes lead, other diners'
        likes follow). Everything not listed here — favorites, calorie
        target, numeric goal targets — stays the primary's.

        Goals are the delicate part. The primary member's goals keep their
        numeric targets (``nutrition_profile``, ``min_nutri_score``), because
        stacking several members' targets can empty the candidate set. Every
        other diner's goal is demoted to the soft ``preferences`` channel
        instead of being dropped, and the whole picture — whose goal, applied
        as a target or only as a signal — is recorded in
        ``goal_reconciliation`` so the plan can say so out loud.

        ``constraint_origins`` keeps the member each constraint came from, so
        the ledger can attribute "no peanuts" to the diner who is allergic
        rather than to everyone at the table.
        """
        from services.profile_service import goal_preference_strings

        merged = dict(primary_profile)
        origins: dict[str, dict[str, list[str]]] = {}

        def union(key: str) -> list:
            seen: dict[str, str] = {}
            key_origins: dict[str, list[str]] = {}
            for d in self.diners:
                for item in getattr(d, key):
                    low = str(item).lower()
                    seen.setdefault(low, item)
                    who = key_origins.setdefault(low, [])
                    if d.name and d.name not in who:
                        who.append(d.name)
            # Re-key origins by the value as it will be displayed
            origins[key] = {seen[low]: who for low, who in key_origins.items()}
            return list(seen.values())

        merged["allergies"] = union("allergies")
        merged["diet"] = union("diet")
        merged["food_dislikes"] = union("food_dislikes")
        merged["constraint_origins"] = origins

        merged["food_likes"], merged["like_conflicts"] = self.table_likes()

        # ── Goal reconciliation ──
        primary = self.primary
        primary_name = primary.name if primary else ""
        primary_goals = [s.lower() for s in (primary.dietary_goals if primary else [])]
        reconciliation: list[dict] = [
            {"slug": slug, "member": primary_name, "applied": "target"}
            for slug in primary_goals
        ]

        demoted: list[str] = []
        for d in self.others:
            for slug in d.dietary_goals:
                slug = str(slug).lower()
                if slug in primary_goals:
                    # Two diners wanting the same thing is agreement, not conflict
                    reconciliation.append({"slug": slug, "member": d.name, "applied": "target"})
                    continue
                if slug not in demoted:
                    demoted.append(slug)
                reconciliation.append({"slug": slug, "member": d.name, "applied": "soft"})

        if demoted:
            preferences = list(merged.get("preferences") or [])
            for text in goal_preference_strings(demoted):
                if text not in preferences:
                    preferences.append(text)
            merged["preferences"] = preferences

        merged["goal_reconciliation"] = reconciliation
        merged["cooking_for_names"] = self.names
        return merged
