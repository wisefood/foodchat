"""
Transparency (M4a) — the *reasons* behind a plan as structured data.

Pure functions (no LLM, no I/O) that compute what the UI renders:

    match_reasons(course, ...)      → per-course chips ("you liked chickpeas",
                                      "no peanuts — Tom's allergy", "requested by you")
    constraints_ledger(profile, …)  → plan-level hard/soft constraint rows
    personalization_summary(...)    → counts linking to the memory panel

Reason kinds (shared contract with the UI):
    pinned | favorite | memory | profile | feedback | diner | guideline
"""

from typing import Optional

import texts
from services.candidates_client import display_allergen


def match_reasons(
    course_recipe_id: str,
    ingredients_text: str,
    profile: dict,
    pinned_recipe_ids: set[str],
) -> list[dict]:
    """Why this recipe is in the plan (order: strongest signal first)."""
    reasons: list[dict] = []

    if course_recipe_id in pinned_recipe_ids:
        reasons.append({"kind": "pinned", "label": texts.say("reason.requested") if texts.active() else "requested by you"})

    if course_recipe_id in (profile.get("favorite_recipe_ids") or []):
        reasons.append({"kind": "favorite", "label": texts.say("reason.favorite") if texts.active() else "one of your favorites"})
    else:
        # Another diner's favourite, boosted for the table: say whose.
        whose = (profile.get("household_favorites") or {}).get(str(course_recipe_id))
        if whose:
            reasons.append({
                "kind": "diner",
                "label": texts.say("reason.diner_favorite", names=texts.names(whose)) if texts.active()
                else "one of " + _names([f"{name}'s" for name in whose]) + " favorites",
            })

    memory_values = {
        str(e.get("value", "")).lower()
        for e in (profile.get("memory_log") or [])
        if e.get("kind") in ("like", "cuisine")
    }
    likers = _likers(profile)

    for like in profile.get("food_likes") or []:
        like_l = str(like).lower()
        if like_l and mentions_like(ingredients_text, like_l):
            who = likers.get(like_l)
            if who:
                # Another diner's like, not the session member's: say whose.
                reasons.append({"kind": "diner", "label": (
                    texts.say("reason.diner_likes", names=texts.names(who), like=like_l) if texts.active()
                    else f"{_names(who)} like{'s' if len(who) == 1 else ''} {like_l}")})
            else:
                kind = "memory" if like_l in memory_values else "profile"
                reasons.append({"kind": kind, "label": (
                    texts.say("reason.you_like", like=like_l) if texts.active() else f"you like {like_l}")})
            break  # one like-chip per course keeps cards readable

    return reasons


_DAIRY_WORDS = {"milk", "butter", "cream", "cheese", "yogurt", "yoghurt", "dairy"}


def mentions_like(text: str, like: str) -> bool:
    """Whether a dish's text mentions something a diner likes.

    The one definition of "this dish has what they like", shared by the like
    chips above and by per-diner utility (`models.household.diner_utility`),
    so a dish can never score as liked without the chip saying so, or the
    other way round.

    The pantry's matcher, not a substring test. `"ham" in "graham flour"` is
    True, and so are "egg" in eggplant, "corn" in peppercorns and "rice" in
    liquorice — so a chocolate loaf carried "you like beef" and a steak relish
    "you like broccoli". `matched_items` uses word boundaries and
    singular/plural, as the pantry does when it decides whether a member has an
    ingredient.

    "coconut milk" is not the milk somebody likes, nor "peanut butter" their
    butter: a korma carried "you like milk" on the strength of its coconut. So
    plant dairy is masked before a dairy word is looked for.
    """
    from services.candidates_client import PLANT_DAIRY
    from services.pantry_service import matched_items

    like_l = str(like or "").strip().lower()
    if not like_l:
        return False
    haystack = (text or "").lower()
    if like_l in _DAIRY_WORDS:
        haystack = PLANT_DAIRY.sub(" ", haystack)
    return bool(matched_items(haystack, [like_l]))


def _names(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


# --------------------------------------------------------------------------- #
# Split meals: part of the table has its own dish                            #
# --------------------------------------------------------------------------- #
#
# One wording for the daily and the weekly plan. A meal is split only when no
# recipe suited everyone at the table (HOUSEHOLD_SPLIT_SLOTS_PLAN.md, trigger
# A); its plates carry `eaten_by`. Everything here is read off the plates, so a
# reloaded or edited plan explains itself the same way a fresh one does, and a
# plan with no marked plate gets nothing.

SPLIT_LEDGER_KEY = "split_meals"


def diner_names(profile: dict) -> dict[str, str]:
    """Member id -> display name for the session's household, or {}."""
    from models.household import HouseholdContext

    household = HouseholdContext.from_profile(profile)
    if household is None:
        return {}
    return {d.key: (d.name or d.key) for d in household.diners}


def split_chip(names: list[str]) -> dict:
    """"just for audit-base" — first on a plate only some of the table eats."""
    names = [str(n) for n in names if str(n)]
    label = (
        texts.say("reason.split_for", names=texts.names(names)) if texts.active()
        else f"just for {_names(names)}"
    )
    return {"kind": "diner", "label": label}


def split_ledger_row(meals: list) -> dict:
    """The one row that says one dish for everyone was not possible.

    ``meals`` is ``[(slot label, [(names, titles), ...]), ...]``, groups in
    plate order (the session member's first). `relaxed`, so the reply hears
    it among what could not be honoured.
    """
    described = []
    for label, groups in meals:
        who = "; ".join(f"{_names(names)}: {', '.join(titles)}" for names, titles in groups)
        described.append(f"{label} ({who})")
    return {
        "constraint": "one dish for the whole table",
        "type": "soft",
        "status": "relaxed",
        "source": "this table's restrictions",
        "detail": (
            f"No recipe suited everyone at the table for {len(meals)} meal(s), "
            "so part of the table has its own dish: " + "; ".join(described)
        ),
        "key": SPLIT_LEDGER_KEY,
    }


def apply_split_notes(meal_plan, profile: dict) -> list[str]:
    """Explain a daily plan's split meals, in place. Returns one sentence per
    split meal for the reply ("dinner: Liza — Lamb roast; …"), [] for a plan
    without one, which is then left exactly as it was.

    Puts the "just for …" chip first on every marked plate and appends the
    `split_meals` ledger row. Idempotent: a chip already there is not added
    twice, and an existing row is replaced.
    """
    from models.household import plate_eaten_by

    names = diner_names(profile)
    days = list(getattr(meal_plan, "day_plans", None) or [])
    meals: list = []
    sentences: list[str] = []
    for day in days:
        for meal in day.meals:
            marked = [p for p in meal.plates if plate_eaten_by(p)]
            if not marked:
                continue
            groups: list = []
            for plate in marked:
                who = [names.get(m, m) for m in plate_eaten_by(plate)]
                chip = split_chip(who)
                plate.match_reasons = [chip] + [
                    r for r in (plate.match_reasons or []) if r.get("label") != chip["label"]
                ]
                group = next((g for g in groups if g[0] == who), None)
                if group is None:
                    groups.append((who, [plate.title]))
                else:
                    group[1].append(plate.title)
            label = meal.meal_type if len(days) == 1 else f"day {day.day} {meal.meal_type}"
            meals.append((label, groups))
            sentences.append(
                f"{label}: " + "; ".join(
                    f"{_names(who)} — {', '.join(titles)}" for who, titles in groups
                )
            )
    if meals:
        meal_plan.constraints_applied = [
            row for row in (meal_plan.constraints_applied or [])
            if row.get("key") != SPLIT_LEDGER_KEY
        ] + [split_ledger_row(meals)]
    return sentences


def _likers(profile: dict) -> dict[str, list[str]]:
    """Like -> the OTHER diners who hold it, for likes the session member does
    not. Empty for a solo plan, and for a like the session member shares:
    "you like salmon" is still true when Anna likes it too.
    """
    from models.household import HouseholdContext

    household = HouseholdContext.from_profile(profile)
    if household is None or not household.is_group:
        return {}
    own = {str(v).lower() for v in household.primary.food_likes}
    out: dict[str, list[str]] = {}
    for diner in household.others:
        for like in diner.food_likes:
            low = str(like).lower()
            if low in own or not diner.name:
                continue
            who = out.setdefault(low, [])
            if diner.name not in who:
                who.append(diner.name)
    return out


def attributed(profile: dict, key: str, values=None) -> list[str]:
    """Constraint values with the diner each came from, for a sentence.

    ``["milk (Miranda)", "peanut (Liza)"]`` when several people are eating and
    the origin is known; the bare values otherwise. ``values`` defaults to
    ``profile[key]`` — pass the list that was actually applied when it is not
    the stored one. An apology that lists the table's constraints without
    saying whose they are leaves the member guessing which diner to ask.
    """
    values = profile.get(key) if values is None else values
    values = [values] if isinstance(values, str) else [str(v) for v in (values or [])]
    if len(profile.get("cooking_for_names") or []) < 2:
        return values
    origins = {
        str(value).lower(): who
        for value, who in ((profile.get("constraint_origins") or {}).get(key) or {}).items()
    }
    return [
        f"{value} ({', '.join(origins[value.lower()])})" if origins.get(value.lower()) else value
        for value in values
    ]


def _life_stage_rows(profile: dict) -> list[dict]:
    """One row per life stage at the table that the plan is NOT judged for.

    Guidelines are resolved once, for the session member (`resolve_scope`).
    A teenager or a child eating the same plan is therefore held to adult
    rules, and until that changes the plan has to say so rather than let
    "follows the guidelines" be read as true of everyone eating it.
    """
    from models.household import HouseholdContext
    from services.guidelines_service import (
        DEFAULT_LIFE_STAGE, _STAGE_LABELS, life_stage_of,
    )

    household = HouseholdContext.from_profile(profile)
    if household is None or not household.is_group:
        return []
    judged = life_stage_of(profile) or DEFAULT_LIFE_STAGE
    by_stage: dict[str, list[str]] = {}
    for diner in household.others:
        stage = life_stage_of({"age_group": diner.age_group})
        if stage and stage != judged and diner.name:
            by_stage.setdefault(stage, []).append(diner.name)
    return [
        {
            "constraint": f"guidelines for {_STAGE_LABELS.get(stage, stage)} ({_names(names)})",
            "type": "soft", "status": "unsupported",
            "source": "guidelines",
            "detail": "This plan is checked against the guidelines for "
                      f"{_STAGE_LABELS.get(judged, judged)}. The ones written for "
                      f"{_STAGE_LABELS.get(stage, stage)} were not applied.",
            "members": names,
        }
        for stage, names in by_stage.items()
    ]


def _like_conflict_rows(profile: dict) -> list[dict]:
    """One row per like the table could not have, saying who it gave way to.

    A like that vanished without a word is the same silence as a dropped
    goal: the member who likes cheese sees a week without it and no reason.
    """
    reasons = {"allergy": "allergy", "diet": "diet", "dislike": "dislike"}
    rows = []
    for conflict in profile.get("like_conflicts") or []:
        like = str(conflict.get("like") or "")
        if not like:
            continue
        members = [str(m) for m in conflict.get("members") or [] if m]
        whose = f"{_names(members)}'s" if members else "another diner's"
        reason = reasons.get(str(conflict.get("blocked_by")), "restriction")
        value = str(conflict.get("value") or "")
        rows.append({
            # The reply writer is handed the constraint text alone
            # (`split_ledger`), so the text has to carry the reason.
            "constraint": f"liking for {like} (set aside for {whose} {reason})",
            "type": "soft", "status": "relaxed",
            "source": "preferences",
            "detail": f"Not used to choose dishes for this plan: {whose} {reason}"
                      + (f" ({value})" if value and value.lower() != like.lower() else "")
                      + " comes first.",
            "members": [str(m) for m in conflict.get("liked_by") or [] if m],
        })
    return rows


def _diet_row(diet, members: list[str]) -> dict:
    """One ledger row per diet value, saying what actually happened to it — or
    ``None`` for a value that is not a constraint at all.

    Every value used to render as ``hard`` / ``satisfied``, which is only true
    of the ones RecipeWrangler has a filter for. 26 of the gateway's 37 dietary
    groups have none, so a member who selected ``peanut_free`` was shown a
    peanut-free guarantee with nothing behind it.

    Three things can happen to a value, and the row says which:

    * **filtered** — the original claim, now made only when it is true;
    * **unsupported** — a real restriction the member chose that nothing
      upstream can filter on (``peanut_free``, ``halal``, and the nutrition
      claims, which travel as claim tags instead). Never ``satisfied``, and
      never silently dropped either: dropping it would trade a false claim for
      a silent one, which is the same failure in its other direction. A
      free-from slug names the allergen backstop that DOES cover it;
    * **not a restriction** — ``omnivore``, ``mediterranean``, ``flexitarian``:
      reported as the soft description it is, rather than as an enforced rule.
      EVERY value keeps a row, which is the invariant worth more than the one
      it costs: a member can see each diet value they set and what became of
      it, and none of them disappears silently.
    """
    from services.candidates_client import (  # local import; avoids a cycle
        DIET_FILTER,
        DIET_NOT_RESTRICTIVE,
        FREE_FROM_TO_ALLERGEN,
        diet_tag_status,
    )

    status, _tag = diet_tag_status(diet)
    if status == DIET_NOT_RESTRICTIVE:
        return {
            "constraint": str(diet), "type": "soft", "status": "satisfied",
            "source": "dietary group",
            "detail": "a description of how you eat, not a recipe filter — "
                      "no dishes were excluded for it",
            "members": members,
            # Codes so a reader can say the row in the member's language;
            # `constraint` and `detail` stay the English fallback.
            "name_code": "diet", "name_params": {"diet": str(diet)},
            "code": "diet.notAFilter", "params": {},
        }
    if status == DIET_FILTER:
        return {
            "constraint": str(diet), "type": "hard", "status": "satisfied",
            "source": "dietary group", "members": members,
            "name_code": "diet", "name_params": {"diet": str(diet)},
        }

    detail = (
        "The recipe catalogue has no filter for this, so it did not narrow "
        "the search."
    )
    backstop = FREE_FROM_TO_ALLERGEN.get(str(diet).strip().lower())
    if backstop:
        detail = (
            "The recipe catalogue has no filter for this, so it did not narrow "
            f"the search — but {backstop} are screened out of every plate by "
            "ingredient name."
        )
    row = {
        "constraint": str(diet), "type": "hard", "status": "unsupported",
        "source": "dietary group", "detail": detail, "members": members,
        "name_code": "diet", "name_params": {"diet": str(diet)},
        "code": "diet.noFilterBackstop" if backstop else "diet.noFilter",
        "params": {"backstop": backstop} if backstop else {},
    }
    if backstop:
        # Read by `split_ledger`: an unsupported value that something ELSE
        # covers must not be reported to the member as a failure.
        row["covered_by"] = backstop
    return row


def constraints_ledger(profile: dict, downvoted_count: int = 0) -> list[dict]:
    """Hard/soft constraint rows for the plan header.

    Sources: the merged session profile (whose ``constraint_origins`` records
    which diner each constraint came from) and feedback exclusions.

    Rows carry ``members`` so a household plan can attribute a constraint to
    the diner it protects. Listing every diner on every row — which is what
    this did before — reads as if the whole table were allergic, and hides the
    one member the row is actually there for.

    Goals get rows too, including the ones reconciliation demoted to a soft
    signal. A goal that steered the plan without appearing anywhere is the
    "silently dominates" failure; a goal that was dropped without a trace is
    its mirror image.
    """
    ledger: list[dict] = []
    diners = profile.get("cooking_for_names") or []
    household = len(diners) > 1
    origins = profile.get("constraint_origins") or {}

    def members_for(key: str, value: str) -> list[str]:
        # Attribution only means something when several people are eating
        if not household:
            return []
        return list((origins.get(key) or {}).get(value) or [])

    for missing in profile.get("diners_unavailable") or []:
        who = str(missing.get("name") or "A selected diner")
        ledger.append({
            "constraint": f"{who}'s profile could not be loaded",
            # `unsupported`, not `violated`: nothing on the plate is known to
            # be wrong, but nothing was checked for this person either.
            "type": "hard", "status": "unsupported",
            "source": "household",
            "detail": f"This plan does not account for {who}'s allergies or diet. "
                      "Select them again to retry.",
            "members": [who],
            "name_code": "profileMissing", "name_params": {"who": who},
            "code": "profileMissing", "params": {"who": who},
        })

    for allergen in profile.get("allergies") or []:
        ledger.append({
            "constraint": f"no {display_allergen(allergen)}",
            "type": "hard", "status": "satisfied",
            "source": "allergy",
            "members": members_for("allergies", allergen),
            "name_code": "allergy", "name_params": {"allergen": str(allergen)},
        })
    for diet in profile.get("diet") or []:
        ledger.append(_diet_row(diet, members_for("diet", diet)))
    for dislike in (profile.get("food_dislikes") or [])[:5]:
        ledger.append({
            "constraint": f"avoiding {dislike}",
            "type": "soft", "status": "satisfied",
            "source": "preferences",
            "members": members_for("food_dislikes", dislike),
            "name_code": "dislike", "name_params": {"item": str(dislike)},
        })

    ledger.extend(_like_conflict_rows(profile))
    ledger.extend(_life_stage_rows(profile))
    ledger.extend(_goal_rows(profile, household))

    if downvoted_count:
        ledger.append({
            "constraint": f"excluding {downvoted_count} recipe(s) you disliked",
            "type": "soft", "status": "satisfied",
            "source": "your feedback",
            "members": [],
            "name_code": "downvoted", "name_params": {"count": int(downvoted_count)},
        })
    return ledger


def _goal_rows(profile: dict, household: bool) -> list[dict]:
    """One row per goal, saying whether it became a target or only a signal."""
    reconciliation = profile.get("goal_reconciliation") or []
    if not reconciliation:
        # Solo plans have no reconciliation record; the member's own goals are
        # all targets, so report them as such rather than not at all.
        return [
            {
                "constraint": _goal_label(slug),
                "type": "soft", "status": "satisfied",
                "source": "your goal", "members": [],
                "name_code": "goal", "name_params": {"goal": str(slug)},
            }
            for slug in (profile.get("dietary_goals") or [])
        ]

    # Collapse to one row per goal, collecting who asked for it
    rows: dict[str, dict] = {}
    for record in reconciliation:
        slug = str(record.get("slug") or "")
        if not slug:
            continue
        applied = record.get("applied") == "target"
        member = str(record.get("member") or "")
        row = rows.setdefault(slug, {
            "constraint": _goal_label(slug),
            "type": "soft",
            "status": "satisfied" if applied else "relaxed",
            "source": "goal",
            "members": [],
            "name_code": "goal", "name_params": {"goal": slug},
        })
        if member and member not in row["members"]:
            row["members"].append(member)
        # Any member holding it as a target makes the goal a target
        if applied:
            row["status"] = "satisfied"

    for row in rows.values():
        if row["status"] == "relaxed":
            row["detail"] = (
                "Applied as a preference, not a target — another diner's goal "
                "sets this plan's numeric targets."
            )
            row["code"], row["params"] = "goal.preference", {}
        elif household:
            row["detail"] = "Sets this plan's numeric targets."
            row["code"], row["params"] = "goal.target", {}

    return list(rows.values())


def _goal_label(slug: str) -> str:
    return str(slug).replace("_", " ").strip() or "goal"


def split_ledger(ledger: list, limit: int = 4) -> tuple[list[str], list[str]]:
    """Split a ledger into what was actually honoured and what was not.

    ``constraints_applied`` mixes statuses — "satisfied", "relaxed" and, on
    weekly plans, "violated". Handing the first N rows to the response writer
    under ``constraints_honored`` let it announce a relaxed goal as honoured
    while the ledger rendered beside it said otherwise; the writer is told to
    mention "an honored request", and it believed the key.

    Returns ``(honored, not_honored)`` constraint strings. A row with no
    recognised status lands in NEITHER list: plans stored before the status
    field existed would otherwise be claimed as honoured (a false positive) or
    apologised for (a false negative), and silence is the only honest option
    when the ledger does not say.
    """
    honored: list[str] = []
    not_honored: list[str] = []
    for row in ledger or []:
        text = row.get("constraint")
        if not text:
            continue
        status = row.get("status")
        if status == "satisfied":
            honored.append(text)
        elif status in ("relaxed", "violated"):
            not_honored.append(text)
        elif status == "unsupported" and not row.get("covered_by"):
            # Nothing filtered on it and nothing else covers it, so the member
            # should hear that from the reply and not only from a chip.
            not_honored.append(text)
        # An `unsupported` value WITH a backstop is deliberately in neither
        # list. Claiming it honoured would be the lie this status exists to
        # stop; reporting "couldn't honour peanut_free" would over-alarm a
        # member whose peanuts ARE screened out of every plate by ingredient
        # name. The row carries that nuance in its detail; prose should not
        # flatten it either way.
    return honored[:limit], not_honored[:limit]


def personalization_summary(profile: dict, feedback_lines: int = 0) -> dict:
    """Counts for the "Personalized with …" line (links to the memory panel)."""
    return {
        "memories_used": len(profile.get("memory_log") or []),
        "favorites_used": len(profile.get("favorite_recipe_ids") or []),
        "feedback_signals": feedback_lines,
        "diners": len(profile.get("cooking_for_names") or []) or 1,
    }


def apply_transparency(
    meal_plan,
    profile: dict,
    pinned_recipe_ids: set[str],
    enrichment: dict,
    downvoted_count: int = 0,
    feedback_lines: int = 0,
) -> None:
    """Attach enrichment + transparency to a freshly built MealPlan in place.

    Iterates `day_plans`, the uniform days→meals→plates view, rather than the
    three legacy scalar accessors. Those only ever reach day 1's main plates —
    a compatibility projection — so on a multi-plate or multi-day plan every
    side, dessert and every day after the first got no nutrition, no image and
    no reason chip. The same iteration `pantry_service.annotate_daily_plan`
    already uses, and it reads a legacy plan identically.
    """
    for day in meal_plan.day_plans:
        for meal in day.meals:
            for plate in meal.plates:
                if not getattr(plate, "recipe_id", ""):
                    continue  # `from_days` inserts blanks for absent legacy slots
                rich = enrichment.get(plate.recipe_id)
                if rich:
                    plate.nutrition = rich.nutrition_dict()
                    plate.image_url = rich.image_url
                plate.match_reasons = match_reasons(
                    plate.recipe_id, plate.ingredients, profile, pinned_recipe_ids,
                )
    meal_plan.constraints_applied = constraints_ledger(profile, downvoted_count)
    meal_plan.personalization_summary = personalization_summary(profile, feedback_lines)

# --------------------------------------------------------------------------- #
# What is GOOD about this plan                                                  #
# --------------------------------------------------------------------------- #
#
# The ledger above answers "was every constraint respected". That is a real
# question and it has an honest answer, and it is not what a member came for.
#
# FoodChat is not a constraint solver. It is meant to help a household shape
# meals that are better for them and to say WHY — and the facts handed to the
# reply were five parts constraint bookkeeping (`constraints_honored`,
# `constraints_not_honored`, `verified_problems`, `repair`, `pantry`) to zero
# parts health. So every plan was explained as a compliance result: what was
# permitted, what was swapped, what fell short. Meanwhile the system had
# measured food variety, guideline adherence, meal diversity, Nutri-Score and
# the day's calories, and handed the member a collapsed panel of scores out of
# five instead of a sentence.
#
# This builds the other half. Every value here is MEASURED — a count, a total,
# or a judge's own sentence — because a reply is only allowed to phrase what
# the facts contain, and "healthy" is not a measurement.


def plan_value(
    meal_plan,
    profile: dict,
    metrics: Optional[dict] = None,
    kcal_target: Optional[float] = None,
    pantry_facts: Optional[dict] = None,
) -> dict:
    """The reasons this plan is worth eating, for the reply to draw on.

    Empty keys are omitted rather than sent as zero: a reply that says "0
    unique foods" or "no guidance" because a metric was skipped is worse than
    one that talks about the food.
    """
    metrics = metrics or {}
    value: dict = {}

    diners = [str(d) for d in (profile.get("cooking_for_names") or []) if d]
    if len(diners) > 1:
        # Named, because a plan for a household is a different thing from a
        # plan for one person, and the reply should sound like it knows.
        value["cooking_for"] = diners

    totals = _day_totals(meal_plan)
    if totals:
        nutrition = {
            "kcal_per_day": round(totals["kcal"] / max(1, totals["days"])),
            "protein_g_per_day": round(totals["protein"] / max(1, totals["days"])),
        }
        if not totals["complete"]:
            # Said, so the reply cannot present a partial sum as the day.
            nutrition["partial"] = "some dishes carry no nutrition data"
        if kcal_target:
            nutrition["kcal_target"] = int(kcal_target)
        value["nutrition"] = nutrition

    if metrics.get("fvs_count"):
        # Food variety: distinct ingredients across the plan. A real number
        # about a real thing — a varied plate is the least controversial
        # nutrition advice there is.
        value["distinct_foods"] = int(metrics["fvs_count"])

    for key, name in (
        ("guideline_adherence_reasoning", "guidance"),
        ("diversity_llm_reasoning", "balance"),
    ):
        sentence = str(metrics.get(key) or "").strip()
        if sentence:
            # The judge's own sentence, not its score. "3 out of 5" is not
            # something to tell someone about their dinner.
            value[name] = sentence[:300]

    grades = _nutri_grades(meal_plan)
    if grades:
        value["nutri_score"] = grades

    pairings = [str(x) for x in (getattr(meal_plan, "pairings", None) or []) if x]
    if pairings:
        # Why the dishes of a meal go together, in the judge's own words. The
        # one part of composition worth saying out loud — and it reaches the
        # reply as a fact to phrase rather than as a string rendered on the
        # canvas, which is how "chosen for the table:" ended up on a plan.
        value["pairings"] = pairings[:3]

    if pantry_facts and pantry_facts.get("used"):
        # The sustainability half, and the only one the member asked for
        # directly: food they already had, now going into a meal instead of a
        # bin.
        value["using_up"] = list(pantry_facts["used"])

    return value


def _day_totals(meal_plan) -> Optional[dict]:
    """Summed macros across the session member's plates, and how many it
    could not see. On a split meal only their dish counts; on any other meal
    that is every plate."""
    from models.household import session_member_share

    kcal = protein = 0.0
    counted = plates = 0
    days = 0
    for day in getattr(meal_plan, "day_plans", None) or []:
        days += 1
        for meal in getattr(day, "meals", None) or []:
            for plate in session_member_share(getattr(meal, "plates", None) or []):
                if not getattr(plate, "recipe_id", ""):
                    continue
                plates += 1
                nutrition = getattr(plate, "nutrition", None) or {}
                value = nutrition.get("kcal")
                if not isinstance(value, (int, float)):
                    continue
                counted += 1
                kcal += float(value)
                protein += float(nutrition.get("protein_g") or 0)
    if not counted:
        return None
    return {
        "kcal": kcal, "protein": protein, "days": max(1, days),
        "complete": counted == plates,
    }


def _nutri_grades(meal_plan) -> Optional[str]:
    """"4 of 5 dishes are Nutri-Score A or B", or None when none are graded."""
    good = graded = 0
    for day in getattr(meal_plan, "day_plans", None) or []:
        for meal in getattr(day, "meals", None) or []:
            for plate in getattr(meal, "plates", None) or []:
                label = str(
                    (getattr(plate, "nutrition", None) or {}).get("nutri_score_label")
                    or ""
                ).strip().upper()
                if not label:
                    continue
                graded += 1
                if label[-1] in ("A", "B"):
                    good += 1
    if not graded:
        return None
    return f"{good} of {graded} dishes are Nutri-Score A or B"
