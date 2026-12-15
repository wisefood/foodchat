"""
Verified slot editing (M4b) — "swap Tuesday's dinner for something lighter,"
and the result is PROVABLY lighter.

Flow: EditCommandExtractor parses the request → the target slot is resolved
on the active canvas (one conversational follow-up when ambiguous, via the
persisted clarification state kind="edit_slot") → replacement candidates are
fetched for that slot only (hard filters + current plan excluded) → the
directive becomes a measurable predicate checked against RecipeWrangler
nutrition BEFORE selection → the plan is PATCHED (only the target slot
changes; version+1, lineage preserved) → the response carries the
before/after proof in ``changed_slots``.

Honest failure: when no candidate passes both the hard constraints and the
predicate, we say so and offer the nearest miss instead of pretending.

Directive predicates (quantitative when nutrition data exists):
    lighter / lower calorie   → kcal_new ≤ 0.85 × kcal_old
    more protein / high prot. → protein_new > protein_old
    quicker / faster          → duration_new < duration_old
    vegetarian/vegan/…        → diet tag present on the replacement
    anything else             → no predicate (best-effort pick, noted as
                                unverified in the response facts)
"""

import copy
import logging
import os
import re
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Optional

import httpx

import texts
from agents import EditCommandExtractor
from models.recipe import CandidateRecipe, RecipeEnrichment
from models.household import table_favorites
from models.session import MealCourse, MealPlan
from services import plan_parameters
from services.candidates_client import CANDIDATES, effective_diet, screening_allergens
from .session_service import SessionService
from models.plan_spec import KNOWN_SLOTS, ROLES
from .weekly_planner.day_summary import build_day_summaries
from .weekly_planner.explainability import build_weekly_explainability

logger = logging.getLogger(__name__)

MEAL_IDX = {"breakfast": 0, "lunch": 1, "dinner": 2}
IDX_MEAL = {v: k for k, v in MEAL_IDX.items()}
DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
CANDIDATE_POOL = 8
LIGHTER_RATIO = 0.85

# How long a swap from the meal card may spend looking for a replacement.
#
# The gateway gives a tool call 90 seconds, then answers 504 whatever FoodChat
# is doing. A swap's own calls had 60 seconds each (RecipeWrangler's candidates,
# then its details), so two slow answers in a row outlasted the gateway and the
# member saw "taking longer than usual" for a swap FoodChat may still have
# finished. Within this budget each call gets only what is left, and when it
# runs out the meal is kept and the reply says so.
SWAP_BUDGET_SECONDS = float(os.getenv("FOODCHAT_SWAP_BUDGET", "40"))
# Below this, a call is not worth starting: it would time out on the way.
_MIN_CALL_SECONDS = 3.0

_DEADLINE: ContextVar[Optional[float]] = ContextVar("edit_deadline", default=None)


class _OutOfTime(Exception):
    """The edit's own budget ran out before a replacement was found."""


@contextmanager
def _deadline(seconds: Optional[float]):
    """Bound this edit's remote calls to ``seconds``; None leaves them as they were."""
    if not seconds:
        yield
        return
    token = _DEADLINE.set(time.monotonic() + seconds)
    try:
        yield
    finally:
        _DEADLINE.reset(token)


def _bounded() -> dict:
    """``{"timeout": seconds left}`` for the next remote call, or ``{}`` with no budget.

    Empty with no budget, so a chat-turn edit (and every client stand-in that
    takes no ``timeout``) calls exactly as before.
    """
    deadline = _DEADLINE.get()
    if deadline is None:
        return {}
    left = deadline - time.monotonic()
    if left < _MIN_CALL_SECONDS:
        raise _OutOfTime()
    return {"timeout": left}


def _recipe_of(entry: dict) -> dict:
    """The recipe dict on a weekly entry, or {} — entries are plain dicts."""
    recipe = entry.get("recipe")
    return recipe if isinstance(recipe, dict) else {}

DIET_TAG_DIRECTIVES = {
    "vegetarian": "vegetarian", "vegan": "vegan",
    "gluten free": "gluten_free", "gluten-free": "gluten_free",
    "dairy free": "dairy_free", "dairy-free": "dairy_free",
    "pescatarian": "pescatarian",
}


@dataclass
class EditOutcome:
    """Result of an edit turn — mirrors the shapes ChatTurn carries."""
    text: str
    needs_clarification: bool = False
    meal_plan: Optional[object] = None          # MealPlan on daily edits
    weekly_meal_plan: Optional[object] = None   # WeeklyMealPlan on weekly edits
    changed_slots: list = field(default_factory=list)
    facts: dict = field(default_factory=dict)   # for the ResponseWriter
    # True when a clarification reply didn't answer the slot question at all:
    # the state is cleared, NOTHING was logged, and the orchestrator should
    # route the message as a fresh turn instead of re-interrogating.
    unresolved: bool = False


class DirectivePredicate:
    """A measurable check the replacement must pass, given old/new enrichment."""

    def __init__(self, directive: str):
        self.directive = (directive or "different").lower().strip()
        self.kind, self.tag = self._classify(self.directive)

    # "something with zucchini", "one using the leftover chicken", "use up my
    # spinach" — an ingredient requirement, verifiable by text match.
    #
    # The capture is at most TWO words ("ground beef") and never crosses into
    # the rest of the sentence. A greedy [a-z\s-]{1,40} run swallowed whatever
    # followed — "zucchini please", "chicken instead", "zucchini and spinach" —
    # and a term like that hard-fails: the include fetch finds nothing, the
    # text match finds nothing, and the member is told no candidate satisfies a
    # request that used to produce an ordinary swap.
    _USES_RE = re.compile(
        r"(?:\busing\b|\bwith\b|\bthat\s+uses\b|\buses?\s+up\b)\s+"
        r"(?:(?:the|my|our|some|a|an|leftover|left-over|remaining)\s+)*"
        r"([a-z][a-z-]*(?:\s+[a-z][a-z-]*)?)"
    )
    # Words that can follow an ingredient without belonging to it.
    _TRAILING_FILLER = frozenset({
        "please", "instead", "too", "also", "again", "thanks", "tonight",
        "today", "tomorrow", "now", "and", "or", "but", "for", "in", "on",
        "with", "this", "that", "time", "one", "ones",
    })
    # An opener that means the phrase never named an ingredient. Comparatives
    # matter most: "with less salt" is a directive about a quantity, and
    # searching for an ingredient called "less salt" finds nothing at all.
    _NOT_AN_INGREDIENT = frozenset({
        "something", "anything", "nothing", "it", "them", "one",
        "more", "less", "fewer", "lower", "higher", "extra", "much", "many",
        "other", "another", "different", "new", "same", "better",
    })

    @staticmethod
    def _ingredient_term(directive: str) -> Optional[str]:
        """The ingredient a directive requires, or None when it names none.

        Returning None is the safe direction: the directive falls through to
        "unverified", which still produces a swap. Claiming a term that is not
        an ingredient produces a dead end instead.
        """
        match = DirectivePredicate._USES_RE.search(directive)
        if not match:
            return None
        words = [w.strip(".!?,;:") for w in match.group(1).split()]
        words = [w for w in words if w]
        while words and words[-1] in DirectivePredicate._TRAILING_FILLER:
            words.pop()
        if not words or words[0] in DirectivePredicate._NOT_AN_INGREDIENT:
            return None
        return " ".join(words[:2])

    @staticmethod
    def _classify(d: str) -> tuple[str, Optional[str]]:
        if any(w in d for w in ("lighter", "lower calorie", "less calorie", "fewer calorie", "light ")) or d == "light":
            return "lighter", None
        if "protein" in d:
            return "more_protein", None
        if any(w in d for w in ("quicker", "faster", "less time", "quick ")) or d == "quick":
            return "quicker", None
        for phrase, tag in DIET_TAG_DIRECTIVES.items():
            if phrase in d:
                return "diet_tag", tag
        # After the diet tags so "with something vegetarian" stays a diet
        # directive rather than a hunt for an ingredient named "something".
        term = DirectivePredicate._ingredient_term(d)
        if term:
            return "uses_ingredient", term
        return "unverified", None

    @property
    def verifiable(self) -> bool:
        return self.kind != "unverified"

    def passes(self, old: Optional[RecipeEnrichment], new: Optional[RecipeEnrichment]) -> bool:
        """True when `new` provably satisfies the directive vs `old`.

        Missing measurements fail closed (except unverified directives, which
        always pass) — a swap we cannot verify must not claim compliance.
        """
        if self.kind == "unverified":
            return True
        if new is None:
            return False
        if self.kind == "lighter":
            if old is None or old.kcal is None or new.kcal is None:
                return False
            return new.kcal <= LIGHTER_RATIO * old.kcal
        if self.kind == "more_protein":
            if old is None or old.protein_g is None or new.protein_g is None:
                return False
            return new.protein_g > old.protein_g
        if self.kind == "quicker":
            if old is None or old.duration is None or new.duration is None:
                return False
            return new.duration < old.duration
        if self.kind == "diet_tag":
            return self.tag in (new.tags or [])
        if self.kind == "uses_ingredient":
            # Enrichment carries no ingredient text; the check runs against
            # the candidate's own text in `_find_replacement`. From here
            # alone this fails closed, per the rule above.
            return False
        return False

    def nearest(self, old: Optional[RecipeEnrichment], candidates: dict) -> Optional[str]:
        """recipe_id of the nearest miss for quantitative predicates."""
        if self.kind == "lighter" and old and old.kcal is not None:
            measurable = {rid: e for rid, e in candidates.items() if e.kcal is not None}
            if measurable:
                return min(measurable, key=lambda rid: measurable[rid].kcal)
        if self.kind == "more_protein":
            measurable = {rid: e for rid, e in candidates.items() if e.protein_g is not None}
            if measurable:
                return max(measurable, key=lambda rid: measurable[rid].protein_g)
        return None


# Unverified directives that mean "change it" rather than naming a dish.
_GENERIC_DIRECTIVES = frozenset({
    "different", "something else", "something different", "anything",
    "another", "another one", "surprise me", "change it", "swap it",
    "new", "something new", "other", "else",
})


# Ordinal words for "the second day". Only as far as a plan can go.
_ORDINALS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4,
    "fifth": 5, "sixth": 6, "seventh": 7,
}
_DAY_N_RE = re.compile(r"\bday\s*([1-7])\b")
_ORDINAL_RE = re.compile(
    r"\b(" + "|".join(_ORDINALS) + r")\s+day\b"
)


def _named_day(message: str, *, weekdays: bool) -> Optional[int]:
    """The day the member named, read from their own words. None when none.

    A deterministic fallback for when the extractor returns no day — which it
    routinely does on a multi-day DAILY plan, because the prompt telling it
    how to answer says the day field is "only for weekly plans". That prompt
    is Langfuse-managed: editing the text here would ship dead (`sync_prompts`
    skips prompts that already exist), and a new prompt name is a bigger
    change than this needs. So the day is read here instead, from the same
    message, with no model call.

    `weekdays` is False for a multi-day daily plan on purpose: such a plan
    carries no calendar anchoring — its day 1 is "the first day", not Monday —
    so mapping "Wednesday" onto index 3 would be a guess presented as a fact.
    """
    text = (message or "").lower()
    match = _DAY_N_RE.search(text)
    if match:
        return int(match.group(1))
    match = _ORDINAL_RE.search(text)
    if match:
        return _ORDINALS[match.group(1)]
    if weekdays:
        for idx, name in enumerate(DAY_NAMES, start=1):
            if re.search(rf"\b{name.lower()}\b", text):
                return idx
    return None


# Words that describe the SHAPE of a day, never a dish in it. A directive made
# of nothing but these is the member talking about the plan, not naming food.
#
# This set is why "remove the snack from midday" stopped being answered with
# Oat Snack Cakes, and "better before lunch" with a 1,907 kcal recipe called
# "Sunday Lunch". A leftover phrase used to be searched as a recipe title, and
# the corpus obligingly contains dishes named after meals — so a member's word
# for WHEN they eat came back as WHAT they eat, at four times the calories,
# reported as "Done".
_STRUCTURAL_WORDS = frozenset({
    *KNOWN_SLOTS, *ROLES,
    "meal", "meals", "course", "courses", "plate", "plates", "dish", "dishes",
    "midday", "midmorning", "mid", "morning", "afternoon", "evening", "night",
    "noon", "brunch", "supper",
    "earlier", "later", "sooner", "before", "after", "first", "second", "last",
    "today", "tomorrow", "tonight", "day", "week",
    "the", "a", "an", "my", "me", "i", "it", "one", "that", "this", "at",
    "in", "on", "for", "of", "to", "and", "is", "be", "will", "have",
})


def _names_a_cuisine(directive: str) -> bool:
    """Whether the directive is a CUISINE rather than a dish.

    "Greek breakfast?" asked for a Greek-style breakfast and got Greek chicken —
    a main course, served as breakfast. The named-dish search runs with no
    course-type filter, deliberately: a member asking for apple pie at breakfast
    has decided pie is breakfast food and the taxonomy should not argue.

    A cuisine is not that. It describes a STYLE, and every slot has one, so
    overriding the slot's courses for it is how a title search lands on the
    first Greek thing in the corpus whatever meal it belongs to. Falling through
    to the slot's own candidates keeps breakfast a breakfast.

    Read from RecipeWrangler's live vocabulary rather than a list kept here, so
    a cuisine the corpus gains is understood without a deploy. Unreachable
    returns False, which is exactly the behaviour this replaces.
    """
    word = (directive or "").strip().lower()
    if not word:
        return False
    try:
        from services.candidates_client import CANDIDATES

        cuisines, _ingredients = CANDIDATES.split_cuisines([word])
    except Exception:  # noqa: BLE001 — the vocabulary is best-effort everywhere
        return False
    return bool(cuisines)


def _names_a_dish(directive: str) -> bool:
    """Whether an unverified directive reads as a dish name.

    Errs toward yes — a false positive costs one name search that returns
    nothing, a false negative silently hands the member the slot's default —
    but NOT toward yes for a phrase that is entirely structural.

    "Every word is structural" is the test rather than a blocklist of phrases,
    because the member's wording is theirs: "midday", "before lunch", "later
    today" and "the snack" are all the same request and none of them is food.
    A real dish keeps at least one word that is not on the list, so "oat snack
    cakes" survives the word "snack" sitting inside it.
    """
    d = (directive or "").strip().lower()
    if not d or len(d) <= 2 or d in _GENERIC_DIRECTIVES:
        return False
    words = set(re.findall(r"[a-z]+", d))
    if words and words <= _STRUCTURAL_WORDS:
        return False
    return True


class EditService:
    """Targeted single-slot plan edits with verified directives."""

    def __init__(self, session_service: SessionService, client=None, extractor=None):
        self.session_service = session_service
        self.client = client or CANDIDATES
        self.extractor = extractor or EditCommandExtractor()

    # ------------------------------------------------------------------ #
    # Entry points                                                         #
    # ------------------------------------------------------------------ #

    def process(
        self, session_id: str, message: str, *,
        command: Optional[dict] = None,
        shown_as: Optional[str] = None,
        time_budget: Optional[float] = None,
    ) -> EditOutcome:
        """Run one slot edit.

        ``message`` is what the edit reads: the member's words in a chat turn,
        or the English sentence the meal card's Swap button stands for.

        ``command`` is the edit already parsed — ``{meal_type, day,
        directive}`` — from a caller that has it in structured form (the
        `swap_meal` tool). It skips the model that would only parse it back
        out of ``message``.

        ``shown_as`` is the member's line in the conversation, when it should
        differ from ``message``. A button press has no words of its own, and
        the English sentence it stands for read as if a Hungarian member had
        typed "swap dinner for lighter".

        ``time_budget`` bounds the edit's calls to RecipeWrangler, in seconds.
        """
        with _deadline(time_budget):
            return self._process(
                session_id, message, command=command,
                shown_as=shown_as or message,
            )

    def _process(
        self, session_id: str, message: str, *,
        command: Optional[dict], shown_as: str,
    ) -> EditOutcome:
        session = self._get_session(session_id)

        canvas = session.active_canvas
        if canvas is None:
            text = texts.say("edit.no_canvas") if texts.active() else (
                "There's no plan on the canvas yet — ask me for a daily or "
                "weekly plan first, then I can swap meals in it.")
            self.session_service.add_message(session_id, "user", shown_as)
            self.session_service.add_message(session_id, "assistant", text)
            return EditOutcome(text=text)

        if command is not None:
            command = {
                "needs_slot_clarification": False, "question": None,
                **command,
                "directive": (command.get("directive") or "").strip() or "different",
            }
        else:
            command = self.extractor.extract(message, plan_type=canvas.plan_type)
        if command is None:
            # Not parseable as a slot edit — but the classifier heard a
            # request to change the plan, and "could you rephrase?" answers
            # that request with homework. Nothing is logged here; the
            # orchestrator reroutes the message through the refinement path,
            # which understands free text and stores the turn itself.
            return EditOutcome(text="", unresolved=True)

        self.session_service.add_message(session_id, "user", shown_as)

        # Every edit needs a meal type. A day is needed whenever the plan HAS
        # days — weekly always, and a daily canvas holding a multi-day plan,
        # which used to silently edit day 1 whatever the member named.
        needs_day = self._needs_day(session, canvas)
        if needs_day and command.get("day") is None:
            command["day"] = _named_day(message, weekdays=canvas.plan_type == "weekly")

        missing_slot = (
            command.get("needs_slot_clarification")
            or command.get("meal_type") is None
            or (needs_day and command.get("day") is None)
        )
        if missing_slot:
            question = command.get("question") or (
                texts.say("edit.which_meal_day" if needs_day else "edit.which_meal")
                if texts.active() else
                "Which meal should I swap — breakfast, lunch, or dinner"
                + (", and on which day?" if needs_day else "?")
            )
            self.session_service.set_clarification_state(session_id, {
                "kind": "edit_slot",
                "original_message": message,
                "command": command,
                "plan_type": canvas.plan_type,
                "needs_day": needs_day,
            })
            self.session_service.add_message(session_id, "assistant", question)
            return EditOutcome(text=question, needs_clarification=True)

        return self._execute(session, command, message)

    def continue_clarification(self, session_id: str, message: str) -> EditOutcome:
        """Resume after the slot question — re-extract over combined context.

        A reply that still doesn't resolve the slot usually isn't an answer
        at all (a preference, a new question, a topic change), so instead of
        re-asking we return ``unresolved=True`` with no messages logged and
        let the orchestrator classify the turn fresh.
        """
        session = self._get_session(session_id)
        pending = session.clarification or {}
        self.session_service.clear_clarification_state(session_id)

        combined = f"{pending.get('original_message', '')} — {message}"
        plan_type = pending.get("plan_type", "daily")
        command = self.extractor.extract(combined, plan_type=plan_type)
        # `needs_day` is carried in the state rather than re-derived: the rule
        # must be the same one that asked the question, even if the canvas
        # moved on between turns.
        needs_day = bool(pending.get("needs_day", plan_type == "weekly"))
        if command is not None and needs_day and command.get("day") is None:
            command["day"] = _named_day(combined, weekdays=plan_type == "weekly")
        if command is None or command.get("meal_type") is None or (
            needs_day and command.get("day") is None
        ):
            return EditOutcome(text="", unresolved=True)

        self.session_service.add_message(session_id, "user", message)
        return self._execute(session, command, pending.get("original_message", message))

    # ------------------------------------------------------------------ #
    # Execution                                                            #
    # ------------------------------------------------------------------ #

    def _execute(self, session, command: dict, original_message: str) -> EditOutcome:
        canvas = session.active_canvas
        meal_type = command["meal_type"]
        predicate = DirectivePredicate(command.get("directive", "different"))

        if canvas.plan_type == "daily":
            return self._edit_daily(
                session, meal_type, predicate, original_message,
                day=command.get("day"),
            )
        return self._edit_weekly(session, command.get("day"), meal_type, predicate, original_message)

    def _needs_day(self, session, canvas) -> bool:
        """Whether an edit on this canvas has to name a day.

        Weekly always does. A daily canvas does when the plan on it spans more
        than one day — the shape `plan_structured` produces and that the daily
        edit path used to flatten.
        """
        if canvas is None:
            return False
        if canvas.plan_type == "weekly":
            return True
        try:
            plan = session.get_current_daily_plan()
        except Exception:  # noqa: BLE001
            return False
        return plan is not None and len(plan.day_plans) > 1

    def _replacement_in_time(
        self, session, meal_type: str, predicate: DirectivePredicate,
        old_recipe_id: str, exclude_ids: list[str],
    ) -> tuple[Optional[CandidateRecipe], Optional[RecipeEnrichment], Optional[RecipeEnrichment], dict]:
        """`_find_replacement`, within the edit's time budget when it has one.

        An edit that runs out of time finds nothing, with ``facts["failure"]``
        saying so: the meal stays as it is and the reply says why, instead of
        the gateway cutting the request off.
        """
        try:
            return self._find_replacement(
                session, meal_type, predicate, old_recipe_id, exclude_ids,
            )
        except (_OutOfTime, httpx.TimeoutException) as exc:
            logger.warning(
                "[%s] Swap of %s ran out of time (%s) — keeping the meal",
                session.session_id, meal_type, type(exc).__name__,
            )
            return None, None, None, {
                "directive": predicate.directive, "failure": "out_of_time",
            }

    def _find_replacement(
        self, session, meal_type: str, predicate: DirectivePredicate,
        old_recipe_id: str, exclude_ids: list[str],
    ) -> tuple[Optional[CandidateRecipe], Optional[RecipeEnrichment], Optional[RecipeEnrichment], dict]:
        """Fetch slot candidates, verify the predicate, pick the replacement.

        Returns (choice, old_enrichment, new_enrichment, facts).
        """
        # The standing constraints, applied to the profile this fetch uses. An
        # edit is a fetch like any other: "swap the dinner, but keep it under
        # 20 minutes" has to narrow the replacement pool, and the pool is
        # narrowed by `plan_parameters.max_duration_minutes(profile[...])`.
        from services import plan_parameters, turn_intake

        profile = plan_parameters.apply_state(
            dict(session.user_profile or {}),
            turn_intake.current(session.session_id, session_service=self.session_service),
        )

        # A directive that names a dish resolves BY NAME, before any slot
        # candidates. "i want apple pie for breakfast" used to classify as an
        # unverified predicate that every breakfast candidate trivially
        # passes — so the member got the slot's top-ranked muffins while the
        # reply claimed a "best match for apple pie". An explicit name beats
        # the slot's course taxonomy: someone asking for pie at breakfast has
        # already decided pie is breakfast food. Hard constraints still hold —
        # the name search runs with the member's allergens, diet and dislikes.
        if (
            predicate.kind == "unverified"
            and _names_a_dish(predicate.directive)
            and not _names_a_cuisine(predicate.directive)
        ):
            named = self._resolve_named_dish(predicate.directive, profile, exclude_ids)
            if named is not None:
                enrichment = self.client.fetch_details(
                    [old_recipe_id, named.recipe_id], **_bounded(),
                )
                facts = {
                    "directive": predicate.directive, "verified": False,
                    "named_dish": named.title,
                }
                return named, enrichment.get(old_recipe_id), enrichment.get(named.recipe_id), facts
            # Fall through to slot candidates, but say the truth about it.
            # (facts merged below via named_miss.)

        # Replacements come from the planning endpoint, like every other
        # candidate in the service. A swap that pulled from a source with no
        # annotations and no `planning_tier` could hand the user a recipe the
        # original plan was not allowed to contain — "make it lighter" is not
        # licence to reach outside the constraints.
        if predicate.kind == "uses_ingredient":
            # "Something with zucchini": fetch this slot with a single-item
            # hard include (see pantry_service — one item is exactly "must
            # use this"), then verify by text match. slot_candidates cannot
            # express the include, so it is only the fallback pool here.
            from services.candidates_client import CANDIDATES as _CANDS
            from services.pantry_service import fetch_pantry_candidates

            # Same cuisine filter `slot_candidates` applies, so the two
            # branches of this if/else cannot offer differently-constrained
            # pools — "make it lighter is not licence to reach outside the
            # constraints" has to hold for "something with zucchini" too.
            # (Neither branch applies the cooking-time slider; that gap is
            # older than the pantry work and belongs to slot_candidates.)
            _cuisines, _ = _CANDS.split_cuisines(profile.get("food_likes") or [])
            _bounded()  # not started at all when the budget is already spent
            candidates = fetch_pantry_candidates(
                profile, [predicate.tag], slots=(meal_type,),
                exclude_recipe_ids=exclude_ids, per_item=CANDIDATE_POOL,
                cuisines=_cuisines,
            ).get(meal_type, [])
            if not candidates:
                candidates = self.client.slot_candidates(
                    profile, meal_type, exclude_ids, **_bounded(),
                )
        else:
            candidates = self.client.slot_candidates(
                profile, meal_type, exclude_ids, **_bounded(),
            )

        if not candidates:
            return None, None, None, {"failure": "no candidates for this slot"}

        # One batch details call covers the predicate for old + all candidates.
        enrichment = self.client.fetch_details(
            [old_recipe_id] + [c.recipe_id for c in candidates], **_bounded(),
        )
        old_rich = enrichment.get(old_recipe_id)

        if predicate.kind == "uses_ingredient":
            # Verified against the candidate's own ingredient text — the one
            # source that can prove "uses zucchini". Deterministic, no model.
            from services.pantry_service import matched_items

            passing = [
                c for c in candidates
                if matched_items(f"{c.title} {c.ingredients}", [predicate.tag])
            ]
        else:
            passing = [
                c for c in candidates
                if predicate.passes(old_rich, enrichment.get(c.recipe_id))
            ]

        facts: dict = {"directive": predicate.directive, "verified": predicate.verifiable}
        if predicate.kind == "unverified" and _names_a_dish(predicate.directive):
            # The name found nothing above; the reply must not pretend the
            # slot's top candidate matched it.
            facts["named_miss"] = predicate.directive
        if passing:
            favorites = set(table_favorites(session.user_profile))
            choice = next((c for c in passing if c.recipe_id in favorites), passing[0])
            return choice, old_rich, enrichment.get(choice.recipe_id), facts

        # Honest failure — offer the nearest miss when one is measurable.
        nearest_id = predicate.nearest(old_rich, {
            c.recipe_id: enrichment[c.recipe_id]
            for c in candidates if c.recipe_id in enrichment
        })
        if nearest_id:
            nearest = next(c for c in candidates if c.recipe_id == nearest_id)
            facts["nearest_miss"] = {
                "title": nearest.title,
                "kcal": enrichment[nearest_id].kcal,
                "protein_g": enrichment[nearest_id].protein_g,
            }
        return None, old_rich, None, facts

    def _resolve_named_dish(
        self, name: str, profile: dict, exclude_ids: list[str]
    ) -> Optional[CandidateRecipe]:
        """The member's named dish, via full-text search under hard constraints.

        No course-type filter on purpose — the name is the member overriding
        the taxonomy. Allergens, diet and dislikes still apply; a named dish
        that violates them returns nothing rather than something unsafe.
        """
        from services.plan_client import PLANNER

        try:
            hits = PLANNER.find_recipes(
                name,
                allergens=screening_allergens(profile),
                diet=effective_diet(profile),
                exclude_ingredients=profile.get("food_dislikes") or [],
                max_minutes=plan_parameters.max_duration_minutes(
                    profile.get("plan_parameters") or {}
                ),
                min_nutri_score=profile.get("min_nutri_score"),
                favorite_recipe_ids=table_favorites(profile),
                limit=3,
                **_bounded(),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("named-dish search failed for %r: %s", name, exc)
            return None
        for hit in hits:
            if hit.recipe_id not in exclude_ids:
                return hit
        return None

    def _edit_daily(self, session, meal_type: str, predicate, original_message: str,
                    day: Optional[int] = None) -> EditOutcome:
        plan = session.get_current_daily_plan()
        if plan is None:
            text = (texts.say("edit.no_daily") if texts.active() else
                    "I couldn't find the current daily plan to edit.")
            self.session_service.add_message(session.session_id, "assistant", text)
            return EditOutcome(text=text)

        # A plan with `days` is the source of truth for itself. Rebuilding it
        # from three scalar courses — which is all the path below can do —
        # keeps day 1's mains and throws away every other day and every side,
        # dessert and drink. So a plan that has days is patched in place.
        if plan.days is not None:
            return self._edit_structured(
                session, plan, day, meal_type, predicate, original_message,
            )

        old_course = getattr(plan, meal_type)
        current_ids = [plan.breakfast.recipe_id, plan.lunch.recipe_id, plan.dinner.recipe_id]
        choice, old_rich, new_rich, facts = self._replacement_in_time(
            session, meal_type, predicate, old_course.recipe_id,
            current_ids + self._standing_exclusions(session),
        )

        if choice is None:
            text = self._failure_text(meal_type, predicate, facts)
            self.session_service.add_message(session.session_id, "assistant", text)
            return EditOutcome(text=text, facts=facts)

        # PATCH: unchanged slots carry over; only the target slot is replaced.
        courses = [
            choice if slot == meal_type else getattr(plan, slot).to_candidate()
            for slot in ("breakfast", "lunch", "dinner")
        ]
        metrics = {  # carry scores forward; a slot swap doesn't re-grade the plan
            "llm_score": plan.llm_score, "llm_reasoning": plan.llm_reasoning,
            "fvs_count": plan.fvs_count, "fvs_reasoning": plan.fvs_reasoning,
            "diversity_llm_score": plan.diversity_llm_score,
            "diversity_llm_reasoning": plan.diversity_llm_reasoning,
            "guideline_adherence_score": plan.guideline_adherence_score,
            "guideline_adherence_reasoning": plan.guideline_adherence_reasoning,
        }
        new_plan = self.session_service.refine_meal_plan(
            session.session_id, courses,
            reasoning=f"Swapped {meal_type}: {predicate.directive}", metrics=metrics,
        )
        # Preserve prior transparency/enrichment on unchanged courses
        for slot in ("breakfast", "lunch", "dinner"):
            if slot != meal_type:
                old_slot = getattr(plan, slot)
                new_slot = getattr(new_plan, slot)
                new_slot.nutrition = old_slot.nutrition
                new_slot.image_url = old_slot.image_url
                new_slot.match_reasons = old_slot.match_reasons
        new_course = getattr(new_plan, meal_type)
        if new_rich:
            new_course.nutrition = new_rich.nutrition_dict() or new_course.nutrition
            new_course.image_url = new_rich.image_url or new_course.image_url
        new_course.match_reasons = [{"kind": "pinned", "label": (
            texts.say("reason.swapped") if texts.active() else "swapped at your request")}]
        new_plan.constraints_applied = plan.constraints_applied
        new_plan.personalization_summary = plan.personalization_summary

        changed = [self._changed_slot(meal_type, None, old_course.title, old_rich,
                                      choice.title, new_rich, predicate)]
        for key in ("named_dish", "named_miss"):
            if key in facts:
                changed[0][key] = facts[key]
        facts.update({"changed": changed[0]})
        text = self._success_text(changed[0], predicate)

        # A dish the member named and got is a standing choice, not a
        # property of this turn: pin it so the next refinement re-anchors it
        # instead of regenerating it away — which is exactly how the apple
        # pie vanished one turn after being served.
        #
        # And the dish they swapped AWAY is a standing rejection, recorded the
        # same way. `_standing_exclusions` has read that list since it was
        # written and nothing ever wrote to it: every consumer of
        # `excluded_recipe_ids` was in place — the daily fetch, the structured
        # fetch, the swap itself — with no producer, so a regenerate could hand
        # back the exact dinner the member had just replaced.
        self._record_edit(session, meal_type, old_course, choice, facts)
        self.session_service.add_message(session.session_id, "assistant", text)
        return EditOutcome(
            text=text, meal_plan=new_plan, changed_slots=changed, facts=facts,
        )

    def _edit_structured(
        self, session, plan, day: Optional[int], meal_type: str, predicate,
        original_message: str,
    ) -> EditOutcome:
        """Swap ONE plate of a multi-day / multi-plate plan, in place.

        The plan is the shape `plan_structured` builds: N days, each with its
        own meals, each meal one or more plates. Every plate outside the target
        comes through byte-identical — the plan is deep-copied and exactly one
        `MealCourse` is replaced, so nothing depends on a rebuild getting the
        rest right.

        The copy matters twice: the parent version is a live object in
        `session.meal_plans`, so patching `plan.days` in place would rewrite
        history the member can scroll back to.
        """
        days = plan.day_plans
        target_day = int(day) if day else (int(days[0].day) if len(days) == 1 else 0)

        coords = None
        for di, dp in enumerate(days):
            if int(getattr(dp, "day", di + 1)) != target_day:
                continue
            for mi, meal in enumerate(dp.meals):
                if meal.meal_type != meal_type:
                    continue
                # The same plate `Meal.main` resolves to, by index so the copy
                # below can be addressed identically.
                mains = [
                    pi for pi, plate in enumerate(meal.plates)
                    if getattr(plate, "role", "main") == "main"
                ]
                coords = (di, mi, (mains or [0])[0])
                break
            break

        if coords is None:
            text = self._structured_miss_text(days, target_day, meal_type)
            self.session_service.add_message(session.session_id, "assistant", text)
            return EditOutcome(text=text)

        di, mi, pi = coords
        old_course = days[di].meals[mi].plates[pi]

        # Every recipe already in the plan is excluded, not just three slots —
        # otherwise a swap on day 2 can hand back day 5's dinner.
        in_plan = [
            plate.recipe_id
            for dp in days for meal in dp.meals for plate in meal.plates
            if plate.recipe_id
        ]
        choice, old_rich, new_rich, facts = self._replacement_in_time(
            session, meal_type, predicate, old_course.recipe_id,
            in_plan + self._standing_exclusions(session),
        )
        if choice is None:
            text = self._failure_text(
                meal_type, predicate, facts,
                day=target_day if len(days) > 1 else None, weekdays=False,
            )
            self.session_service.add_message(session.session_id, "assistant", text)
            return EditOutcome(text=text, facts=facts)

        new_days = copy.deepcopy(days)
        replacement = MealCourse.from_candidate(choice)
        # The plate keeps its place in the meal: a main stays a main, a side
        # stays a side, and the order the UI renders is untouched.
        replacement.role = getattr(old_course, "role", "main")
        # And it stays the plate of the diners it was for. Dropping this would
        # turn the session member's half of a split meal into a dish for the
        # whole table, beside the other diners' own.
        replacement.eaten_by = tuple(getattr(old_course, "eaten_by", ()) or ())
        if new_rich:
            replacement.nutrition = new_rich.nutrition_dict() or replacement.nutrition
            # `or` and not a plain assignment: enrichment that came back without
            # a picture must not erase the one the candidate arrived with.
            replacement.image_url = new_rich.image_url or replacement.image_url
        replacement.match_reasons = [
            {"kind": "pinned", "label": (
                texts.say("reason.swapped") if texts.active() else "swapped at your request")}
        ]
        new_days[di].meals[mi].plates[pi] = replacement

        metrics = {  # a slot swap doesn't re-grade the plan
            "llm_score": plan.llm_score, "llm_reasoning": plan.llm_reasoning,
            "fvs_count": plan.fvs_count, "fvs_reasoning": plan.fvs_reasoning,
            "diversity_llm_score": plan.diversity_llm_score,
            "diversity_llm_reasoning": plan.diversity_llm_reasoning,
            "guideline_adherence_score": plan.guideline_adherence_score,
            "guideline_adherence_reasoning": plan.guideline_adherence_reasoning,
        }
        new_plan = MealPlan.from_days(
            new_days,
            reasoning=f"Swapped day {target_day} {meal_type}: {predicate.directive}",
            metrics=metrics,
        )
        # Set before storing: `refine_prepared_meal_plan` serializes to the
        # database inside the call, so anything attached afterwards would be
        # missing from the row the next reload reads.
        new_plan.constraints_applied = plan.constraints_applied
        new_plan.personalization_summary = plan.personalization_summary
        new_plan = self.session_service.refine_prepared_meal_plan(
            session.session_id, new_plan,
        )

        # A day is reported only when the plan HAS days. On a single-day plan
        # `target_day` is 1 by construction, and carrying it made the reply
        # name a day the member never mentioned ("Monday's dinner" on a plan
        # with one unnamed day) and made the UI look for a slot key of
        # "1-dinner" where the single-day canvas renders "dinner" — so the
        # before/after flash never fired either.
        changed = [self._changed_slot(
            meal_type, target_day if len(days) > 1 else None,
            old_course.title, old_rich, choice.title, new_rich, predicate,
        )]
        for key in ("named_dish", "named_miss"):
            if key in facts:
                changed[0][key] = facts[key]
        facts.update({"changed": changed[0]})
        text = self._success_text(changed[0], predicate, weekdays=False)

        self._record_edit(session, meal_type, old_course, choice, facts)
        self.session_service.add_message(session.session_id, "assistant", text)
        return EditOutcome(
            text=text, meal_plan=new_plan, changed_slots=changed, facts=facts,
        )

    @staticmethod
    def _structured_miss_text(days: list, day: int, meal_type: str) -> str:
        """Say what the plan actually covers rather than editing the wrong slot."""
        numbers = [int(getattr(dp, "day", i + 1)) for i, dp in enumerate(days)]
        matching = [dp for i, dp in enumerate(days) if numbers[i] == day]
        if not matching and texts.active():
            return texts.say(
                "edit.no_day", span=", ".join(texts.day(n, weekdays=False) for n in numbers),
                day=texts.day(day, weekdays=False),
            )
        if not matching:
            span = ", ".join(f"day {n}" for n in numbers)
            return (
                f"This plan covers {span} — I don't have a day {day} to change. "
                "Tell me which of those you meant and I'll swap it."
            )
        have = [m.meal_type for m in matching[0].meals]
        if texts.active():
            return texts.say(
                "edit.no_meal", meal=texts.quote(texts.meal(meal_type)),
                have=", ".join(texts.meal(m) for m in have) or texts.say("edit.no_meals"),
            )
        # Offering to ADD it, not asking which existing meal to change.
        #
        # The old sentence sent the member in a circle: they asked for a meal
        # the plan does not have, and were asked to pick one it does. Saying
        # "ask me to add it" is the way out, and the shape reader upstream
        # (`shape_intent`) is what makes "add breakfast" work when they do.
        return (
            f"This plan has no {meal_type} — it has "
            f"{', '.join(have) or 'no meals'}. Say \"add {meal_type}\" and I "
            f"will plan one in, or tell me which of those to change instead."
        )

    def _edit_weekly(self, session, day: int, meal_type: str, predicate, original_message: str) -> EditOutcome:
        plan = session.get_current_weekly_plan()
        if plan is None:
            text = (texts.say("edit.no_weekly") if texts.active() else
                    "I couldn't find the current weekly plan to edit.")
            self.session_service.add_message(session.session_id, "assistant", text)
            return EditOutcome(text=text)

        meal_idx = MEAL_IDX[meal_type]
        target = next(
            (e for e in plan.entries if e.get("day") == day and e.get("meal_idx") == meal_idx),
            None,
        )
        if target is None:
            text = (texts.say("edit.no_slot", slot=texts.slot(meal_type, day)) if texts.active() else
                    f"I couldn't find {meal_type} on {DAY_NAMES[day - 1]} in the current plan.")
            self.session_service.add_message(session.session_id, "assistant", text)
            return EditOutcome(text=text)

        old = target.get("recipe", {})
        all_ids = [str(e.get("recipe", {}).get("recipe_id", "")) for e in plan.entries]
        choice, old_rich, new_rich, facts = self._replacement_in_time(
            session, meal_type, predicate, str(old.get("recipe_id", "")),
            all_ids + self._standing_exclusions(session),
        )

        if choice is None:
            text = self._failure_text(meal_type, predicate, facts, day=day)
            self.session_service.add_message(session.session_id, "assistant", text)
            return EditOutcome(text=text, facts=facts)

        replacement = {
            "recipe_id": choice.recipe_id,
            "recipe_title": choice.title,
            "recipe_ingredients": choice.ingredients,
            "recipe_directions": choice.directions,
            "pinned": True,
        }
        if new_rich:
            nutrition = new_rich.nutrition_dict()
            if nutrition:
                replacement["nutrition"] = nutrition
            replacement["image_url"] = new_rich.image_url
            replacement["tags"] = new_rich.tags or []
            replacement["dish_types"] = new_rich.dish_types or []

        # Slots that eat this one's leftovers (M10). Editing the dinner that a
        # later lunch is a second serving of cannot leave that lunch pointing
        # at a dish the week no longer contains: `repeat_facts` would drop the
        # now-false claim, which keeps the member from being lied to, but it
        # would leave an unexplained duplicate on the plate and a violated row
        # in the ledger. So the edit follows the food — that is what "cook
        # once, eat twice" means, and it is the only reading in which the two
        # slots still describe the same act of cooking.
        dependents = self._leftover_dependents(plan.entries, target)

        # PATCH: copy entries, replace only the target slot (and anything that
        # was eating it). No 21-meal regen.
        new_entries = []
        for entry in plan.entries:
            if entry is target:
                new_entries.append({
                    **entry,
                    "recipe": dict(replacement),
                    "reward": entry.get("reward", 0.0),
                })
            elif any(entry is dependent for dependent in dependents):
                # Same dish, still marked as the leftover of the same slot —
                # the relationship is unchanged, only the food is. `pinned` is
                # dropped: the member asked to change the dinner, not to anchor
                # its lunch.
                follows = {
                    key: value for key, value in replacement.items()
                    if key != "pinned"
                }
                follows["repeat_of_day"] = _recipe_of(entry).get("repeat_of_day")
                follows["repeat_source"] = _recipe_of(entry).get("repeat_source")
                follows["leftover_of"] = dict(_recipe_of(entry)["leftover_of"])
                new_entries.append({
                    **entry,
                    "recipe": follows,
                    "reward": entry.get("reward", 0.0),
                })
            else:
                new_entries.append(dict(entry))
        # Day summaries + explainability reflect the patched week (M6/M7).
        # No planner ran, so there are no selection events; ledger statuses
        # come from the final counts alone, and the feedback rows stay out
        # (a patch doesn't consult feedback exclusions — claiming them
        # here would be unverified).
        day_summaries = build_day_summaries(new_entries)
        explainability = build_weekly_explainability(
            new_entries, session.user_profile,
            selection_events=[], day_summaries=day_summaries,
        )
        new_plan = self.session_service.refine_weekly_meal_plan(
            session.session_id, new_entries,
            day_summaries=day_summaries, explainability=explainability,
        )

        changed = [self._changed_slot(
            meal_type, day, old.get("recipe_title", ""), old_rich,
            choice.title, new_rich, predicate,
        )]
        facts.update({"changed": changed[0]})
        text = self._success_text(changed[0], predicate)
        if dependents:
            # Said, not done quietly. A member who edits one slot and finds two
            # cards changed has been surprised by their own plan; the sentence
            # is what makes the cascade a feature rather than a bug report.
            followed = sorted(
                {int(e.get("day") or 0) for e in dependents}
            )
            names = ", ".join(
                DAY_NAMES[d - 1] for d in followed if 1 <= d <= len(DAY_NAMES)
            )
            facts["leftovers_followed"] = [
                {"day": d, "meal_type": "lunch"} for d in followed
            ]
            text += (
                f" {names} lunch was the leftovers of that dinner, so it "
                "follows the swap."
                if len(followed) == 1 else
                f" {names} lunches were the leftovers of that dinner, so they "
                "follow the swap."
            )
        self.session_service.add_message(session.session_id, "assistant", text)
        return EditOutcome(
            text=text, weekly_meal_plan=new_plan, changed_slots=changed, facts=facts,
        )

    # ------------------------------------------------------------------ #
    # Formatting                                                           #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _leftover_dependents(entries: list, target: dict) -> list:
        """Entries serving ``target``'s dish again as leftovers (M10).

        Matched on the slot the leftover names AND on the recipe id, not on
        the slot alone: a stale marker left by an earlier edit points at a
        slot that no longer holds its dish, and cascading a swap into it would
        overwrite an unrelated meal the member never asked about.
        """
        day = target.get("day")
        meal_type = str(target.get("meal_type") or "").lower()
        recipe_id = str(_recipe_of(target).get("recipe_id") or "")
        if not recipe_id or not isinstance(day, int):
            return []
        out = []
        for entry in entries:
            if entry is target:
                continue
            marker = _recipe_of(entry).get("leftover_of")
            if not isinstance(marker, dict):
                continue
            if str(_recipe_of(entry).get("recipe_id") or "") != recipe_id:
                continue
            if (
                marker.get("day") == day
                and str(marker.get("meal_type") or "").lower() == meal_type
            ):
                out.append(entry)
        return out

    @staticmethod
    def _changed_slot(meal_type, day, old_title, old_rich, new_title, new_rich, predicate) -> dict:
        return {
            "meal_type": meal_type,
            "day": day,
            "old": {"title": old_title, "kcal": old_rich.kcal if old_rich else None},
            "new": {"title": new_title, "kcal": new_rich.kcal if new_rich else None},
            "directive": predicate.directive,
            "verified": predicate.verifiable,
        }

    @staticmethod
    def _slot_phrase(meal_type: str, day: Optional[int], *, weekdays: bool) -> str:
        """Name the slot the way the plan is entitled to name it.

        A weekly plan's day 3 IS Wednesday. A multi-day plan on the daily
        canvas has no weekdays at all — it starts when the member cooks it — so
        "I swapped Wednesday's dinner" answered a swap on day 3 of a plan that
        has no Wednesday in it. `_named_day` already refuses to READ weekdays
        there for exactly this reason; the reply now agrees with it.
        """
        if not day:
            return f"the {meal_type}"
        if weekdays and 1 <= int(day) <= 7:
            return f"{DAY_NAMES[int(day) - 1]}'s {meal_type}"
        return f"day {int(day)}'s {meal_type}"

    @staticmethod
    def _success_text(changed: dict, predicate, *, weekdays: bool = True) -> str:
        if texts.active():
            return EditService._success_text_localized(changed, predicate, weekdays=weekdays)
        where = EditService._slot_phrase(
            changed["meal_type"], changed["day"], weekdays=weekdays,
        )
        text = f"Done — I swapped {where}: “{changed['old']['title']}” → “{changed['new']['title']}”."
        old_kcal, new_kcal = changed["old"]["kcal"], changed["new"]["kcal"]
        if predicate.kind == "lighter" and old_kcal and new_kcal:
            text += f" That takes it from {old_kcal:.0f} to {new_kcal:.0f} kcal per serving."
        elif predicate.kind == "uses_ingredient":
            text += f" Verified: it uses your {predicate.tag} — less food waste."
        elif predicate.verifiable and changed["verified"]:
            text += f" Verified: the new pick satisfies “{changed['directive']}”."
        elif changed.get("named_dish"):
            # The member named this dish and we found exactly it — no hedging.
            pass
        elif changed.get("named_miss"):
            text += (
                f" I couldn't find “{changed['named_miss']}” in our recipes, "
                "so I picked a fitting alternative — name another dish if "
                "you had one in mind."
            )
        elif not predicate.verifiable:
            text += f" I picked the best match for “{changed['directive']}” — tell me if it's not quite right."
        return text

    @staticmethod
    def _success_text_localized(changed: dict, predicate, *, weekdays: bool) -> str:
        """`_success_text` in the reader's language (src/texts.py), same branches."""
        text = texts.say(
            "edit.done",
            where=texts.slot(changed["meal_type"], changed["day"], weekdays=weekdays),
            old=texts.quote(changed["old"]["title"]),
            new=texts.quote(changed["new"]["title"]),
        )
        old_kcal, new_kcal = changed["old"]["kcal"], changed["new"]["kcal"]
        directive = texts.quote(texts.term(changed["directive"]))
        if predicate.kind == "lighter" and old_kcal and new_kcal:
            text += texts.say("edit.lighter", old=f"{old_kcal:.0f}", new=f"{new_kcal:.0f}")
        elif predicate.kind == "uses_ingredient":
            text += texts.say("edit.uses", tag=predicate.tag)
        elif predicate.verifiable and changed["verified"]:
            text += texts.say("edit.verified", directive=directive)
        elif changed.get("named_dish"):
            pass
        elif changed.get("named_miss"):
            text += texts.say("edit.named_miss", dish=texts.quote(changed["named_miss"]))
        elif not predicate.verifiable:
            text += texts.say("edit.best_match", directive=directive)
        return text

    @staticmethod
    def _failure_text(meal_type, predicate, facts, day=None, *,
                      weekdays: bool = True) -> str:
        if facts.get("failure") == "out_of_time":
            # Not "nothing passes the bar": nothing was looked at in full, and
            # saying otherwise would send the member to relax a requirement
            # that was never the problem.
            if texts.active():
                return texts.say(
                    "edit.out_of_time",
                    where=texts.slot(meal_type, day, weekdays=weekdays),
                )
            where = EditService._slot_phrase(meal_type, day, weekdays=weekdays)
            return (f"I couldn't find a replacement for {where} in time, so "
                    "I kept the meal you have. Try again in a moment.")
        if texts.active():
            text = texts.say(
                "edit.failed",
                where=texts.slot(meal_type, day, weekdays=weekdays),
                directive=texts.quote(texts.term(predicate.directive)),
            )
            nearest = facts.get("nearest_miss")
            if nearest and nearest.get("kcal") is not None:
                return text + texts.say(
                    "edit.failed_nearest", title=texts.quote(nearest["title"]),
                    kcal=f"{nearest['kcal']:.0f}",
                )
            return text + texts.say("edit.failed_relax")
        where = EditService._slot_phrase(meal_type, day, weekdays=weekdays)
        text = (f"I looked for a replacement for {where} that's provably "
                f"“{predicate.directive}”, but nothing in the matching recipes passes the bar")
        nearest = facts.get("nearest_miss")
        if nearest and nearest.get("kcal") is not None:
            text += (f" — the closest is “{nearest['title']}” at {nearest['kcal']:.0f} kcal "
                     "per serving. Want that one, or should I relax something else?")
        else:
            text += ". Want me to relax the requirement or another constraint?"
        return text

    def _record_edit(self, session, meal_type: str, old_course, choice, facts: dict) -> None:
        """What this swap means for the NEXT plan, not just this one.

        Two standing facts, and both were previously half-wired:

        * a dish the member NAMED and got is anchored, so the next refinement
          re-pins it instead of regenerating it away;
        * the dish they swapped away is excluded, so it cannot come back.

        Best-effort: a state write that fails costs the memory, never the swap
        the member can already see.
        """
        from models.planning_state import PlanningStateDelta

        rejected = getattr(old_course, "recipe_id", "") or ""
        anchors = (
            {meal_type: choice.recipe_id} if facts.get("named_dish") else None
        )
        if not rejected and not anchors:
            return
        try:
            state = self.session_service.get_planning_state(session.session_id)
            self.session_service.set_planning_state(
                session.session_id,
                state.merge(PlanningStateDelta(
                    anchors=anchors,
                    excluded_recipe_ids=(rejected,) if rejected else (),
                )),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[%s] Could not record the edit as standing state: %s",
                session.session_id, exc,
            )

    def _standing_exclusions(self, session) -> list[str]:
        """Recipes the member already rejected (downvote, "not that one").

        A swap that could resurrect one of them reads as not listening —
        the same rule regeneration already follows. Best-effort: an
        unreadable state costs the exclusion, never the swap.
        """
        try:
            state = self.session_service.get_planning_state(session.session_id)
            return [r for r in state.excluded_recipe_ids if r]
        except Exception:  # noqa: BLE001
            return []

    def _get_session(self, session_id: str):
        session = self.session_service.get_session(session_id)
        if not session:
            raise ValueError(f"Session {session_id} not found")
        return session
