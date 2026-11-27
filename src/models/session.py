"""
Session domain models — conversation, meal plans, and plan canvases.

A *canvas* is the versioned lineage of plans of one type (daily or weekly)
within a session: ``current_id`` points at the version shown to the user,
``root_id`` at the first version of the lineage. Refinements create new
versions (``version`` + ``parent_id``); switching plan types freezes the old
canvas without deleting it, so history stays retrievable.

Clarification state is a plain JSON-able dict (see
``services.clarification.ClarificationState``) persisted on the session row —
never a live object — so sessions survive restarts and replicas.
"""

import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal, Optional

from models.recipe import CandidateRecipe


def _utcnow() -> datetime:
    """Aware UTC now — every timestamp in the domain model carries tzinfo."""
    return datetime.now(timezone.utc)

MAX_MESSAGES_PER_SESSION = int(os.getenv("SESSION_MAX_MESSAGES", "200"))

Intent = Literal[
    "daily_plan", "weekly_plan", "refine_plan", "edit_plan_slot",
    "switch_plan_type", "nutrition_question", "plan_question",
    "favorites_offer", "score_plan", "chat",
]


@dataclass
class Message:
    role: Literal["user", "assistant"]
    content: str
    timestamp: datetime = field(default_factory=_utcnow)
    intent: Optional[Intent] = None
    plan_id: Optional[str] = None  # references MealPlan.id or WeeklyMealPlan.id
    # FoodScholar provenance (dict form of models.attribution.Attribution) —
    # persisted so the citation box survives conversation reloads.
    attribution: Optional[dict] = None
    # Everything else the turn produced: memory nudges, slot-edit proofs, the
    # plan-parameter card. Persisted for the same reason `attribution` is —
    # they were grafted onto the message client-side, so a reload erased them.
    extras: Optional[dict] = None
    # Plan-scorer payload on a score_plan reply — persisted so the score card
    # survives conversation reloads, like the citation box above.
    plan_score: Optional[dict] = None


@dataclass
class MealCourse:
    recipe_id: str
    title: str
    ingredients: str
    directions: str
    # M4 enrichment (RecipeWrangler batch details; None/[] when unavailable)
    nutrition: Optional[dict] = None       # {kcal, protein_g, carbs_g, fat_g, nutri_score_label}
    image_url: Optional[str] = None
    # Why this recipe was chosen — transparency chips in the UI
    match_reasons: list = field(default_factory=list)   # [{kind, label}]
    # A MealCourse is one PLATE within a meal. Default "main" keeps every
    # existing single-course plan a single main plate (DYNAMIC_MEALS_PLAN.md).
    role: str = "main"                                  # main | side | dessert | drink
    # The FoodOn-derived food groups of the recipe on this plate. Carried so a
    # finished plan can be MEASURED against a food-based guideline — "wholemeal
    # cereals at each meal", "no dairy servings" — rather than only searched
    # for. See `CandidateRecipe.food_groups`.
    food_groups: tuple = ()
    # Member ids of the diners who eat this plate. Empty: the whole table,
    # which is every plate of every plan that does not split a meal. See
    # `models.household` for the ordering contract that goes with it.
    eaten_by: tuple = ()

    @classmethod
    def from_candidate(cls, candidate: CandidateRecipe) -> "MealCourse":
        """A plate from a candidate, carrying what the candidate already knows.

        `image_url` and `nutrition` used to be dropped here and re-fetched from
        `/recipes/details` afterwards — so a swap whose enrichment call came
        back empty produced a plate with no picture, and the member saw the meal
        change while the image did not. RecipeWrangler sends both with every
        candidate; discarding them and hoping a second request returns them is
        two ways to fail where there was one.

        Enrichment still runs and still wins where it has more (it is the only
        source of `nutri_score_label`), so this is a floor, not a replacement.
        """
        return cls(
            recipe_id=candidate.recipe_id,
            title=candidate.title,
            ingredients=candidate.ingredients,
            directions=candidate.directions,
            image_url=getattr(candidate, "image_url", None),
            nutrition=getattr(candidate, "nutrition", None),
            food_groups=tuple(getattr(candidate, "food_groups", ()) or ()),
        )

    def to_candidate(self) -> CandidateRecipe:
        """Back-convert for patch edits (unchanged slots of a new version)."""
        return CandidateRecipe(
            recipe_id=self.recipe_id, title=self.title,
            ingredients=self.ingredients, directions=self.directions,
            food_groups=tuple(self.food_groups or ()),
        )


@dataclass
class Meal:
    """Everything eaten at one slot — an ordered list of plates (>= 1).

    Today's plans have exactly one 'main' plate per meal; multi-plate meals
    (DYNAMIC_MEALS_PLAN.md) add sides/desserts here without touching the
    per-meal nutrition budget (a meal is the sum of its plates)."""
    meal_type: str
    plates: list                                # list[MealCourse], >= 1

    @property
    def main(self) -> "MealCourse":
        """The primary plate — the single course for a legacy meal.

        In a meal whose plates are not all for everyone, the session member's
        plates are listed first (`models.household`), so this is the session
        member's main. That is the meaning every caller of it already assumed.
        """
        mains = [p for p in self.plates if getattr(p, "role", "main") == "main"]
        return (mains or self.plates)[0]

    def main_for(self, member_id: str) -> "MealCourse":
        """The main this member eats; `main` when they eat none of them."""
        from models.household import eats

        mains = [
            p for p in self.plates
            if getattr(p, "role", "main") == "main" and eats(p, member_id)
        ]
        return mains[0] if mains else self.main


@dataclass
class DayPlan:
    """One day of meals, 1-based day index (1 = Monday for weekly)."""
    day: int
    meals: list                                 # list[Meal], ordered


@dataclass
class MealPlan:
    id: str
    created_at: datetime
    breakfast: MealCourse
    lunch: MealCourse
    dinner: MealCourse
    reasoning: str
    # Version lineage — v1 has parent_id=None; each refinement increments version
    version: int = 1
    parent_id: Optional[str] = None
    llm_score: int = 0
    llm_reasoning: str = ""
    fvs_count: int = 0
    fvs_reasoning: str = ""
    diversity_llm_score: int = 0
    diversity_llm_reasoning: str = ""
    guideline_adherence_score: int = 0
    guideline_adherence_reasoning: str = ""
    # M4 transparency: the constraint ledger and personalization counts the
    # UI renders above the plan ([{constraint, type, status, source}]).
    constraints_applied: list = field(default_factory=list)
    personalization_summary: Optional[dict] = None
    # Multi-plate / N-day storage (DYNAMIC_MEALS_PLAN.md phase 1, additive).
    # None => this is a legacy single-plate, single-day plan and the three
    # scalar courses above are canonical. When set, `days` is the source of
    # truth and the scalars mirror day-1's first plate per meal for back-compat.
    days: Optional[list] = None                 # list[DayPlan] | None

    @property
    def day_plans(self) -> list:
        """Uniform plates-as-list view — every reader can iterate days →
        meals → plates regardless of how the plan was built. Explicit `days`
        wins; otherwise the three scalar courses become one day of
        single-plate meals (byte-identical intent to today)."""
        if self.days is not None:
            return self.days
        return [DayPlan(day=1, meals=[
            Meal("breakfast", [self.breakfast]),
            Meal("lunch", [self.lunch]),
            Meal("dinner", [self.dinner]),
        ])]

    @property
    def is_multiplate(self) -> bool:
        return self.days is not None

    @classmethod
    def from_days(
        cls,
        days: list,
        reasoning: str,
        metrics: Optional[dict] = None,
        version: int = 1,
        parent_id: Optional[str] = None,
    ) -> "MealPlan":
        """Build a general (multi-plate / N-day) plan. The scalar
        breakfast/lunch/dinner mirror day-1's first plate per meal so legacy
        readers and the wire response keep working during rollout."""
        if not days or not days[0].meals:
            raise ValueError("from_days needs at least one day with one meal")
        by_type = {m.meal_type: m.main for m in days[0].meals}
        blank = MealCourse("", "", "", "")
        metrics = metrics or {}
        return cls(
            id=str(uuid.uuid4()),
            created_at=_utcnow(),
            breakfast=by_type.get("breakfast", blank),
            lunch=by_type.get("lunch", blank),
            dinner=by_type.get("dinner", blank),
            reasoning=reasoning,
            version=version,
            parent_id=parent_id,
            days=days,
            llm_score=int(metrics.get("llm_score", 0)),
            llm_reasoning=str(metrics.get("llm_reasoning", "")),
            fvs_count=int(metrics.get("fvs_count", 0)),
            fvs_reasoning=str(metrics.get("fvs_reasoning", "")),
            diversity_llm_score=int(metrics.get("diversity_llm_score", 0)),
            diversity_llm_reasoning=str(metrics.get("diversity_llm_reasoning", "")),
            guideline_adherence_score=int(metrics.get("guideline_adherence_score", 0)),
            guideline_adherence_reasoning=str(metrics.get("guideline_adherence_reasoning", "")),
        )

    @classmethod
    def from_courses(
        cls,
        courses: list[CandidateRecipe],
        reasoning: str,
        metrics: Optional[dict] = None,
        version: int = 1,
        parent_id: Optional[str] = None,
    ) -> "MealPlan":
        """Build a plan from [breakfast, lunch, dinner] candidates + quality metrics."""
        if len(courses) != 3:
            raise ValueError(f"A daily plan needs exactly 3 courses, got {len(courses)}")
        metrics = metrics or {}
        return cls(
            id=str(uuid.uuid4()),
            created_at=_utcnow(),
            breakfast=MealCourse.from_candidate(courses[0]),
            lunch=MealCourse.from_candidate(courses[1]),
            dinner=MealCourse.from_candidate(courses[2]),
            reasoning=reasoning,
            version=version,
            parent_id=parent_id,
            llm_score=int(metrics.get("llm_score", 0)),
            llm_reasoning=str(metrics.get("llm_reasoning", "")),
            fvs_count=int(metrics.get("fvs_count", 0)),
            fvs_reasoning=str(metrics.get("fvs_reasoning", "")),
            diversity_llm_score=int(metrics.get("diversity_llm_score", 0)),
            diversity_llm_reasoning=str(metrics.get("diversity_llm_reasoning", "")),
            guideline_adherence_score=int(metrics.get("guideline_adherence_score", 0)),
            guideline_adherence_reasoning=str(metrics.get("guideline_adherence_reasoning", "")),
        )


@dataclass
class WeeklyMealPlan:
    id: str
    created_at: datetime
    entries: list[dict]
    # Version lineage
    version: int = 1
    parent_id: Optional[str] = None
    # M6 presentation: {day (1-7) -> short headline, e.g. "dinner with fish"}.
    # Additive like MealPlan.constraints_applied — {} on plans stored before M6.
    day_summaries: dict = field(default_factory=dict)
    # M7 explainability — measured constraint ledger (statuses: satisfied |
    # relaxed | violated), personalization counts, deterministic weekly
    # metrics (variety, guideline checklist, nutrition trackers, per-day
    # breakdown, selection events), and a whole-week justification.
    # All additive: empty defaults on plans stored before M7.
    constraints_applied: list = field(default_factory=list)
    personalization_summary: Optional[dict] = None
    metrics: dict = field(default_factory=dict)
    reasoning: str = ""


@dataclass
class PlanCanvas:
    """Live canvas pointer for one plan type (see module docstring)."""

    plan_type: Literal["daily", "weekly"]
    current_id: str
    root_id: str


@dataclass
class Session:
    session_id: str
    member_id: str
    user_profile: dict

    # Member-facing name. None means never titled; the UI falls back to the
    # first user message so naming is a choice, not a chore.
    title: Optional[str] = None

    # Unified conversation thread (user + assistant turns, all intents)
    conversation: list[Message] = field(default_factory=list)

    # Plan stores (separate for typed access)
    meal_plans: list[MealPlan] = field(default_factory=list)
    weekly_meal_plans: list[WeeklyMealPlan] = field(default_factory=list)

    # Two independent canvases — one per plan type
    daily_canvas: Optional[PlanCanvas] = None
    weekly_canvas: Optional[PlanCanvas] = None

    max_messages: int = MAX_MESSAGES_PER_SESSION

    # Clarification flow: "clarifying" while a question is outstanding.
    # ``clarification`` is the serialized ClarificationState dict (or None).
    state: Literal["ready", "clarifying"] = "ready"
    clarification: Optional[dict] = None

    created_at: datetime = field(default_factory=_utcnow)

    # ------------------------------------------------------------------ #
    # Canvas helpers                                                       #
    # ------------------------------------------------------------------ #

    @property
    def active_canvas(self) -> Optional[PlanCanvas]:
        """The most recently updated canvas — drives refine_plan routing."""
        daily_ts = self._canvas_ts(self.daily_canvas)
        weekly_ts = self._canvas_ts(self.weekly_canvas)
        if daily_ts is None and weekly_ts is None:
            return None
        if weekly_ts is None:
            return self.daily_canvas
        if daily_ts is None:
            return self.weekly_canvas
        return self.daily_canvas if daily_ts >= weekly_ts else self.weekly_canvas

    def _canvas_ts(self, canvas: Optional[PlanCanvas]) -> Optional[datetime]:
        if canvas is None:
            return None
        plan = self._find_plan(canvas.plan_type, canvas.current_id)
        return plan.created_at if plan else None

    @property
    def active_canvas_updated_at(self) -> Optional[datetime]:
        """Timestamp of the active canvas's current plan (recency ordering
        across a member's sessions — see the dashboard current-plans lookup)."""
        return self._canvas_ts(self.active_canvas)

    def _find_plan(self, plan_type: str, plan_id: str):
        if plan_type == "daily":
            return next((p for p in self.meal_plans if p.id == plan_id), None)
        return next((p for p in self.weekly_meal_plans if p.id == plan_id), None)

    def get_current_daily_plan(self) -> Optional[MealPlan]:
        if self.daily_canvas is None:
            return None
        return self._find_plan("daily", self.daily_canvas.current_id)

    def get_current_weekly_plan(self) -> Optional[WeeklyMealPlan]:
        if self.weekly_canvas is None:
            return None
        return self._find_plan("weekly", self.weekly_canvas.current_id)

    @property
    def is_at_message_limit(self) -> bool:
        return len(self.conversation) >= self.max_messages

    @classmethod
    def create(cls, member_id: str, user_profile: dict) -> "Session":
        return cls(
            session_id=str(uuid.uuid4()),
            member_id=member_id,
            user_profile=user_profile,
        )
