"""
FoodChat HTTP API.

All conversational traffic goes through ONE endpoint —
``POST /foodchat/sessions/{session_id}/chat`` — which classifies intent
server-side and routes internally (see services/orchestrator_service.py).
The remaining endpoints are session lifecycle, plan/canvas reads,
paginated conversation history, and message feedback.

Authorization model — two layers, and neither is optional.

The gateway authenticates the Keycloak user and checks that they own the
household member they name. It then SIGNS that answer into an
``X-WiseFood-Member`` assertion (see auth.py), because only the gateway can
answer "does this user own this member" — the household tables live there.

FoodChat verifies the signature on every member-scoped request and requires the
``member_id`` in the request to match the member the gateway vouched for. That
is what makes reaching this service's port insufficient to act as someone else.
Then, as before, every session-scoped endpoint checks that the member owns the
session, returning 404 on a mismatch — never 403, which would confirm that a
session id is real.

Both checks live in ``_require_session``. A new session-scoped route that skips
it fails ``tests/test_route_authorization.py``, which is parameterised over the
router's own route table.

Removed in M0 (see CHANGES.md): the legacy pre-orchestrator endpoints
``POST/GET /sessions/{id}/messages`` and ``POST/GET /sessions/{id}/weekly``.
Their gateway proxies were removed in the same change.
"""

import logging
from contextlib import contextmanager
from datetime import datetime
from typing import Annotated, Dict, List, Literal, Optional

from fastapi import APIRouter, HTTPException, Path, Query, Response, status
from sqlalchemy import text as sa_text
from pydantic import BaseModel, Field

import auth
import obs_context
import services
from db import (
    SessionLocal,
    db_upsert_feedback,
    db_get_message_by_id,
    db_list_feedback,
)
from models.planning_state import MAX_PANTRY_ITEM_CHARS, MAX_PANTRY_ITEMS
from models.session import MealCourse
from services import admission, plan_parameters, turn_budget
from services.candidates_client import MEAL_SLOTS
from services.orchestrator_service import OrchestratorService, SessionAccessError
from services.profile_service import DinerNotInHousehold
from services.session_service import MessageLimitReached

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/foodchat",
    tags=["foodchat"],
    responses={404: {"description": "Not found"}},
)


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

# A member id is a UUID from the gateway. Bounded and NON-EMPTY on every model
# and query that takes one: an empty `member_id` used to reach
# `get_session(member_id="")`, whose ownership check was `if member_id and …`
# — so an empty id skipped it and read anyone's session.
MAX_MEMBER_ID_CHARS = 128
MemberId = Annotated[str, Field(min_length=1, max_length=MAX_MEMBER_ID_CHARS)]
MemberPath = Path(..., min_length=1, max_length=MAX_MEMBER_ID_CHARS)

# Input bounds (FC-13). A household is a handful of people; a memory value is
# a food or a condition; the pantry bounds live with the state they cap.
MAX_DINERS = 12
MAX_MEMORY_VALUE_CHARS = 100


class CreateSessionRequest(BaseModel):
    member_id: MemberId
    # Household members this session cooks for (M3). The primary member is
    # always included; extra diners contribute hard constraints (allergies,
    # diets — union) and soft preferences (weighted below the primary's).
    # Bounded: each entry costs several gateway calls (FC-13).
    cooking_for: Optional[List[MemberId]] = Field(None, max_length=MAX_DINERS)


class SessionResponse(BaseModel):
    session_id: str
    member_id: str
    state: str
    message_count: int
    created_at: datetime
    # Auto-named from the opening message on the first turn, and renamable
    # thereafter (PATCH /sessions/{id}) — a member name always wins. None
    # only when titling declined or failed; the client then falls back to
    # the created_at timestamp. It never fell back to the first user
    # message, which is what this comment used to claim.
    title: Optional[str] = None


class RenameSessionRequest(BaseModel):
    member_id: MemberId
    title: str = Field(..., min_length=1, max_length=120)


class SavePlanRequest(BaseModel):
    member_id: MemberId
    saved: bool = True
    # Optional custom name; defaults to the session title or plan type.
    title: Optional[str] = Field(None, max_length=120)


class SavedPlanResponse(BaseModel):
    plan_id: str
    session_id: str
    plan_type: str
    saved_title: Optional[str] = None
    saved_at: Optional[datetime] = None
    created_at: Optional[datetime] = None
    plan: dict


class MatchReasonResponse(BaseModel):
    """Why a recipe is in the plan — transparency chip (M4a)."""
    kind: str        # pinned | favorite | memory | profile | feedback | diner | guideline
    label: str


class MealCourseResponse(BaseModel):
    recipe_id: str
    title: str
    ingredients: str
    directions: str
    # M4 enrichment — null/[] when RecipeWrangler data is unavailable
    nutrition: Optional[dict] = None      # {kcal, protein_g, carbs_g, fat_g, nutri_score_label}
    image_url: Optional[str] = None
    match_reasons: List[MatchReasonResponse] = []
    role: str = "main"                    # main | side | dessert | drink
    # Member ids of the diners this plate is for; [] = the whole table. The UI
    # already holds the household, so it maps ids to names itself.
    eaten_by: List[str] = []

    @classmethod
    def from_meal_course(cls, course: MealCourse) -> "MealCourseResponse":
        return cls(
            recipe_id=course.recipe_id,
            title=course.title,
            ingredients=course.ingredients,
            directions=course.directions,
            nutrition=course.nutrition,
            image_url=course.image_url,
            match_reasons=[MatchReasonResponse(**r) for r in (course.match_reasons or [])],
            role=getattr(course, "role", "main"),
            eaten_by=list(getattr(course, "eaten_by", ()) or ()),
        )


class MealResponse(BaseModel):
    """One meal = an ordered list of plates (DYNAMIC_MEALS_PLAN.md)."""
    meal_type: str
    plates: List[MealCourseResponse]


class DayPlanResponse(BaseModel):
    day: int
    meals: List[MealResponse]


class MealPlanResponse(BaseModel):
    id: str
    created_at: datetime
    version: int
    parent_id: Optional[str] = None
    breakfast: MealCourseResponse
    lunch: MealCourseResponse
    dinner: MealCourseResponse
    reasoning: str
    llm_score: int | None = None
    llm_reasoning: str | None = None
    fvs_count: int | None = None
    fvs_reasoning: str | None = None
    diversity_llm_score: int | None = None
    diversity_llm_reasoning: str | None = None
    guideline_adherence_score: int | None = None
    guideline_adherence_reasoning: str | None = None
    # M4a transparency: constraint ledger + personalization counts
    constraints_applied: List[dict] = []
    personalization_summary: Optional[dict] = None
    # Plates-as-list view (DYNAMIC_MEALS_PLAN.md phase 1). Additive: null for
    # legacy single-plate plans, so the UI keeps reading breakfast/lunch/dinner
    # until it migrates to `days`. Populated only for multi-plate / N-day plans.
    days: Optional[List[DayPlanResponse]] = None

    @classmethod
    def from_meal_plan(cls, mp) -> "MealPlanResponse":
        days = None
        if getattr(mp, "days", None) is not None:
            days = [
                DayPlanResponse(
                    day=d.day,
                    meals=[
                        MealResponse(
                            meal_type=m.meal_type,
                            plates=[MealCourseResponse.from_meal_course(p) for p in m.plates],
                        )
                        for m in d.meals
                    ],
                )
                for d in mp.days
            ]
        return cls(
            id=mp.id,
            created_at=mp.created_at,
            version=mp.version,
            parent_id=mp.parent_id,
            breakfast=MealCourseResponse.from_meal_course(mp.breakfast),
            lunch=MealCourseResponse.from_meal_course(mp.lunch),
            dinner=MealCourseResponse.from_meal_course(mp.dinner),
            reasoning=mp.reasoning,
            llm_score=mp.llm_score,
            llm_reasoning=mp.llm_reasoning,
            fvs_count=mp.fvs_count,
            fvs_reasoning=mp.fvs_reasoning,
            diversity_llm_score=mp.diversity_llm_score,
            diversity_llm_reasoning=mp.diversity_llm_reasoning,
            guideline_adherence_score=mp.guideline_adherence_score,
            guideline_adherence_reasoning=mp.guideline_adherence_reasoning,
            constraints_applied=mp.constraints_applied or [],
            personalization_summary=mp.personalization_summary,
            days=days,
        )


class WeeklyMealPlanEntryResponse(BaseModel):
    day: int
    meal_idx: int
    meal_type: str
    recipe: dict
    reward: float
    # Which plate of the meal this is. Two entries share a day, a slot and a
    # `meal_idx` when a dinner is served as a main and a salad; this is the only
    # thing that says which is which, and without it the field would be dropped
    # here by pydantic's default extra='ignore' and the UI would label the
    # plates "Dinner 1" and "Dinner 2".
    #
    # "main" for every plan made before meals could have plates, which is what
    # a single-dish entry is.
    role: str = "main"
    # Member ids of the diners this plate is for; [] = the whole table. Without
    # the field, pydantic's extra='ignore' would drop it here and a split meal
    # would reach the UI as two dinners for everyone.
    eaten_by: List[str] = []


class WeeklyMealPlanResponse(BaseModel):
    id: str
    created_at: datetime
    version: int
    parent_id: Optional[str] = None
    entries: List[WeeklyMealPlanEntryResponse]
    # M6: {day (1-7) -> short headline, e.g. "dinner with fish"}. Additive —
    # `entries` stays flat; the UI groups by day as before and gets a
    # headline per group. {} for plans stored before M6.
    day_summaries: Dict[int, str] = {}
    # M7 explainability (all additive, empty for pre-M7 plans):
    # - constraints_applied: hard/soft ledger rows [{constraint, type,
    #   status, source, detail?}] — weekly rows are MEASURED and status can
    #   be "satisfied" | "relaxed" | "violated" (daily only ever says
    #   "satisfied"; treat unknown statuses as informational).
    # - metrics: {variety, guideline_checklist, nutrition, days,
    #   selection_events} — deterministic weekly trackers (meat count,
    #   calorie budget, category distribution, per-day breakdown).
    # - reasoning: whole-week justification prose. Per-meal reasons ride on
    #   each entry's recipe dict as match_reasons [{kind, label}].
    constraints_applied: List[dict] = []
    personalization_summary: Optional[dict] = None
    metrics: dict = {}
    reasoning: str = ""

    @classmethod
    def from_weekly_meal_plan(cls, wmp) -> "WeeklyMealPlanResponse":
        return cls(
            id=wmp.id,
            created_at=wmp.created_at,
            version=wmp.version,
            parent_id=wmp.parent_id,
            entries=[WeeklyMealPlanEntryResponse(**entry) for entry in wmp.entries],
            day_summaries=getattr(wmp, "day_summaries", None) or {},
            constraints_applied=getattr(wmp, "constraints_applied", None) or [],
            personalization_summary=getattr(wmp, "personalization_summary", None),
            metrics=getattr(wmp, "metrics", None) or {},
            reasoning=getattr(wmp, "reasoning", None) or "",
        )


# What a person types, with room to paste a recipe or describe a week — and a
# ceiling, because every one of these is stored, replayed into a prompt, and
# billed by the token. Unbounded, one paste could carry a megabyte into the
# conversation history and into every subsequent turn's context.
MAX_MESSAGE_CHARS = 4000


class ChatRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=MAX_MESSAGE_CHARS)
    member_id: MemberId


class MemorySuggestionModel(BaseModel):
    """A consent nudge shown under an assistant message (M3).

    Echoed back by the client and written to the durable profile on accept,
    so every field is bounded (FC-13) — generously above what FoodChat itself
    generates, which is what a well-behaved client sends back.
    """
    id: str = Field(..., max_length=64)
    kind: str = Field(..., max_length=32)   # like | dislike | cuisine | constraint | allergy_hint | standing_seed
    value: str = Field(..., max_length=MAX_MEMORY_VALUE_CHARS)
    statement: str = Field(..., max_length=1000)
    # What in the turn supports this, echoed back on accept and stored with the
    # memory. It is the answer to "why am I seeing this?" in the memory panel,
    # and it was being extracted and then discarded. Stored truncated to 240.
    evidence: Optional[str] = Field(None, max_length=1000)


class CitationResponse(BaseModel):
    title: str
    source_type: str            # "article" | "guideline"
    url: Optional[str] = None
    label: Optional[str] = None  # short inline label, e.g. "G1"


class AttributionResponse(BaseModel):
    """Provenance of an answer delegated to another WiseFood app (FoodScholar).

    ``learn_more_url`` is a UI-relative path (e.g. ``/foodscholar?q=...``).
    """

    source: str                  # "foodscholar"
    confidence: Optional[str] = None
    citations: List[CitationResponse] = []
    learn_more_url: Optional[str] = None

    @classmethod
    def from_attribution(cls, a) -> "AttributionResponse":
        return cls(
            source=a.source,
            confidence=a.confidence,
            citations=[
                CitationResponse(
                    title=c.title, source_type=c.source_type, url=c.url, label=c.label,
                )
                for c in a.citations
            ],
            learn_more_url=a.learn_more_url,
        )


class PlanParameterOptionModel(BaseModel):
    value: str
    label: str


class PlanParameterModel(BaseModel):
    key: str
    label: str
    kind: str                                   # "scale" | "choice"
    min: Optional[int] = None                   # scale only
    max: Optional[int] = None
    step: Optional[int] = None
    unit: Optional[str] = None
    options: Optional[List[PlanParameterOptionModel]] = None  # choice only
    default: object = None
    value: object = None                        # currently applied, if any


class PlanParameterCardModel(BaseModel):
    """Optional slider card attached to fresh plans; the UI answers via
    POST /sessions/{id}/plan-parameters instead of a textual question.

    ``plan_type`` is the card's address — echo it back on apply so the
    values refine the plan the card belongs to.
    """
    parameters: List[PlanParameterModel]
    plan_type: Literal["daily", "weekly"] = "daily"


class PlanScoreGroundingRow(BaseModel):
    """How one pasted dish was read (score_plan turns)."""
    day: Optional[int] = None                 # 1-7; None for a one-day plan
    slot: str                                 # breakfast | lunch | dinner | snack | other
    title_given: str                          # the member's words
    title_matched: Optional[str] = None       # the catalogue recipe it was read as
    recipe_id: Optional[str] = None
    state: str                                # matched | approximate | unresolved
    ingredients_source: str                   # recipe | as_written | unknown
    has_nutrition: bool = False
    kcal: Optional[int] = None                # per serving, rounded; None when unknown
    # An approximate dish whose figures are its closest recipe's (a more generic name)
    borrows_nutrition: bool = False
    # recipe | closest_recipe | typical_ingredients (a small model's typical
    # serving, profiled in composition tables) | model_estimate (the model's
    # calorie guess, calories only) | "" when nothing is known
    nutrition_source: str = ""
    # A small model's typical serving [{name, quantity}] — a guess. Present for
    # dishes missing calories or ingredients. When the dish has no other
    # ingredient list it counts towards food variety, decides the food group,
    # and an allergen in it is a POSSIBLE conflict (evidence "typical_serving").
    typical_ingredients: List[dict] = []
    # Plain sentences naming what in this row is a guess (calories, ingredients)
    guess_remarks: List[str] = []
    # [{allergen, evidence: as_written | recipe | closest_recipe}] — closest_recipe is a warning
    allergen_conflicts: List[dict] = []


class PlanScoreMetric(BaseModel):
    """One row of the score card. Every metric has this shape, so the UI can
    render rows without knowing metric names."""
    # daily:  fvs | daily_nutrition | diversity | guideline_adherence | fit
    # weekly: weekly_variety | weekly_guidelines | weekly_nutrition | diversity
    #         | guideline_adherence | fit
    key: str
    label: str
    score: Optional[float] = None             # None = not measured / not graded
    kind: str                                 # likert5 | count | percent | checklist
    reasoning: str = ""
    detail: dict = {}                         # checklist rows, totals, coverage, cap applied


class PastedPlanView(BaseModel):
    """The pasted plan in the plan-card shapes (``origin: "pasted"`` — no
    refine or edit controls). ``days`` is the plates-as-list view, which can
    show a partial or two-plate day; ``entries`` is filled for weekly plans."""
    origin: str = "pasted"
    plan_type: str
    days: List[DayPlanResponse] = []
    entries: List[WeeklyMealPlanEntryResponse] = []


class PlanScoreResponse(BaseModel):
    """A plan the member wrote, scored with FoodChat's plan metrics.

    ``constraints_applied`` uses the ledger row shape of the plan endpoints;
    status is satisfied | violated | unchecked (treat unknown as informational).
    """
    plan_type: str                            # daily | weekly
    days_scored: int
    meals_scored: int
    metrics: List[PlanScoreMetric] = []
    constraints_applied: List[dict] = []
    grounding: List[PlanScoreGroundingRow] = []
    unparsed: List[str] = []                  # lines that could not be read, verbatim
    warnings: List[str] = []
    scored_plan: Optional[PastedPlanView] = None
    context: Optional[str] = None             # the member's stated aim, if given


class ChatTurnResponse(BaseModel):
    role: str
    content: str
    intent: str
    needs_clarification: bool = False
    meal_plan: Optional[MealPlanResponse] = None
    weekly_meal_plan: Optional[WeeklyMealPlanResponse] = None
    at_message_limit: bool = False
    # Version metadata so the UI knows which canvas version was just produced
    plan_version: Optional[int] = None
    plan_parent_id: Optional[str] = None
    # Set when the answer came from another WiseFood app (nutrition_question)
    attribution: Optional[AttributionResponse] = None
    # Consent nudges detected in the user's turn (M3); answered via
    # POST /sessions/{id}/memory
    memory_suggestions: Optional[List[MemorySuggestionModel]] = None
    # Slot-edit proof (M4b): what changed, with before/after kcal when known
    changed_slots: Optional[List[dict]] = None
    # Interactive plan-parameter card (time/difficulty/goal sliders)
    plan_parameters: Optional[PlanParameterCardModel] = None
    # A pasted plan as the scorer read it (intent == "score_plan" only)
    plan_score: Optional[PlanScoreResponse] = None


class ConversationPage(BaseModel):
    messages: List[dict]
    has_more: bool
    next_before_id: Optional[int] = None


class FeedbackRequest(BaseModel):
    member_id: MemberId
    # Declared rather than checked in the handler: an unknown rating was a
    # value that reached the database and skewed the feedback the grader reads.
    rating: Literal["up", "down"]
    comment: Optional[str] = Field(None, max_length=1000)


class MemoryDecisionRequest(BaseModel):
    member_id: MemberId
    decision: str        # "accept" | "decline"
    suggestion: MemorySuggestionModel


class PlanParametersRequest(BaseModel):
    member_id: MemberId
    values: dict         # {parameter_key: chosen_value} — sanitized server-side
    # The card's own address (echoed back from the card payload) so the
    # values refine the plan the card was rendered with, not whichever
    # canvas is newest by the time the member clicks. Omitted → active canvas.
    plan_type: Optional[Literal["daily", "weekly"]] = None


class ComposePick(BaseModel):
    """One hand-picked recipe on the manual-mode canvas.

    Constraints are declared, not re-checked imperatively: an out-of-range
    day or unknown meal type is a 422 at parse time rather than a pick that
    silently disappears from the plan.
    """
    meal_type: Literal[MEAL_SLOTS]
    recipe_id: str = Field(min_length=1, max_length=200)
    title: Optional[str] = Field(None, max_length=200)   # display name; also the id-miss fallback
    day: Optional[int] = Field(default=None, ge=1, le=7)  # weekly plans only


class ComposeRequest(BaseModel):
    member_id: MemberId
    # One pick per addressed slot. 21 is a full week; a longer list is not a
    # compose, and each pick is resolved against the corpus one at a time.
    picks: List[ComposePick] = Field(..., max_length=21)
    plan_type: Literal["daily", "weekly"] = "daily"
    # Optional chat text sent alongside ("fill out the rest, keep it light");
    # empty → a canonical completion query
    message: Optional[str] = Field(None, max_length=MAX_MESSAGE_CHARS)


MAX_PASTED_PLAN_CHARS = 8000


class ScorePlanRequest(BaseModel):
    """The text box: a meal plan the member wrote, pasted as free text."""
    member_id: MemberId
    plan_text: str = Field(min_length=1, max_length=MAX_PASTED_PLAN_CHARS)
    # "auto" reads the shape from the text; "daily"/"weekly" settles it
    plan_type: Literal["auto", "daily", "weekly"] = "auto"
    # What the member is aiming for ("trying to eat less meat"); read by the fit score
    context: Optional[str] = Field(default=None, max_length=500)


class MemoryDecisionResponse(BaseModel):
    applied: bool        # True when a durable profile change was persisted


class SetDinersRequest(BaseModel):
    member_id: MemberId
    cooking_for: List[MemberId] = Field(..., max_length=MAX_DINERS)


class DinersResponse(BaseModel):
    cooking_for: List[str]
    cooking_for_names: List[str]
    # Selected diners whose profile could not be loaded. They are NOT in
    # `cooking_for`: the plan does not account for them, and says so.
    unavailable: List[str] = []


class FeedbackResponse(BaseModel):
    message_id: int
    rating: str
    comment: Optional[str] = None


class FeedbackEntry(BaseModel):
    """One rating, with enough of the message to know what was rated."""

    message_id: int
    session_id: str
    member_id: str
    rating: str
    comment: Optional[str] = None
    created_at: datetime
    intent: Optional[str] = None
    plan_id: Optional[str] = None
    message_preview: Optional[str] = None


class FeedbackListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: List[FeedbackEntry] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Service guard
# ---------------------------------------------------------------------------


def _require_orchestrator_service():
    """Defensive guard — the orchestrator is initialized unconditionally at
    startup since M0 (no data-file dependency), so this should never fire."""
    if services.orchestrator_service is None:
        logger.error("orchestrator_service is None — startup initialization failed.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Orchestrator service unavailable. Check server logs.",
        )
    return services.orchestrator_service


#: What a member is told when something breaks on our side. The exception
#: text stays in the log: SQLAlchemy, psycopg2, httpx and Groq messages carry
#: internal hostnames, ports, SQL with bound parameters and provider details,
#: and the gateway forwarded `detail` straight to the browser.
SERVER_ERROR_DETAIL = "Something went wrong on our side. Please try again in a moment."

#: Same message for every lookup or ownership failure, so the response never
#: says which one it was (and never echoes the session id back).
NOT_FOUND_DETAIL = "Session not found or access denied"


def _server_error(where: str, session_id: Optional[str], exc: BaseException) -> HTTPException:
    """Log the real error with its stack; hand the caller a generic one.

    The request id is the bridge: it is in every log line for this request
    and in the gateway's, so a member quoting it finds the stack.
    """
    logger.error("[%s] %s 500: %s", session_id or "-", where, exc, exc_info=True)
    request_id = obs_context.get_request_id()
    detail = SERVER_ERROR_DETAIL + (f" (reference {request_id})" if request_id else "")
    return HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=detail)


def _message_limit(where: str, session_id: str, exc: MessageLimitReached) -> HTTPException:
    logger.warning("[%s] %s 429: message limit (%d)", session_id, where, exc.limit)
    return HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc))


def _require_member(member_id: str) -> str:
    """Refuse a request that claims to be someone the gateway did not vouch for.

    The first of the two checks. It answers "are you who you say you are",
    which `_require_session` below cannot: that one only knows whether the
    member it was handed owns the session, and a caller free to name any member
    can always satisfy it.

    401, not 404: this is not "you may not see that", it is "I do not know who
    you are" — and unlike session ownership there is nothing to leak, because
    the answer does not depend on any session existing.
    """
    # Checked here as well as on the models: a handler called directly (the
    # tests, a future internal caller) has no pydantic in front of it, and an
    # empty id is exactly the value that used to skip the ownership check.
    if not isinstance(member_id, str) or not member_id.strip():
        raise HTTPException(status_code=422, detail="member_id is required")
    try:
        auth.check_member(member_id)
    except auth.AssertionsUnconfigured as exc:
        # Not the caller's fault: this pod cannot verify anyone. Fail closed.
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from None
    except auth.AssertionError_ as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)
        ) from None
    return member_id


def _require_session(session_id: str, member_id: str):
    """Both checks, in the order they have to happen.

    First that the caller IS this member (the gateway's signed assertion), then
    that this member owns the session. Ownership alone was never enough: a
    caller who can name any member can name the owner.

    404 on an ownership mismatch, never 403 — a member who does not own a
    session must not learn that it exists.
    """
    _require_member(member_id)
    session = services.session_service.get_session(session_id, member_id=member_id)
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Session not found or access denied"
        )
    return session


# ---------------------------------------------------------------------------
# Admission: how many turns run at once, and one change per session at a time
# ---------------------------------------------------------------------------

#: What a member hears when the session is busy with another request.
BUSY_DETAIL = "Still working on your last request. Please try again in a moment."
BUSY_RETRY_AFTER_SECONDS = 5


def _too_many(detail: str, retry_after: int) -> HTTPException:
    """A 429 the gateway passes through as a rate limit, with Retry-After."""
    return HTTPException(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        detail=detail,
        headers={"Retry-After": str(max(1, int(retry_after)))},
    )


@contextmanager
def _turn_admission(session_id: str, member_id: str, *, guard_held: bool = False):
    """Admit one model-backed request, or refuse it with a 429.

    Wraps every turn endpoint and every mutating or model-backed tool: the
    work that holds a thread for a minute and spends model calls. Two checks,
    both before any of that work starts:

    * a concurrency slot (FC-5), released whatever the turn does;
    * one unit of the member's daily cap (FC-4) — not charged for a turn the
      per-session guard is about to refuse as "still working", so a member
      double-clicking does not pay twice for one answer. `guard_held` says
      the caller already holds that guard (the tools), so it is ours.
    """
    try:
        release = admission.TURNS.acquire(member_id)
    except admission.TurnRefused as exc:
        raise _too_many(exc.detail, exc.retry_after) from None
    try:
        if guard_held or not OrchestratorService.session_busy(session_id):
            try:
                admission.DAILY.charge(member_id)
            except admission.TurnRefused as exc:
                raise _too_many(exc.detail, exc.retry_after) from None
        yield
    finally:
        release()


@contextmanager
def _session_write(session_id: str):
    """Hold the session's turn guard for a state change, or refuse (FC-16).

    A pantry, facet, diner or memory write that lands while a turn is planning
    changes the profile that turn is planning from. Refused like a second
    turn rather than queued; the change takes milliseconds, so the window in
    which a turn is told "busy" by one is equally small.
    """
    with OrchestratorService.hold_session(session_id) as held:
        if not held:
            logger.info("[%s] State change refused: the session is busy", session_id)
            raise _too_many(BUSY_DETAIL, BUSY_RETRY_AFTER_SECONDS)
        yield


# ---------------------------------------------------------------------------
# Session lifecycle
# ---------------------------------------------------------------------------


@router.post(
    "/sessions", response_model=SessionResponse, status_code=status.HTTP_201_CREATED
)
def create_session(request: CreateSessionRequest):
    """Create a new chat session; fetches the member's profile from WiseFood."""
    # There is no session to own yet, so ownership cannot be the check here —
    # identity is. Without it, anyone reachable could open a session AS another
    # member and then legitimately own everything they did in it.
    _require_member(request.member_id)
    try:
        # Owner profile + favorites + adapted recipes, merged with any extra
        # household diners (M3). Carries the per-member `household` context.
        user_profile = services.profile_service.build_session_profile(
            request.member_id, request.cooking_for
        )

        session = services.session_service.create_session(request.member_id, user_profile)
        logger.info("Session %s created for member %s.", session.session_id, request.member_id)
        return SessionResponse(
            session_id=session.session_id,
            member_id=session.member_id,
            title=session.title,
            state=session.state,
            message_count=len(session.conversation),
            created_at=session.created_at,
        )
    except DinerNotInHousehold as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except Exception as e:
        raise _server_error("create_session", None, e) from None


@router.get("/sessions/{session_id}", response_model=SessionResponse)
def get_session(
    session_id: str,
    member_id: str = Query(..., min_length=1, max_length=MAX_MEMBER_ID_CHARS, description="Must match session owner"),
):
    """Get session state and metadata. Only the owning member may read it."""
    session = _require_session(session_id, member_id)
    return SessionResponse(
        session_id=session.session_id,
        member_id=session.member_id,
        title=session.title,
        state=session.state,
        message_count=len(session.conversation),
        created_at=session.created_at,
    )


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_session(
    session_id: str,
    member_id: str = Query(..., min_length=1, max_length=MAX_MEMBER_ID_CHARS, description="Must match session owner"),
):
    """Delete a session. Only the owning member may delete it."""
    _require_member(member_id)
    if not services.session_service.delete_session(session_id, member_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Session not found or access denied"
        )


@router.patch("/sessions/{session_id}", response_model=SessionResponse)
def rename_session(session_id: str, request: RenameSessionRequest):
    """Rename a session. Only the owning member may."""
    # Identity and ownership BEFORE the write. This used to rename first and
    # check second, so a caller with anyone's assertion could retitle a
    # victim's session and get a 401 back for a change that had already landed.
    _require_session(session_id, request.member_id)
    if not services.session_service.rename_session(
        session_id, request.member_id, request.title
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Session not found or access denied"
        )
    session = _require_session(session_id, request.member_id)
    return SessionResponse(
        session_id=session.session_id,
        member_id=session.member_id,
        title=session.title,
        state=session.state,
        message_count=len(session.conversation),
        created_at=session.created_at,
    )


@router.post("/sessions/{session_id}/meal-plans/{plan_id}/save", status_code=status.HTTP_204_NO_CONTENT)
def save_meal_plan(session_id: str, plan_id: str, request: SavePlanRequest):
    """Save (or unsave) a plan so it outlives its conversation."""
    _require_session(session_id, request.member_id)
    if not services.session_service.set_plan_saved(
        session_id, request.member_id, plan_id, request.saved, request.title
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Plan not found in this session"
        )


@router.get("/members/{member_id}/saved-plans", response_model=List[SavedPlanResponse])
def get_member_saved_plans(member_id: str = MemberPath):
    """Every plan the member saved, across all their sessions, newest first."""
    # Member-scoped rather than session-scoped: the id in the path IS the thing
    # being authorized, so the assertion is the only check there is.
    _require_member(member_id)
    return [
        SavedPlanResponse(**row)
        for row in services.session_service.get_member_saved_plans(member_id)
    ]


@router.get("/members/{member_id}/sessions", response_model=List[SessionResponse])
def get_member_sessions(
    member_id: str = MemberPath,
    limit: Optional[int] = Query(None, ge=1, le=500, description="Page size; omit for every session"),
    offset: int = Query(0, ge=0, description="Sessions to skip, oldest first"),
):
    """Get all sessions for a specific member (optionally one page of them).

    The route the isolation requirement is really about: it lists someone's
    whole conversation history from their id alone.

    Metadata only, from one query — it used to load every session in full to
    read three fields (FC-7). Without `limit` it returns every session, as it
    always has: the gateway's account erasure lists them all to delete them.
    """
    _require_member(member_id)
    # Called directly (tests, internal callers) the defaults are Query objects.
    limit = limit if isinstance(limit, int) else None
    offset = offset if isinstance(offset, int) else 0
    rows = services.session_service.list_member_sessions(member_id, limit=limit, offset=offset)
    return [SessionResponse(**row) for row in rows]


class MemberCurrentPlansResponse(BaseModel):
    """Latest saved plan canvases for a member, across all their sessions.

    FoodChat plans are versioned canvases, not calendar entries — this is the
    member-scoped view the dashboard renders as "Recent Meal Plans".
    ``cooking_for`` echoes the session's diner selection so the UI can show
    who the plan covers.
    """

    session_id: Optional[str] = None
    plan_type: Optional[str] = None            # "daily" | "weekly" | None
    meal_plan: Optional[MealPlanResponse] = None
    weekly_meal_plan: Optional[WeeklyMealPlanResponse] = None
    cooking_for: List[str] = []


@router.get(
    "/members/{member_id}/current-plans",
    response_model=MemberCurrentPlansResponse,
)
def get_member_current_plans(member_id: str = MemberPath):
    """Most recent daily/weekly plans for a member (dashboard widget)."""
    _require_member(member_id)
    session = services.session_service.get_member_current_plans(member_id)
    if session is None:
        return MemberCurrentPlansResponse()

    daily = session.get_current_daily_plan()
    weekly = session.get_current_weekly_plan()
    canvas = session.active_canvas
    return MemberCurrentPlansResponse(
        session_id=session.session_id,
        plan_type=canvas.plan_type if canvas else None,
        meal_plan=MealPlanResponse.from_meal_plan(daily) if daily else None,
        weekly_meal_plan=(
            WeeklyMealPlanResponse.from_weekly_meal_plan(weekly) if weekly else None
        ),
        cooking_for=list(session.user_profile.get("cooking_for") or []),
    )


# ---------------------------------------------------------------------------
# Unified chat
# ---------------------------------------------------------------------------


@router.post("/sessions/{session_id}/chat", response_model=ChatTurnResponse)
def unified_chat(session_id: str, request: ChatRequest):
    """
    Unified conversational endpoint.

    Accepts any message and routes to the correct sub-service based on intent:
      - daily_plan         → new daily meal plan (fresh canvas)
      - weekly_plan        → new weekly meal plan (fresh canvas)
      - refine_plan        → update the active canvas plan in-place (version++)
      - switch_plan_type   → freeze current canvas type, start fresh canvas of the other type
      - nutrition_question → evidence-based answer via FoodScholar (with attribution)
      - preference_update  → acknowledge a stated durable preference (write stays
                             consent-gated behind the memory nudge)
      - score_plan         → read a meal plan the member wrote and pasted
                             (parsed and matched to recipes; no canvas change)
      - chat               → general conversation

    The caller must supply member_id to prove session ownership.

    Response includes plan_version and plan_parent_id so the UI can track
    which canvas version was just produced.
    """
    # Identity BEFORE service availability: an unauthenticated caller should
    # not learn whether the orchestrator is up, and authorization that runs
    # second is authorization that a 503 can skip.
    _require_member(request.member_id)
    orch_svc = _require_orchestrator_service()
    # Ownership before admission: a caller who does not own the session gets
    # the 404, not a "busy" or a rate limit that would confirm it exists.
    _require_session(session_id, request.member_id)

    # The length, never the text: messages carry allergies, conditions and
    # children's names, and logs sit outside the erasure path (FC-9).
    logger.info("[%s] /chat (%d chars)", session_id, len(request.content))
    with _turn_admission(session_id, request.member_id):
        try:
            turn = orch_svc.process(session_id, request.member_id, request.content)
            logger.info(
                "[%s] /chat response — intent=%s v=%s needs_clarification=%s at_limit=%s",
                session_id, turn.intent, turn.plan_version, turn.needs_clarification, turn.at_message_limit,
            )
        except SessionAccessError as e:
            # ONLY a lookup/ownership failure is a 404 — a ValueError raised deep
            # in the planning stack is a server error, not a missing session.
            logger.warning("[%s] /chat 404: %s", session_id, e)
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=NOT_FOUND_DETAIL)
        except MessageLimitReached as e:
            # Only the real cap. Any other RuntimeError is a server error.
            raise _message_limit("/chat", session_id, e) from None
        except Exception as e:
            raise _server_error("/chat", session_id, e) from None

    return _finalize_turn(session_id, turn)


def _turn_extras(turn) -> dict:
    """What this turn produced besides its text.

    Exactly the three things the UI used to graft onto the last assistant
    message client-side — and therefore lost on every reload: the memory nudge,
    the slot-edit proof, and the plan-parameter card. Empty when the turn
    produced none, so a plain answer stores nothing.
    """
    extras = {}
    if turn.memory_suggestions:
        extras["memory_suggestions"] = turn.memory_suggestions
    if turn.changed_slots:
        extras["changed_slots"] = turn.changed_slots
    if turn.plan_parameters:
        extras["plan_parameters"] = turn.plan_parameters
    return extras


def _finalize_turn(session_id: str, turn) -> ChatTurnResponse:
    """Persist the turn's extras, then return it on the wire.

    The single funnel for every turn-shaped endpoint — /chat, /compose,
    /plan-parameters, /replan — because the alternative is four places that
    each have to remember, and the one that forgets loses a memory nudge with
    no error anywhere.

    The write is best-effort inside `attach_turn_extras`: the turn has already
    happened and its plan is already stored, so failing to record the nudge
    must not turn a successful turn into a 500.
    """
    services.session_service.attach_turn_extras(session_id, _turn_extras(turn))
    # Which intent the turn had and which plan it made, on its messages, so a
    # reviewer reading the conversation back can tell which message asked for
    # which plan. Best-effort, like the extras.
    plan = turn.weekly_meal_plan or turn.meal_plan
    services.session_service.stamp_turn(session_id, turn.intent, getattr(plan, "id", None))
    return _chat_turn_response(turn)


def _chat_turn_response(turn) -> ChatTurnResponse:
    """Map an orchestrator ChatTurn onto the wire model (shared by /chat and
    /plan-parameters, which return the same turn shape)."""
    return ChatTurnResponse(
        role=turn.role,
        content=turn.content,
        intent=turn.intent,
        needs_clarification=turn.needs_clarification,
        meal_plan=MealPlanResponse.from_meal_plan(turn.meal_plan) if turn.meal_plan else None,
        weekly_meal_plan=(
            WeeklyMealPlanResponse.from_weekly_meal_plan(turn.weekly_meal_plan)
            if turn.weekly_meal_plan else None
        ),
        at_message_limit=turn.at_message_limit,
        plan_version=turn.plan_version,
        plan_parent_id=turn.plan_parent_id,
        attribution=(
            AttributionResponse.from_attribution(turn.attribution)
            if turn.attribution else None
        ),
        memory_suggestions=(
            [MemorySuggestionModel(**s) for s in turn.memory_suggestions]
            if turn.memory_suggestions else None
        ),
        changed_slots=turn.changed_slots,
        plan_parameters=(
            PlanParameterCardModel(**turn.plan_parameters)
            if turn.plan_parameters else None
        ),
        plan_score=(
            PlanScoreResponse(**turn.plan_score)
            if getattr(turn, "plan_score", None) else None
        ),
    )


@router.post("/sessions/{session_id}/compose", response_model=ChatTurnResponse)
def compose_plan(session_id: str, request: ComposeRequest):
    """
    Manual mode: complete a hand-started plan (daily or weekly). The user
    picked recipes for some slots on a blank canvas; FoodChat pins them
    (id-resolved, allergy/diet re-checked) and fills the remaining slots —
    deterministic, no intent classification.

    Pick shape is enforced by ``ComposePick`` (422 on a bad meal type or an
    out-of-range day), so this only resolves slot collisions.
    """
    # Identity BEFORE service availability: an unauthenticated caller should
    # not learn whether the orchestrator is up, and authorization that runs
    # second is authorization that a 503 can skip.
    _require_member(request.member_id)
    orch_svc = _require_orchestrator_service()
    plan_type = request.plan_type

    # One pick per ADDRESSED slot (daily: meal_type; weekly: day+meal_type).
    # Day-less weekly picks are spread across the week by the planner, so
    # several of the same meal type are legitimate and must all pass.
    picks: list[dict] = []
    seen_slots: set = set()
    for pick in request.picks:
        day = pick.day if plan_type == "weekly" else None
        if day is not None or plan_type == "daily":
            slot = (day, pick.meal_type)
            if slot in seen_slots:
                continue
            seen_slots.add(slot)
        entry = {
            "meal_type": pick.meal_type,
            "recipe_id": pick.recipe_id.strip(),
            "title": pick.title,
        }
        if day is not None:
            entry["day"] = day
        picks.append(entry)
    if not picks:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No picks provided",
        )

    _require_session(session_id, request.member_id)
    logger.info(
        "[%s] /compose (%s) from member %s: %d pick(s)",
        session_id, plan_type, request.member_id, len(picks),
    )
    with _turn_admission(session_id, request.member_id):
        try:
            turn = orch_svc.compose_plan(
                session_id, request.member_id, picks,
                plan_type=plan_type, message=request.message,
            )
        except SessionAccessError as e:
            logger.warning("[%s] /compose 404: %s", session_id, e)
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=NOT_FOUND_DETAIL)
        except MessageLimitReached as e:
            raise _message_limit("/compose", session_id, e) from None
        except Exception as e:
            raise _server_error("/compose", session_id, e) from None

    return _finalize_turn(session_id, turn)


@router.post("/sessions/{session_id}/score-plan", response_model=ChatTurnResponse)
def score_plan(session_id: str, request: ScorePlanRequest):
    """
    Score a meal plan the member wrote — the text box beside the plan cards.

    The same turn as a ``score_plan`` chat message, without intent
    classification: the text is parsed, matched to recipes, measured and
    graded with FoodChat's plan metrics, and answered with a summary. The
    member's text and the reply are stored in the conversation, the score
    payload with the reply. No canvas changes; a pending clarification is
    superseded.

    Returns the ChatTurnResponse shape; ``plan_score`` carries the card.
    ``needs_clarification`` is true when FoodChat has to ask what the text is
    (no meals found, or an unclear number of days) — the member answers in chat.
    """
    # Identity before service availability, as on every turn endpoint.
    _require_member(request.member_id)
    orch_svc = _require_orchestrator_service()
    if not request.plan_text.strip():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="plan_text is empty")

    _require_session(session_id, request.member_id)
    logger.info(
        "[%s] /score-plan (%s) from member %s: %d chars",
        session_id, request.plan_type, request.member_id, len(request.plan_text),
    )
    with _turn_admission(session_id, request.member_id):
        try:
            turn = orch_svc.score_plan(
                session_id, request.member_id, request.plan_text,
                plan_type=request.plan_type, context=request.context,
            )
        except SessionAccessError as e:
            logger.warning("[%s] /score-plan 404: %s", session_id, e)
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=NOT_FOUND_DETAIL)
        except MessageLimitReached as e:
            raise _message_limit("/score-plan", session_id, e) from None
        except Exception as e:
            raise _server_error("/score-plan", session_id, e) from None

    return _finalize_turn(session_id, turn)


@router.post("/sessions/{session_id}/plan-parameters", response_model=ChatTurnResponse)
def apply_plan_parameters(session_id: str, request: PlanParametersRequest):
    """
    Apply values from the interactive plan-parameter card (time budget,
    difficulty, goal). Deterministic alternative to typing a refinement:
    no intent classification, no clarification round — the values refine the
    plan the card was rendered with (``plan_type``), or the active canvas
    when the client didn't say.
    """
    # Identity BEFORE service availability: an unauthenticated caller should
    # not learn whether the orchestrator is up, and authorization that runs
    # second is authorization that a 503 can skip.
    _require_member(request.member_id)
    orch_svc = _require_orchestrator_service()

    sanitized = plan_parameters.sanitize(request.values)
    if not sanitized:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No valid plan parameter values provided",
        )

    _require_session(session_id, request.member_id)
    logger.info(
        "[%s] /plan-parameters (%s) from member %s: %s",
        session_id, request.plan_type or "active", request.member_id, sanitized,
    )
    with _turn_admission(session_id, request.member_id):
        try:
            turn = orch_svc.apply_plan_parameters(
                session_id, request.member_id, sanitized, plan_type=request.plan_type,
            )
        except SessionAccessError as e:
            logger.warning("[%s] /plan-parameters 404: %s", session_id, e)
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=NOT_FOUND_DETAIL)
        except MessageLimitReached as e:
            raise _message_limit("/plan-parameters", session_id, e) from None
        except Exception as e:
            raise _server_error("/plan-parameters", session_id, e) from None

    return _finalize_turn(session_id, turn)


@router.get("/sessions/{session_id}/conversation", response_model=ConversationPage)
def get_conversation(
    session_id: str,
    member_id: str = Query(..., min_length=1, max_length=MAX_MEMBER_ID_CHARS, description="WiseFood member ID — must match session owner"),
    before_id: Optional[int] = Query(None, description="Cursor: return messages with DB id < this value"),
    limit: int = Query(20, ge=1, le=100, description="Number of messages to return"),
):
    """
    Cursor-based paginated conversation history for infinite scroll.

    First call: omit before_id → returns the most recent `limit` messages.
    Next page:  pass next_before_id from the previous response.
    Scroll is exhausted when has_more=False.

    Returns messages oldest-first so the UI can prepend to the top of the chat.
    """
    _require_session(session_id, member_id)

    page = services.session_service.get_messages_page(session_id, before_id=before_id, limit=limit)

    has_more = len(page) == limit
    next_cursor = page[0]["id"] if has_more else None

    return ConversationPage(
        messages=[
            {
                "id": m["id"],
                "role": m["role"],
                "content": m["content"],
                "intent": m["intent"],
                "plan_id": m["plan_id"],
                "attribution": m.get("attribution"),
                # The nudge, the edit proof and the settings card that went with
                # this message. Client-side grafting meant a reload showed the
                # plan with none of the explanation that came with it.
                "extras": m.get("extras"),
                "plan_score": m.get("plan_score"),
                "timestamp": m["timestamp"].isoformat(),
            }
            for m in page
        ],
        has_more=has_more,
        next_before_id=next_cursor,
    )


# ---------------------------------------------------------------------------
# Plan / canvas reads
# ---------------------------------------------------------------------------


@router.get("/sessions/{session_id}/meal-plans", response_model=List[MealPlanResponse])
def get_meal_plans(
    session_id: str,
    member_id: str = Query(..., min_length=1, max_length=MAX_MEMBER_ID_CHARS, description="Must match session owner"),
):
    """Get all daily meal plan versions in this session (canvas history)."""
    session = _require_session(session_id, member_id)
    return [MealPlanResponse.from_meal_plan(mp) for mp in session.meal_plans]


@router.get("/sessions/{session_id}/meal-plans/current", response_model=Optional[MealPlanResponse])
def get_current_meal_plan(
    session_id: str,
    member_id: str = Query(..., min_length=1, max_length=MAX_MEMBER_ID_CHARS, description="Must match session owner"),
):
    """Get the current (latest) daily meal plan on the canvas."""
    session = _require_session(session_id, member_id)
    plan = session.get_current_daily_plan()
    return MealPlanResponse.from_meal_plan(plan) if plan else None


@router.get("/sessions/{session_id}/meal-plans/history", response_model=List[MealPlanResponse])
def get_daily_plan_history(
    session_id: str,
    member_id: str = Query(..., min_length=1, max_length=MAX_MEMBER_ID_CHARS, description="Must match session owner"),
):
    """
    Full version history of daily meal plans, oldest first. Each entry has
    version and parent_id set so the caller can reconstruct the refinement chain.
    """
    _require_session(session_id, member_id)
    plans = services.session_service.get_daily_plan_history(session_id)
    return [MealPlanResponse.from_meal_plan(mp) for mp in plans]


@router.get("/sessions/{session_id}/weekly-meal-plans", response_model=List[WeeklyMealPlanResponse])
def get_weekly_meal_plans(
    session_id: str,
    member_id: str = Query(..., min_length=1, max_length=MAX_MEMBER_ID_CHARS, description="Must match session owner"),
):
    """Get all weekly meal plan versions in this session (canvas history)."""
    session = _require_session(session_id, member_id)
    return [WeeklyMealPlanResponse.from_weekly_meal_plan(wmp) for wmp in session.weekly_meal_plans]


@router.get("/sessions/{session_id}/weekly-meal-plans/current", response_model=Optional[WeeklyMealPlanResponse])
def get_current_weekly_meal_plan(
    session_id: str,
    member_id: str = Query(..., min_length=1, max_length=MAX_MEMBER_ID_CHARS, description="Must match session owner"),
):
    """Get the current (latest) weekly meal plan on the canvas."""
    session = _require_session(session_id, member_id)
    plan = session.get_current_weekly_plan()
    return WeeklyMealPlanResponse.from_weekly_meal_plan(plan) if plan else None


@router.get("/sessions/{session_id}/weekly-meal-plans/history", response_model=List[WeeklyMealPlanResponse])
def get_weekly_plan_history(
    session_id: str,
    member_id: str = Query(..., min_length=1, max_length=MAX_MEMBER_ID_CHARS, description="Must match session owner"),
):
    """Full version history of weekly meal plans, oldest first."""
    _require_session(session_id, member_id)
    plans = services.session_service.get_weekly_plan_history(session_id)
    return [WeeklyMealPlanResponse.from_weekly_meal_plan(wmp) for wmp in plans]


# ---------------------------------------------------------------------------
# Feedback
# ---------------------------------------------------------------------------


@router.post(
    "/sessions/{session_id}/messages/{message_id}/feedback",
    response_model=FeedbackResponse,
)
def submit_feedback(session_id: str, message_id: int, request: FeedbackRequest):
    """
    Submit thumbs up/down feedback on an assistant message.

    Calling again with the same member_id updates the existing feedback (upsert).
    """
    if request.rating not in ("up", "down"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="rating must be 'up' or 'down'",
        )

    _require_session(session_id, request.member_id)

    db = SessionLocal()
    try:
        msg_row = db_get_message_by_id(db, message_id)
        if not msg_row or msg_row.session_id != session_id:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Message not found")
        if msg_row.role != "assistant":
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Feedback can only be submitted on assistant messages",
            )
        fb = db_upsert_feedback(
            db,
            message_id=message_id,
            session_id=session_id,
            member_id=request.member_id,
            rating=request.rating,
            comment=request.comment,
        )
        # Mirrored to the gateway's shared inbox. The row above stays: it is
        # what feeds personalisation, and that must not depend on a network
        # call to another service succeeding.
        try:
            import activity

            activity.report_feedback(
                message_id=str(message_id),
                rating=request.rating,
                comment=request.comment,
                member_id=request.member_id,
            )
        except Exception:  # pragma: no cover - never fail the write
            logger.debug("Feedback mirroring failed", exc_info=True)
        return FeedbackResponse(message_id=fb.message_id, rating=fb.rating, comment=fb.comment)
    finally:
        db.close()


@router.get("/members/{member_id}/feedback", response_model=FeedbackListResponse)
def get_member_feedback(
    member_id: str = MemberPath,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    rating: Optional[str] = Query(None, pattern="^(up|down)$"),
):
    """One member's ratings, newest first, with the message each one rates.

    The read side of a table that has been filling since it was added and read
    only by the personalisation loop — a thumbs-down was previously invisible
    without a database shell.

    Deliberately member-scoped, like every other route that names a member: the
    id in the path IS the thing being authorized, and the assertion is the only
    check there is. An unscoped "all feedback" listing was the obvious thing to
    write here and would have handed every member's comments to anything that
    can reach this port, since FoodChat authenticates nobody. Experts get the
    cross-member view from the gateway's feedback inbox instead, which is fed
    by the mirror in `submit_feedback` and carries FoodScholar's and the
    platform widget's feedback alongside this.
    """
    _require_member(member_id)
    db = SessionLocal()
    try:
        total, items = db_list_feedback(
            db, limit=limit, offset=offset, member_id=member_id, rating=rating
        )
        return FeedbackListResponse(
            total=total, limit=limit, offset=offset, items=items
        )
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Consented memory (M3)
# ---------------------------------------------------------------------------


@router.post("/sessions/{session_id}/memory", response_model=MemoryDecisionResponse)
def decide_memory(session_id: str, request: MemoryDecisionRequest):
    """
    Answer a memory nudge ("It seems you don't like blueberries — remember?").

    accept  → the preference is written to the durable member profile with
              provenance (properties.memory_log) and takes effect immediately
              in this session.
    decline → recorded in properties.memory_optouts; never suggested again.

    The suggestion payload is echoed back by the client and re-validated here
    — there is no server-side pending store.
    """
    if request.decision not in ("accept", "decline"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="decision must be 'accept' or 'decline'",
        )
    session = _require_session(session_id, request.member_id)

    try:
        with _session_write(session_id):
            applied = services.memory_service.decide(
                session, request.suggestion.model_dump(), request.decision
            )
    except ValueError as e:
        # The payload failed re-validation. A fixed sentence: a ValueError from
        # deeper down (a lookup, a parse) can carry ids and internals.
        logger.warning("[%s] Memory decision refused: %s", session_id, e)
        raise HTTPException(status_code=422, detail="Invalid memory suggestion payload")
    return MemoryDecisionResponse(applied=applied)


# ---------------------------------------------------------------------------
# Household diners (M3)
# ---------------------------------------------------------------------------


@router.put("/sessions/{session_id}/diners", response_model=DinersResponse)
def set_diners(session_id: str, request: SetDinersRequest):
    """
    Update who this session cooks for. Rebuilds the merged session profile
    (hard constraints = union of allergies/diets; soft preferences keep the
    owner's weighting). The owner is always included.
    """
    session = _require_session(session_id, request.member_id)

    # The whole rebuild under the guard: a turn planning from the old diners
    # must not have its profile swapped underneath it (FC-16).
    with _session_write(session_id):
        try:
            profile = services.profile_service.build_session_profile(
                request.member_id, request.cooking_for, always_name_diners=True
            )
        except DinerNotInHousehold as e:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
        names = profile["cooking_for_names"]

        # The rebuild starts from member records, so anything the member did in
        # THIS session — hand-picked dishes, applied slider values, facts they
        # told us — would be dropped without this carry-over.
        profile = services.profile_service.carry_session_state(session.user_profile, profile)

        session.user_profile = profile
        services.session_service.persist_profile(session_id)
    logger.info("[%s] Diners set: %d", session_id, len(names))
    return DinersResponse(
        cooking_for=profile["cooking_for"], cooking_for_names=names,
        unavailable=[
            str(d.get("name") or d.get("member_id") or "")
            for d in profile.get("diners_unavailable") or []
        ],
    )


# --------------------------------------------------------------------------- #
# Standing planning state — the pantry panel and the facet chips              #
# --------------------------------------------------------------------------- #
# Everything the member has said that outlives a turn lives in `PlanningState`
# and, until now, was reachable only by saying it again. So the pantry was
# invisible ("did it hear me?"), a facet inferred from a sentence could not be
# taken back except by arguing with the assistant, and a page reload showed a
# plan whose constraints had no explanation on screen.
#
# Reading and changing that state is deliberately separate from re-planning:
# a member ticking off three pantry items should not trigger three
# regenerations, and a tick-off is not always a request for a new plan.


class PlanningStateResponse(BaseModel):
    """What is currently in force for this session."""

    pantry: List[str]
    facets: Dict[str, List[str]]
    diet_tags: List[str]
    claim_tags: List[str]
    anchors: Dict[str, str]
    excluded_recipe_ids: List[str]
    # None means never offered, False means offered and declined. The
    # distinction is the whole reason the field is tri-state.
    use_favorites: Optional[bool]
    # The shape of plan standing for this session, and whether it is the
    # default — the UI shows the ribbon only when the member changed something.
    plan_shape: Dict
    plan_shape_is_default: bool
    # The same shape as a sentence — "3 days — breakfast; lunch; dinner: main +
    # side". `plan_shape` is the machine form; reconstructing this description
    # client-side would mean a second implementation of `PlanSpec.describe()`
    # that drifts from the one the planner actually builds from.
    plan_shape_summary: str
    # A cooking-time ceiling in force, in minutes, whether it came from the
    # slider or from a sentence. Surfaced so the ribbon can show one constraint
    # once — the card would otherwise render the slider's own value and say
    # nothing about a limit the member spoke.
    max_minutes: Optional[int]
    # The query a regeneration would run, so the UI can show what it is about
    # to ask for rather than describing the button.
    query: str

    @classmethod
    def from_state(cls, state) -> "PlanningStateResponse":
        return cls(
            pantry=list(state.pantry),
            # Every family, including the empty ones: `state.facets()` omits
            # empties because a fetch should not send an empty filter, but a
            # client that has to check whether a key exists is a client that
            # will forget to.
            facets={
                family: list(getattr(state, family))
                for family in type(state).FACET_FIELDS
            },
            diet_tags=list(state.diet_tags),
            claim_tags=list(state.claim_tags),
            anchors=dict(state.anchors),
            excluded_recipe_ids=list(state.excluded_recipe_ids),
            use_favorites=state.use_favorites,
            plan_shape=state.spec.to_dict(),
            plan_shape_is_default=state.spec.is_default,
            plan_shape_summary=state.spec.describe(),
            max_minutes=state.max_minutes,
            query=state.as_query(),
        )


class PantryRequest(BaseModel):
    """Pantry items, as the member typed them. Normalized server-side.

    Bounded per request and in total (FC-13): the whole pantry goes into every
    regeneration query, and POST is additive.
    """
    member_id: MemberId
    items: List[Annotated[str, Field(max_length=MAX_PANTRY_ITEM_CHARS)]] = Field(
        default_factory=list, max_length=MAX_PANTRY_ITEMS,
    )


class RegenerateRequest(BaseModel):
    member_id: MemberId
    # The canvas to re-plan, for the same reason /plan-parameters takes one:
    # without it the target is whichever canvas is newest at click time.
    plan_type: Optional[Literal["daily", "weekly"]] = None


def _state_response(session_id: str, delta) -> PlanningStateResponse:
    """Apply a delta to the standing state and return the result.

    One funnel for every mutation below, so no endpoint can write the state
    without returning it — a client that has to re-fetch to find out what its
    own write did is a client that will render a stale chip.
    """
    if not callable(delta) and delta.is_empty:
        return PlanningStateResponse.from_state(
            services.session_service.get_planning_state(session_id)
        )
    # Read-merge-write under the session's guard (FC-16): a turn running on
    # this session reads and writes the same state, and the merge must see
    # what it wrote rather than overwrite it with a copy from before it ran.
    # A callable delta is built from the state read INSIDE the guard (the
    # pantry replace, which is a diff against what is there now).
    with _session_write(session_id):
        state = services.session_service.get_planning_state(session_id)
        if callable(delta):
            delta = delta(state)
        if not delta.is_empty:
            state = state.merge(delta)
            services.session_service.set_planning_state(session_id, state)
    return PlanningStateResponse.from_state(state)


@router.get("/sessions/{session_id}/planning-state", response_model=PlanningStateResponse)
def get_planning_state(
    session_id: str,
    member_id: str = Query(..., min_length=1, max_length=MAX_MEMBER_ID_CHARS, description="WiseFood member ID — must match session owner"),
):
    """Everything standing for this session: pantry, facets, stated diet, claims.

    This is what makes the constraints on a plan survive a reload. The plan's
    own ledger says what was applied to THAT plan; this says what is still in
    force for the next one.
    """
    _require_session(session_id, member_id)
    return PlanningStateResponse.from_state(
        services.session_service.get_planning_state(session_id)
    )


@router.put("/sessions/{session_id}/pantry", response_model=PlanningStateResponse)
def set_pantry(session_id: str, request: PantryRequest):
    """Replace the pantry with exactly these items.

    The whole list, not a delta: this is the panel's save, and a member who
    cleared the last item means the pantry is empty — which an additive-only
    write could never express.
    """
    from models.planning_state import PlanningStateDelta
    from services import pantry_service

    _require_session(session_id, request.member_id)
    wanted = pantry_service.normalize_items(request.items)

    def replace(state):
        current = state.pantry
        return PlanningStateDelta(
            pantry_add=tuple(i for i in wanted if i not in current),
            pantry_remove=tuple(i for i in current if i not in wanted),
        )

    logger.info("[%s] Pantry set: %d item(s)", session_id, len(wanted))
    return _state_response(session_id, replace)


@router.post("/sessions/{session_id}/pantry", response_model=PlanningStateResponse)
def add_pantry_items(session_id: str, request: PantryRequest):
    """Add items, leaving the rest of the pantry alone."""
    from models.planning_state import PlanningStateDelta
    from services import pantry_service

    _require_session(session_id, request.member_id)
    items = pantry_service.normalize_items(request.items)
    if not items:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No usable pantry items provided",
        )

    def add(state):
        # Checked against what is there NOW, inside the guard: POST is
        # additive, so the per-request cap alone did not bound the total.
        new = [i for i in items if i not in state.pantry]
        if len(state.pantry) + len(new) > MAX_PANTRY_ITEMS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"The pantry holds up to {MAX_PANTRY_ITEMS} items. "
                       "Remove some before adding more.",
            )
        return PlanningStateDelta(pantry_add=items)

    logger.info("[%s] Pantry += %d item(s)", session_id, len(items))
    return _state_response(session_id, add)


@router.delete("/sessions/{session_id}/pantry/{item}", response_model=PlanningStateResponse)
def remove_pantry_item(
    session_id: str,
    item: str,
    member_id: str = Query(..., min_length=1, max_length=MAX_MEMBER_ID_CHARS, description="WiseFood member ID — must match session owner"),
):
    """Take one item out — "used up the zucchini", or heard wrong."""
    from models.planning_state import PlanningStateDelta
    from services import pantry_service

    _require_session(session_id, member_id)
    names = pantry_service.normalize_items([item])
    logger.info("[%s] Pantry -= %d item(s)", session_id, len(names))
    return _state_response(session_id, PlanningStateDelta(pantry_remove=names))


class FacetRequest(BaseModel):
    """Facet values to add, from the live vocabulary."""
    member_id: MemberId
    values: List[Annotated[str, Field(max_length=64)]] = Field(default_factory=list, max_length=12)


@router.post("/sessions/{session_id}/facets", response_model=PlanningStateResponse)
def add_facets(session_id: str, request: FacetRequest):
    """Ask for a taste the assistant did not infer.

    The other half of the removable chip. Without it the member could take back
    what FoodChat heard and never state something it missed — and `/vocabularies`
    existed with nothing able to act on what it returned.

    Values are matched against the LIVE vocabulary and anything unlisted is
    dropped, reported in the log, and left out of the state. Not tidiness:
    RecipeWrangler ANDs facet values and never relaxes an unlisted one, so
    accepting an invented mood would not narrow the next plan — it would empty
    it, and the member would be told no meals exist because of a word this
    endpoint agreed to.
    """
    from models.planning_state import PlanningStateDelta
    from services.candidates_client import CANDIDATES

    _require_session(session_id, request.member_id)

    try:
        vocab = CANDIDATES.vocabularies() or {}
    except Exception as exc:  # noqa: BLE001
        logger.warning("Vocabulary unavailable, refusing facet add: %s", exc)
        vocab = {}
    if not vocab:
        # With no live list there is no value that is safe to accept. 503
        # rather than a silent no-op: the member asked for something and is
        # entitled to know it did not land.
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The recipe vocabulary is unavailable, so this can't be applied yet",
        )

    families = ("cuisines", "moods", "flavor_profiles", "food_groups")
    allowed = {
        family: {str(v).strip().lower() for v in (vocab.get(family) or ())}
        for family in families
    }
    accepted: dict[str, list[str]] = {family: [] for family in families}
    rejected: list[str] = []
    for raw in request.values:
        slug = str(raw).strip().lower().replace("-", "_").replace(" ", "_")
        if not slug:
            continue
        # By value, not by family — symmetric with removal, and the member
        # does not know which family a word belongs to either.
        family = next((f for f in families if slug in allowed[f]), None)
        if family is None:
            rejected.append(slug)
        elif slug not in accepted[family]:
            accepted[family].append(slug)

    if rejected:
        logger.info("[%s] Dropped facets not in the vocabulary: %s", session_id, rejected)
    if not any(accepted.values()):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="None of those are things the recipe collection is tagged with",
        )

    logger.info("[%s] Facets added: %s", session_id, accepted)
    return _state_response(session_id, PlanningStateDelta(
        **{family: tuple(values) for family, values in accepted.items()}
    ))


@router.delete("/sessions/{session_id}/facets/{value}", response_model=PlanningStateResponse)
def remove_facet(
    session_id: str,
    value: str,
    member_id: str = Query(..., min_length=1, max_length=MAX_MEMBER_ID_CHARS, description="WiseFood member ID — must match session owner"),
):
    """Take back one inferred facet — the removable chip on the plan header.

    Matched across all four families rather than addressed by family: a member
    removing "light" does not know or care whether it was read as a mood or a
    flavour, and requiring the client to know would make the chip's own
    rendering the source of truth for what it deletes.
    """
    from models.planning_state import PlanningStateDelta

    _require_session(session_id, member_id)
    slug = str(value or "").strip().lower()
    if not slug:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="No facet value given"
        )
    logger.info("[%s] Facet removed: %s", session_id, slug)
    return _state_response(session_id, PlanningStateDelta(facets_remove=(slug,)))


@router.post("/sessions/{session_id}/replan", response_model=ChatTurnResponse)
def replan(session_id: str, request: RegenerateRequest):
    """Re-plan from the standing state — no new message, no classification.

    What a facet chip removal or a pantry edit calls once the member is done
    changing things. Spends model calls, so it is a separate request from the
    state writes above rather than a side effect of them.
    """
    # Identity BEFORE service availability: an unauthenticated caller should
    # not learn whether the orchestrator is up, and authorization that runs
    # second is authorization that a 503 can skip.
    _require_member(request.member_id)
    orch_svc = _require_orchestrator_service()
    _require_session(session_id, request.member_id)
    logger.info(
        "[%s] /replan (%s) from member %s",
        session_id, request.plan_type or "active", request.member_id,
    )
    with _turn_admission(session_id, request.member_id):
        try:
            turn = orch_svc.regenerate(
                session_id, request.member_id, plan_type=request.plan_type,
            )
        except SessionAccessError as e:
            logger.warning("[%s] /replan 404: %s", session_id, e)
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=NOT_FOUND_DETAIL)
        except MessageLimitReached as e:
            raise _message_limit("/replan", session_id, e) from None
        except Exception as e:
            raise _server_error("/replan", session_id, e) from None

    return _finalize_turn(session_id, turn)


@router.get("/vocabularies")
def get_vocabularies():
    """The live facet vocabulary RecipeWrangler actually annotates.

    Exposed so the UI can offer real values instead of a hardcoded list that
    drifts. It matters more than a convenience: RecipeWrangler ANDs facet
    values and never relaxes an unlisted one to nothing, so an invented mood
    does not soften a search — it empties it, and the member is told no meals
    exist. Empty when the vocabulary is unreachable, which is the signal to
    offer nothing rather than to guess.
    """
    from services.candidates_client import CANDIDATES

    try:
        vocab = CANDIDATES.vocabularies() or {}
    except Exception as exc:  # noqa: BLE001
        logger.warning("Vocabulary fetch failed: %s", exc)
        vocab = {}
    return {"vocabularies": {k: list(v) for k, v in vocab.items()}}


# --------------------------------------------------------------------------- #
# Tool surface                                                                 #
# --------------------------------------------------------------------------- #
# The same protocol FoodChat already consumes from RecipeWrangler: a manifest
# to discover what exists, and one POST to invoke by name. A model can be
# handed the manifest directly; the UI can call a tool without a chat turn.


class ToolInvokeRequest(BaseModel):
    """Invoke one tool. `member_id` proves ownership of the session it names.

    String arguments are bounded by each tool's schema (`maxLength`), checked
    in `tools._validate`; the argument count is bounded here (FC-13).
    """
    member_id: MemberId
    arguments: Dict = Field(default_factory=dict, max_length=12)


@router.get("/tools")
def list_tools():
    """Every tool the agent can call, with its schema.

    Discovery, not documentation: the manifest is generated from the registry,
    so a tool that exists is listed and a tool that is listed exists.
    """
    import tools

    return {"tools": tools.manifest()}


@router.post("/tools/{tool_name}")
def invoke_tool(tool_name: str, request: ToolInvokeRequest):
    """Run one tool.

    Ownership is enforced HERE rather than inside the tool: a tool trusts that
    its caller proved the member owns the session, which is the same contract
    every service in this codebase follows. A tool naming a session it was not
    given access to gets the same 404 as a missing one — a mismatched member
    must not learn the session exists.
    """
    import tools

    arguments = dict(request.arguments or {})
    declared = tools.get(tool_name)
    takes_session = declared is not None and "session_id" in (
        declared.parameters.get("properties") or {}
    )
    if takes_session:
        # A tool that works on a session gets its ownership check, always. This
        # was `if session_id:`, so an empty or falsy id skipped the check
        # entirely and the tool ran against whatever that resolved to.
        session_id = arguments.get("session_id")
        if not isinstance(session_id, str) or not session_id.strip():
            _require_member(request.member_id)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"{tool_name} needs session_id.",
            )
        _require_session(session_id, request.member_id)
    else:
        _require_member(request.member_id)

    # A tool that changes the plan or spends model/candidate calls is a turn in
    # all but name: it holds a thread for as long as a replan does. It used to
    # run with no per-session guard, no admission and no budget, so one guest
    # firing replace_day in parallel could hold every thread in the pool
    # (FC-5) and race a chat turn on the same canvas (FC-16). Read-only tools
    # (summaries, totals, the shopping list) are deterministic and fast, and
    # stay as cheap as the GET routes.
    heavy = declared is not None and (declared.mutates or declared.uses_model)
    if heavy and takes_session:
        with _session_write(session_id):
            # The conversation's message cap binds the tools too. swap_meal
            # writes messages and used to hit the cap as a 500 halfway through;
            # replace_day writes none and ignored it entirely (FC-4). Checked
            # before admission, so a refused call costs no daily allowance.
            session = services.session_service.get_session(session_id)
            if session is not None and session.is_at_message_limit:
                raise _message_limit(
                    f"/tools/{tool_name}", session_id,
                    MessageLimitReached(session.max_messages),
                )
            with _turn_admission(session_id, request.member_id, guard_held=True), \
                    turn_budget.start():
                return _run_tool(tools, tool_name, arguments)
    if heavy:
        with _turn_admission("-", request.member_id, guard_held=True), turn_budget.start():
            return _run_tool(tools, tool_name, arguments)
    return _run_tool(tools, tool_name, arguments)


def _run_tool(tools, tool_name: str, arguments: dict) -> dict:
    """Invoke one tool and map its outcome onto HTTP."""
    import pii

    # A directive or note is the member's own words; with PII_REDACTION on,
    # they are redacted wherever a model prompt quotes them (FC-10).
    member_words = [
        value for key, value in arguments.items()
        if key != "session_id" and isinstance(value, str)
    ]
    try:
        with pii.member_text(*member_words):
            result = tools.invoke(tool_name, arguments)
    except MessageLimitReached as exc:
        raise _message_limit(f"/tools/{tool_name}", str(arguments.get("session_id") or "-"), exc) from None
    except tools.ToolError as exc:
        # Something the caller can fix — a bad day number, no plan yet — so it
        # is a 400 carrying member-facing prose, never a 500.
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from None
    except Exception as exc:  # noqa: BLE001
        logger.error("Tool %s failed: %s", tool_name, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Tool {tool_name} failed",
        ) from None

    return {"tool": tool_name, "result": result}


@router.get("/health")
async def health_check():
    """Liveness: is this process running and able to answer.

    Deliberately shallow and deliberately dependency-free. A liveness probe
    that fails when Groq or RecipeWrangler is down restarts a pod that is
    working perfectly — and restarting it does not bring the dependency back.
    Use `/ready` to decide whether to send traffic.

    `async def`, so it runs on the event loop and never waits for a thread.
    As a sync `def` it shared anyio's 40-thread pool with every planning turn,
    and forty slow turns queued it past the probe's 5-second timeout — kubelet
    then restarted a healthy pod and every turn in flight was lost (FC-5).
    """
    return {"status": "ok", "service": "foodchat"}


#: The database check's own thread allowance and deadline. Separate from the
#: default pool so a probe never queues behind turns, and bounded so a hung
#: database answers "unavailable" inside the probe's timeout instead of
#: hanging the probe.
READY_DB_TIMEOUT_SECONDS = 3.0
_probe_limiter = None


def _database_ok() -> None:
    db = SessionLocal()
    try:
        db.execute(sa_text("SELECT 1"))
    finally:
        db.close()


@router.get("/ready")
async def readiness_check(response: Response):
    """Readiness: can this process actually serve a request.

    Two classes of dependency, and only one of them can say no.

    REQUIRED is the database, the orchestrator and a way to verify callers
    (the assertion secret, or the explicit local-development opt-out). Without
    any of them, every session-scoped route fails, so the pod should not be in
    the load balancer — 503, and Kubernetes takes it out until it recovers.

    OPTIONAL is everything the app degrades around: RecipeWrangler, the data
    catalog, Groq. FoodChat is built to answer without them — an unreachable
    catalog costs regional guidelines, an unreachable RecipeWrangler costs a
    plan and produces an apology. Reporting them keeps the check useful for a
    human reading it, and NOT failing on them keeps a recipe-service blip from
    taking the whole chat offline.
    """
    import anyio

    global _probe_limiter
    if _probe_limiter is None:
        _probe_limiter = anyio.CapacityLimiter(2)

    checks: Dict[str, str] = {}

    try:
        with anyio.fail_after(READY_DB_TIMEOUT_SECONDS):
            await anyio.to_thread.run_sync(
                _database_ok, limiter=_probe_limiter, abandon_on_cancel=True,
            )
        checks["database"] = "ok"
    except TimeoutError:
        logger.error("Readiness: database did not answer within %ss", READY_DB_TIMEOUT_SECONDS)
        checks["database"] = "unavailable"
    except Exception as exc:  # noqa: BLE001
        logger.error("Readiness: database unreachable: %s", exc)
        checks["database"] = "unavailable"

    checks["orchestrator"] = (
        "ok" if services.orchestrator_service is not None else "unavailable"
    )
    # Reported, never fatal. `available()` is a config check, not a call.
    from backend.catalog import CATALOG

    checks["catalog"] = "configured" if CATALOG.available() else "not configured"
    # "missing" is fatal on purpose: without the secret every member-scoped
    # request is refused, so the pod cannot serve — and failing readiness
    # makes a rollout without the secret stall with the old pod still serving,
    # instead of replacing it with one that refuses everyone.
    checks["member_assertions"] = {
        "enforced": "enforced",
        "unsigned": "disabled (FOODCHAT_ALLOW_UNSIGNED)",
        "refusing": "missing",
    }[auth.mode()]

    # Reported, never fatal: where prompt text comes from. Turns never wait
    # on Langfuse, so an unreachable one costs UI edits, not answers.
    from prompts import prompt_source

    checks["prompts"] = prompt_source()
    # Reported, never fatal: how busy the turn admission is right now.
    load = admission.TURNS.in_flight()
    checks["turns_in_flight"] = f"{load['turns']}/{load['limit'] or 'unbounded'}"

    required = ("database", "orchestrator")
    ready = (
        all(checks[name] == "ok" for name in required)
        and checks["member_assertions"] != "missing"
    )
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {"ready": ready, "checks": checks}
