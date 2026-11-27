import logging
from typing import Dict, Any, List, Tuple, Optional
from models.household import (
    meat_limit_holders, plate_eaten_by, session_member_id, session_member_share,
)
from models.session import MealCourse
from .state_tracking import WeeklyNutritionalTracker
from .action_adapter import RecipeActionSpace
from .reward_logic import RewardCalculator

logger = logging.getLogger(__name__)

class WeeklyMealPlanEnv:
    """
    An environment for the 7-day meal planning MDP.
    Each step represents choosing a recipe for a specific meal (Breakfast, Lunch, Dinner).
    Total steps: 21 (7 days * 3 meals).
    """

    def __init__(
        self, 
        user_profile: Dict[str, Any], 
        action_space: RecipeActionSpace, 
        reward_calculator: RewardCalculator,
        user_query: Optional[str] = None,
        stated_diet: Optional[list] = None,
        spec: Optional[object] = None,
    ):
        """
        Initialize the environment with user preferences and components.
        
        Args:
            user_profile: Dict containing user preferences and constraints.
            action_space: The RecipeActionSpace instance to fetch candidate recipes.
            reward_calculator: The RewardCalculator instance to evaluate actions.
            user_query: Optional user query to guide LLM evaluation during planning.
            stated_diet: Diet tags the member stated in chat this session. The
                tracker needs them for the meat limit and for whether fish
                counts as meat — reading only the stored profile meant a
                stated vegetarian was still budgeted three meat meals.
        """
        self.user_profile = user_profile
        self.action_space = action_space
        self.reward_calculator = reward_calculator
        self.preferences = user_profile.get("preferences", [])
        self.user_query = user_query
        self.stated_diet = list(stated_diet or [])
        # Whose calories the tracker counts when a meal is split; "" falls
        # back to the plate-ordering contract (`models.household`).
        self.session_member_id = session_member_id(user_profile)

        # The shape being planned.
        #
        # This walk was a hardcoded 7 days x ["breakfast", "lunch", "dinner"],
        # with the 7 and the 3 written as literals in `step()`. So "plan me
        # three days" and "a week with a snack" were both unbuildable on this
        # path — `PlanSpec` exists to express exactly that and never reached
        # here. The default is the old shape, so every existing caller is
        # unchanged.
        self.num_days = 7
        self.meal_types = ["breakfast", "lunch", "dinner"]
        if spec is not None:
            days = int(getattr(spec, "num_days", 0) or 0)
            slots = [str(m) for m in (getattr(spec, "meals", ()) or ())]
            # `> 1`, not `> 0`. `PlanSpec.default()` is ONE day, and the
            # default is what a spec looks like when the extractor found no
            # shape in the message — so honouring it here would turn "plan my
            # week" into a single day whenever the words did not happen to
            # name a number. The extractor does set num_days=7 for weekly
            # language, so a real request still lands.
            if days > 1:
                self.num_days = days
            if slots:
                self.meal_types = slots

        self.tracker = WeeklyNutritionalTracker(
            user_profile, self.stated_diet, num_days=self.num_days,
        )
        self.current_day = 1
        self.current_meal_idx = 0
        self.done = False
        self.plan = [] # To store the generated plan details
        # Selection events recorded while picking (M7 explainability) —
        # meat-pool prunes and limit relaxations appended by the planner,
        # sanctioned repeats appended below, and the action space's own
        # sourcing decisions (M9). One ledger, so `metrics.selection_events`
        # carries the whole selection story in the order it happened.
        self.selection_events: List[Dict[str, Any]] = []
        if hasattr(action_space, "selection_events"):
            action_space.selection_events = self.selection_events
        # Whether the action space can be handed the committed candidate, not
        # just its id (M10 leftovers). Measured once here, the same way the
        # planner measures a scorer's arity and for the same reason: a
        # try/except around the call would also swallow a TypeError raised
        # inside `mark_committed` itself, and retrying after that would commit
        # the slot twice.
        self._commit_takes_action = False
        commit = getattr(action_space, "mark_committed", None)
        if callable(commit):
            import inspect
            try:
                self._commit_takes_action = (
                    "action" in inspect.signature(commit).parameters
                )
            except (TypeError, ValueError):  # builtins, C callables, odd wrappers
                self._commit_takes_action = False

    @property
    def total_slots(self) -> int:
        """Every slot this plan will fill. Was the constant `TOTAL_SLOTS = 21`."""
        return self.num_days * len(self.meal_types)

    @property
    def slots_filled(self) -> int:
        """Meals committed so far — NOT rows in `self.plan`.

        The two were the same number until a meal could be more than one plate.
        `self.plan` now holds one row per plate, so a caller measuring progress
        by its length reads a two-plate week as twice as far along as it is —
        and the calorie scorer divides the remaining budget by "slots left",
        which would go negative before the week was half planned.
        """
        return len({(row.get("day"), row.get("meal_idx")) for row in self.plan})

    def reset(self, user_query: Optional[str] = None) -> Dict[str, Any]:
        """
        Reset the environment to start a new planning cycle.
        
        Args:
            user_query: Optional update to the user query for the new cycle.
        """
        self.tracker = WeeklyNutritionalTracker(
            self.user_profile, self.stated_diet, num_days=self.num_days,
        )
        self.current_day = 1
        self.current_meal_idx = 0
        self.done = False
        self.plan = []
        # Cleared in place: the action space holds a reference to this same
        # list (see __init__), and rebinding it here would silently orphan
        # every event it records after a reset.
        self.selection_events.clear()
        if user_query is not None:
            self.user_query = user_query
        return self._get_state()

    def _get_state(self) -> Dict[str, Any]:
        """Returns the current state of the environment."""
        return {
            "day": self.current_day,
            "meal_idx": self.current_meal_idx,
            "meal_type": self.meal_types[self.current_meal_idx],
            "tracker_status": self.tracker.get_status(),
            "done": self.done
        }

    def _entries_for(
        self, chosen_recipe: Dict[str, Any], plates: List[Dict[str, Any]], reward: float
    ) -> List[Dict[str, Any]]:
        """The plan rows this meal becomes — one per plate, or one for a dish.

        The reward belongs to the MEAL, and it is written onto the first plate
        only. Repeating it on every plate would make a two-plate dinner look
        twice as well-scored as a single-plate one to anything that sums the
        column.
        """
        base = {
            "day": self.current_day,
            "meal_idx": self.current_meal_idx,
            "meal_type": self.meal_types[self.current_meal_idx],
        }
        if not plates:
            return [{**base, "recipe": chosen_recipe, "reward": reward}]

        rows = []
        for index, plate in enumerate(plates):
            recipe = {k: v for k, v in plate.items() if k not in ("role", "eaten_by")}
            if chosen_recipe.get("pinned"):
                recipe["pinned"] = True
            row = {
                **base,
                "role": plate.get("role") or "main",
                "recipe": recipe,
                "reward": reward if index == 0 else 0.0,
            }
            # Who the plate is for sits on the ROW, beside `role`: both say
            # which plate of the meal this is, and neither belongs to the
            # recipe. Written only when set, so an unsplit meal's rows are
            # unchanged.
            eaten_by = plate_eaten_by(plate)
            if eaten_by:
                row["eaten_by"] = list(eaten_by)
            rows.append(row)
        return rows

    @staticmethod
    def _is_split(chosen_recipe: Dict[str, Any]) -> bool:
        """Whether some plate of this meal is not for the whole table."""
        return any(plate_eaten_by(p) for p in (chosen_recipe.get("plates") or []))

    def _meat_view(self, chosen_recipe: Dict[str, Any]) -> tuple:
        """What the meat limit sees of a split meal: ``(meal, tags)``.

        The limit is counted on the plates of the diners it belongs to
        (`meat_limit_holders`). For a limit a vegetarian diet implies, that is
        the vegetarian's plate, so the others' lamb is not a meat meal in
        their week; for any other limit it is every plate, as for an unsplit
        meal. Each plate is judged with its own tags, so one plate's
        "vegetarian" tag cannot clear another plate's meat. If any counted
        plate is meat, that plate is what the tracker is shown.
        """
        from .day_summary import is_meat_meal

        holders = meat_limit_holders(self.user_profile, self.tracker.targets, self.stated_diet)
        plates = [
            p for p in (chosen_recipe.get("plates") or [])
            if not plate_eaten_by(p) or set(plate_eaten_by(p)) & holders
        ]
        shown = next(
            (
                p for p in plates
                if is_meat_meal(
                    str(p.get("recipe_title") or ""),
                    str(p.get("recipe_ingredients") or ""),
                    tags=p.get("tags"),
                    count_fish=self.tracker.counts_fish_as_meat,
                )
            ),
            plates[0] if plates else None,
        )
        if shown is None:
            # Nobody the limit belongs to eats any plate of this meal: an
            # empty meal, which no meat check can count.
            return MealCourse(recipe_id="", title="", ingredients="", directions=""), None
        meal = MealCourse(
            recipe_id=str(shown.get("recipe_id") or ""),
            title=str(shown.get("recipe_title") or ""),
            ingredients=str(shown.get("recipe_ingredients") or ""),
            directions=str(shown.get("recipe_directions") or ""),
        )
        return meal, shown.get("tags")

    def _session_member_nutrition(self, chosen_recipe: Dict[str, Any]) -> Optional[dict]:
        """The nutrition the tracker counts for this meal.

        The tracker measures the session member's week against their target,
        so it counts what THEY eat. For an unsplit meal that is the action's
        own `nutrition` (every plate, already totalled). For a meal with plates
        for only some diners it is the session member's plates, re-totalled;
        summing every plate would charge them both halves of a split dinner.
        """
        plates = chosen_recipe.get("plates") or []
        if not any(plate_eaten_by(p) for p in plates):
            return chosen_recipe.get("nutrition")
        mine = session_member_share(plates, self.session_member_id)
        totals: Dict[str, float] = {}
        counted = 0
        for plate in mine:
            nutrition = plate.get("nutrition") or {}
            if not nutrition:
                continue
            counted += 1
            for key in ("kcal", "calories", "protein_g", "carbs_g", "fat_g"):
                value = nutrition.get(key)
                if isinstance(value, (int, float)):
                    totals[key] = totals.get(key, 0.0) + float(value)
        if not totals:
            return None
        totals["complete"] = counted == len(mine)
        return totals

    def step(self, chosen_recipe: Dict[str, Any]) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """
        Execute one step in the environment.
        Calculates the reward, updates the tracker, and advances the state.
        
        Args:
            chosen_recipe: The recipe dictionary selected from candidate actions.
            
        Returns:
            A tuple of (next_state, reward, done, info).
        """
        if self.done:
            raise RuntimeError("Environment is done. Please reset.")

        # 1. Update Tracker
        #
        # One update per MEAL, not per plate. `nutrition` on a composed action
        # already totals every plate and `meal_ingredients` already concatenates
        # them, so the tracker counts the whole table once — a main-plus-side
        # meal counted twice would double the day against its calorie budget,
        # and counted as the main alone would let every side through unmeasured.
        meal = MealCourse(
            recipe_id=str(chosen_recipe.get("recipe_id", "")),
            title=chosen_recipe.get("recipe_title", ""),
            ingredients=(
                chosen_recipe.get("meal_ingredients")
                or chosen_recipe.get("recipe_ingredients", "")
            ),
            directions=chosen_recipe.get("recipe_directions", "")
        )
        meat_tags = chosen_recipe.get("tags")
        split = self._is_split(chosen_recipe)
        if split:
            meal, meat_tags = self._meat_view(chosen_recipe)

        # update_tracker handles meat detection and cumulative nutritional totals.
        # Candidates carry nutrition/tags from the per-day enrichment (M6);
        # both stay optional so bare recipes (pins, fakes) still work.
        # Meat is read from `meal_ingredients`, every plate: a meal counts as
        # meat if anyone at the table is served meat. A split meal is the one
        # exception (`_meat_view`). Calories are the session member's own
        # (see `_session_member_nutrition`).
        self.tracker.update_tracker(
            meal,
            nutrition_info=self._session_member_nutrition(chosen_recipe),
            tags=meat_tags,
        )
        
        # 2. Calculate Reward
        # reward_logic.py: calculate_step_reward(action, tracker, preferences, user_query)
        # We calculate the reward AFTER updating the tracker to include constraint penalties
        reward = self.reward_calculator.calculate_step_reward(
            chosen_recipe, 
            self.tracker, 
            self.preferences,
            user_query=self.user_query
        )
        
        # Register the commitment so later fetches know what the week has
        # already served. `mark_committed` carries the day and the slot, which
        # is what the repeat policy needs; an action space that predates it
        # (the fakes in the tests) falls back to the old never-again call and
        # behaves exactly as before.
        #
        # EVERY plate, not just the main: marking the main alone would let a
        # week serve the same salad on Tuesday as a side and on Friday as a
        # main. Only the main carries the `action`, because `_served` holds the
        # MEAL a leftover would be rebuilt from — handing it a side plate would
        # make tomorrow's lunch the salad rather than the dinner.
        recipe_id = str(chosen_recipe.get("recipe_id", ""))
        plates = list(chosen_recipe.get("plates") or [])
        plate_ids = [
            str(plate.get("recipe_id", "")) for plate in plates
        ] or [recipe_id]
        slot = self.meal_types[self.current_meal_idx]
        commit = getattr(self.action_space, "mark_committed", None)
        if split:
            # A split meal is never served again — not as a repeat, not as
            # tomorrow's leftover lunch. Both are rebuilt from the committed
            # action, which would copy a two-group meal into a slot as if it
            # were one dish for everyone. `mark_selected` is the "no way
            # back" route pinned and downvoted dishes already take.
            for plate_id in plate_ids:
                if plate_id:
                    self.action_space.mark_selected(plate_id)
        elif callable(commit):
            # The chosen action goes too, so tomorrow's lunch can be built from
            # the dinner actually served (M10 leftovers). An action space that
            # predates it takes three arguments, and is called with three —
            # decided once at construction, not per call.
            if self._commit_takes_action:
                commit(recipe_id, self.current_day, slot, action=chosen_recipe)
            else:
                commit(recipe_id, self.current_day, slot)
            for plate_id in plate_ids:
                if plate_id and plate_id != recipe_id:
                    commit(plate_id, self.current_day, slot)
        else:
            for plate_id in plate_ids:
                self.action_space.mark_selected(plate_id)

        # A repeat is a decision, so it is recorded where the other selection
        # decisions are, at the moment it is taken. `source` is the whole point:
        # a second serving the member starred and one the planner chose are
        # different claims, and only this event knows which happened.
        if chosen_recipe.get("repeat_of_day"):
            event = {
                "type": "repeat_allowed",
                "day": self.current_day,
                "meal_type": self.meal_types[self.current_meal_idx],
                "recipe_id": recipe_id,
                "recipe_title": chosen_recipe.get("recipe_title", ""),
                "repeat_of_day": chosen_recipe["repeat_of_day"],
                "source": chosen_recipe.get("repeat_source", "plan"),
            }
            leftover = chosen_recipe.get("leftover_of")
            if leftover:
                # The slot it came FROM, which is the only part a leftover
                # adds to the story a repeat already tells. Without it the
                # event says "the same lunch as Monday" about a dinner.
                event["leftover_of"] = dict(leftover)
            self.selection_events.append(event)

        # Store the step: ONE ENTRY PER PLATE.
        #
        # That is the shape the weekly plan is already read through — the
        # renderer groups entries by `(day, meal_type)` and draws one cell each,
        # `_as_meal_plan` collects them into a meal's plates, and the API model
        # is a flat list. So a two-plate dinner is two entries sharing a day, a
        # slot and a `meal_idx`; sorting is stable, so they stay in plate order.
        # Nothing downstream needed a new shape — this walk was simply the only
        # thing that could not produce the one that existed.
        self.plan.extend(self._entries_for(chosen_recipe, plates, reward))

        # 3. Advance to the next meal/day
        status = self.tracker.get_status()
        cumulative = status["cumulative"]
        targets = status["targets"]
        remaining = status["remaining"]
        
        logger.info(f"--- Tracker Status after Day {self.current_day}, {self.meal_types[self.current_meal_idx].capitalize()} ---")
        logger.info(f"Calories: {cumulative['calories']:.1f}/{targets['calories']:.1f} (Remaining: {remaining['calories']:.1f})")
        logger.info(f"Meat Meals: {cumulative['meat_meals']}/{targets['meat_limit']} (Limit Left: {remaining['meat_limit_left']})")
        logger.info(f"Protein: {cumulative['protein']:.1f}g, Carbs: {cumulative['carbs']:.1f}g, Fat: {cumulative['fat']:.1f}g")
        logger.info("-" * 40)

        self.current_meal_idx += 1
        # `>= 3` and `> 7` were literals here, which is what made the shape
        # fixed no matter what the member asked for.
        if self.current_meal_idx >= len(self.meal_types):
            self.current_meal_idx = 0
            self.current_day += 1

        if self.current_day > self.num_days:
            self.done = True
            
        return self._get_state(), reward, self.done, {}
