# Split slots: a second dish when no shared dish works

**Status (2026-11-27):** phases 0 and 1 done. Trigger A done for the
**weekly** planner and for the **default daily** path (phase 5), always on
for a household (no `split_meals` setting: it only replaces a failed plan
with a planned one), with the in-repo parts of phase 4. Not built: trigger B
and the setting (they would change plans that work today), structured daily
plans and multi-plate weeks, edits (phase 6), the UI, and the replay study.
Daily split days are not LLM-graded: they take the plate critic's order plus
each group's own utility. See CHANGES.md for each step. It builds on
household phases 0 and 1 (`models/household.py`, CHANGES.md 2026-11-12) and on
multi-plate meals (`DYNAMIC_MEALS_PLAN.md`).

**Decisions taken while building trigger A** (they override the text below
where it differs):

* No setting. Trigger A only fires where the planner used to fail, so there
  is no behaviour for a setting to protect; trigger B, which would need one,
  is not built.
* The session member's group is chosen by the most-restrictive-first
  partition, not by `like_conflicts` (that is trigger B's input).
* Each group's dish uses greedy's own score plus `2.0 × Σ diner_utility` of
  its eaters. The cost model (`λ`) is trigger B's and is not used.
* A split meal's recipes are barred for the rest of the week via
  `mark_selected`, which is simpler than excluding them from the repeat and
  leftover paths separately.
* The split reason is not stored on the row (`split: {…}` below): the
  `split_slot` event records it at decision time, and the ledger and chips
  are derived from `eaten_by`.

## The problem

Satisfy-all fetches every candidate pool under the union of everyone's
constraints. That keeps everyone safe (0 of 30 dishes broke a selected diner's
rules in the household study), but it has two costs:

1. **Sometimes no dish fits everyone.** A slot's pool comes back empty, the
   planner raises `PlanGenerationError` (`weekly_planner/planner.py:780`), and
   the member is told the week could not be built.
2. **One person's restriction shapes everyone's week.** One vegetarian at the
   table makes all 21 slots vegetarian. Liza likes lamb, but under the merged
   view that like is set aside (`like_conflicts`), so none of her weekly plans
   with audit-base can reward it.

Real households sometimes solve this by cooking a second dish for part of the
table. A **split slot** is a meal where most of the table eats one dish and
the others eat a different one. It costs extra cooking, so it should be rare,
and every split should explain why it happened.

## Definitions

| Term | Meaning |
|---|---|
| Shared dish `c*` | The dish greedy picks for the slot from the shared pool, exactly as today. |
| Subgroup `T` | The diners who get a different dish. `S` = everyone else, who eat `c*`. |
| Variant `d_T` | The dish `T` eats instead of `c*`. |
| Restriction | A diet tag RecipeWrangler filters on, or a dislike. **Never an allergy** (see below). |
| Binding restriction `r` | A restriction some diners hold and others don't, which removes dishes that someone else at the table would like. |
| `u_i(d)` | Diner `i`'s utility for dish `d`, computed from `i`'s own profile, not the merged one. |
| Sacrifice of `i` | `u_i(best dish i could have under their own restrictions) − u_i(c*)`. How much the shared dish costs `i`. |

## When to split

### Hard rules (never split if any fails)

1. **The setting allows it.** New plan parameter `split_meals`:
   `off` (default) | `rarely` (at most 2 per week) | `when_needed` (at most 5
   per week). It is one ordered control, like `repeat_meals` and `waste_mode`.
   `off` must produce exactly today's plan for the same seed.
2. **More than one diner, with different restrictions.** If every diner has the
   same diet and dislikes, every subgroup's pool equals the shared pool and a
   split can't help.
3. **Allergies are never split.** Every dish in the plan, including every
   variant, excludes the allergens of everyone at the table. Two dishes from
   one kitchen carry a cross-contact risk, and FoodChat can't judge how severe
   an allergy is. Consequence: Liza's "cheese" like, which is blocked by
   Miranda's milk allergy, can never be served through a split.
4. **Every diner's own plate obeys their own diet and dislikes.** `T`'s variant
   is fetched under the union of `T`'s diets and dislikes plus **all** table
   allergens.
5. **The slot is free.** It is not pinned by the member, not a sanctioned
   repeat (`repeat_of_day`), and not a leftover (`leftover_of`).
6. **Budget is left.** Fewer splits so far than the setting's weekly cap, and
   no other split on the same day.
7. **Not for portions, calories or life-stage guidelines.** A teenager and an
   adult eating the same dish in different amounts is a portion problem.
   Splitting for that would hide the missing portion model, so it is out of
   scope here.

### Triggers (at least one must hold)

**A. No shared dish exists.** After hard filters, the shared pool for the slot
is empty. Today this raises `PlanGenerationError`. With splitting enabled, the
planner first tries to partition the table into two subgroups by diet and
dislikes so each subgroup's pool is non-empty. If no partition works, it
raises as today. With `split_meals = off`, the existing "couldn't find enough
recipes" reply adds one sentence offering to plan a separate dish for the
diner whose restriction emptied the pool.

**B. The shared dish costs someone too much.** A subgroup `T` exists where:

- `T` is "the diners who don't hold binding restriction `r`", for some `r`
  that appears in `like_conflicts` with `blocked_by` = `diet` or `dislike`.
  This reuses phase 1's output: `like_conflicts` already records where the
  union takes something away from someone. A household without such conflicts
  never triggers B, and a diner with no likes or favourites can't claim a
  sacrifice. Both are intended.
- The mean sacrifice across `T` is at least `θ` (starting value 0.5).
- The net gain, defined below, is positive.

A third trigger, **C, the member asks** ("make something different for
Miranda on Tuesday"), belongs in the edit path (phase 6), not in the planner.

### Net gain and effort cost

```
gain(T, d_T) = Σ_{i∈T} [ u_i(d_T) − u_i(c*) ]
cost(slot)   = λ_meal[meal_type]               breakfast 0.2, lunch 0.6, dinner 0.8
             + λ_used × splits_so_far          0.2 per split already in the week
             − λ_overlap × shared_perishables(c*, d_T)   0.1 each, capped at 0.3
split iff  gain − cost > 0  (and the hard rules and a trigger hold)
```

- **Breakfast is cheapest**, because people often eat different breakfasts
  anyway.
- **Each split makes the next one dearer**, so the cap is rarely what stops
  splitting.
- **A variant that shares perishables with `c*` costs less.** The same pasta
  with a different sauce is less work than two unrelated meals, and the shared
  ingredients reduce waste.

All constants are starting values to tune in the replay study (phase 7), not
claims.

## Per-diner utility (prerequisite)

**Implemented 2026-11-27** as `diner_utility` in `models/household.py`.

```
u_i(d) = 1.0  if d is one of i's favourites
       + 0.5 × min(1, liked_matches_i(d) / min(|likes_i|, 2))
       − 1.0  if i downvoted d
```

- **Like credit saturates at two matches** (or all of a diner's likes, if they
  list fewer), so whoever lists the most likes doesn't dominate. That is the
  fairness problem in the current merged scorer. Dividing by the whole list,
  as this plan first proposed, would flip the bias: a diner with ten likes
  would need five matches on one dish, and dishes rarely match more than two.
- **Uses `i`'s own likes, including ones the merged view set aside.** That is
  what lets the split serve Liza's lamb to the subgroup that can eat it.
- **Like matching is `transparency.mentions_like`**, now shared with the like
  chips: word boundaries, singular/plural, and the plant-dairy mask. A dish
  can't score as liked without the chip saying so, and "you like milk" can't
  return through this route. The dish's title counts as well as its
  ingredients.
- **Taste only.** It assumes the dish already passed the diner's hard filters.

The same function is what the fairness strategies (least misery, Nash welfare)
need later, so it is worth building on its own.

## How it fits the current greedy loop

Splitting is a **post-step after greedy's pick**, not a replacement for it.
Greedy chooses `c*` exactly as today. Only then does the planner ask whether
part of the table should eat something else. With `split_meals = off`, the
post-step returns immediately.

```
for each slot (day, meal) in WeeklyPlanner.generate_full_plan:
    candidates = action_space.get_candidate_actions(meal, state)

    if not candidates:                                   # trigger A
        split = try_partition(day, meal)                 # S/T pools by restriction
        if split is None: raise PlanGenerationError(meal, day)   # today's behaviour
        commit(split); continue

    c* = argmax(score + constraint_score)                # unchanged greedy pick
    best = None
    if split_allowed(slot, budget):                      # hard rules 1–6
        for T in candidate_subgroups(household):         # from like_conflicts, ≤ 2
            P_T = action_space.subgroup_pool(day, meal, T)   # cached per day + restriction set
            d_T = argmax_{d ∈ P_T, d not committed} [ Σ_{i∈T} u_i(d) + variety/reuse terms ]
            if mean_sacrifice(T, c*) ≥ θ and gain(T, d_T) − cost(slot) > best.net:
                best = (T, d_T)
    commit(best ? split_action(c*, S, best.d_T, best.T) : c*)
```

### Where each piece lives

| Piece | File | Change |
|---|---|---|
| `u_i`, sacrifice, `candidate_subgroups` | `models/household.py` | New pure functions on `HouseholdContext`. |
| Subgroup pools | `weekly_planner/action_adapter.py` | `subgroup_pool(day, meal, T)`: `_fetch_candidate_pool` with `T`'s diets and dislikes plus every table allergen. Cached per (day, restriction set). At most 2 extra fetches per day; no extra fetch when no subgroup exists. |
| Split action | `action_adapter.py`, next to `_as_action` | Builds one action dict for the meal. Its `plates` carry `eaten_by`. The top-level `recipe_*` fields are the **session member's** plate, the same convention `_as_action` uses for the main plate. |
| Post-step | `weekly_planner/planner.py` | New `consider_split(...)` called after `c*` is chosen. Greedy's code above it stays unchanged. |
| Trigger A | `planner.py:775` | `try_partition` before raising. |
| Setting | `services/plan_parameters.py` | `split_meals` control with `split_mode()` and `split_cap()`, like `waste_mode` / `repeat_mode`. Included in `build_card` and `sanitize`. |

### What the rest of the week sees

| Concern | Rule for a split meal |
|---|---|
| Calorie tracker (`env.step`) | Counts the plates the **session member** eats, not the sum of all plates. Today `nutrition` totals every plate, which would double-count a split meal. The tracker is the session member's (their calorie target), so it counts their meal. |
| Meat limit | A meal counts as meat if **any** plate has meat. This is conservative: a split can never be the reason a limit is exceeded. Per-diner trackers come with the portion work. **Exception, phase 2:** the "no meat" limit a vegetarian or vegan diet implies applies to the plates its holders eat, otherwise every diet-driven split would read as that diet broken. |
| Variety (`chosen_titles`) | Both titles are added, so the variant isn't repeated later in the week. |
| Ingredient basket | Both dishes' ingredients are added. The basket is the shopping list, and both get bought. |
| Committed ids | Both are marked committed, so neither recipe is served again in the week. |
| Repeats and leftovers | A split meal is never a repeat source or a leftover source in v1. |
| Ledger row `reward` | Stays on the meal's first row only, as today. |

## Data model and API (additive)

| Where | Field |
|---|---|
| Plate dict in weekly `entries`; `MealCourse` (`models/session.py`) | `eaten_by: list[str]` (member ids). Empty means the whole table, so every existing plan and plate keeps its meaning. |
| Weekly entry | `split: {trigger: "no_shared_dish" \| "sacrifice", restriction, for: [names], gain, cost}` on the variant's row. |
| `MealCourseResponse`, `WeeklyMealPlanEntryResponse` (`routers/foodchat_router.py`) | `eaten_by: list[str] = []` (member ids). No names field: the UI already holds the household and maps ids itself. |
| `env.selection_events` | `{"type": "split_slot", day, meal_type, trigger, restriction, for, gain, cost}`, and `split_skipped` when a trigger held but the cost won, so "why wasn't this split?" can be answered. |

Two plates with `role: "main"` in one meal **break the assumption** that a
meal has one main. The phase 1 audit found 10 real sites (`Meal.main`,
`MealPlan.from_days`, `adapted_recipes`, `edit_service`, the pipeline's anchor
swap, `session_service`, `shape_intent`, `_as_action`); the earlier "about 29"
counted comments. They are all kept correct by one **ordering contract**: in a
meal with marked plates, the session member's plates come first. The
producer (phase 2) must honour it. `Meal.main_for(member_id)` finds anyone
else's main.

**Phase 1 done 2026-11-27** (CHANGES.md).

## Safety and honesty checks that must change

These are what keep a split from being reported as a violation, or a
violation from being hidden as a split:

| Check | Today | After |
|---|---|---|
| `plan_verifier._check_allergens` | Every plate vs table allergens | Unchanged. This is deliberate, per hard rule 3. |
| `plan_verifier._check_diet`, `_check_dislikes` | Every plate vs merged diet and dislikes | Each plate vs the diet and dislikes of its `eaten_by` diners (whole table if empty). Otherwise a meat plate for Liza fails "vegetarian" for audit-base. |
| `transparency.constraints_ledger`, weekly `explainability` | One row per table restriction | Unchanged rows, plus one `relaxed` row per split: "Tuesday dinner: a separate dish for Liza, John and Miranda; audit-base's vegetarian dish is the shared one." The constraint is relaxed for one meal for some diners, and the ledger says so in those words. |
| `match_reasons` | Per plate | Per plate, naming the eaters: "for Liza: Liza likes lamb". |
| Reply writer facts | Plan summary | One sentence per split, with day, meal and the reason. A split is never presented as something the member asked for. |
| `studies/household/analyze.py` "cannot eat" | Every dish vs each member | Only dishes in that member's `eaten_by`. |

## Phases

| # | Scope | Behaviour change |
|---|---|---|
| 0 | `u_i`, sacrifice and `candidate_subgroups` on `HouseholdContext`, with tests. Also fix `like_conflicts` not being recomputed when a mid-session memory changes a diner (CHANGES.md, "Not done"), because trigger B reads it. | None |
| 1 | `eaten_by` through the model, storage, API and verifier; audit of the one-main assumptions; tracker counts the session member's plates. | None (no plan has a split yet) |
| 2 | `split_meals` setting; trigger A in the weekly planner. | Weeks that failed with `PlanGenerationError` can be built when the setting allows it. |
| 3 | Trigger B, cost model, `split_skipped` events. | Opted-in households get up to the cap of sacrifice-driven splits. |
| 4 | Ledger and reply wording; `CHAT_ENDPOINT_PIPELINE.md` (weekly branch); UI rendering of `eaten_by` in the gateway and UI repos. | Visible |
| 5 | Daily path: the same post-step in `planning_pipeline` after the LLM grader has chosen a combination. It is deterministic and adds no LLM call. | Daily plans can split |
| 6 | Edit path: trigger C ("something else for Miranda on Tuesday") through `edit_service`, targeting one diner's plate. | Member-driven splits |
| 7 | Replay study (below), then tune `θ` and the `λ` constants. | Constants only |

Each phase gets a `CHANGES.md` entry in the What / Detail table format.

## Tests (LLM-free, fake pools)

- `split_meals = off` gives the same plan as today for the same seed and fake pools.
- An allergen conflict never splits, even with high sacrifice and budget left.
- A variant never breaks its own eaters' diet or dislikes, and never contains any table allergen.
- Trigger A: an empty shared pool with two non-empty subgroup pools gives a split. Any empty subgroup pool still raises `PlanGenerationError`.
- Trigger B: no `like_conflicts` means no split. Sacrifice below `θ` means no split. Gain below cost means no split, plus a `split_skipped` event.
- The cap and the one-per-day rule hold. Pinned, repeat and leftover slots never split.
- The tracker counts only the session member's plates. Meat counts if any plate has meat.
- The verifier passes a vegetarian main for the vegetarian plus a lamb main for the others, and fails a lamb main whose `eaten_by` includes the vegetarian.
- Old stored plans (no `eaten_by`) load and render as before.
- Example from the study household: audit-base is vegetarian and Liza likes lamb, which gives a lamb variant for {Liza, John, Miranda} that has no peanut, crustaceans, molluscs or milk. Liza's cheese like never produces a split.

## Evaluation

Record the candidate pools (shared and subgroup) from one live run of the
household study, then replay them offline across many seeds with no Groq calls.
Compare `off`, `rarely` and `when_needed`:

| Measure | Why |
|---|---|
| Lowest per-diner utility, and the spread between diners | Whether splits help the diner who loses most. |
| Sacrifice per diner | Whether the union's cost is actually reduced. |
| Splits per week, extra distinct recipes, extra perishables | The price paid in effort and shopping. |
| Weeks that `PlanGenerationError` failed and now succeed | Trigger A's value. |
| Dishes a diner in `eaten_by` cannot eat | Must stay at 0. |
| kcal per day vs target, per diner | That splits don't make the calorie problem worse. |

## Open questions

1. **Default for `split_meals`.** `off` keeps every current plan and the study
   baseline unchanged. `rarely` would help households that never find the
   control. Recommendation: `off` until the replay study has been run.
2. **Should a household be able to opt into splitting on an allergy** (e.g. a
   mild intolerance)? Recommendation: no in v1. If yes later, it needs a
   per-allergy severity field the gateway doesn't have.
3. **`eaten_by`: ids or names?** Ids are stable, names are what the UI shows.
   Recommendation: store ids and derive names at response time.
4. **Durable preference.** Is `split_meals` a session parameter (like the other
   sliders) or a household setting stored on the gateway? Session first; a
   household setting needs a gateway field.
