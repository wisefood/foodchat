"""
Consented memory (M3) — "It seems you don't like blueberries. Remember this?"

Principle: **session-scoped adaptation is automatic; durable memory requires
an explicit yes.** The PreferenceExtractor detects candidates in each user
turn; this service applies the nudge policy and, on the user's decision
(POST /sessions/{id}/memory), writes to the durable member profile with
provenance — or records an opt-out so the same thing is never suggested again.

Nudge policy (deliberately conservative):
  - only high-confidence, explicitly-stated candidates are suggested —
    EXCEPT allergy hints, which are suggested at any confidence and are the
    ONLY path that ever touches the allergies field (safety data demands
    explicit consent);
  - nothing already in the profile (likes/dislikes/allergies/standing seeds)
    is re-suggested;
  - nothing the user previously declined (properties.memory_optouts) is
    re-suggested;
  - one-off constraints never nudge (the extractor filters them, this
    service double-checks kind validity).

Cross-app payoff: FoodScholar reads the same profile, so an accepted memory
personalizes its answers with no extra work.
"""

import logging
import uuid
from typing import Optional

import texts
from agents import PreferenceExtractor
from models.household import HOUSEHOLD_KEY, HouseholdContext
from .profile_service import (
    GOAL_PREFERENCE_STRINGS,
    goals_min_nutri_score,
    goals_nutrition_profile,
    ProfileService,
    goal_preference_strings,
)
from .session_service import SessionService

logger = logging.getLogger(__name__)

VALID_KINDS = {
    "like", "dislike", "cuisine", "constraint", "allergy_hint",
    "standing_seed", "dietary_goal", "diet",
}
# At most this many nudges per turn — more reads as surveillance, not help.
MAX_SUGGESTIONS_PER_TURN = 2


_THE_USER = {"", "user", "me", "i", "myself", "we", "us"}


def _about_the_user(candidate: dict) -> bool:
    """A candidate with no subject is the user's: extractors and stored
    prompts from before the field existed never set one."""
    return str(candidate.get("subject") or "").strip().lower() in _THE_USER


class MemoryService:
    """Suggestion policy + consented write-back for durable preferences."""

    def __init__(
        self,
        session_service: SessionService,
        profile_service: ProfileService,
        extractor: Optional[PreferenceExtractor] = None,
    ):
        self.session_service = session_service
        self.profile_service = profile_service
        self.extractor = extractor or PreferenceExtractor()

    # ------------------------------------------------------------------ #
    # Suggestion (attached to chat turns by the orchestrator)              #
    # ------------------------------------------------------------------ #

    def suggest(self, session, message: str) -> list[dict]:
        """Return nudge-worthy memory suggestions for this user turn."""
        candidates = self.extractor.extract(message)
        if not candidates:
            return []

        # A statement about somebody else is not the session member's memory.
        # "Miranda hates mushrooms" used to be offered as "It seems you don't
        # like mushrooms — remember this?", and a yes wrote it to the wrong
        # person's durable profile.
        about_others = [c for c in candidates if not _about_the_user(c)]
        candidates = [c for c in candidates if _about_the_user(c)]
        if about_others:
            self._apply_to_other_diners(session, about_others)
        if not candidates:
            return []

        profile = session.user_profile
        # Same-KIND dedupe only: a dislike of something currently in the
        # LIKES list must still nudge — it's a contradiction the user should
        # resolve, and filtering it against a flat "known" set silently
        # swallowed exactly the most valuable suggestions (pre-fix bug).
        likes = {str(v).lower() for v in (profile.get("food_likes") or [])}
        dislikes = {str(v).lower() for v in (profile.get("food_dislikes") or [])}
        allergies = {str(v).lower() for v in (profile.get("allergies") or [])}
        seeds = {str(s.get("name", "")).lower() for s in (profile.get("standing_seeds") or [])}
        goals = {str(v).lower() for v in (profile.get("dietary_goals") or [])}
        known_by_kind = {
            "like": likes, "cuisine": likes,
            "dislike": dislikes,
            "allergy_hint": allergies,
            "standing_seed": seeds,
            "diet": {
                str(d).strip().lower()
                for d in (
                    [profile.get("diet")] if isinstance(profile.get("diet"), str)
                    else (profile.get("diet") or [])
                )
            },
            "dietary_goal": goals,
            "constraint": set(),
        }
        optouts = {str(v).lower() for v in (profile.get("memory_optouts") or [])}

        suggestions = []
        for cand in candidates:
            kind = cand.get("kind")
            value = str(cand.get("value", "")).strip().lower()
            if kind not in VALID_KINDS or not value:
                continue
            # Goals must be canonical slugs the planner understands — an
            # off-list value would be written but never acted on.
            if kind == "dietary_goal" and value not in GOAL_PREFERENCE_STRINGS:
                continue
            if value in known_by_kind.get(kind, set()) or value in optouts:
                continue
            # Allergy hints always nudge; everything else needs an explicit statement.
            if kind != "allergy_hint" and cand.get("confidence") != "high":
                continue
            local = texts.active()
            statement = cand.get("statement") or (
                texts.say("memory.matters", value=texts.quote(value)) if local else
                f"It seems “{value}” matters to you — want me to remember this?"
            )
            # Contradiction with the existing profile deserves an explicit callout.
            if kind == "dislike" and value in likes:
                statement = (
                    texts.say("memory.gone_off", value=texts.quote(value)) if local else
                    f"“{value}” is currently in your likes, but it sounds like "
                    f"you've gone off it — update your profile?"
                )
            elif kind in ("like", "cuisine") and value in dislikes:
                statement = (
                    texts.say("memory.come_round", value=texts.quote(value)) if local else
                    f"“{value}” is currently in your dislikes, but it sounds like "
                    f"you enjoy it now — update your profile?"
                )
            suggestions.append({
                "id": str(uuid.uuid4()),
                "kind": kind,
                "value": value,
                "statement": statement,
                # The extractor's own justification, carried to the client and
                # back so an accepted memory can say what it was inferred from.
                "evidence": str(cand.get("evidence") or "")[:240],
            })
            if len(suggestions) >= MAX_SUGGESTIONS_PER_TURN:
                break

        if suggestions:
            # Kinds only: a suggestion's value can be an allergy hint (FC-9).
            logger.info(
                "[%s] %d memory suggestion(s): %s",
                session.session_id, len(suggestions),
                [s["kind"] for s in suggestions],
            )
        return suggestions

    # ------------------------------------------------------------------ #
    # Decision (POST /sessions/{id}/memory)                                #
    # ------------------------------------------------------------------ #

    def decide(self, session, suggestion: dict, decision: str) -> bool:
        """Apply an accepted suggestion or record a declined one.

        The client echoes the suggestion payload back (no server-side pending
        store) — kind/value are re-validated here before any write.
        Returns True if a durable change was persisted.
        """
        kind = suggestion.get("kind")
        value = str(suggestion.get("value", "")).strip().lower()
        if kind not in VALID_KINDS or not value:
            raise ValueError("Invalid memory suggestion payload")

        if decision == "accept":
            applied = self.profile_service.apply_memory(
                session.member_id, kind, value,
                session_id=session.session_id,
                evidence=str(suggestion.get("evidence") or "")[:240],
            )
            if applied:
                # Keep the live session consistent so the very next plan
                # already honors the new memory.
                self._apply_to_session_profile(session, kind, value)
            return applied

        # decline → never suggest this value again
        declined = self.profile_service.record_memory_optout(session.member_id, value)
        if declined:
            optouts = list(session.user_profile.get("memory_optouts") or [])
            if value not in optouts:
                optouts.append(value)
            session.user_profile["memory_optouts"] = optouts
            self.session_service.persist_profile(session.session_id)
        return False

    # What a statement about another diner may change for this session, and
    # the merged-profile key it lands in. Hard constraints only: they are the
    # ones a plan must not miss, and they are already a union across diners.
    _OTHER_DINER_KEYS = {"allergy_hint": "allergies", "dislike": "food_dislikes", "diet": "diet"}

    def _apply_to_other_diners(self, session, candidates: list[dict]) -> None:
        """Apply statements about another diner AT THE TABLE to this session.

        Session-scoped only — the module's principle: adaptation within a
        session is automatic, a durable write needs an explicit yes, and the
        yes has to be that person's (or a deliberate household decision), not
        the session member's by default. So nothing is written to the gateway
        and no nudge is shown; the diner's own record and the merged view are
        updated, attributed to them, and the next plan honours it.

        A subject who is not one of this session's diners is ignored: there
        is nobody at this table to apply it to.
        """
        profile = session.user_profile
        household = HouseholdContext.from_profile(profile)
        if household is None or not household.is_group:
            return
        changed = False
        for cand in candidates:
            kind = cand.get("kind")
            key = self._OTHER_DINER_KEYS.get(kind)
            value = str(cand.get("value", "")).strip().lower()
            diner = household.diner(str(cand.get("subject") or ""))
            if not key or not value or diner is None or diner.primary:
                continue
            # Same bar as a nudge: allergies at any confidence, the rest only
            # when stated outright.
            if kind != "allergy_hint" and cand.get("confidence") != "high":
                continue
            household.remember_for(diner, kind, value)
            items = profile.get(key) or []
            items = [items] if isinstance(items, str) else list(items)
            if value not in [str(v).lower() for v in items]:
                items.append(value)
            profile[key] = items
            origins = dict(profile.get("constraint_origins") or {})
            by_value = dict(origins.get(key) or {})
            shown = next((k for k in by_value if str(k).lower() == value), value)
            who = list(by_value.get(shown) or [])
            if diner.name and diner.name not in who:
                who.append(diner.name)
            by_value[shown] = who
            origins[key] = by_value
            profile["constraint_origins"] = origins
            changed = True
            logger.info(
                "[%s] Session-scoped %s for diner %s: %s",
                session.session_id, kind, diner.name or diner.member_id, value,
            )
        if changed:
            profile[HOUSEHOLD_KEY] = household.snapshot()
            # A new allergy, diet or dislike for this diner can block a like
            # another diner holds; the table's likes are re-derived so it is
            # set aside now rather than when the diners are next chosen.
            household.refresh_merged_tastes(profile)
            self.session_service.persist_profile(session.session_id)

    @staticmethod
    def _attribute_to_session_member(profile: dict, key: str, value: str) -> None:
        """Record the accepting member as the origin of a just-added constraint.

        ``merge_profiles`` builds ``constraint_origins`` when the diner set is
        chosen; a memory accepted mid-session never passes through it, so its
        row rendered with ``members: []`` beside properly attributed siblings —
        which reads as "nobody at this table asked for this".

        Solo sessions are skipped on purpose: ``transparency`` attributes only
        when several people are eating, so there is nothing to say and writing
        the record would be inventing a household.
        """
        diners = profile.get("cooking_for_names") or []
        if len(diners) < 2:
            return
        primary = str(diners[0] or "")
        if not primary:
            return
        origins = dict(profile.get("constraint_origins") or {})
        by_value = dict(origins.get(key) or {})
        who = list(by_value.get(value) or [])
        if primary not in who:
            who.append(primary)
        by_value[value] = who
        origins[key] = by_value
        profile["constraint_origins"] = origins

    def _apply_to_session_profile(self, session, kind: str, value: str) -> None:
        profile = session.user_profile
        if kind in ("like", "cuisine"):
            items = list(profile.get("food_likes") or [])
            if value not in [str(v).lower() for v in items]:
                items.append(value)
            profile["food_likes"] = items
            profile["food_dislikes"] = [
                v for v in (profile.get("food_dislikes") or [])
                if str(v).lower() != value
            ]
        elif kind == "dislike":
            items = list(profile.get("food_dislikes") or [])
            if value not in [str(v).lower() for v in items]:
                items.append(value)
            profile["food_dislikes"] = items
            profile["food_likes"] = [
                v for v in (profile.get("food_likes") or [])
                if str(v).lower() != value
            ]
            self._attribute_to_session_member(profile, "food_dislikes", value)
        elif kind == "allergy_hint":
            items = list(profile.get("allergies") or [])
            if value not in [str(v).lower() for v in items]:
                items.append(value)
            profile["allergies"] = items
            self._attribute_to_session_member(profile, "allergies", value)
        elif kind == "standing_seed":
            seeds = list(profile.get("standing_seeds") or [])
            if value not in [s.get("name", "").lower() for s in seeds]:
                seeds.append({"name": value})
            profile["standing_seeds"] = seeds
        elif kind == "diet":
            # Mirror the durable write so the very next plan filters on it
            # without waiting for a profile refetch, and drop "omnivore" here
            # too — the session copy has to agree with what was stored.
            groups = profile.get("diet") or []
            groups = [groups] if isinstance(groups, str) else list(groups)
            groups = [g for g in groups if str(g).strip().lower() != "omnivore"]
            if value not in [str(g).strip().lower() for g in groups]:
                groups.append(value)
            profile["diet"] = groups
        elif kind == "constraint":
            history = profile.get("history", "") or ""
            profile["history"] = (history + "\n" if history else "") + value
        elif kind == "dietary_goal":
            # Mirror ProfileService._map_profile so the very next plan sees
            # the goal exactly as a fresh profile fetch would: the slug, its
            # soft preference string, and (when mapped) the hard diet tag.
            goals = list(profile.get("dietary_goals") or [])
            if value not in goals:
                goals.append(value)
            profile["dietary_goals"] = goals
            prefs = list(profile.get("preferences") or [])
            for pref in goal_preference_strings([value]):
                if pref not in prefs:
                    prefs.append(pref)
            profile["preferences"] = prefs
            goal_nutrition = goals_nutrition_profile(goals)
            if goal_nutrition:
                existing = dict(profile.get("nutrition_profile") or {})
                for key, bound in goal_nutrition.items():
                    if key.startswith("max_"):
                        existing[key] = min(existing[key], bound) if key in existing else bound
                    else:
                        existing[key] = max(existing[key], bound) if key in existing else bound
                profile["nutrition_profile"] = existing
            # `min_nutri_score` is the ONLY goal-derived value that reaches
            # `plan_meals` — `nutrition_profile` above has no parameter to
            # travel on. It was the one thing this mirror did not set, so
            # accepting "lose weight" mid-conversation changed the profile,
            # the preferences and a field nothing reads, and left the plan
            # identical until the next session or a diner change.
            floor = goals_min_nutri_score(goals)
            if floor:
                profile["min_nutri_score"] = floor
            # The ledger reads goals from `goal_reconciliation`, which
            # `merge_profiles` wrote when the diners were chosen — so a goal
            # accepted afterwards had no row at all, not even a demoted one.
            # Only extended when a record already exists: with none,
            # `_goal_rows` derives rows from `dietary_goals` directly, and
            # creating one here would render a solo session as a household.
            reconciliation = list(profile.get("goal_reconciliation") or [])
            if reconciliation and not any(
                str(r.get("slug") or "").lower() == value for r in reconciliation
            ):
                diners = profile.get("cooking_for_names") or []
                reconciliation.append({
                    "slug": value,
                    "member": str(diners[0]) if diners else "",
                    # The session member is the primary, and merge_profiles
                    # treats every primary goal as a target.
                    "applied": "target",
                })
                profile["goal_reconciliation"] = reconciliation
        # Keep the per-member record in step with the merged view: the memory
        # is the session member's, so it lands on the primary diner.
        household = HouseholdContext.from_profile(profile)
        if household is not None:
            if household.remember_for_primary(kind, value):
                profile[HOUSEHOLD_KEY] = household.snapshot()
            # The edits above are to the merged view directly, and the merged
            # likes and dislikes are derived from every diner: "I like olives
            # now" must not drop Anna's dislike, and a new like another diner
            # cannot eat must be set aside like one known at the start.
            household.refresh_merged_tastes(profile)
        self.session_service.persist_profile(session.session_id)
