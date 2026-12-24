"""
RecipeWrangler candidate-recipe client.

This is FoodChat's ONLY recipe source. It wraps RecipeWrangler's
``POST /api/v1/recipes/foodchat_candidates`` endpoint, which applies the
hard constraints server-side (allergen exclusion via the FoodOn taxonomy,
diet-tag matching, ingredient include/exclude, recipe-id exclusion) and
returns candidates already grouped by meal slot (breakfast/lunch/dinner).

Upstream contract: RecipeWrangler-Backend
``src/recipe_wrangler/api/routers/recipes.py`` (``FoodChatRequest`` model).
Downstream consumers: ``services.planning_pipeline`` (daily plans) and
``services.weekly_planner.action_adapter`` (weekly plans).

Replaces the pre-M0 ``KG_neo4j`` module, which carried a direct-Neo4j
fallback (``RECIPE_SOURCE`` switch) that is no longer deployed anywhere.
"""

import logging
import os
import re
import threading
import time
from typing import Optional

from urllib.parse import quote

import httpx

from models.recipe import CandidateRecipe, ProfiledNutrition, RecipeEnrichment, ResolvedRecipe

logger = logging.getLogger(__name__)

RECIPEWRANGLER_API_URL = os.getenv("RECIPEWRANGLER_API_URL", "http://recipewrangler:8001")
REQUEST_TIMEOUT_SECONDS = float(os.getenv("RECIPEWRANGLER_TIMEOUT", "60"))

# Retained for `fetch_details` batching and the response readers below. The
# candidate fetch that used to live here is gone: every slot pool now comes
# from `/api/v2/tools/plan_meals` via `services.plan_client`, which is the only
# surface that knows the corpus's annotations and its planning tier.
MEAL_SLOTS = ("breakfast", "lunch", "dinner")

# Dietary tags actually carried by RecipeWrangler recipes, censused against the
# corpus dump (dumps/*/elastic-recipes.ndjson.gz, n=4500) rather than assumed:
#
#   nut_free 3757 · dairy_free 2815 · pescatarian_safe 2717 · gluten_free 2605
#   vegetarian_or_vegan 2437 · vegetarian 2436 · pescatarian 2141 · vegan 1336
#   gluten_free_option 1316
#
# RW ANDs diet tags and never relaxes them, so a tag no recipe carries is not a
# narrow filter — it is a guaranteed-empty one.
VALID_RW_DIET_TAGS = {
    "gluten_free", "gluten_free_option", "pescatarian", "pescatarian_safe",
    "vegan", "vegetarian", "vegetarian_or_vegan", "dairy_free", "nut_free",
}

# Nutrition CLAIMS, not diets. "low-carb", "low-fat" and "high-protein" were in
# the valid-tag set and mapped straight through as hard diet filters — but the
# census above finds them on ZERO recipes (they live in the separate `tags`
# claim field). So "I want a low-carb week" filtered every slot to nothing and
# came back as "I couldn't find enough recipes", which is how a stated
# preference became an outage. They are routed to the grader as soft signals
# instead, and become real numeric targets when RW grows nutrition_targets.
NUTRITION_CLAIM_TAGS = {"low-carb", "low-fat", "high-protein"}

# Common user-profile diet values → RecipeWrangler tag. Values mapped to None are
# non-restrictive labels (they would produce empty result sets if sent as filters).
DIET_TAG_MAP = {
    "gluten_free": "gluten_free",
    "gluten-free": "gluten_free",
    "gluten_free_option": "gluten_free_option",
    "pescatarian": "pescatarian",
    "pescatarian_safe": "pescatarian_safe",
    "vegan": "vegan",
    "dairy_free": "dairy_free",
    "dairy-free": "dairy_free",
    "nut_free": "nut_free",
    "nut-free": "nut_free",
    "vegetarian": "vegetarian",
    "vegetarian_or_vegan": "vegetarian_or_vegan",
    # Claims — deliberately not diet filters. See NUTRITION_CLAIM_TAGS.
    "high_protein": None,
    "high-protein": None,
    "low_carb": None,
    "low-carb": None,
    "low_fat": None,
    "low-fat": None,
    # Non-restrictive labels.
    "omnivore": None,
    "mediterranean": None,
    "balanced": None,
    "healthy": None,
    "flexitarian": None,
}


def split_diet_intent(tags) -> tuple[list[str], list[str]]:
    """Split extracted diet words into (hard filters, soft nutrition claims).

    The extractor is allowed to say "low-carb" — it is a real thing a member
    wants. What it must not do is become a `diet` filter, because no recipe
    carries that tag. The claims come back separately so the caller can carry
    them as grader signals rather than dropping them silently.
    """
    filterable: list[str] = []
    claims: list[str] = []
    for tag in tags or ():
        key = str(tag).strip().lower()
        if not key:
            continue
        mapped = DIET_TAG_MAP.get(key, key if key in VALID_RW_DIET_TAGS else None)
        canonical = key.replace("_", "-")
        if mapped:
            if mapped not in filterable:
                filterable.append(mapped)
        elif canonical in NUTRITION_CLAIM_TAGS and canonical not in claims:
            claims.append(canonical)
    return filterable, claims


# --------------------------------------------------------------------------- #
# Defense-in-depth allergen screening (added after a live incident where the
# recipe graph tagged an almond dish "nut_free" with no allergen edges — see
# CHANGES.md). RecipeWrangler's hard filters remain the primary gate; this is
# a client-side ingredient-text backstop so poisoned tags can't reach a plan.
# --------------------------------------------------------------------------- #

ALLERGEN_SYNONYMS = {
    # Keys are what `canonical_allergen` folds a profile name to: the gateway's
    # EU-list slugs (`milk`, `tree_nut`, `crustacean_shellfish`, ...) reach a
    # key here through `ALLERGEN_ALIASES`. The words are what a recipe's title
    # or ingredient text says instead of the allergen's name. Ingredients, not
    # dishes: satay or halva can be made without the allergen, so naming the
    # dish would refuse safe plates and still miss the unsafe ones it misnames.
    "tree nuts": ["almond", "walnut", "cashew", "pecan", "hazelnut", "pistachio",
                  "macadamia", "brazil nut", "pine nut", "chestnut", "praline",
                  "marzipan"],
    "nuts": ["almond", "walnut", "cashew", "pecan", "hazelnut", "pistachio",
             "macadamia", "brazil nut", "pine nut", "peanut", "praline",
             "marzipan", "groundnut"],
    "peanuts": ["peanut", "groundnut"],
    "shellfish": ["shrimp", "prawn", "crab", "lobster", "mussel", "oyster",
                  "scallop", "clam", "crayfish", "squid", "octopus",
                  "langoustine", "scampi", "calamari", "cuttlefish", "cockle",
                  "whelk"],
    # The EU list splits shellfish in two, and so does the gateway. A member
    # allergic to crustaceans only is not refused mussels.
    "crustaceans": ["shrimp", "prawn", "crab", "lobster", "crayfish",
                    "langoustine", "scampi"],
    "molluscs": ["mussel", "oyster", "scallop", "clam", "squid", "octopus",
                 "calamari", "cuttlefish", "snail", "escargot", "cockle",
                 "whelk"],
    "fish": ["salmon", "tuna", "cod", "haddock", "trout", "sardine", "anchovy",
             "mackerel", "halibut", "sea bass", "tilapia"],
    "dairy": ["milk", "cheese", "butter", "cream", "yogurt", "yoghurt", "ghee",
              "whey", "paneer", "halloumi", "mozzarella", "parmesan", "ricotta",
              "feta", "mascarpone", "cheddar", "brie", "gouda", "camembert"],
    "lactose": ["milk", "cheese", "cream", "yogurt", "yoghurt"],
    "eggs": ["egg", "mayonnaise", "meringue", "aioli"],
    "gluten": ["wheat", "flour", "barley", "rye", "semolina", "couscous",
               "spelt", "bulgur", "seitan"],
    "wheat": ["wheat", "flour", "semolina", "couscous", "spelt", "bulgur",
              "seitan"],
    "soy": ["soy", "soya", "tofu", "edamame", "miso", "tempeh"],
    "sesame": ["sesame", "tahini"],
    "celery": ["celery", "celeriac"],
    "lupin": ["lupin", "lupine", "lupini"],
    "mustard": ["mustard", "dijon"],
    "sulphites": ["sulphite", "sulfite", "sulphur dioxide", "sulfur dioxide",
                  "metabisulphite", "metabisulfite"],
}

# Allergen names as profiles actually carry them -> the keys above. The
# gateway stores allergies as free strings and its UI writes EU-list slugs
# (`milk`, `crustacean_shellfish`, `molluscs`, `peanut`), none of which is a
# key of the table — so the backstop searched for the literal slug only. Live,
# a member allergic to `milk` was served yoghurt and one allergic to
# `crustacean_shellfish` was told a shrimp salad was clear, both under a ledger
# row reading "satisfied". Keys are compared after `canonical_allergen`
# lowercases and turns `_`/`-` into spaces.
ALLERGEN_ALIASES = {
    "milk": "dairy", "milk products": "dairy", "cow milk": "dairy",
    "cows milk": "dairy", "milk protein": "dairy",
    "peanut": "peanuts", "groundnut": "peanuts", "groundnuts": "peanuts",
    "egg": "eggs",
    "nut": "nuts",
    "tree nut": "tree nuts", "treenut": "tree nuts", "treenuts": "tree nuts",
    "crustacean": "crustaceans", "crustacean shellfish": "crustaceans",
    "mollusc": "molluscs", "mollusk": "molluscs", "mollusks": "molluscs",
    "molluscan shellfish": "molluscs",
    "soya": "soy", "soybean": "soy", "soybeans": "soy", "soya beans": "soy",
    "sesame seed": "sesame", "sesame seeds": "sesame",
    "cereals containing gluten": "gluten",
    "lupine": "lupin",
    "sulphite": "sulphites", "sulfite": "sulphites", "sulfites": "sulphites",
    "sulphur dioxide": "sulphites", "sulfur dioxide": "sulphites",
}

# Broader allergen names and the narrower ones they contain, for comparing a
# profile allergen with a recipe's allergen label (`allergen_label_match`).
_ALLERGEN_FAMILIES = {
    "shellfish": {"crustaceans", "molluscs"},
    "nuts": {"tree nuts", "peanuts"},
    "dairy": {"lactose"},
    "gluten": {"wheat"},
}

# "peanut butter" is not butter, "oat milk" is not milk, "vegan cheese" and
# "dairy-free yoghurt" are not dairy. Masked before a dairy or lactose check.
PLANT_DAIRY = re.compile(
    r"\b(?:peanut|almond|cashew|hazelnut|nut|seed|sunflower|apple|coconut|oat|soy|soya|rice"
    r"|plant|vegan|dairy[\s-]*free|lactose[\s-]*free)"
    r"[\s-]+(?:butter|milk|cream|yogh?urt|cheese)\b",
    re.IGNORECASE,
)
_DAIRY_KEYS = {"dairy", "lactose"}


def canonical_allergen(name) -> str:
    """The `ALLERGEN_SYNONYMS` key a profile allergen name stands for.

    Lowercased, `_`/`-` read as spaces, then looked up in `ALLERGEN_ALIASES`.
    A name with no alias comes back normalized and unchanged otherwise, so an
    allergen the table has never heard of is still searched for by name.
    """
    key = re.sub(r"[\s_-]+", " ", str(name or "").strip().lower())
    return ALLERGEN_ALIASES.get(key, key)


def allergen_label_match(allergen, labels) -> bool:
    """Whether a recipe's allergen labels name this profile allergen.

    Compared canonically, so a `milk` allergy meets a `dairy` label, and by
    family in both directions: a `shellfish` label counts against a crustacean
    allergy (it cannot be ruled out) and a `crustacean` label against a
    shellfish one.
    """
    wanted = canonical_allergen(allergen)
    if not wanted:
        return False
    for label in labels or ():
        found = canonical_allergen(label)
        if found == wanted:
            return True
        if found in _ALLERGEN_FAMILIES.get(wanted, ()) or wanted in _ALLERGEN_FAMILIES.get(found, ()):
            return True
    return False

# The gateway's dietary_groups enum carries free-from values that RecipeWrangler
# has no diet tag for, so they were dropped and nothing filtered on them — while
# the ledger still announced them as satisfied hard constraints. They cannot
# become RW filters, but they CAN reach the client-side allergen backstop, which
# is the same defence that exists because the corpus has tagged almond dishes
# `nut_free` in production. Mapped to the allergen names above rather than new
# term lists, so there is one place to maintain.
FREE_FROM_TO_ALLERGEN = {
    "peanut_free": "peanuts",
    "nut_free": "tree nuts",
    "tree_nut_free": "tree nuts",
    "egg_free": "eggs",
    "dairy_free": "dairy",
    "lactose_free": "lactose",
    "gluten_free": "gluten",
    "soy_free": "soy",
    "sesame_free": "sesame",
    "shellfish_free": "shellfish",
    "fish_free": "fish",
}


def free_from_allergens(diet) -> list[str]:
    """Allergen names implied by free-from diet slugs on a profile.

    Returned so callers can union them into `allergies` before screening: a
    member who selected `peanut_free` gets the peanut backstop even though no
    RW diet tag exists for it.
    """
    raw = diet if isinstance(diet, list) else ([diet] if diet else [])
    out: list[str] = []
    for value in raw:
        allergen = FREE_FROM_TO_ALLERGEN.get(str(value).strip().lower())
        if allergen and allergen not in out:
            out.append(allergen)
    return out


def display_allergen(name: object) -> str:
    """How an allergen identifier reads in a sentence: `tree_nut` → "tree nut"."""
    return str(name or "").replace("_", " ").strip()


def _allergen_terms(allergies: list[str]) -> list[str]:
    """Expand profile allergen names into matchable ingredient terms.

    The name as given (and its spaced form) is always a term; the synonyms
    come from the canonical key, so `milk` expands like `dairy`.
    """
    terms: list[str] = []
    for allergen in allergies or []:
        key = str(allergen).strip().lower()
        if not key:
            continue
        canonical = canonical_allergen(key)
        terms.append(key)
        terms.append(re.sub(r"[\s_-]+", " ", key))
        if canonical not in ALLERGEN_SYNONYMS:
            terms.append(canonical)
        terms.extend(ALLERGEN_SYNONYMS.get(canonical, []))
    return list(dict.fromkeys(terms))


def allergen_conflict(text: str, allergies: list[str]) -> Optional[str]:
    """First allergen term found in the text (word-boundary match), or None.

    Plant "dairy" (peanut butter, coconut milk) is masked for a dairy, lactose
    or milk allergen only — it stays visible to a peanut or tree-nut check.
    """
    haystack = (text or "").lower()
    masked: Optional[str] = None
    for allergen in allergies or []:
        searched = haystack
        if canonical_allergen(allergen) in _DAIRY_KEYS:
            if masked is None:
                masked = PLANT_DAIRY.sub(" ", haystack)
            searched = masked
        for term in _allergen_terms([allergen]):
            if re.search(r"\b" + re.escape(term) + r"s?\b", searched):
                return term
    return None


# Values that are deliberately not filters: they describe an absence of
# restriction, so forwarding one would empty every slot for no reason.
NON_RESTRICTIVE = {"omnivore", "mediterranean", "balanced", "healthy", "flexitarian"}

# What `normalize_diet_tags` does with one value.
DIET_FILTER = "filter"                    # forwarded to RW as a hard filter
DIET_NOT_RESTRICTIVE = "not_restrictive"  # a label, deliberately not forwarded
DIET_UNKNOWN = "unknown"                  # no filter exists for it; reported, not dropped


def diet_tag_status(value) -> tuple[str, Optional[str]]:
    """``(status, rw_tag)`` for one profile diet value — the classification
    behind `classify_diet_tags`, for one value and without its log line.

    The transparency ledger needs to say which of the three things happened to
    each value rather than assuming the first, and it should not have to
    re-derive the rule to do it.

    The ORDER of the checks is the whole of the logic. `NON_RESTRICTIVE` is
    tested first because those words are also mapped to ``None`` in
    `DIET_TAG_MAP`, and the two reasons for a ``None`` are not the same thing:

    * ``omnivore`` is the absence of a restriction — nothing was excluded and
      nothing was meant to be, so there is nothing to report;
    * ``high_protein`` is a real restriction the member chose, mapped to
      ``None`` because it is a nutrition CLAIM: the census finds it on zero
      recipes as a diet tag, so sending it as one emptied every slot. It
      travels as a claim tag instead, and as a DIET it is honestly unsupported.

    Collapsing the second into the first would tell a member who asked for high
    protein that their request was "a description of how you eat".
    """
    key = str(value).lower().strip()
    if not key or key in NON_RESTRICTIVE:
        return DIET_NOT_RESTRICTIVE, None
    if key in DIET_TAG_MAP:
        mapped = DIET_TAG_MAP[key]
        return (DIET_FILTER, mapped) if mapped is not None else (DIET_UNKNOWN, None)
    if key in VALID_RW_DIET_TAGS:
        return DIET_FILTER, key
    return DIET_UNKNOWN, None


def screening_allergens(profile: dict) -> list[str]:
    """Allergen names to screen a plate against: stated allergies PLUS the ones
    implied by free-from diet slugs.

    A member who set `peanut_free` in their dietary groups had no filter and no
    backstop — the slug is not an RW diet tag and not an allergy entry. Unioning
    here means every call site that already screens gets the cover, in one
    place, without each one learning about diet slugs.
    """
    allergies = profile.get("allergies") or []
    allergies = [allergies] if isinstance(allergies, str) else list(allergies)
    implied = free_from_allergens(profile.get("diet"))
    known = {str(a).strip().lower() for a in allergies}
    return list(allergies) + [a for a in implied if a not in known]


def classify_diet_tags(diet) -> tuple[list[str], list[str]]:
    """Split profile diet values into (filterable, unsupported).

    The second list is the point. 26 of the gateway's 37 dietary groups have no
    RecipeWrangler diet tag — `peanut_free`, `halal`, `kosher`, `keto`,
    `low_sodium` and the rest — and they used to be dropped with a log line
    while `transparency.constraints_ledger` still rendered every raw profile
    diet value as a hard constraint with status "satisfied". A member who
    selected `peanut_free` was shown a plan asserting a peanut-free guarantee
    that nothing had enforced.

    Nothing here can invent a filter that does not exist upstream. What it can
    do is refuse to pretend: the caller gets the unsupported values back and
    says so, and free-from slugs additionally reach the allergen backstop via
    `free_from_allergens`.
    """
    raw = diet if isinstance(diet, list) else ([diet] if diet else [])
    tags: list[str] = []
    unsupported: list[str] = []
    for d in raw:
        key = str(d).lower().strip()
        if not key:
            continue
        status, tag = diet_tag_status(key)
        if status == DIET_FILTER:
            if tag not in tags:
                tags.append(tag)
        elif status == DIET_UNKNOWN and key not in unsupported:
            # Mapped to None but still a real restriction the member chose (the
            # nutrition claims), or a word nothing upstream knows. Not
            # filterable, and not nothing.
            unsupported.append(key)
    if unsupported:
        logger.warning(
            "Diet values with no RecipeWrangler filter: %s — reported to the "
            "member as unenforced rather than dropped", unsupported,
        )
    return tags, unsupported


def normalize_diet_tags(diet) -> list[str]:
    """The filterable diet tags only. See `classify_diet_tags` for the rest."""
    return classify_diet_tags(diet)[0]


def effective_diet(profile: dict) -> list[str]:
    """The diet to filter on: what the member SAID plus what their profile says.

    A diet stated in chat outranks a stored setting, and must not be lost to
    it. `profile["_diet_tags"]` is the transient stash chat_service fills from
    `PlanningState.diet_tags` (same underscore convention as `_pantry`).

    Before this existed every fetch site read `profile["diet"]` alone, so "I
    need something vegetarian" reached the grader as prose over a pool that had
    never been filtered — and the reply then blamed `diet: omnivore`, a value
    `normalize_diet_tags` had already dropped as non-restrictive.

    Union rather than override: a vegetarian request from a member whose profile
    says `gluten_free` must satisfy both. `omnivore` drops out on its own — it
    is not in the tag map, so it was never a constraint to override.
    """
    stated = list(profile.get("_diet_tags") or [])
    stored = profile.get("diet") or []
    stored = [stored] if isinstance(stored, str) else list(stored)
    return normalize_diet_tags(stated + stored)


#: What a RecipeWrangler recipe id looks like: UUIDs, hex digests and
#: `urn:recipe:...` URNs. Never a slash, `?`, `#`, `%`, a backslash or
#: whitespace, never a dot segment.
_RECIPE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9:_.\-]{0,199}$")


def valid_recipe_id(recipe_id) -> bool:
    """Whether this is safe to use as one RecipeWrangler path segment."""
    if not isinstance(recipe_id, str) or not _RECIPE_ID.match(recipe_id):
        return False
    return ".." not in recipe_id


class RecipeCandidatesClient:
    """Thin, stateless HTTP client for RecipeWrangler candidate generation."""

    def __init__(self, base_url: Optional[str] = None):
        self.base_url = (base_url or RECIPEWRANGLER_API_URL).rstrip("/")

    # Vocabulary cache. RecipeWrangler owns these lists and they change when the
    # corpus is re-annotated, so hardcoding them here would drift silently — a
    # cuisine added upstream would keep being sent as an ingredient forever.
    #
    # `_vocab_cache` is the value; `_vocab_expires_at` (monotonic) says when to
    # ask again. None means "no expiry", which is what a value set by hand (the
    # tests) gets.
    _vocab_cache: Optional[dict] = None
    _vocab_expires_at: Optional[float] = None
    _vocab_backoff: float = 0.0
    _vocab_lock = threading.Lock()

    #: A good vocabulary is re-read hourly: it changes when the corpus is
    #: re-annotated, and a restart should not be the only way to pick that up.
    VOCAB_TTL_SECONDS = float(os.getenv("RECIPEWRANGLER_VOCAB_TTL", "3600"))
    #: After a failure: retry after 30 s, doubling to 10 min while it keeps failing.
    VOCAB_RETRY_START_SECONDS = 30.0
    VOCAB_RETRY_MAX_SECONDS = 600.0

    def vocabularies(self) -> dict:
        """Closed vocabularies from RecipeWrangler's tool manifest.

        Failure returns an empty dict rather than raising: every caller
        degrades to "treat nothing as a cuisine", which is exactly the
        behaviour that existed before this was added.

        What used to be cached for the life of the process was whatever the
        FIRST call got — including the `{}` of a failed one. One RecipeWrangler
        blip at first use (a deploy, a slow start after a FoodChat reboot)
        disabled facet filtering for every member until FoodChat restarted:
        `/facets` answered 503 forever and plans quietly lost their filters
        (FC-8). Now a failure is retried with backoff, a good vocabulary is
        kept (and served) through a later failure, and a good one is re-read
        hourly. One caller fetches at a time; the others get what is in hand.
        """
        cls = RecipeCandidatesClient
        now = time.monotonic()
        cached, expires = cls._vocab_cache, cls._vocab_expires_at
        if cached is not None and (expires is None or now < expires):
            return cached
        if not cls._vocab_lock.acquire(blocking=False):
            return cached or {}
        try:
            try:
                with httpx.Client(timeout=10.0) as client:
                    response = client.get(f"{self.base_url}/api/v2/tools")
                    response.raise_for_status()
                    vocab = response.json().get("vocabularies") or {}
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not load RecipeWrangler vocabularies: %s", exc)
                vocab = {}
            now = time.monotonic()
            if vocab:
                cls._vocab_cache = vocab
                cls._vocab_expires_at = now + self.VOCAB_TTL_SECONDS
                cls._vocab_backoff = 0.0
                return vocab
            # Empty or failed: never cache it as the answer. Keep a good
            # vocabulary we already had; ask again after the backoff.
            cls._vocab_backoff = min(
                self.VOCAB_RETRY_MAX_SECONDS,
                max(self.VOCAB_RETRY_START_SECONDS, cls._vocab_backoff * 2),
            )
            cls._vocab_expires_at = now + cls._vocab_backoff
            if not cached:
                cls._vocab_cache = {}
            return cls._vocab_cache
        finally:
            cls._vocab_lock.release()

    # The four facet families RecipeWrangler annotates and relaxes. Cuisine was
    # the only one FoodChat ever sent, even though its own client declared all
    # four and the persona promised them — so "something comforting", "light and
    # fresh" and "more vegetables" reached the grader as prose over a pool that
    # had never been shaped by them.
    FACET_FAMILIES = ("cuisines", "moods", "flavor_profiles", "food_groups")

    def split_preferences(self, words: list[str]) -> dict[str, list[str]]:
        """Sort free-text preference words into the facet family each belongs to.

        Returns ``{"cuisines": [...], "moods": [...], "flavor_profiles": [...],
        "food_groups": [...], "ingredients": [...]}`` — everything unrecognised
        falls through to ``ingredients``, which is the pre-existing behaviour.

        Generalises `split_cuisines`, and keeps its two properties: the
        vocabulary is fetched LIVE from RecipeWrangler's manifest, so a value
        that only becomes a recognised mood next month starts working then; and
        the sort happens at READ time, so existing profiles are fixed with no
        migration.

        A word in two families goes to the first that claims it, in
        FACET_FAMILIES order — cuisine is the most specific signal and the one
        RecipeWrangler relaxes last.
        """
        vocab = self.vocabularies()
        known = {
            family: {str(v).lower() for v in (vocab.get(family) or [])}
            for family in self.FACET_FAMILIES
        }
        out: dict[str, list[str]] = {f: [] for f in self.FACET_FAMILIES}
        out["ingredients"] = []

        for raw in words or []:
            value = str(raw or "").strip().lower()
            if not value:
                continue
            slug = value.replace("-", "_").replace(" ", "_")
            for family in self.FACET_FAMILIES:
                if slug in known[family]:
                    if slug not in out[family]:
                        out[family].append(slug)
                    break
            else:
                out["ingredients"].append(raw)
        return out

    def split_cuisines(self, likes: list[str]) -> tuple[list[str], list[str]]:
        """Separate cuisines from ingredients in a member's `food_likes`.

        The profile stores both in one list — `apply_memory` folds a `cuisine`
        memory into `food_likes` alongside a `like` — so "greek" arrived at
        RecipeWrangler as an ingredient to search for, matching nothing, while
        the cuisine filter it should have driven went unused.

        Splitting here rather than at write time means existing profiles are
        fixed too, without a migration, and a member whose stored "thai" only
        becomes a recognised cuisine next month starts benefiting then.

        Returns ``(cuisines, remaining_ingredients)``.
        """
        known = {c.lower() for c in (self.vocabularies().get("cuisines") or [])}
        if not known:
            return [], list(likes or [])

        cuisines, ingredients = [], []
        for raw in likes or []:
            value = str(raw or "").strip().lower()
            if not value:
                continue
            slug = value.replace("-", "_").replace(" ", "_")
            if slug in known:
                cuisines.append(slug)
            else:
                ingredients.append(raw)
        return cuisines, ingredients

    def slot_candidates(
        self, profile: dict, meal_type: str, exclude_ids: list[str], limit: int = 8,
        timeout: Optional[float] = None,
    ) -> list[CandidateRecipe]:
        """Candidates for one slot, from `/api/v2/tools/plan_meals`.

        Lives on this client so the services that need recipes keep a single
        dependency, even though the pool now comes from the v2 planning surface
        rather than the v1 candidate endpoint this class was built around.

        Only the requested slot is asked for: a single-slot swap does not touch
        the other meals, and asking for them would spend the exclusion budget on
        recipes nobody will look at.

        ``timeout`` is for a caller working to its own deadline, and such a
        caller is told when it ran out (``httpx.TimeoutException``) instead of
        getting ``[]``: "no recipe passed" and "no answer in time" are
        different sentences to the member. Without it, any failure is ``[]``.
        """
        from services import intent_facets
        from services.plan_client import PLANNER

        cuisines, _ = self.split_cuisines(profile.get("food_likes") or [])
        bounded = {"timeout": timeout} if timeout is not None else {}
        try:
            envelope = PLANNER.plan_meals(
                **bounded,
                days=1,
                slots=(meal_type,),
                count_per_slot=limit,
                allergens=screening_allergens(profile),
                # Normalised: an unknown tag ANDs to zero candidates.
                diet=effective_diet(profile),
                **intent_facets.facet_kwargs(profile, cuisines),
                exclude_ingredients=profile.get("food_dislikes") or [],
                exclude_recipe_ids=list(exclude_ids),
                favorite_recipe_ids=profile.get("favorite_recipe_ids") or [],
                min_nutri_score=profile.get("min_nutri_score"),
            )
        except Exception as exc:  # noqa: BLE001
            if timeout is not None and isinstance(exc, httpx.TimeoutException):
                raise
            logger.error("slot candidate fetch failed for %s: %s", meal_type, exc)
            return []

        return PLANNER.to_candidates(
            envelope, allergens=screening_allergens(profile)
        ).get(meal_type, [])

    def autocomplete(self, name: str, limit: int = 5) -> list[tuple[str, str]]:
        """Resolve a dish name to (recipe_id, title) suggestions.

        Wraps ``GET /api/v1/recipes/autocomplete`` (ES prefix search on
        titles). Returns [] on any failure — resolution is best-effort.
        """
        query = (name or "").strip()
        if len(query) < 2:
            return []
        try:
            with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS) as client:
                response = client.get(
                    f"{self.base_url}/api/v1/recipes/autocomplete",
                    params={"q": query, "limit": limit},
                )
                response.raise_for_status()
                suggestions = response.json().get("suggestions", {})
        except httpx.HTTPError as e:
            logger.warning("Autocomplete failed for %r: %s", name, e)
            return []
        return [(rid, title) for rid, title in suggestions.items()]

    def fetch_recipe(self, recipe_id: str) -> Optional[ResolvedRecipe]:
        """Fetch full recipe detail; None on failure (best-effort).

        The id comes from clients (`/compose` picks, stored favourites) and was
        put into the URL as is: httpx normalises dot segments, so
        `../../v2/tools` became `/api/v2/tools`, and `abc?x=1#y` injected a
        query — arbitrary GETs on RecipeWrangler from FoodChat (FC-14). An id
        that is not shaped like a recipe id is now refused before any request
        (callers already treat None as "not found" and fall back to a name
        search, which legacy title-shaped favourites need anyway), and a valid
        one is percent-encoded into its single path segment.
        """
        if not valid_recipe_id(recipe_id):
            logger.debug("Not a recipe id, not fetched: %.60r", recipe_id)
            return None
        try:
            with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS) as client:
                response = client.get(
                    f"{self.base_url}/api/v1/recipes/{quote(str(recipe_id), safe='')}"
                )
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPError as e:
            logger.warning("Recipe detail fetch failed for %s: %s", recipe_id, e)
            return None

        # Detail ingredients are structured dicts; flatten to the text form
        # the rest of the pipeline (grading, plan storage) works with.
        ingredient_names = []
        for item in data.get("ingredients") or []:
            if isinstance(item, dict):
                text = item.get("name") or item.get("original") or ""
            else:
                text = str(item)
            if text:
                ingredient_names.append(text)

        return ResolvedRecipe(
            recipe=CandidateRecipe(
                recipe_id=str(data.get("recipe_id") or recipe_id),
                title=data.get("title") or "",
                ingredients=", ".join(ingredient_names),
                directions="\n".join(data.get("instructions") or []),
            ),
            dish_types=[str(d).lower() for d in (data.get("dish_types") or [])],
            allergens=[str(a).lower() for a in (data.get("allergens") or [])],
            tags=[str(t).lower() for t in (data.get("tags") or [])],
        )


    def profile_recipe(
        self, raw_recipe: str, region: Optional[str] = None, timeout: Optional[float] = None,
    ) -> Optional[ProfiledNutrition]:
        """Per-serving nutrition for recipe text, via RecipeWrangler's profiler.

        Wraps ``POST /api/v1/recipes/profile`` ("Run parsing + profiling
        pipeline on raw recipe text"), which matches each ingredient line in
        food composition tables. The plan scorer sends it a typical serving's
        ingredients, with quantities, for a pasted dish no recipe matched: a
        bare dish name makes the pipeline invent its own recipe, which once
        weighed the pasta in "pasta with zucchini" at 0 g.

        Raises ``ProfilingTimeout`` when the call outlasts ``timeout`` — a
        stalled pipeline, which a caller with more dishes should stop asking.
        Returns None on any other failure or when there are no calorie figures.
        """
        text = (raw_recipe or "").strip()
        if not text:
            return None
        payload: dict = {"raw_recipe": text[:2000], "persist_trace": False}
        if region:
            payload["region"] = region
        try:
            with httpx.Client(timeout=timeout or REQUEST_TIMEOUT_SECONDS) as client:
                response = client.post(f"{self.base_url}/api/v1/recipes/profile", json=payload)
                response.raise_for_status()
                data = response.json()
        except httpx.TimeoutException as e:
            raise ProfilingTimeout(f"profiling timed out for {text[:60]!r}: {e}") from e
        except (httpx.HTTPError, ValueError) as e:
            logger.warning("Recipe profiling failed for %.60r: %s", text, e)
            return None
        return profile_nutrition(data)

    def fetch_details(
        self, recipe_ids: list[str], timeout: Optional[float] = None,
    ) -> dict[str, RecipeEnrichment]:
        """Batch nutrition/image/tag details (M4 enrichment + edit predicates).

        Wraps ``POST /api/v1/recipes/details``. Best-effort: failures return
        {} and unknown ids are simply absent — enrichment must never block a
        plan response. A caller that passes its own ``timeout`` gets the
        ``httpx.TimeoutException`` instead, as `slot_candidates` explains.
        """
        ids = [str(r) for r in recipe_ids if r]
        if not ids:
            return {}
        try:
            with httpx.Client(timeout=timeout or REQUEST_TIMEOUT_SECONDS) as client:
                response = client.post(
                    f"{self.base_url}/api/v1/recipes/details",
                    json={"recipe_ids": ids[:30]},
                )
                response.raise_for_status()
                results = response.json().get("results", {})
        except httpx.HTTPError as e:
            if timeout is not None and isinstance(e, httpx.TimeoutException):
                raise
            logger.warning("Batch details fetch failed (%d ids): %s", len(ids), e)
            return {}

        enriched: dict[str, RecipeEnrichment] = {}
        for rid, r in results.items():
            enriched[str(rid)] = RecipeEnrichment(
                recipe_id=str(r.get("recipe_id") or rid),
                title=r.get("title") or "",
                image_url=r.get("image_url"),
                duration=r.get("duration"),
                kcal=r.get("kcal_per_serving"),
                protein_g=r.get("protein_g_per_serving"),
                carbs_g=r.get("carbs_g_per_serving"),
                fat_g=r.get("fat_g_per_serving"),
                nutri_score_label=r.get("nutri_score_label"),
                tags=[str(t).lower() for t in (r.get("tags") or [])],
                dish_types=[str(d).lower() for d in (r.get("dish_types") or [])],
                diet_tags=[str(d).lower() for d in (r.get("diet_tags") or [])],
                allergens=[str(a).lower() for a in (r.get("allergens") or [])],
            )
        return enriched


class ProfilingTimeout(Exception):
    """The profiling pipeline did not answer in time.

    Raised rather than returned as None because it means something different
    from "no figures for this dish": the pipeline is stalled, and a caller with
    more dishes to profile should stop asking instead of waiting on each one.
    """


# Per-serving totals in a profiling response, by the prefix of their key. The
# suffix names the composition table used ("..._irish"), given by
# `nutrition_source_key`. The whole-recipe totals sit right beside these
# ("total_energy_kcal_irish"), and reading them doubled a two-serving dish.
_PROFILE_PER_SERVING = {
    "kcal": "total_energy_kcal_per_serving",
    "protein_g": "total_protein_g_per_serving",
    "carbs_g": "total_carbohydrate_g_per_serving",
    "fat_g": "total_fat_g_per_serving",
}


def _number(value) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _per_serving_total(totals: dict, prefix: str, table: str) -> Optional[float]:
    if table:
        value = _number(totals.get(f"{prefix}_{table}"))
        if value is not None:
            return value
    for key, value in totals.items():
        if str(key).startswith(prefix):
            number = _number(value)
            if number is not None:
                return number
    return None


def profile_nutrition(payload) -> Optional[ProfiledNutrition]:
    """Per-serving nutrition and coverage from a profiling response.

    Reads ``profiling_totals.total_energy_kcal_per_serving_<table>`` and its
    protein, carbohydrate and fat siblings, falling back to
    ``full_profile.nutrition_summary.energy_kcal_per_serving`` for calories.
    Always per serving. Accepts the gateway's ``{success, result}`` envelope
    or the bare result. None when there is no calorie figure; zero is unknown.
    """
    if not isinstance(payload, dict):
        return None
    result = payload["result"] if isinstance(payload.get("result"), dict) else payload
    totals = result.get("profiling_totals")
    totals = totals if isinstance(totals, dict) else {}
    table = str(result.get("nutrition_source_key") or "")

    nutrition: dict = {}
    for name, prefix in _PROFILE_PER_SERVING.items():
        value = _per_serving_total(totals, prefix, table)
        if value is not None:
            nutrition[name] = value
    if not nutrition.get("kcal"):
        full = result.get("full_profile")
        summary = full.get("nutrition_summary") if isinstance(full, dict) else None
        kcal = _number(summary.get("energy_kcal_per_serving")) if isinstance(summary, dict) else None
        if kcal:
            nutrition["kcal"] = kcal

    kcal = nutrition.get("kcal")
    if not kcal or kcal <= 0:
        return None
    return ProfiledNutrition(
        nutrition=nutrition,
        coverage=_number(result.get("nutrition_coverage")),
        low_coverage=bool(result.get("nutrition_low_coverage")),
    )


# Module-level singleton — the client is stateless, so sharing is safe.
CANDIDATES = RecipeCandidatesClient()
