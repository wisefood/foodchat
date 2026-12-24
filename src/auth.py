"""
Who the caller actually is.

FoodChat has been internally unauthenticated since it was written: every
session-scoped endpoint takes `member_id` as DATA and trusts it. The gateway in
front of it does authenticate — Keycloak token, then a household-ownership check
— but nothing stopped a caller who could reach FoodChat's port from acting as
any member alive. Inside a cluster that is one misconfigured NetworkPolicy, one
port-forward, or one other pod away.

The fix is defence in depth, and the shape of it follows from one fact: **only
the gateway can answer "does this Keycloak user own this member".** The
household tables live there. FoodChat validating the bearer token itself would
prove "some authenticated user" and nothing more — which is not the question.

So the gateway signs its own answer and FoodChat verifies the signature:

    X-WiseFood-Member: <member_id>.<expires_at>.<hmac-sha256>

The assertion is the gateway saying "I checked, and this caller is this member",
in a form the caller cannot forge or edit. FoodChat then requires that the
member_id in the request MATCHES the asserted one — which is the actual
isolation guarantee: reaching the port is no longer enough to act as someone
else.

**Production fails closed.** With `FOODCHAT_ASSERTION_SECRET` set on both
sides, assertions are required. Without it, FoodChat used to log a warning and
accept any member_id — and that is exactly how it ran in production for weeks,
because a warning is not an outage and nobody reads boot logs. So an unset
secret now REFUSES every member-scoped request with a 503 (and `/ready` reports
the pod as not ready, so a rollout without the secret stalls instead of
replacing a working pod). The old behaviour is still available for local
development, behind an explicit opt-in that says what it does:
`FOODCHAT_ALLOW_UNSIGNED=1`. Never set it in a deployment.

The rollout is therefore: create the secret, restart the gateway so it starts
signing (sending the header is harmless to a FoodChat that is not checking
yet), then deploy FoodChat.

Replay is bounded by the expiry rather than by a nonce store: the assertion
carries no authority beyond "act as this member for the next few minutes", the
gateway has already authenticated the caller, and a nonce store would be shared
mutable state on the request path for a threat the expiry already covers.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import time
from contextvars import ContextVar
from typing import Optional

logger = logging.getLogger(__name__)

HEADER = "X-WiseFood-Member"

# How long an assertion stays valid. Long enough to survive a slow plan
# generation and any clock skew between pods; short enough that a captured
# header is worth little.
DEFAULT_TTL_SECONDS = 300

# Tolerated clock skew between the gateway and FoodChat. Without it, a pod a
# second ahead rejects every assertion the moment it is minted.
CLOCK_SKEW_SECONDS = 30


class AssertionError_(Exception):
    """The assertion was absent, malformed, expired or not ours."""


# The member the gateway vouched for, for the duration of one request.
#
# A ContextVar rather than a parameter threaded through 31 handlers: the
# identity is a property of the request, not of any one endpoint's signature,
# and a handler that forgets to accept the parameter is a handler that silently
# skips the check. The middleware sets it; `_require_session` reads it.
_asserted_member: ContextVar[Optional[str]] = ContextVar(
    "asserted_member", default=None
)


def secret() -> Optional[str]:
    """The shared signing key, or None when assertions are not configured."""
    value = (os.getenv("FOODCHAT_ASSERTION_SECRET") or "").strip()
    return value or None


def enforcing() -> bool:
    """Whether a valid assertion is required on member-scoped requests."""
    return secret() is not None


_TRUTHY = ("1", "true", "yes", "on")


def allow_unsigned() -> bool:
    """Whether a missing secret means "trust the member_id" (local dev only).

    Off unless asked for, and asked for by name. Read on every call rather
    than once at import so a test or an operator can flip it without a
    restart being the thing that decides what runs.
    """
    return (os.getenv("FOODCHAT_ALLOW_UNSIGNED") or "").strip().lower() in _TRUTHY


def mode() -> str:
    """How member identity is decided right now.

    ``enforced``  the secret is set: a valid gateway assertion is required.
    ``unsigned``  no secret, but FOODCHAT_ALLOW_UNSIGNED is on: member_id is
                  taken as given (local development only).
    ``refusing``  no secret and no opt-in: member-scoped requests get a 503.
    """
    if enforcing():
        return "enforced"
    if allow_unsigned():
        return "unsigned"
    return "refusing"


class AssertionsUnconfigured(Exception):
    """FoodChat cannot tell who is calling, so it will not act for anyone.

    Separate from `AssertionError_` because the answer is a 503 (the service
    is misconfigured), not a 401 (the caller is not who they claim).
    """


#: What a caller is told. Deliberately says nothing about which variable is
#: missing — that goes to the log, where an operator reads it.
UNCONFIGURED_DETAIL = "FoodChat is not configured to verify callers yet"


def sign(member_id: str, *, ttl: int = DEFAULT_TTL_SECONDS,
         key: Optional[str] = None, now: Optional[float] = None) -> str:
    """Mint an assertion. Lives here so both sides sign the same bytes.

    FoodChat never calls this in production — the gateway does. It is here so
    the format has exactly one definition, and so the tests that prove a forged
    assertion is rejected can build a real one to compare against.
    """
    signing_key = key or secret()
    if not signing_key:
        raise ValueError("No assertion secret configured")
    expires = int((now if now is not None else time.time()) + ttl)
    return f"{member_id}.{expires}.{_digest(member_id, expires, signing_key)}"


def _digest(member_id: str, expires: int, key: str) -> str:
    # The separator is inside the signed payload, so a member id containing a
    # dot cannot be shifted into the expiry field and re-signed.
    payload = f"{member_id}|{expires}".encode()
    return hmac.new(key.encode(), payload, hashlib.sha256).hexdigest()


def verify(header_value: Optional[str], *, key: Optional[str] = None,
           now: Optional[float] = None) -> str:
    """The member id this assertion vouches for. Raises otherwise."""
    signing_key = key or secret()
    if not signing_key:
        raise AssertionError_("Assertions are not configured")
    if not header_value:
        raise AssertionError_("Missing member assertion")

    # rsplit: a member id may contain dots; the last two fields never do.
    parts = header_value.rsplit(".", 2)
    if len(parts) != 3:
        raise AssertionError_("Malformed member assertion")
    member_id, expires_raw, provided = parts
    if not member_id:
        raise AssertionError_("Malformed member assertion")
    try:
        expires = int(expires_raw)
    except ValueError:
        raise AssertionError_("Malformed member assertion") from None

    # Signature BEFORE expiry: an attacker must not learn whether a forged id
    # would have been in date, and comparing the digest first means the answer
    # is the same either way.
    expected = _digest(member_id, expires, signing_key)
    if not hmac.compare_digest(expected, provided):
        raise AssertionError_("Invalid member assertion")

    current = now if now is not None else time.time()
    if current > expires + CLOCK_SKEW_SECONDS:
        raise AssertionError_("Expired member assertion")
    return member_id


def set_asserted_member(member_id: Optional[str]) -> None:
    """Record who the gateway vouched for, for this request."""
    _asserted_member.set(member_id)


def asserted_member() -> Optional[str]:
    """Who the gateway vouched for, or None when not enforcing."""
    return _asserted_member.get()


def check_member(member_id: str) -> None:
    """Refuse a request that claims to be a member the gateway did not vouch for.

    Called wherever a member id is first known — `_require_session` and the
    `/members/{id}/…` handlers — because that is where the identity actually
    enters the decision, and a check placed anywhere else is a check some future
    route will be written around.

    Without a secret this refuses (`AssertionsUnconfigured`, a 503), unless
    local development opted out with FOODCHAT_ALLOW_UNSIGNED.
    """
    if not enforcing():
        _unconfigured_or_allowed()
        return
    vouched = asserted_member()
    if vouched is None or vouched != member_id:
        # Deliberately the same message either way: whether the assertion was
        # missing or simply named someone else is not the caller's business.
        raise AssertionError_("Member assertion does not match this request")


#: Who a review read is signed as. Not a member id — the gateway signs a
#: member id only after checking the caller owns that member, and member ids
#: are UUIDs — so the review routes can tell a reviewer the gateway vouched
#: for apart from a member, and from a caller nobody vouched for.
REVIEWER = "reviewer"


def check_reviewer() -> None:
    """Refuse a review read the gateway did not sign as one.

    The review routes read conversations and plans no caller owns, so the
    member check cannot guard them. Before this, any member's assertion opened
    them — and a deployment that enforced assertions refused the gateway's own
    review reads, which named no member at all. Refuses without a secret,
    like `check_member` — the review routes read every member's
    conversations by sequential id, so they are the last place to fail open.
    """
    if not enforcing():
        _unconfigured_or_allowed()
        return
    if asserted_member() != REVIEWER:
        raise AssertionError_("Review reads need the gateway's reviewer assertion")


def _unconfigured_or_allowed() -> None:
    """The no-secret branch: allowed only by the explicit dev opt-in."""
    if allow_unsigned():
        return
    _log_unconfigured()
    raise AssertionsUnconfigured(UNCONFIGURED_DETAIL)


# One loud line per minute rather than one per request: a misconfigured pod
# under traffic would otherwise drown every other log line in the same words.
_UNCONFIGURED_LOG_EVERY = 60.0
_unconfigured_logged_at = 0.0
_unconfigured_suppressed = 0


def _log_unconfigured(method: str = "", path: str = "") -> None:
    global _unconfigured_logged_at, _unconfigured_suppressed
    now = time.monotonic()
    if _unconfigured_logged_at and now - _unconfigured_logged_at < _UNCONFIGURED_LOG_EVERY:
        _unconfigured_suppressed += 1
        return
    suppressed, _unconfigured_suppressed = _unconfigured_suppressed, 0
    _unconfigured_logged_at = now
    logger.error(
        "Refused %s %s with 503: FOODCHAT_ASSERTION_SECRET is not set, so FoodChat "
        "cannot verify which member is calling. Set the same secret here and on "
        "the gateway (production), or FOODCHAT_ALLOW_UNSIGNED=1 for local "
        "development only.%s",
        method or "a", path or "member-scoped request",
        f" ({suppressed} more refused since the last line)" if suppressed else "",
    )


async def assertion_middleware(request, call_next):
    """Verify the assertion once per request and stash who it names.

    Verification happens here — early, uniformly, and without any handler
    having to remember. Identity MATCHING happens later, where the member id is
    known. Splitting them that way means a new route inherits the verification
    for free and can only get the matching wrong by not checking ownership at
    all, which the route audit test catches.
    """
    from fastapi.responses import JSONResponse

    set_asserted_member(None)
    if not _is_open_path(request.url.path):
        if enforcing():
            try:
                set_asserted_member(verify(request.headers.get(HEADER)))
            except AssertionError_ as exc:
                logger.warning(
                    "Rejected %s %s: %s", request.method, request.url.path, exc,
                )
                return JSONResponse(status_code=401, content={"detail": str(exc)})
        elif not allow_unsigned():
            # Fail closed: no secret means no way to know who is calling.
            _log_unconfigured(request.method, request.url.path)
            return JSONResponse(
                status_code=503, content={"detail": UNCONFIGURED_DETAIL},
            )
    return await call_next(request)


# Paths that carry no member identity and must stay reachable: the health probe
# (kubelet has no assertion to send), the corpus vocabulary and tool manifest
# (identical for everyone), and the docs.
_OPEN_PATHS = frozenset({
    "/", "/docs", "/redoc", "/openapi.json",
    # Both probes. The kubelet has no assertion to send, so enforcing here
    # would fail every liveness and readiness check the moment the secret is
    # set — the deployment would go down BECAUSE it was secured.
    "/foodchat/health", "/foodchat/ready",
    "/foodchat/vocabularies", "/foodchat/tools",
})


def _is_open_path(path: str) -> bool:
    return path.rstrip("/") in _OPEN_PATHS or path in _OPEN_PATHS
