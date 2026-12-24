"""
Relaying the gateway's FoodScholar identity assertion, unopened.

FoodScholar will refuse member-scoped calls without a signed
`X-WiseFood-Identity` once its own secret is set (wisefood/foodscholar#3), and
FoodChat asks FoodScholar `/api/v1/qa/ask` on the member's behalf during a
nutrition-question turn. FoodChat cannot mint that assertion — only the
gateway knows who the caller is, and FoodChat holds no FoodScholar key — so the
gateway attaches one meant for FoodScholar (audience "foodscholar") to the
request it sends FoodChat, in `X-WiseFood-Identity-FoodScholar`.

FoodChat forwards that value verbatim as `X-WiseFood-Identity` on the
FoodScholar calls made while handling THAT request, and nowhere else:

* it lives in a ContextVar set for one request and reset after it, so it can
  never ride along on another member's request;
* it is never cached, stored or logged;
* FoodChat does not parse or verify it — FoodScholar does, against its own
  secret and audience. A value FoodChat made up would simply be refused there.

Absent the header, nothing changes: FoodScholar calls carry no identity, as
before. Opt-in by construction: it does something only once the gateway sends
the header.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import Dict, Optional

INCOMING_HEADER = "X-WiseFood-Identity-FoodScholar"
OUTGOING_HEADER = "X-WiseFood-Identity"

#: Longest value relayed. An assertion is a few hundred bytes; anything far
#: larger is not one and is dropped rather than forwarded.
MAX_ASSERTION_CHARS = 4096

_FOODSCHOLAR_IDENTITY: ContextVar[Optional[str]] = ContextVar(
    "foodscholar_identity", default=None
)


def _clean(raw: str) -> Optional[str]:
    value = raw.strip()
    if not value or len(value) > MAX_ASSERTION_CHARS:
        return None
    # Visible ASCII only: what a signed token is made of, and nothing that
    # could split or smuggle a header on the way out.
    if any(ord(c) < 0x21 or ord(c) > 0x7E for c in value):
        return None
    return value


def foodscholar_headers() -> Dict[str, str]:
    """The header to add to a FoodScholar call, or {} when there is none."""
    value = _FOODSCHOLAR_IDENTITY.get()
    return {OUTGOING_HEADER: value} if value else {}


class ForwardedIdentityMiddleware:
    """Pick the FoodScholar assertion off the incoming request, for its duration.

    Pure ASGI (like `obs_context.RequestContextMiddleware`) so the ContextVar
    is set in the request's own context, inherited by the handler and the
    worker thread it runs in, and reset when the request ends.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        value = None
        wanted = INCOMING_HEADER.lower().encode("latin-1")
        for raw_key, raw_value in scope.get("headers") or []:
            if raw_key.lower() == wanted:
                value = _clean(raw_value.decode("latin-1"))
                break
        token = _FOODSCHOLAR_IDENTITY.set(value)
        try:
            await self.app(scope, receive, send)
        finally:
            _FOODSCHOLAR_IDENTITY.reset(token)
