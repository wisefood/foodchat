"""
The gateway's FoodScholar identity assertion is relayed verbatim, for one
request only, and never logged.

FoodScholar will refuse member-scoped calls without a signed
`X-WiseFood-Identity` once its secret is set (wisefood/foodscholar#3). The
gateway sends FoodChat a FoodScholar-audience assertion in
`X-WiseFood-Identity-FoodScholar`; FoodChat forwards it on the `/qa/ask` calls
it makes while handling that request. Absent the header, nothing changes.
"""

from __future__ import annotations

import logging
import sys

import pytest

sys.path.insert(0, "src")

import forwarded_identity as fi                              # noqa: E402

ASSERTION = "v1.eyJhdWQiOiJmb29kc2Nob2xhciJ9.c2lnbmF0dXJl"


def _app():
    from fastapi import FastAPI

    app = FastAPI()
    app.add_middleware(fi.ForwardedIdentityMiddleware)

    @app.get("/sync")
    def sync_handler():          # a sync def, like every FoodChat route
        return fi.foodscholar_headers()

    @app.get("/async")
    async def async_handler():
        return fi.foodscholar_headers()

    return app


class TestTheRelay:
    @pytest.mark.parametrize("path", ["/sync", "/async"])
    def test_the_assertion_is_forwarded_verbatim(self, path):
        from fastapi.testclient import TestClient

        with TestClient(_app()) as client:
            got = client.get(path, headers={fi.INCOMING_HEADER: ASSERTION}).json()
        assert got == {fi.OUTGOING_HEADER: ASSERTION}

    def test_without_the_header_nothing_is_added(self):
        from fastapi.testclient import TestClient

        with TestClient(_app()) as client:
            assert client.get("/sync").json() == {}

    def test_it_never_carries_over_to_the_next_request(self):
        from fastapi.testclient import TestClient

        with TestClient(_app()) as client:
            client.get("/sync", headers={fi.INCOMING_HEADER: ASSERTION})
            assert client.get("/sync").json() == {}
        assert fi.foodscholar_headers() == {}

    @pytest.mark.parametrize("bad", ["", "   ", "x" * (fi.MAX_ASSERTION_CHARS + 1), "a b", "a\tb"])
    def test_a_value_that_is_not_a_token_is_dropped(self, bad):
        from fastapi.testclient import TestClient

        with TestClient(_app()) as client:
            assert client.get("/sync", headers={fi.INCOMING_HEADER: bad}).json() == {}


class TestTheFoodScholarCall:
    def _capture(self, monkeypatch):
        from services import foodscholar_service as fss

        sent = {}

        class _Response:
            def raise_for_status(self):
                pass

            def json(self):
                return {"answer": "ok"}

        class _Client:
            def __init__(self, *a, **k):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def post(self, url, json=None, headers=None, **kw):
                sent["url"], sent["headers"] = url, dict(headers or {})
                return _Response()

        monkeypatch.setattr(fss.httpx, "Client", _Client)
        return fss.FoodScholarClient("http://foodscholar.test"), sent

    def test_qa_ask_carries_the_assertion_when_the_request_had_one(self, monkeypatch, caplog):
        client, sent = self._capture(monkeypatch)
        token = fi._FOODSCHOLAR_IDENTITY.set(ASSERTION)
        caplog.set_level(logging.DEBUG)
        try:
            client.ask("is oat milk high in sugar?", member_id="m-1")
        finally:
            fi._FOODSCHOLAR_IDENTITY.reset(token)
        assert sent["url"].endswith("/api/v1/qa/ask")
        assert sent["headers"][fi.OUTGOING_HEADER] == ASSERTION
        assert ASSERTION not in caplog.text, "the assertion is never logged"

    def test_and_behaves_as_before_without_one(self, monkeypatch):
        client, sent = self._capture(monkeypatch)
        client.ask("is oat milk high in sugar?", member_id="m-1")
        assert fi.OUTGOING_HEADER not in sent["headers"]

    def test_the_app_installs_the_relay(self):
        import main

        assert any(m.cls is fi.ForwardedIdentityMiddleware for m in main.app.user_middleware)
