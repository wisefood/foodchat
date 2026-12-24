"""
A RecipeWrangler blip does not switch facets off until restart (FC-8).

`vocabularies()` cached whatever its first call got for the life of the
process, including the `{}` of a failed call — so one outage at first use left
`/facets` answering 503 and every plan without facet filters until somebody
restarted FoodChat.
"""

from __future__ import annotations

import sys
import time

import pytest

sys.path.insert(0, "src")

from services import candidates_client as cc                 # noqa: E402

GOOD = {"cuisines": ["greek", "thai"], "moods": ["light"]}


class _Response:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return {"vocabularies": self.payload}


class _Upstream:
    """RecipeWrangler double: a queue of outcomes, one per request."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def client(self, *a, **k):
        upstream = self

        class _Client:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def get(self, url, **kw):
                upstream.calls += 1
                outcome = upstream.outcomes.pop(0) if upstream.outcomes else ConnectionError("down")
                if isinstance(outcome, Exception):
                    raise outcome
                return _Response(outcome)

        return _Client()


@pytest.fixture
def fresh(monkeypatch):
    cls = cc.RecipeCandidatesClient
    saved = (cls._vocab_cache, cls._vocab_expires_at, cls._vocab_backoff)
    cls._vocab_cache, cls._vocab_expires_at, cls._vocab_backoff = None, None, 0.0
    yield cls
    cls._vocab_cache, cls._vocab_expires_at, cls._vocab_backoff = saved


def _use(monkeypatch, upstream):
    monkeypatch.setattr(cc.httpx, "Client", upstream.client)
    return cc.RecipeCandidatesClient("http://rw.test")


def _expire(cls):
    cls._vocab_expires_at = time.monotonic() - 1


class TestAFailureIsNotForever:
    def test_a_failed_first_call_is_retried_after_the_backoff(self, fresh, monkeypatch):
        upstream = _Upstream(ConnectionError("rw restarting"), GOOD)
        client = _use(monkeypatch, upstream)
        assert client.vocabularies() == {}
        assert client.vocabularies() == {}, "inside the backoff: not asked again"
        assert upstream.calls == 1
        _expire(fresh)
        assert client.vocabularies() == GOOD

    def test_an_empty_answer_is_treated_like_a_failure(self, fresh, monkeypatch):
        upstream = _Upstream({}, GOOD)
        client = _use(monkeypatch, upstream)
        assert client.vocabularies() == {}
        _expire(fresh)
        assert client.vocabularies() == GOOD

    def test_the_backoff_doubles_and_is_capped(self, fresh, monkeypatch):
        client = _use(monkeypatch, _Upstream())
        waits = []
        for _ in range(7):
            _expire(fresh)
            client.vocabularies()
            waits.append(fresh._vocab_backoff)
        assert waits[:3] == [30.0, 60.0, 120.0] and waits[-1] == 600.0


class TestAGoodVocabularyIsKept:
    def test_a_later_failure_keeps_serving_it(self, fresh, monkeypatch):
        upstream = _Upstream(GOOD, ConnectionError("rw deploy"))
        client = _use(monkeypatch, upstream)
        assert client.vocabularies() == GOOD
        _expire(fresh)
        assert client.vocabularies() == GOOD, "a blip must not empty a good vocabulary"
        assert upstream.calls == 2

    def test_it_is_reread_after_its_ttl(self, fresh, monkeypatch):
        newer = {**GOOD, "moods": ["light", "cosy"]}
        upstream = _Upstream(GOOD, newer)
        client = _use(monkeypatch, upstream)
        client.vocabularies()
        assert fresh._vocab_expires_at - time.monotonic() > 3000, "kept about an hour"
        _expire(fresh)
        assert client.vocabularies() == newer

    def test_a_value_set_by_hand_never_expires(self, fresh, monkeypatch):
        upstream = _Upstream()
        client = _use(monkeypatch, upstream)
        fresh._vocab_cache = dict(GOOD)
        assert client.vocabularies() == GOOD and upstream.calls == 0


class TestOneFetchAtATime:
    def test_a_caller_does_not_wait_while_another_fetches(self, fresh, monkeypatch):
        client = _use(monkeypatch, _Upstream(GOOD))
        fresh._vocab_lock.acquire()
        try:
            assert client.vocabularies() == {}, "answered at once with what is in hand"
        finally:
            fresh._vocab_lock.release()
        assert client.vocabularies() == GOOD
