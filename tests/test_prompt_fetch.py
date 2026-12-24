"""
Langfuse prompt text never costs a turn time (FC-6).

Production points at a Langfuse host that does not resolve. `compile()` called
`get_prompt` every time and a failed fetch was not remembered, so each of the
~20 compiles in a planning turn paid the SDK's retries again: 0.5–1.6 s each in
the pod's logs, 2–5 s locally, out of a 70-second turn budget.

Now a compile never does I/O: it uses the text in hand (Langfuse's, or the
in-code fallback), a background worker fetches with no retries and a short
timeout, and failures back off — per prompt, and for every prompt once a run
of transport failures says the host itself is down.
"""

from __future__ import annotations

import inspect
import sys
import threading
import time

import pytest

sys.path.insert(0, "src")

import prompts                                              # noqa: E402
from prompts import _Prompt, _PromptFetcher, sync_prompts    # noqa: E402


class _Managed:
    def __init__(self, text):
        self.prompt = text


class _Client:
    """A Langfuse client double that records calls and can stall or fail."""

    def __init__(self, text="managed text", fail=None, delay=0.0):
        self.text, self.fail, self.delay = text, fail, delay
        self.calls = []
        self.kwargs = []

    def get_prompt(self, name, **kwargs):
        self.calls.append(name)
        self.kwargs.append(kwargs)
        if self.delay:
            time.sleep(self.delay)
        if self.fail is not None:
            raise self.fail
        return _Managed(self.text)


@pytest.fixture
def fetcher(monkeypatch):
    f = _PromptFetcher()
    monkeypatch.setattr(prompts, "_PROMPTS", f)
    return f


@pytest.fixture
def client(monkeypatch):
    c = _Client()
    monkeypatch.setattr(prompts, "get_langfuse_client", lambda: c)
    return c


def _wait(predicate, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.01)
    return False


class TestACompileNeverWaits:
    def test_a_slow_langfuse_does_not_slow_the_compile(self, fetcher, client):
        client.delay = 2.0
        p = _Prompt("slow", "in-code text")
        started = time.monotonic()
        assert p.compile() == "in-code text"
        assert time.monotonic() - started < 0.5, "the compile waited on the network"

    def test_the_fetched_text_is_used_once_it_arrives(self, fetcher, client):
        p = _Prompt("arrives", "in-code {x}")
        client.text = "managed {x}"
        assert p.compile(x=1) == "in-code 1"
        assert _wait(lambda: p.compile(x=1) == "managed 1")

    def test_an_unreachable_langfuse_costs_nothing_per_compile(self, fetcher, client):
        """The production state: every fetch fails. Twenty compiles must not
        mean twenty failures."""
        client.fail = OSError("[Errno -2] Name or service not known")
        p = _Prompt("down", "in-code text")
        started = time.monotonic()
        for _ in range(20):
            assert p.compile() == "in-code text"
        assert time.monotonic() - started < 0.5
        _wait(lambda: not fetcher._pending)
        assert len(client.calls) == 1, "a failure is remembered, not retried per compile"

    def test_the_request_path_never_calls_the_client_itself(self, fetcher, client):
        caller = []
        original = client.get_prompt

        def spy(name, **kwargs):
            caller.append(threading.current_thread().name)
            return original(name, **kwargs)

        client.get_prompt = spy
        _Prompt("where", "x").compile()
        _wait(lambda: caller)
        assert caller and caller[0] != threading.current_thread().name


class TestFailuresAreRemembered:
    def test_one_prompt_backs_off(self, fetcher):
        c = _Client(fail=TimeoutError("read timed out"))
        p = _Prompt("p", "x")
        assert fetcher.fetch_now(p, c) is False
        assert fetcher.fetch_now(p, c) is False
        assert c.calls == ["foodchat/p"], "asked again inside the backoff"

    def test_the_backoff_doubles_and_is_capped(self, fetcher, monkeypatch):
        monkeypatch.setattr(prompts, "PROMPT_RETRY_START_SECONDS", 10)
        monkeypatch.setattr(prompts, "PROMPT_RETRY_MAX_SECONDS", 25)
        c = _Client(fail=Exception("404 not found"))
        p = _Prompt("p", "x")
        backoffs = []
        for _ in range(4):
            fetcher.fetch_now(p, c)
            backoffs.append(fetcher._failed["foodchat/p"][1])
            retry_at, backoff = fetcher._failed["foodchat/p"]
            fetcher._failed["foodchat/p"] = (0.0, backoff)  # let it retry now
        assert backoffs == [10, 20, 25, 25]

    def test_a_run_of_transport_failures_pauses_every_prompt(self, fetcher):
        c = _Client(fail=OSError("Name or service not known"))
        for name in ("a", "b", "c"):
            fetcher.fetch_now(_Prompt(name, "x"), c)
        assert fetcher.fetch_now(_Prompt("d", "x"), c) is False
        assert c.calls == ["foodchat/a", "foodchat/b", "foodchat/c"]
        assert "unreachable" in fetcher.status()

    def test_missing_prompts_do_not_mean_the_host_is_down(self, fetcher):
        missing = _Client(fail=Exception("404 Not Found"))
        for name in ("a", "b", "c", "d"):
            fetcher.fetch_now(_Prompt(name, "x"), missing)
        ok = _Client(text="live")
        assert fetcher.fetch_now(_Prompt("e", "x"), ok) is True

    def test_a_success_clears_the_pause(self, fetcher):
        down = _Client(fail=OSError("down"))
        for name in ("a", "b", "c"):
            fetcher.fetch_now(_Prompt(name, "x"), down)
        fetcher._host_down_until = 0.0  # the pause ran out
        assert fetcher.fetch_now(_Prompt("a2", "x"), _Client(text="live"))
        assert fetcher._host_backoff == 0 and fetcher._streak == 0

    def test_fetches_use_no_retries_and_a_short_timeout(self, fetcher):
        c = _Client()
        fetcher.fetch_now(_Prompt("p", "x"), c)
        kwargs = c.kwargs[0]
        assert kwargs["max_retries"] == 0
        assert kwargs["fetch_timeout_seconds"] <= 5
        assert "fallback" not in kwargs, "a failure must raise so it can be remembered"

    def test_the_real_sdk_accepts_those_arguments(self):
        from langfuse import Langfuse

        params = inspect.signature(Langfuse.get_prompt).parameters
        assert {"max_retries", "fetch_timeout_seconds", "cache_ttl_seconds", "label"} <= set(params)


class TestAStaleCopyIsRefreshedInTheBackground:
    def test_the_old_text_serves_while_the_new_one_loads(self, fetcher, client):
        p = _Prompt("ttl", "in-code", cache_ttl_seconds=0)
        client.text = "v1"
        fetcher.fetch_now(p, client)
        client.text, client.delay = "v2", 0.3
        assert p.compile() == "v1", "served the copy in hand, did not wait"
        assert _wait(lambda: p.compile() == "v2")


class TestTheBootSeedGivesUpOnADownHost:
    def test_it_stops_after_a_few_transport_failures(self):
        c = _Client(fail=OSError("Name or service not known"))
        registry = [_Prompt(f"p{i}", "x") for i in range(10)]
        result = sync_prompts(client=c, registry=registry)
        assert len(c.calls) == 3
        assert result["unchecked"] == 10 and result["created"] == 0

    def test_a_missing_prompt_does_not_count_towards_giving_up(self):
        class _Mixed(_Client):
            def get_prompt(self, name, **kwargs):
                self.calls.append(name)
                raise Exception("404 not found")

            def create_prompt(self, **kwargs):
                pass

        c = _Mixed()
        result = sync_prompts(client=c, registry=[_Prompt(f"p{i}", "x") for i in range(5)])
        assert result["created"] == 5

    def test_warm_up_fetches_every_prompt_once(self, fetcher, monkeypatch):
        c = _Client(text="live")
        monkeypatch.setattr(prompts, "get_langfuse_client", lambda: c)
        registry = [_Prompt(f"w{i}", "x") for i in range(4)]
        assert prompts.warm_prompts(client=c, registry=registry) == 4
        assert all(p.compile() == "live" for p in registry)
