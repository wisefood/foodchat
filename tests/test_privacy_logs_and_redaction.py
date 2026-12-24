"""
What members write stays out of INFO logs (FC-9), and with PII_REDACTION on,
their identifiers stay out of model prompts without touching FoodChat's own
prompt text (FC-10).
"""

from __future__ import annotations

import logging
import sys
import uuid

import pytest

sys.path.insert(0, "src")

import pii                                                   # noqa: E402
import services                                              # noqa: E402
from routers import foodchat_router as api                    # noqa: E402
from services.orchestrator_service import ChatTurn, OrchestratorService  # noqa: E402

SECRET_SENTENCE = "my son Tamas has a severe peanut allergy, call me on +36 30 123 4567"


@pytest.fixture(autouse=True)
def _clean_guard():
    OrchestratorService._turns_in_flight.clear()
    yield
    OrchestratorService._turns_in_flight.clear()


def _info_text(caplog) -> str:
    return "\n".join(
        r.getMessage() for r in caplog.records if r.levelno >= logging.INFO
    )


class TestNothingTheMemberWroteIsLoggedAtInfo:
    def test_a_chat_message_is_logged_as_a_length(self, monkeypatch, caplog):
        member = f"m-{uuid.uuid4()}"
        session = services.session_service.create_session(member, {"diet": []})

        class _Orch:
            def process(self, *a, **k):
                return ChatTurn(role="assistant", content="ok", intent="chat")

        monkeypatch.setattr(services, "orchestrator_service", _Orch())
        caplog.set_level(logging.INFO)
        api.unified_chat(session.session_id, api.ChatRequest(
            member_id=member, content=SECRET_SENTENCE))
        text = _info_text(caplog)
        assert "peanut" not in text and "Tamas" not in text
        assert f"({len(SECRET_SENTENCE)} chars)" in text

    def test_tool_arguments_are_logged_by_name(self, caplog):
        import tools

        caplog.set_level(logging.INFO)
        with pytest.raises(tools.ToolError):
            tools.invoke("swap_meal", {
                "session_id": "no-such-session", "meal_type": "lunch",
                "directive": SECRET_SENTENCE,
            })
        text = _info_text(caplog)
        assert "peanut" not in text
        assert "directive" in text

    def test_an_applied_memory_logs_its_kind_not_its_value(self, caplog):
        from services.profile_service import ProfileService

        class _Profile:
            def __init__(self):
                self.properties = {}
                self.allergies = []
                self.dietary_groups = []
                self.nutritional_preferences = {}

        class _Member:
            profile = _Profile()

        class _Client:
            class members:
                @staticmethod
                def get(member_id):
                    return _Member()

            def __getattr__(self, name):
                return lambda *a, **k: None

        class _Pool:
            def client(self):
                import contextlib

                @contextlib.contextmanager
                def cm():
                    yield _Client()
                return cm()

        service = ProfileService.__new__(ProfileService)
        service.client_pool = _Pool()
        caplog.set_level(logging.INFO)
        service.apply_memory("m-1", "allergy_hint", "sesame", session_id="s-1")
        assert "sesame" not in _info_text(caplog)

    def test_the_profile_fetch_logs_counts(self, caplog):
        from services.profile_service import ProfileService

        service = ProfileService.__new__(ProfileService)

        class _Member:
            id = "m-1"
            age_group = ""
            household_id = ""
            profile = None

        class _Client:
            class members:
                @staticmethod
                def get(member_id):
                    return _Member()

        class _Pool:
            def client(self):
                import contextlib

                @contextlib.contextmanager
                def cm():
                    yield _Client()
                return cm()

        service.client_pool = _Pool()
        service._map_profile = lambda _p: {
            "diet": ["vegetarian"], "allergies": ["peanuts"],
            "food_likes": [], "food_dislikes": [],
        }
        caplog.set_level(logging.INFO)
        service.get_member_profile("m-1")
        text = _info_text(caplog)
        assert "peanuts" not in text and "vegetarian" not in text
        assert "allergies=1" in text


class TestRedactionTouchesOnlyWhatTheMemberWrote:
    @pytest.fixture(autouse=True)
    def on(self, monkeypatch):
        monkeypatch.setattr(pii, "ENABLED", True)

    def test_a_members_phone_number_is_redacted_in_a_prompt(self):
        from langchain_core.messages import HumanMessage, SystemMessage

        prompt = [
            SystemMessage(content="You plan meals. Targets: 1200 1500 1800 kcal; 2000 Calories."),
            HumanMessage(content=f'Message:\n"""{SECRET_SENTENCE}"""\n\nJSON:'),
        ]
        with pii.member_text(SECRET_SENTENCE):
            out = pii.redact_messages(prompt)
        assert "+36 30 123 4567" not in out[1].content and "[PHONE]" in out[1].content
        assert "peanut allergy" in out[1].content, "the food content still reaches the model"
        assert out[0].content == prompt[0].content, "FoodChat's own prompt is untouched"
        assert prompt[1].content.endswith('JSON:') and "+36" in prompt[1].content, "not mutated"

    def test_numbers_in_our_own_prompts_are_not_mistaken_for_identifiers(self):
        """What a blanket redaction would have broken."""
        from langchain_core.messages import HumanMessage

        ours = HumanMessage(content="Candidates: 1200 1500 1800 kcal. Target 2000 Calories.")
        with pii.member_text("plan me a lighter week please"):
            assert pii.redact_messages([ours])[0].content == ours.content

    def test_nothing_happens_outside_a_turn_or_when_switched_off(self, monkeypatch):
        from langchain_core.messages import HumanMessage

        msg = HumanMessage(content=SECRET_SENTENCE)
        assert pii.redact_messages([msg])[0].content == SECRET_SENTENCE
        monkeypatch.setattr(pii, "ENABLED", False)
        with pii.member_text(SECRET_SENTENCE):
            assert pii.redact_messages([msg])[0].content == SECRET_SENTENCE

    def test_the_scope_ends_with_the_turn(self):
        with pii.member_text(SECRET_SENTENCE):
            assert pii._MEMBER_TEXTS.get()
        assert pii._MEMBER_TEXTS.get() == ()

    def test_the_model_client_redacts_before_sending(self, monkeypatch):
        """The pool's client is the redacting one, and it redacts in invoke."""
        from langchain_core.messages import HumanMessage
        from langchain_groq import ChatGroq

        from backend.groq import RedactingChatGroq

        seen = {}

        def fake_invoke(self, input, config=None, **kwargs):
            seen["content"] = input[0].content
            return "ok"

        monkeypatch.setattr(ChatGroq, "invoke", fake_invoke)
        client = RedactingChatGroq(model="m", api_key="gsk_x")
        with pii.member_text(SECRET_SENTENCE):
            client.invoke([HumanMessage(content=SECRET_SENTENCE)])
        assert "[PHONE]" in seen["content"]

    def test_it_is_serialised_as_chatgroq(self):
        """Traces and usage reporting key on the model class; nothing changes."""
        from langchain_core.load import dumpd

        from backend.groq import RedactingChatGroq

        data = dumpd(RedactingChatGroq(model="m", api_key="gsk_x"))
        assert data["id"][-1] == "ChatGroq" and data["name"] == "ChatGroq"

    def test_the_pool_hands_out_the_redacting_client(self):
        from backend.groq import GroqConnectionPool, RedactingChatGroq

        assert isinstance(GroqConnectionPool().get_client(api_key="gsk_x"), RedactingChatGroq)

    def test_a_turn_records_the_message_and_the_history(self, monkeypatch):
        session = services.session_service.create_session(f"m-{uuid.uuid4()}", {"diet": []})
        services.session_service.add_message(session.session_id, "user", "earlier: email me at a@b.org")
        with pii.member_text():
            OrchestratorService._note_member_words(session, SECRET_SENTENCE)
            noted = set(pii._MEMBER_TEXTS.get())
        assert SECRET_SENTENCE in noted and "earlier: email me at a@b.org" in noted
