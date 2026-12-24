"""
A retention period for chat data (FC-11).

Nothing deleted conversations: every session kept its messages, plans and a
frozen copy of the member's health profile for ever. `FOODCHAT_RETENTION_DAYS`
now sets a period (off by default); conversations with a saved plan are kept.
"""

from __future__ import annotations

import sys
import uuid
from datetime import datetime, timedelta, timezone

import pytest

sys.path.insert(0, "src")

import db                                                    # noqa: E402
import retention                                             # noqa: E402
import services                                              # noqa: E402
from conftest import make_candidates                          # noqa: E402

NOW = datetime.now(timezone.utc)


def _age(session_id: str, days: int, *, messages=True, plans=True) -> None:
    """Move a session's whole history `days` into the past."""
    when = NOW - timedelta(days=days)
    s = db.SessionLocal()
    try:
        s.query(db.SessionRow).filter_by(session_id=session_id).update({"created_at": when})
        if messages:
            s.query(db.MessageRow).filter_by(session_id=session_id).update({"timestamp": when})
        if plans:
            s.query(db.MealPlanRow).filter_by(session_id=session_id).update({"created_at": when})
        s.commit()
    finally:
        s.close()


def _exists(session_id: str) -> bool:
    s = db.SessionLocal()
    try:
        return s.query(db.SessionRow).filter_by(session_id=session_id).count() == 1
    finally:
        s.close()


def _rows(model, session_id: str) -> int:
    s = db.SessionLocal()
    try:
        return s.query(model).filter_by(session_id=session_id).count()
    finally:
        s.close()


@pytest.fixture
def conversation(sample_profile):
    def make(days_old: int, *, saved=False, recent_message=False):
        svc = services.session_service
        session = svc.create_session(f"m-{uuid.uuid4()}", sample_profile)
        svc.add_message(session.session_id, "user", "my son has a peanut allergy")
        plan = svc.add_meal_plan(session.session_id, make_candidates(), "r", {})
        if saved:
            svc.set_plan_saved(session.session_id, session.member_id, plan.id, True, "keep")
        _age(session.session_id, days_old)
        if recent_message:
            svc.add_message(session.session_id, "user", "still here")
        return session.session_id
    return make


class TestTheSweep:
    def test_off_by_default(self, monkeypatch, conversation):
        monkeypatch.delenv("FOODCHAT_RETENTION_DAYS", raising=False)
        old = conversation(400)
        assert retention.retention_days() == 0
        assert retention.apply_retention() == 0 and _exists(old)
        assert retention.start_sweeper() is False

    def test_an_inactive_conversation_is_deleted_with_everything_in_it(self, conversation):
        old = conversation(120)
        assert retention.apply_retention(90, now=NOW) >= 1
        assert not _exists(old)
        assert _rows(db.MessageRow, old) == 0 and _rows(db.MealPlanRow, old) == 0

    def test_a_recent_conversation_is_kept(self, conversation):
        fresh = conversation(10)
        retention.apply_retention(90, now=NOW)
        assert _exists(fresh)

    def test_recent_activity_in_an_old_conversation_keeps_it(self, conversation):
        revived = conversation(200, recent_message=True)
        retention.apply_retention(90, now=NOW)
        assert _exists(revived)

    def test_a_conversation_with_a_saved_plan_is_kept(self, conversation):
        kept = conversation(400, saved=True)
        retention.apply_retention(90, now=NOW)
        assert _exists(kept), "a saved plan cannot outlive its session row"

    def test_ratings_go_with_the_conversation(self, conversation):
        old = conversation(120)
        s = db.SessionLocal()
        try:
            msg = s.query(db.MessageRow).filter_by(session_id=old).first()
            db.db_upsert_feedback(s, message_id=msg.id, session_id=old,
                                  member_id="m", rating="down", comment=None)
        finally:
            s.close()
        retention.apply_retention(90, now=NOW)
        assert _rows(db.FeedbackRow, old) == 0

    def test_deleted_sessions_leave_the_cache(self, conversation):
        old = conversation(120)
        services.session_service.get_session(old)
        retention.apply_retention(90, now=NOW)
        assert old not in services.session_service._sessions.keys()
        assert services.session_service.get_session(old) is None

    def test_it_works_in_batches(self, conversation, monkeypatch):
        monkeypatch.setattr(retention, "BATCH_SIZE", 1)
        olds = [conversation(150) for _ in range(3)]
        retention.apply_retention(90, now=NOW)
        assert not any(_exists(s) for s in olds)

    def test_the_settings_come_from_the_environment(self, monkeypatch):
        monkeypatch.setenv("FOODCHAT_RETENTION_DAYS", "180")
        monkeypatch.setenv("FOODCHAT_RETENTION_SWEEP_HOURS", "nonsense")
        assert retention.retention_days() == 180
        assert retention.sweep_hours() == 24


class TestTheScript:
    def test_dry_run_deletes_nothing(self, conversation, capsys, monkeypatch):
        import importlib.util
        from pathlib import Path

        old = conversation(300)
        path = Path(__file__).resolve().parents[1] / "scripts" / "apply_retention.py"
        spec = importlib.util.spec_from_file_location("apply_retention", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        monkeypatch.setattr(sys, "argv", ["apply_retention.py", "--days", "90", "--dry-run"])
        assert module.main() == 0
        assert "Would delete" in capsys.readouterr().out
        assert _exists(old)
