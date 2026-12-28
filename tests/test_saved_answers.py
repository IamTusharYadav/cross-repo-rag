"""Answers already paid for must survive a restart, and never outlive the code that wrote them."""

import sqlite3

from src.core import saved_answers
from src.core.saved_answers import SavedAnswers


def test_an_answer_survives_a_restart_and_small_differences_in_typing(tmp_path):
    SavedAnswers(tmp_path / "a.db").put("answer", "Can staff refund an order?", {"n": 1})
    after_restart = SavedAnswers(tmp_path / "a.db")
    assert after_restart.get("answer", "  can staff  refund an order ") == {"n": 1}
    assert after_restart.get("answer", "Can't staff refund an order?") is None
    assert after_restart.get("pick", "Can staff refund an order?") is None


def test_new_code_does_not_serve_answers_written_by_old_code(tmp_path, monkeypatch):
    SavedAnswers(tmp_path / "a.db").put("answer", "q", {"n": 1})
    monkeypatch.setattr(saved_answers, "_version", lambda: "new code")
    assert SavedAnswers(tmp_path / "a.db").get("answer", "q") is None


def test_old_answers_expire_and_the_file_stays_small(tmp_path, monkeypatch):
    monkeypatch.setattr(saved_answers, "MAX_SAVED", 2)
    saved = SavedAnswers(tmp_path / "a.db")
    for i in range(3):
        saved.put("answer", f"q{i}", i)
    assert [saved.get("answer", f"q{i}") for i in range(3)] == [None, 1, 2]
    monkeypatch.setattr(saved_answers, "KEEP_SECONDS", -1)
    assert saved.get("answer", "q2") is None


def test_the_question_itself_is_not_stored(tmp_path):
    SavedAnswers(tmp_path / "a.db").put("answer", "my private question", {"n": 1})
    assert b"private" not in (tmp_path / "a.db").read_bytes()


def test_a_broken_file_never_stops_an_answer(tmp_path, monkeypatch):
    saved = SavedAnswers(tmp_path / "a.db")

    def broken():
        raise sqlite3.OperationalError("disk full")

    monkeypatch.setattr(saved, "_connect", broken)
    saved.put("answer", "q", 1)
    assert saved.get("answer", "q") is None
