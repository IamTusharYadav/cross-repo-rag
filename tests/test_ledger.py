"""Tests for the SQLite ingestion state ledger (IngestionStateManager)."""

import pytest

from src.db.state_manager import IngestionStateManager


@pytest.fixture
def ledger(tmp_path):
    db_file = tmp_path / "ledger.db"
    return IngestionStateManager(f"sqlite:///{db_file.as_posix()}")


@pytest.fixture
def repo_root(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    return root


def _make_file(repo_root, repo, name, content):
    repo_dir = repo_root / repo
    repo_dir.mkdir(exist_ok=True)
    f = repo_dir / name
    f.write_text(content, encoding="utf-8")
    return str(f)


def test_new_file_needs_processing(ledger, repo_root):
    path = _make_file(repo_root, "repoA", "mod.py", "x = 1\n")
    assert ledger.needs_processing(path, str(repo_root), "repoA") is True


def test_unchanged_file_is_skipped(ledger, repo_root):
    path = _make_file(repo_root, "repoA", "mod.py", "x = 1\n")
    ledger.mark_as_processed(path, str(repo_root), "repoA")
    assert ledger.needs_processing(path, str(repo_root), "repoA") is False


def test_modified_file_is_reprocessed(ledger, repo_root):
    path = _make_file(repo_root, "repoA", "mod.py", "x = 1\n")
    ledger.mark_as_processed(path, str(repo_root), "repoA")
    _make_file(repo_root, "repoA", "mod.py", "x = 2\n")
    assert ledger.needs_processing(path, str(repo_root), "repoA") is True


def test_same_relative_path_different_repo_is_independent(ledger, repo_root):
    path_a = _make_file(repo_root, "repoA", "mod.py", "x = 1\n")
    path_b = _make_file(repo_root, "repoB", "mod.py", "x = 1\n")
    ledger.mark_as_processed(path_a, str(repo_root), "repoA")
    assert ledger.needs_processing(path_b, str(repo_root), "repoB") is True


def test_reconciliation_helpers(ledger, repo_root):
    path = _make_file(repo_root, "repoA", "mod.py", "x = 1\n")
    ledger.mark_as_processed(path, str(repo_root), "repoA")

    tracked = ledger.get_all_tracked_files()
    assert len(tracked) == 1
    assert tracked[0]["repo_name"] == "repoA"
    assert tracked[0]["file_path"] == "repoA/mod.py"

    ledger.remove_file_record("repoA", "repoA/mod.py")
    assert ledger.get_all_tracked_files() == []


def test_missing_file_does_not_need_processing(ledger, repo_root):
    missing = str(repo_root / "repoA" / "ghost.py")
    assert ledger.needs_processing(missing, str(repo_root), "repoA") is False
