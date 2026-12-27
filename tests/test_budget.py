"""Daily spending cap: the only thing between a public site and an AWS bill."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from src.core.budget import DailyBudget


def test_reservation_that_would_pass_the_limit_is_refused(tmp_path):
    budget = DailyBudget(tmp_path / "b.db", limit_usd=0.10)
    assert budget.reserve(0.06)
    assert not budget.reserve(0.06)
    assert budget.spent_today() == pytest.approx(0.06)


def test_first_reservation_of_the_day_is_also_capped(tmp_path):
    assert not DailyBudget(tmp_path / "b.db", limit_usd=0.10).reserve(0.11)


def test_spending_survives_a_restart(tmp_path):
    DailyBudget(tmp_path / "b.db", limit_usd=0.10).reserve(0.08)
    assert not DailyBudget(tmp_path / "b.db", limit_usd=0.10).reserve(0.08)


def test_settling_replaces_the_estimate_with_the_real_cost(tmp_path):
    budget = DailyBudget(tmp_path / "b.db", limit_usd=0.10)
    budget.reserve(0.08)
    budget.settle(reserved=0.08, actual=0.01)
    assert budget.spent_today() == pytest.approx(0.01)


def test_a_new_day_starts_at_zero(tmp_path, monkeypatch):
    budget = DailyBudget(tmp_path / "b.db", limit_usd=0.10)
    monkeypatch.setattr("src.core.budget._today", lambda: "2026-01-01")
    budget.reserve(0.10)
    monkeypatch.setattr("src.core.budget._today", lambda: "2026-01-02")
    assert budget.reserve(0.10)


def test_parallel_requests_cannot_overspend(tmp_path):
    budget = DailyBudget(tmp_path / "b.db", limit_usd=0.055)
    with ThreadPoolExecutor(8) as pool:
        granted = sum(pool.map(lambda _: budget.reserve(0.01), range(20)))
    assert granted == 5
