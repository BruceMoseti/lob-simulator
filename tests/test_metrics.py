import numpy as np
import pytest

from lobsim.metrics import (
    distribution_summary,
    max_drawdown,
    probability_profitable,
    sharpe_ratio,
)


def test_sharpe_of_a_constant_equity_path_is_undefined():
    assert np.isnan(sharpe_ratio(np.full(10, 100_000.0), 100_000.0))


def test_sharpe_matches_the_definition():
    equity = 100_000.0 + np.array([0.0, 1.0, 0.5, 2.0, 3.5, 3.0])
    returns = np.diff(equity) / 100_000.0
    expected = returns.mean() / returns.std(ddof=1) * np.sqrt(returns.size)
    assert sharpe_ratio(equity, 100_000.0) == pytest.approx(expected)


def test_sharpe_is_negative_for_a_losing_path():
    equity = 100_000.0 - np.arange(20) * 0.5 + np.array([0.1, -0.1] * 10)
    assert sharpe_ratio(equity, 100_000.0) < 0


def test_max_drawdown_of_a_monotone_path_is_zero():
    fraction, dollars = max_drawdown(np.array([100.0, 101.0, 102.0]))
    assert fraction == 0.0 and dollars == 0.0


def test_max_drawdown_finds_the_worst_peak_to_trough():
    equity = np.array([100.0, 120.0, 90.0, 110.0, 60.0, 80.0])
    fraction, dollars = max_drawdown(equity)
    assert dollars == pytest.approx(60.0)  # 120 -> 60
    assert fraction == pytest.approx(0.5)


def test_probability_profitable_counts_strictly_positive_runs():
    assert probability_profitable(np.array([-1.0, 0.0, 1.0, 2.0])) == 0.5


def test_distribution_summary_reports_tails():
    values = np.arange(101, dtype=float)
    summary = distribution_summary(values)
    assert summary["median"] == 50
    assert summary["p5"] == pytest.approx(5)
    assert summary["p95"] == pytest.approx(95)
    assert summary["iqr"] == pytest.approx(50)


def test_distribution_summary_ignores_non_finite_values():
    summary = distribution_summary(np.array([1.0, np.nan, 3.0]))
    assert summary["mean"] == pytest.approx(2.0)
