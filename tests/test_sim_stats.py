from datetime import date
from math import sqrt

import numpy as np
import pytest

from engine.sim.accounting import build_inputs, simulate
from engine.sim.decisions import InProcessSource
from engine.sim.stats import stats
from tests.synth import bars_frame


def test_measures_and_the_move_over_new_year():
    bars = bars_frame({"A": [10, 11, 9, 10]}, start=date(2020, 12, 30))
    inputs = build_inputs(bars, cash_returns=[0, 0, 0.01, 0.02])
    source = InProcessSource(inputs.market, lambda data, *_: {"A": 1} if len(data.days) == 1 else None)
    result = stats(simulate(inputs, source, starting_cash=100))
    returns = np.array([0.1, -2 / 11, 1 / 9])
    excess = returns - [0, 0.01, 0.02]
    assert result["total_return"] == result["annualised_return"] == 0
    assert result["annualised_volatility"] == pytest.approx(returns.std(ddof=1) * sqrt(252))
    assert result["sharpe"] == pytest.approx(excess.mean() / excess.std(ddof=1) * sqrt(252))
    assert result["max_drawdown"] == pytest.approx(2 / 11)
    assert result["average_invested"] == 0.75
    assert result["turnover"] == 1 and result["orders"] == 1
    first, second = result["by_year"][2020], result["by_year"][2021]
    assert first["orders"] == 1 and first["total_return"] == pytest.approx(0.1)
    assert first["annualised_return"] == pytest.approx(1.1 ** 252 - 1)
    assert first["sharpe"] is None
    assert second["orders"] == 0 and second["total_return"] == pytest.approx(-1 / 11)
    assert second["max_drawdown"] == pytest.approx(2 / 11)


def test_annualised_return_overflow_leaves_other_measures_intact():
    inputs = build_inputs(bars_frame({"A": [1, 20]}))
    source = InProcessSource(inputs.market, lambda *_: {"A": 1})
    result = stats(simulate(inputs, source, starting_cash=100))
    assert result["annualised_return"] is None
    assert result["total_return"] == 19 and result["orders"] == 1
    assert result["max_drawdown"] == 0 and result["average_invested"] == 0.5


def test_overflow_in_a_single_year_preserves_full_period_annualisation():
    inputs = build_inputs(bars_frame({"A": [1, 1, 20]}, start=date(2020, 12, 30)))
    source = InProcessSource(inputs.market, lambda *_: {"A": 1})
    result = stats(simulate(inputs, source, starting_cash=100))
    assert result["by_year"][2021]["annualised_return"] is None
    assert result["by_year"][2021]["total_return"] == 19
    assert result["by_year"][2020]["annualised_return"] == 0
    assert result["annualised_return"] == pytest.approx(20.0 ** 126 - 1)


def test_day_numbers_use_252_bar_years_and_cash_alone_has_no_ratio():
    rates = np.linspace(0.0001, 0.0003, 253)
    inputs = build_inputs(bars_frame({"A": [10] * 253}, calendar=False), cash_returns=rates)
    result = stats(simulate(inputs, InProcessSource(inputs.market, lambda *_: None), starting_cash=100))
    assert result["annualised_return"] == pytest.approx(np.prod(1 + rates[1:]) - 1)
    assert result["sharpe"] is None and result["average_invested"] == 0
    assert list(result["by_year"]) == [1, 2]
    assert result["by_year"][2]["total_return"] == pytest.approx(rates[-1])


def test_turnover_includes_both_sides_and_offsets_within_a_run():
    inputs = build_inputs(bars_frame({"A": [10] * 6}))
    source = InProcessSource(inputs.market, lambda data, *_: {"A": 0.5} if len(data.days) == 4 else {})
    result = stats(simulate(inputs, source, starting_cash=100, start=3))
    assert result["orders"] == 2 and result["turnover"] == 1
    assert result["sharpe"] is None and result["annualised_volatility"] == 0
    single = stats(simulate(inputs, source, starting_cash=100, start=5))
    assert single["annualised_return"] is single["annualised_volatility"] is single["sharpe"] is None
    assert single["max_drawdown"] == 0
