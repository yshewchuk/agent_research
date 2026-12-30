import math

import numpy as np
import pytest

from engine.gates import Subject, cut_inputs, evaluate
from engine.gates.calibration import known_good, rough_guide_check
from engine.gates.edge import (Edge, FixedMixSource, evidence_share, holding_period, length_needed, max_drawdowns,
                               resample_rows, t_statistic, t_statistics)
from engine.sim.accounting import build_inputs, simulate
from engine.sim.benchmarks import fixed_mix
from engine.sim.decisions import InProcessSource
from tests.synth import bars_frame, random_walk


def test_block_of_one_gives_the_ordinary_t_statistic():
    x = np.random.default_rng(1).normal(0.1, 1, 500)
    expected = x.mean() / (x.std(ddof=1) / math.sqrt(len(x)))
    assert t_statistic(x, 1) == pytest.approx(expected, rel=1e-12)


def test_overlapping_block_means_worked_by_hand():
    # n = 4, b = 2, mean 2.5. Window means 1.5, 2.5, 3.5. Variance 4*2/(3*2) * (1 + 0 + 1) = 8/3.
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert t_statistic(x, 2) == pytest.approx(2.5 / math.sqrt(8 / 3 / 4))


def test_a_final_test_says_how_much_it_held_in_funds_that_development_never_held():
    """The mix of the final test has development's average weights, so it holds cash for a fund that is new in the test."""
    inputs, subject = known_good(1512, seed=3)
    cap = len(inputs.market) - 504
    new_in_test = {}

    def wider(params, market):
        plain = subject.make_source(params, market)

        class Source:
            def decide(self, bar, holdings):
                found = plain.decide(bar, holdings)
                return found if bar < cap or found is None else {**found, "BD": 0.1}
        return Source()

    for name, make in (("as before", subject.make_source), ("wider", wider)):
        result = evaluate(Subject(make, subject.declared), cut_inputs(inputs, cap), release_holdout=lambda: inputs, holdout_bars=504,
                          settings={"stress": {"missed_order_seeds": 5, "resampling_samples": 200}, "evidence": {"samples": 500}},
                          constraints={"long_only": True, "allow_shorting": False, "allow_margin": False, "max_orders_per_week": 20},
                          starting_cash=100_000)
        new_in_test[name] = result.gates[-1]["numbers"]
    run = simulate(inputs, wider(subject.declared, inputs.market), starting_cash=100_000, start=cap)
    assert new_in_test["as before"]["held_beyond_the_mix"] == 0 and "note" not in new_in_test["as before"]
    held = float(run.weights["BD"].mean())
    assert held > 0.01 and new_in_test["wider"]["held_beyond_the_mix"] == pytest.approx(held)
    assert "never held in development" in new_in_test["wider"]["note"]


def test_no_variation_or_too_few_bars_gives_no_t():
    assert t_statistic(np.zeros(100), 10) is None
    assert t_statistic(np.full(100, 1e-15) + np.arange(100) * 1e-20, 10) is None
    assert t_statistic(np.ones(19), 10) is None


@pytest.mark.parametrize("persistence,block", [(0.0, 10), (0.5, 20)])
def test_t_statistic_false_positive_rate_matches_the_normal_tail(persistence, block):
    rng = np.random.default_rng(5)
    shocks = rng.standard_normal((4000, 1000))
    x = np.empty_like(shocks)
    x[:, 0] = shocks[:, 0]
    for t in range(1, x.shape[1]):
        x[:, t] = persistence * x[:, t - 1] + shocks[:, t]
    share = np.mean(t_statistics(x, block) >= 1.6448536269514715)
    # Independent draws should give 5%; an AR(1) with a block of 20 slightly more.
    assert 0.04 <= share <= 0.07


def test_holding_period_is_twice_invested_over_traded():
    inputs = build_inputs(bars_frame({"A": [10] * 10}))

    class Hold:
        def decide(self, bar, holdings):
            return {"A": 0.5} if bar == 0 else ({} if bar == 5 else None)

    run = simulate(inputs, Hold(), starting_cash=1000)
    # 50 shares worth 500 held at closes 1 to 5; bought and sold once: 1000 traded over 10 bars.
    assert holding_period(run, (1, 126)) == pytest.approx(2 * (500 * 5 / 10) / (1000 / 10))
    assert holding_period(run, (1, 3)) == 3


def test_fixed_mix_source_matches_fixed_mix_from_bar_zero():
    inputs = build_inputs(bars_frame({"A": random_walk(90, 1), "B": random_walk(90, 2)}),
                          costs={"spread_bps": 5})
    weights = {"A": 0.3, "B": 0.45}
    ours = simulate(inputs, FixedMixSource(weights), starting_cash=10_000)
    theirs = simulate(inputs, InProcessSource(inputs.market, fixed_mix(weights)), starting_cash=10_000)
    assert ours.fills == theirs.fills
    assert ours.equity.equals(theirs.equity)
    late = simulate(inputs, FixedMixSource(weights, start=30), starting_cash=10_000, start=30)
    assert late.fills[0].bar == 31


def test_circular_blocks_cover_every_bar_and_keep_order_inside_blocks():
    rows = resample_rows(np.random.default_rng(0), 50, 95, 10, 200)
    assert rows.shape == (200, 95)
    assert set(np.unique(rows)) == set(range(50))
    steps = np.diff(rows[:, :10], axis=1) % 50
    assert (steps == 1).all()


def test_max_drawdown_by_hand():
    assert max_drawdowns(np.array([0.1, -0.5, 0.2]))[0] == pytest.approx(0.5)


def test_evidence_share_rises_with_the_holdout_and_needs_no_holdout_data():
    rng = np.random.default_rng(2)
    x = rng.standard_normal(2000) * 0.01 + 2.0 * 0.01 / math.sqrt(252)
    edge = Edge(x, 10, 252)
    short = evidence_share(edge, 251, 1.2816, share=0.5, samples=1000, seed=0)
    long = evidence_share(edge, 1259, 1.2816, share=0.5, samples=1000, seed=0)
    assert short < long
    needed = length_needed(edge, 1.2816, share=0.5, threshold=0.7, samples=500, seed=0, start=252, limit=252 * 30)
    assert needed is not None and needed > 252
    assert evidence_share(edge, needed - 1, 1.2816, share=0.5, samples=500, seed=0) >= 0.7
    losing = Edge(-np.abs(x), 10, 252)
    assert length_needed(losing, 1.2816, share=0.5, threshold=0.7, samples=200, seed=0, start=252,
                         limit=2520) is None


def test_evidence_check_agrees_with_the_architecture_rough_guide():
    guide = rough_guide_check(samples=2000, settings={"evidence": {"edge_share": 0.5}})     # the share it is worked out with
    assert 0.65 <= guide[2.5]["share_two_years"] <= 0.75          # "confirmed by two years at 70%"
    assert 11 <= guide[1.0]["years_needed"] <= 14.5                # "about thirteen years"
