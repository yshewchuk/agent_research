"""The walk-forward blocks beside the fixed mix (engine/tools/beside_mix.py), on a made-up market."""
import math

import numpy as np
import pytest

from engine.gates import resolve_settings
from engine.gates.claims import CLAIMS, FALLING, LOWER_RISK, RETURN, STEADY, compare
from engine.gates.edge import daily_returns, fair_benchmark, holding_period
from engine.gates.jobs import Judge
from engine.gates.market import DEFAULT_COSTS, Planted, synthetic_market
from engine.gates.outlook import development_edge
from engine.sim.accounting import build_inputs, simulate
from engine.sim.stats import stats
from engine.sim.walkforward import Block, WalkForward, one_account, walk_forward
from engine.tools import beside_mix as view
from engine.tools.beside_mix import CHAINED, COLUMNS, Measures, beside_mix, one_block

CASH, BARS, TRAIN, TEST, START = 100_000, 1400, 500, 250, 7
SETTINGS = resolve_settings({"steady_growth": {"plain_mix": {"EQ": 0.6, "BD": 0.4}}})
LOCAL = {"starting_cash": CASH, "benchmark_fund": "EQ"}
MARKET = synthetic_market(BARS, seed=3, planted=Planted("SC", 0.4, 0.8))
INPUTS = MARKET.inputs()


class Holds:
    """The same weights all the time, set again every 21 bars from its own first one: a fixed mix."""

    def __init__(self, params):
        self.weights, self.first = {"SC": params["weight"], "BD": 0.3}, None

    def decide(self, bar, holdings):
        self.first = bar if self.first is None else self.first
        return self.weights if (bar - self.first) % 21 == 0 else None


class Follows:
    """In SC while the series that predicts it is high, whatever bar the account starts on."""

    def __init__(self, params, first=0):
        self.weight, self.high = params["weight"], MARKET.predictor[first:] > 0

    def decide(self, bar, holdings):
        return {"SC": self.weight} if self.high[bar] else {}


def run_of(source, inputs=INPUTS, start=START, **options):
    return simulate(inputs, source, starting_cash=CASH, start=start, **options)


def measures_of(full, claim=RETURN):
    dev = development_edge(full, INPUTS, starting_cash=CASH, settings=SETTINGS)
    return Measures(SETTINGS, dev, Judge(claim, SETTINGS, "EQ", CASH))


def viewed(make, claim=RETURN, weight=0.5):
    walk = walk_forward(INPUTS, make, {"weight": weight}, starting_cash=CASH, train_bars=TRAIN, test_bars=TEST, start=START)
    full = run_of(make({"weight": weight}))
    return walk, full, beside_mix(full, walk, INPUTS, LOCAL, claim, measures_of(full, claim))


def rows_of(found) -> list[dict]:
    assert found["columns"] == list(COLUMNS) and all(len(line) == len(COLUMNS) for line in found["rows"])
    return [dict(zip(found["columns"], line)) for line in found["rows"]]


def test_a_strategy_that_is_its_own_mix_shows_no_edge_in_any_block_or_year():
    walk, _full, found = viewed(Holds)
    rows = rows_of(found)
    assert [r["first_day"] for r in rows] == [INPUTS.market.label(b.start) for b in walk.blocks] + [CHAINED]
    assert [r["bars"] for r in rows] == [250, 250, 250, 143, 893] and walk.blocks[0].start == START + TRAIN
    for r in rows:
        assert abs(r["annual_edge"]) < 0.004 and abs(r["sharpe"] - r["mix_sharpe"]) < 0.02, r
        for name in ("yearly_return", "downside_swings", "worst_fall"):
            assert r[name] == pytest.approx(r[f"mix_{name}"], abs=0.005), (name, r)
    assert found["mix_weights"] == {"SC": pytest.approx(0.5, abs=0.01), "BD": pytest.approx(0.3, abs=0.01)}
    assert all(abs(edge) < 0.004 for _year, edge in found["by_year"]["rows"])


def test_a_planted_edge_shows_in_every_block_and_clearly_in_the_chain():
    _walk, _full, found = viewed(Follows)
    *blocks, chained = rows_of(found)
    assert all(r["annual_edge"] > 0.02 and r["sharpe"] > r["mix_sharpe"] for r in blocks)
    figures = found["claim_figures"]
    assert figures["claim"] == "return" and figures["annual_edge"] == chained["annual_edge"] and figures["t"] > 3
    assert all(edge > 0 for _year, edge in found["by_year"]["rows"])
    assert "about 25 independent stretches of 10 bars" in found["one_block"]


def test_a_row_is_what_a_market_of_that_blocks_bars_alone_gives():
    """No bar outside the block enters: the same figures come from a market that has no other bar."""
    walk, _full, found = viewed(Follows)
    weights = view.average_weights(one_account([b.run for b in walk.blocks], CASH))
    days = sorted(set(MARKET.bars["date"]))
    for b, shown in zip(walk.blocks, rows_of(found)):
        inside = set(days[b.start:b.stop])
        bars, splits, dividends = (t[t[c].isin(inside)] for t, c in (
            (MARKET.bars, "date"), (MARKET.splits, "known_date"), (MARKET.dividends, "known_date")))
        alone = build_inputs(bars, splits, dividends, tradeable=MARKET.tradeable, costs=DEFAULT_COSTS,
                             cash_returns=MARKET.cash_returns[b.start:b.stop])
        run = run_of(Follows({"weight": 0.5}, b.start), alone, 0)
        mix = fair_benchmark(alone, weights, starting_cash=CASH)
        s, m = daily_returns(run), daily_returns(mix)

        def yearly(x):
            return np.prod(1 + x) ** (252 / len(x)) - 1

        def swings(x):
            return math.sqrt(252 * np.mean(np.minimum(x, 0) ** 2))
        for name, value in (("yearly_return", yearly(s)), ("mix_yearly_return", yearly(m)), ("downside_swings", swings(s)),
                            ("mix_downside_swings", swings(m)), ("annual_edge", 252 * np.mean(s - m)),
                            ("worst_fall", stats(run)["max_drawdown"]), ("mix_worst_fall", stats(mix)["max_drawdown"])):
            assert shown[name] == pytest.approx(value, abs=6e-5), (name, shown)
        assert shown["sharpe"] == pytest.approx(stats(run)["sharpe"], abs=0.006)
        assert shown["mix_sharpe"] == pytest.approx(stats(mix)["sharpe"], abs=0.006)


@pytest.mark.parametrize("claim", CLAIMS)
def test_one_block_over_the_full_period_gives_the_outlooks_own_figures(claim):
    full = run_of(Follows({"weight": 0.5}))
    walk = WalkForward([Block(START, BARS, START, {}, None, full)], full.equity, stats(full), 1, 0, 0)
    measures = measures_of(full, claim)
    found = beside_mix(full, walk, INPUTS, LOCAL, claim, measures)
    dev = measures.dev
    outlook = measures.judge.figures(compare(full, dev.mix, dev.block, SETTINGS), full, dev.mix, INPUTS, dev.block)
    one, chained = rows_of(found)
    assert {**one, "first_day": CHAINED} == chained

    own, mix, gap = outlook["strategy"], outlook["fixed_mix"], outlook["difference"]
    for name in ("yearly_return", "downside_swings", "worst_fall"):
        assert chained[name] == round(own[name], 4) and chained[f"mix_{name}"] == round(mix[name], 4)
    assert chained["annual_edge"] == round(gap["annual_edge"], 4) == round(dev.edge.annual_mean, 4)
    figures = dict(found["claim_figures"])
    assert figures.pop("claim") == claim
    expected = {RETURN: {"annual_edge": gap["annual_edge"], "t": gap["edge_t"], "block_bars": dev.block},
                LOWER_RISK: {"downside_change": gap["downside_swings"], "downside_t": gap["downside_t"],
                             "return_difference": gap["yearly_return"], "over_holding_less": gap["over_holding_less"],
                             "return_difference_range_90": gap["yearly_return_range_90"],
                             "return_may_be_given_up": gap["return_may_be_given_up"], "return_slack": gap["return_slack"],
                             "worst_fall": own["worst_fall"], "mix_worst_fall": mix["worst_fall"]},
                STEADY: outlook["steady"], FALLING: outlook["declines"]}[claim]
    assert figures == {k: view.short(expected[k], k) for k in figures} and len(figures) >= 3

    years = found["by_year"]
    assert years["columns"][:2] == ["year", "edge"] and [line[0] for line in years["rows"]] == list(stats(full)["by_year"])
    whole = sum(line[1] for line in years["rows"])
    assert whole / len(dev.edge.returns) * 252 == pytest.approx(dev.edge.annual_mean, abs=2e-4)
    if claim == FALLING:                                    # what the declines gave adds up too
        assert sum(line[2] for line in years["rows"]) == pytest.approx(outlook["declines"]["beyond_mix"], abs=1e-3)
    assert (len(years["columns"]) == 3) == (claim in (LOWER_RISK, FALLING))


def test_the_joined_account_is_the_chain_the_walk_forward_test_reports():
    walk, full, _found = viewed(Follows)
    joined = one_account([b.run for b in walk.blocks], CASH)
    assert joined.equity.tolist() == walk.equity.tolist() and joined.start == walk.blocks[0].start
    for name, value in stats(joined).items():
        if name != "by_year":
            assert value == pytest.approx(walk.stats[name], rel=1e-9), name
    assert holding_period(one_account([full], CASH), [1, 126]) == holding_period(full, [1, 126])
    with pytest.raises(ValueError, match="consecutive"):
        one_account([walk.blocks[0].run, walk.blocks[2].run], CASH)


def test_the_noise_of_one_block_is_the_chains_standard_error_at_its_length():
    text = one_block(252, 10, 2510, 0.03, 1.5)
    assert "252 bars hold about 25 independent stretches of 10 bars" in text
    assert f"by up to {1.6449 * 0.02 * math.sqrt(10):.1%} either way" in text
    assert "hold only 1.6 independent stretches" in one_block(100, 63, 2510, 0.03, None)
    assert "either way" not in one_block(100, 63, 2510, 0.03, None)
    # half the swings, with a log range of 0.1 around it: not 50% give or take 10 points
    logs = one_block(2511, 10, 2510, math.log(0.5), math.log(0.5) * 1.6448536 / 0.1, figure="change in downside swings", logs=True)
    assert "change in downside swings lies anywhere from -54.8% to -44.7% nine times in ten" in logs
    # the range describes blocks: of many made-up ones with no edge at all, nine in ten stay within it
    edge = np.random.default_rng(0).normal(0, 0.003, 252 * 400)
    blocks = edge.reshape(400, 252).mean(axis=1) * 252
    reach = float(one_block(252, 10, len(edge), 0.003 / math.sqrt(len(edge)) * 252, 1.0).split("up to ")[1].split("%")[0]) / 100
    assert np.mean(np.abs(blocks) <= reach) == pytest.approx(0.9, abs=0.04)


@pytest.mark.parametrize("claim", CLAIMS)
def test_an_idle_strategy_and_a_last_block_of_one_bar_leave_gaps_and_no_error(claim):
    class Idle:
        def __init__(self, params):
            pass

        def decide(self, bar, holdings):
            return None

    walk = walk_forward(INPUTS, Idle, {}, starting_cash=CASH, train_bars=TRAIN, test_bars=BARS - START - TRAIN - 1, start=START)
    full = run_of(Idle({}))
    found = beside_mix(full, walk, INPUTS, LOCAL, claim, measures_of(full, claim))
    first, last, chained = rows_of(found)
    assert last["bars"] == 1 and last["yearly_return"] is None and last["annual_edge"] is None
    assert first["annual_edge"] == chained["annual_edge"] == 0 and found["mix_weights"] == {}
    assert "small sample" in found["one_block"] and "either way" not in found["one_block"]


def test_a_view_that_cannot_be_worked_out_says_so(monkeypatch):
    walk, full, _found = viewed(Holds)
    assert "outlook is unavailable" in beside_mix(full, walk, INPUTS, LOCAL, RETURN, None)["unavailable"]
    monkeypatch.setattr(view, "fair_benchmark", lambda *a, **k: 1 / 0)
    assert beside_mix(full, walk, INPUTS, LOCAL, RETURN, measures_of(full)) == {
        "unavailable": "the comparison could not be worked out (ZeroDivisionError)"}
