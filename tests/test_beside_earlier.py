"""A new strategy beside a recorded one (engine/tools/beside_earlier.py), on made-up markets: first the figures and the
verdict from accounts simulated in this process, then the tool itself in the sandbox."""
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from engine.gates import resolve_settings
from engine.gates.claims import CLAIMS, FALLING, LOWER_RISK, RETURN, STEADY
from engine.gates.edge import daily_returns
from engine.gates.jobs import Judge
from engine.gates.market import Planted, synthetic_market
from engine.gates.outlook import development_edge
from engine.sim.accounting import simulate
from engine.sim.stats import stats
from engine.tools import beside_earlier as view
from engine.tools.beside_earlier import BETTER, COLUMNS, UNCLEAR, WORSE, decide, judged, side_by_side
from engine.tools.beside_mix import Measures

CASH, BARS, START = 100_000, 2400, 7
SETTINGS = resolve_settings({"steady_growth": {"plain_mix": {"EQ": 0.6, "BD": 0.4}}})
MARKET = synthetic_market(BARS, seed=3, planted=Planted("SC", 0.25, 0.8))
INPUTS = MARKET.inputs()
RNG = np.random.default_rng(5)
BLURRED = [MARKET.predictor + RNG.normal(0, 1.5, BARS) for _ in range(2)]        # two readings of the predictor, equally poor


class Follows:
    """In SC while a series is above zero."""

    def __init__(self, series, weight=0.5):
        self.weight, self.high = weight, series > 0

    def decide(self, bar, holdings):
        return {"SC": self.weight} if self.high[bar] else {}


class Sizes:
    """Always in SC, for a share that falls with its volatility over the last month."""

    def __init__(self, weight):
        close = INPUTS.market.column("SC", "close")
        daily = np.r_[0.0, close[1:] / close[:-1] - 1]
        self.size = [weight * min(1.0, 0.009 / max(daily[max(0, k - 20):k + 1].std(), 1e-9)) for k in range(BARS)]

    def decide(self, bar, holdings):
        return {"SC": self.size[bar]} if bar % 5 == 0 else None


def run_of(source, start=START):
    return simulate(INPUTS, source, starting_cash=CASH, start=start)


def compared(new, earlier, claim=RETURN):
    dev = development_edge(new, INPUTS, starting_cash=CASH, settings=SETTINGS)
    return side_by_side(new, earlier, "str-0001", INPUTS, claim, Measures(SETTINGS, dev, Judge(claim, SETTINGS, "EQ", CASH)), CASH)


GOOD, POOR = run_of(Follows(MARKET.predictor)), run_of(Follows(BLURRED[0]))


def rows_of(found) -> dict:
    assert found["columns"] == ["", *COLUMNS]
    return {row[0]: dict(zip(COLUMNS, row[1:])) for row in found["rows"]}


def test_each_side_has_the_engines_own_figures_and_the_ranges_hold_the_differences():
    found = compared(GOOD, POOR)
    rows = rows_of(found)
    for name, run in (("this strategy", GOOD), ("str-0001", POOR)):
        for key, value in rows[name].items():
            assert value == pytest.approx(stats(run)[key], abs=0.0051 if key == "sharpe" else 6e-5), (name, key)
    for key in COLUMNS[:3]:
        assert rows["range_from"][key] < rows["difference"][key] < rows["range_to"][key], key
    assert rows["range_from"]["max_drawdown"] is None and rows["range_to"]["average_invested"] is None
    assert (found["first_day"], found["bars"]) == (INPUTS.market.label(START), BARS - START)
    a, b = daily_returns(GOOD), daily_returns(POOR)
    assert found["daily_correlation"] == round(float(np.corrcoef(a, b)[0, 1]), 2)
    years = GOOD.equity.index[1:].year
    ahead = sum((a[years == y] - MARKET.cash_returns[1]).sum() / a.std() > (b[years == y] - MARKET.cash_returns[1]).sum() / b.std()
                for y in set(years))
    assert (found["better_years"], found["years"]) == (ahead, len(set(years)))
    # the figures behind the resampling are the ones on the page: with every day drawn once they are the same
    returns = np.stack([a, b])
    above = returns - MARKET.cash_returns[1]
    means = np.concatenate([view._daily(r, x) for r, x in zip(returns, above)]).mean(axis=1)
    whole = view._ranged(means[None], len(a))[:, 0]
    assert whole == pytest.approx(np.array([[stats(run)[k] for k in COLUMNS[:3]] for run in (GOOD, POOR)]), rel=1e-9)


def test_a_clear_edge_is_called_and_the_answer_turns_round_with_the_order():
    better, worse = compared(GOOD, POOR), compared(POOR, GOOD)
    assert (better["verdict"], worse["verdict"]) == (BETTER, WORSE) and "why" not in better
    one, other = better["judged_on"], worse["judged_on"]
    assert one["figure"] == "sharpe" and one["difference"] == -other["difference"] > 0.5 and one["range"][0] > 0
    assert one["range"] == [-x for x in reversed(other["range"])]
    assert one["difference"] == rows_of(better)["difference"]["sharpe"]
    assert one["range"] == [rows_of(better)[k]["sharpe"] for k in ("range_from", "range_to")]


def test_two_equally_poor_readings_of_one_signal_cannot_be_told_apart():
    found = compared(POOR, run_of(Follows(BLURRED[1])))
    assert found["verdict"] == UNCLEAR and "why" not in found and found["judged_on"]["range"][0] < 0 < found["judged_on"]["range"][1]


@pytest.mark.parametrize("claim", [RETURN, LOWER_RISK, STEADY])
@pytest.mark.parametrize("make", [lambda w: Follows(MARKET.predictor, w), Sizes])
def test_holding_more_or_less_of_the_same_thing_is_never_better_or_worse(claim, make):
    large, small = run_of(make(0.9)), run_of(make(0.15))
    for new, earlier in ((large, small), (small, large)):
        found = compared(new, earlier, claim)
        assert found["verdict"] == UNCLEAR, found
        assert abs(found["judged_on"]["difference"]) < view.JUDGED[claim][1]
    rows = rows_of(found)
    assert rows["str-0001"]["annualised_volatility"] > 4 * rows["this strategy"]["annualised_volatility"]
    assert found["daily_correlation"] == pytest.approx(1.0, abs=0.01)


def test_lower_risk_is_judged_by_the_swings_against_each_ones_own_mix():
    sized = compared(run_of(Sizes(0.9)), run_of(Follows(np.ones(BARS), 0.6)), LOWER_RISK)
    figures = sized["judged_on"]
    assert figures["figure"] == "downside_reduction" and figures["this_strategy"] > 0.02 > abs(figures["earlier"])
    # and not by the smaller swings of holding less: the earlier one's are smaller here
    held_less = compared(run_of(Sizes(0.9)), run_of(Follows(np.ones(BARS), 0.1)), LOWER_RISK)
    assert held_less["judged_on"]["difference"] == pytest.approx(figures["difference"], abs=0.005)
    assert rows_of(held_less)["difference"]["annualised_volatility"] > 0


def test_an_account_that_gives_up_too_much_return_is_not_called_better_at_lower_risk():
    rng = np.random.default_rng(1)
    wild = np.arange(3000) // 100 % 2 == 1
    fund = np.where(wild, 0.02, 0.005) * rng.standard_normal(3000)
    fund += 0.0004 - fund.mean()
    mix, cash = 0.5 * fund, np.full(3000, 1e-5)
    calm = np.where(wild, 0.2, 0.8) * fund                          # half of its mix's swings on falling days
    kept, lost = (np.stack([calm + gain, mix]) for gain in (0.0002, -0.0008))
    own = np.stack([mix, mix])
    assert judged(LOWER_RISK, kept, own, cash, 10, SETTINGS)["verdict"] == BETTER
    assert judged(LOWER_RISK, kept[::-1], own, cash, 10, SETTINGS)["verdict"] == WORSE
    found = judged(LOWER_RISK, lost, own, cash, 10, SETTINGS)
    assert found["verdict"] == UNCLEAR and found["judged_on"]["range"][0] > 0.1 and "not called better" in found["why"]
    assert judged(LOWER_RISK, lost[::-1], own, cash, 10, SETTINGS)["why"].startswith("The earlier strategy cuts")


def test_falling_markets_gets_the_claims_own_figures_and_no_verdict():
    found = compared(GOOD, POOR, FALLING)
    judge = Judge(FALLING, SETTINGS, "EQ", CASH)
    own = judge.measure(GOOD, development_edge(GOOD, INPUTS, starting_cash=CASH, settings=SETTINGS).mix, INPUTS, 63).numbers
    assert found["verdict"] is None and "few declines" in found["why"] and "judged_on" not in found
    assert found["in_declines"]["declines"] == [own["declines"]] * 2 and set(found["in_declines"]) == set(view.IN_DECLINES)
    assert found["in_declines"]["above_cash"][0] == round(own["above_cash"], 4)


def test_the_rules_of_a_verdict():
    assert decide(0.4, 0.1, 0.7, 0.05) == (BETTER, None) and decide(-0.4, -0.7, -0.1, 0.05) == (WORSE, None)
    assert decide(0.4, -0.1, 0.9, 0.05) == decide(0.0, 0.0, 0.0, 0.05) == (UNCLEAR, None)
    verdict, why = decide(0.03, 0.02, 0.04, 0.05)
    assert verdict == UNCLEAR and "too small to matter" in why
    assert decide(0.4, 0.1, 0.7, 0.05, (False, True))[0] == UNCLEAR and decide(0.4, 0.1, 0.7, 0.05, (True, False))[0] == BETTER
    assert decide(-0.4, -0.7, -0.1, 0.05, (True, False))[0] == UNCLEAR


def test_too_few_independent_stretches_give_figures_and_no_verdict():
    held = [run_of(Follows(np.ones(BARS), w), BARS - 700) for w in (0.5, 0.6)]           # bought once: the longest holding there is
    found = compared(*held)
    assert found["verdict"] is None and "independent stretches" in found["why"] and found["judged_on"]["range"]


def test_an_account_that_only_holds_cash_can_be_compared():
    class Idle:
        def decide(self, bar, holdings):
            return None

    for claim in CLAIMS:
        found = compared(GOOD, run_of(Idle()), claim)
        assert found["daily_correlation"] is None and rows_of(found)["difference"]["sharpe"] is None
        json.dumps(found, allow_nan=False)
        assert all(math.isfinite(x) for x in (found.get("judged_on") or {"range": []})["range"])
