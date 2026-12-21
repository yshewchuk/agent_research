import numpy as np
import pytest

from engine.sim.accounting import RuleBreach, Unfilled, build_inputs, load_costs, simulate
from tests.synth import bars_frame, day_labels, dividends_frame, splits_frame


class Decisions:
    def __init__(self, *targets):
        self.targets = targets
        self.seen = []

    def decide(self, bar, holdings):
        self.seen.append((bar, holdings))
        if bar < len(self.targets):
            return self.targets[bar]


def worked_example(closes, opens, decisions, splits=None, dividends=None):
    inputs = build_inputs(bars_frame(closes, opens=opens), splits, dividends, cash_returns=0.0001,
                          costs={"spread_bps": 10, "slippage_bps": 10})
    source = Decisions(*decisions)
    result = simulate(inputs, source, starting_cash=10_000)
    assert [bar for bar, _ in source.seen] == list(range(5))
    for bar, h in source.seen:
        assert h.shares == result.shares.iloc[bar].to_dict()
        assert h.weights == result.weights.iloc[bar].to_dict()
        assert (h.cash, h.equity) == (result.cash.iloc[bar], result.equity.iloc[bar])
    return result


def exact(values, expected):
    np.testing.assert_allclose(values, expected, atol=1e-9, rtol=0)


def test_buy_hold_and_sell():
    run = worked_example({"A": [100, 102, 104, 101, 100]}, {"A": [100, 101, 102, 103, 100]},
                         [{"A": 0.5}, None, {"A": 0}, None])
    assert run.shares.A.tolist() == [0, 50, 50, 0, 0]
    exact(run.cash, [10000, 4940.9, 4941.39409, 10081.588229409, 10082.5963882319409])
    exact(run.equity, [10000, 10040.9, 10141.39409, 10081.588229409, 10082.5963882319409])
    exact(run.interest, [0, 1, 0.49409, 0.494139409, 1.0081588229409])
    assert [(f.bar, f.fund, f.shares) for f in run.fills] == [(1, "A", 50), (3, "A", -50)]
    exact([f.price for f in run.fills], [101.202, 102.794])
    exact([f.cost for f in run.fills], [10.1, 10.3])
    assert not run.unfilled


def test_ex_dividend_purchase_cut_to_cash():
    run = worked_example({"A": [100, 102, 103, 101, 101]}, {"A": [100, 101, 104, 100, 100]},
                         [{"A": 0.5}, {"A": 1}, None, {"A": 0}],
                         dividends=dividends_frame([("A", day_labels(5, True)[2], 0.50)]))
    assert run.shares.A.tolist() == [0, 50, 97, 97, 0]
    exact(run.cash, [10000, 4940.9, 68.61809, 68.624951809, 9749.2318143041809])
    exact(run.equity, [10000, 10040.9, 10059.61809, 9865.624951809, 9749.2318143041809])
    exact(run.dividends, [0, 0, 25, 0, 0])
    assert run.unfilled == [Unfilled(2, "A", 1, "cash")]


def test_split_of_holding_and_pending_sale_then_fractional_cash_on_reverse_split():
    days = day_labels(5, True)
    run = worked_example({"A": [100, 102, 52, 52, 53], "B": [40, 41, 42, 170, 172]},
                         {"A": [100, 101, 51, 52, 52], "B": [40, 40, 41, 168, 170]},
                         [{"A": 0.5, "B": 0.3}, {"A": 0.25, "B": 0.3}, None, {"A": 0, "B": 0}],
                         splits=splits_frame([("A", days[2], 1, 2), ("B", days[3], 4, 1)]))
    assert run.shares.A.tolist() == [0, 50, 48, 48, 0]
    assert run.shares.B.tolist() == [0, 75, 73, 18, 0]
    exact(run.cash, [10000, 1934.9, 4663.62549, 4706.091852549, 10251.4504617342549])
    exact(run.equity, [10000, 10109.9, 10225.62549, 10262.091852549, 10251.4504617342549])
    assert [(f.fund, f.shares) for f in run.fills] == [
        ("A", 50), ("B", 75), ("A", -52), ("B", -2), ("A", -48), ("B", -18)]


@pytest.mark.parametrize("calendar", [True, False])
def test_missing_day_values_at_last_close_cancels_order_and_delays_events(calendar):
    days = day_labels(5, calendar)
    bars = bars_frame({"A": [10, 11, 10, 6, 6], "B": [5] * 5}, calendar,
                      opens={"A": [10, 10, 10, 6, 6]})
    bars = bars[~((bars.ticker == "A") & (bars.date == days[2]))]
    inputs = build_inputs(bars, splits_frame([("A", days[2], 1, 2)]),
                          dividends_frame([("A", days[2], 1), ("A", days[3], 0.5)]))
    run = simulate(inputs, Decisions({"A": 1}, {}, {}, None), starting_cash=100)
    assert run.shares.A.tolist() == [0, 10, 10, 20, 20]
    exact(run.equity, [100, 110, 110, 150, 150])
    exact(run.dividends, [0, 0, 0, 30, 0])
    assert run.unfilled == [Unfilled(2, "A", -10, "missing_bar")]


def test_reverse_split_rounds_sale_toward_zero_and_pays_dividend_before_sale():
    bars = bars_frame({"A": [10, 10, 40]}, opens={"A": [10, 10, 40]})
    day = bars.date.iloc[2]
    inputs = build_inputs(bars, splits_frame([("A", day, 4, 1)]), dividends_frame([("A", day, 2)]))
    run = simulate(inputs, Decisions({"A": 1}, {"A": 0.5}), starting_cash=100)
    assert run.fills[-1].shares == -1                  # -5 / 4, rounded toward zero
    exact(run.dividends, [0, 0, 4])
    exact(run.cash, [100, 0, 64])                    # half a share, dividend, one share sold
    assert run.shares.A.tolist() == [0, 10, 1]


def test_sells_finance_buys_and_all_buys_get_the_same_cut():
    bars = bars_frame({"A": [10] * 3, "B": [10] * 3, "C": [10] * 3},
                      opens={"A": [10, 10, 20], "B": [10, 10, 20]})
    run = simulate(build_inputs(bars), Decisions({"C": 1}, {"A": 0.7, "B": 0.3}), starting_cash=100)
    assert [(f.fund, f.shares) for f in run.fills] == [("C", 10), ("C", -10), ("A", 3), ("B", 1)]
    exact(run.cash, [100, 0, 20])


def test_cost_overrides_commissions_and_zero_orders():
    costs = {"spread_bps": 10, "spread_bps_by_fund": {"B": 30}, "slippage_bps": 20,
             "commission_per_order": 2, "commission_per_share": 0.1}
    loaded = load_costs(costs, ["A", "B"])
    assert loaded["A"].rate == 0.003 and loaded["B"].rate == 0.005
    inputs = build_inputs(bars_frame({"B": [10] * 4}), costs=costs)
    run = simulate(inputs, Decisions({"B": 0.5}, {"B": 0.6}, {}), starting_cash=100)
    assert [f.shares for f in run.fills] == [5, -5]
    exact(run.cash, [100, 47.25, 47.25, 94.5])
    exact([f.cost for f in run.fills], [2.75, 2.75])


def test_flat_commission_can_require_a_further_cut_after_scaling():
    inputs = build_inputs(bars_frame({"A": [1, 1]}), costs={"commission_per_order": 40})
    run = simulate(inputs, Decisions({"A": 1}), starting_cash=100)
    assert run.fills[0].shares == 60
    exact(run.cash, [100, 0])


@pytest.mark.parametrize("weight,capital,close,price,expected", [
    (0.29, 100, 1, 1, 29),                  # 0.29 * 100 in binary falls just below 29
    (0.289999999, 100, 1, 1, 28),           # a genuinely smaller target still rounds down
    (1, 29, 0.29, 1, 29),                   # cash cuts the order for 100 to exactly 29
    (1, 0.3, 0.1, 0.1, 3),
])
def test_whole_share_boundaries_in_targets_and_cash_cuts(weight, capital, close, price, expected):
    inputs = build_inputs(bars_frame({"A": [close, price]}, opens={"A": [close, price]}))
    run = simulate(inputs, Decisions({"A": weight}), starting_cash=capital)
    assert run.shares.A.iloc[1] == expected
    assert run.cash.iloc[1] >= 0


@pytest.mark.parametrize("target,rule", [
    ({"A": -1e-15}, "long_only"), ({"A": 0.6, "B": 0.400000002}, "no_margin"),
    ({"A": np.nan}, "finite_weight"), ({"A": np.inf}, "finite_weight"), ({"A": "1"}, "finite_weight"),
    ({"A": True}, "finite_weight"), ({"C": 0}, "tradeable"), ({"D": 0}, "unknown_fund"), ([], "decision"),
])
def test_bad_targets_stop_on_the_decision_bar_even_at_the_end(target, rule):
    inputs = build_inputs(bars_frame({s: [1] * 2 for s in "ABC"}), tradeable=["A", "B"])
    with pytest.raises(RuleBreach, match=f"bar 1: {rule}"):
        simulate(inputs, Decisions({"A": 1 + 1e-10}, target), starting_cash=100)


def test_one_bar_fill_delay_worked_by_hand():
    # The decision at close 0 is sized at close 1 (floor(0.5 * 10001 / 102) = 49 shares) and
    # fills at open 2. The sale decided at close 2 is sized at close 3 and fills at open 4.
    inputs = build_inputs(bars_frame({"A": [100, 102, 104, 101, 100]}, opens={"A": [100, 101, 102, 103, 100]}),
                          cash_returns=0.0001, costs={"spread_bps": 10, "slippage_bps": 10})
    source = Decisions({"A": 0.5}, None, {"A": 0}, None)
    run = simulate(inputs, source, starting_cash=10_000, fill_delay=1)
    assert [h.shares["A"] for _, h in source.seen] == [0, 0, 49, 49, 0]
    assert run.shares.A.tolist() == [0, 0, 49, 49, 0]
    exact(run.interest, [0, 1, 1.0001, 0.49940041, 0.499450350041])
    exact(run.cash, [10000, 10001, 4994.0041, 4994.50350041, 9885.202950760041])
    exact(run.equity, [10000, 10001, 10090.0041, 9943.50350041, 9885.202950760041])
    assert [(f.bar, f.fund, f.shares) for f in run.fills] == [(2, "A", 49), (4, "A", -49)]
    exact([f.price for f in run.fills], [102.204, 99.8])
    exact([f.cost for f in run.fills], [9.996, 9.8])
    assert not run.unfilled


def test_fill_delay_converts_repeated_targets_once_and_checks_decisions_when_made():
    inputs = build_inputs(bars_frame({"A": [10] * 6}))
    run = simulate(inputs, Decisions(*[{"A": 1}] * 6), starting_cash=100, fill_delay=2)
    assert [(f.bar, f.shares) for f in run.fills] == [(3, 10)]
    with pytest.raises(RuleBreach, match="bar 0: long_only"):
        simulate(inputs, Decisions({"A": -1}), starting_cash=100, fill_delay=3)
    with pytest.raises(ValueError, match="fill_delay"):
        simulate(inputs, Decisions(), starting_cash=100, fill_delay=-1)


def test_default_options_leave_runs_unchanged():
    inputs = build_inputs(bars_frame({"A": [10, 11, 12, 11, 10], "B": [5, 5, 6, 6, 7]}),
                          costs={"spread_bps": 5, "slippage_bps": 5})
    targets = [{"A": 0.5, "B": 0.3}, {"A": 0.2}, None, {"B": 0.9}]
    plain = simulate(inputs, Decisions(*targets), starting_cash=1_000)
    for options in ({"fill_delay": 0}, {"missed_orders": 0.0, "missed_seed": 3}, {"missed_orders": lambda *a: False}):
        other = simulate(inputs, Decisions(*targets), starting_cash=1_000, **options)
        assert other.fills == plain.fills and other.unfilled == plain.unfilled
        assert other.equity.equals(plain.equity)


def test_missed_order_does_not_fill_and_the_strategy_sees_its_unchanged_holdings():
    inputs = build_inputs(bars_frame({"A": [10] * 4, "B": [10] * 4}))
    source = Decisions({"A": 0.5, "B": 0.5}, None, None)
    run = simulate(inputs, source, starting_cash=100, missed_orders=lambda bar, fund, shares: fund == "A")
    assert [(f.bar, f.fund, f.shares) for f in run.fills] == [(1, "B", 5)]
    assert run.unfilled == [Unfilled(1, "A", 5, "missed")]
    assert source.seen[1][1].shares == {"A": 0, "B": 5}
    assert run.cash.tolist() == [100, 50, 50, 50]


def test_random_misses_are_reproducible_and_follow_the_probability():
    inputs = build_inputs(bars_frame({"A": [10] * 401}))
    targets = [{"A": 1} if bar % 2 == 0 else {} for bar in range(400)]
    runs = [simulate(inputs, Decisions(*targets), starting_cash=100, missed_orders=0.25, missed_seed=seed)
            for seed in (7, 7, 8)]
    assert runs[0].unfilled == runs[1].unfilled != runs[2].unfilled
    missed = [u for u in runs[0].unfilled if u.reason == "missed"]
    assert 60 <= len(missed) <= 140                # 400 orders at most, about 100 expected
    everything = simulate(inputs, Decisions(*targets), starting_cash=100, missed_orders=1.0)
    assert not everything.fills
    with pytest.raises(ValueError, match="probability"):
        simulate(inputs, Decisions(), starting_cash=100, missed_orders=1.5)
    with pytest.raises(ValueError, match="missed_orders"):
        simulate(inputs, Decisions(), starting_cash=100, missed_orders="often")
