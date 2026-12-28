"""What a strategy may know of its own trades: `state.position(fund)` and `state.bars_since_sold(fund)`.

The numbers are checked by hand on small accounts, and on random ones against `by_the_fills`, which works them out
afresh at every bar from the finished run's fills. They must be the same in the sandbox and in this process, on daily
and on five-minute bars, and nothing after the bar a strategy is asked on may change them.
"""
from __future__ import annotations

import math
from dataclasses import astuple
from datetime import date, timedelta

import numpy as np
import pytest

from engine.intraday_market import Fund, make_market
from engine.runner import Limits, Runner, RunnerConfig
from engine.sandbox import lockdown
from engine.sandbox.strategy import Holdings, Position
from engine.sessions import sessions_between
from engine.sim.accounting import build_inputs, simulate
from engine.sim.decisions import InProcessSource, trusted_factory
from engine.sim.sandboxed import sandbox_factory
from engine.sim.walkforward import nearby_parameters, walk_forward
from tests.paperkit import START, World, timeless
from tests.synth import bars_frame, day_labels, dividends_frame, splits_frame
from tests.test_sim_intraday import make_simple_5m
from tests.test_sim_sandboxed import random_market

SUPPORT = lockdown.support()
needs_sandbox = pytest.mark.skipif(not SUPPORT["ok"], reason="sandbox unavailable: " + "; ".join(SUPPORT["missing"]))


@pytest.fixture
def runner(tmp_path):
    return Runner(RunnerConfig(jobs_dir=tmp_path / "jobs", limits=Limits(decision_seconds=10, simulation_seconds=60)))


class Told:
    """A strategy that follows a script (bar: targets) and keeps what it was told, by bar."""

    def __init__(self, targets, funds=("A",)):
        self.targets, self.funds, self.positions, self.sold, self.prices = targets, funds, {}, {}, {}

    def __call__(self, data, state, params):
        bar = len(data.days) - 1
        self.positions[bar] = {f: state.position(f) for f in self.funds}
        self.sold[bar] = {f: state.bars_since_sold(f) for f in self.funds}
        self.prices[bar] = {f: data.price(f) for f in self.funds}
        return self.targets.get(bar)


def account(closes, targets, *, opens=None, splits=(), dividends=(), costs=None, funds=("A",), **options):
    days = day_labels(len(closes[funds[0]]), True)
    inputs = build_inputs(bars_frame(closes, opens=opens or closes), splits_frame([(f, days[i], a, b) for f, i, a, b in splits]),
                          dividends_frame([(f, days[i], cash) for f, i, cash in dividends]), costs=costs)
    told = Told(targets, funds)
    run = simulate(inputs, InProcessSource(inputs.market, told), starting_cash=1000, **options)
    return told, run


def test_a_position_from_the_first_purchase_to_the_next():
    price = [10, 10, 12, 8, 16, 16, 20, 20, 25, 25]
    told, run = account({"A": price}, {0: {"A": 0.5}, 3: {"A": 0.8}, 4: {"A": 0.4}, 5: {}, 7: {"A": 1.0}})
    assert [(f.bar, f.shares) for f in run.fills] == [(1, 50), (4, 31), (5, -49), (6, -32), (8, 57)]
    held = {bar: told.positions[bar]["A"] for bar in told.positions}
    assert held[0] is None
    assert astuple(held[1]) == (10, 1, 10, 10, 0)                      # 1 at the close of the bar it was bought on
    assert astuple(held[2]) == pytest.approx((10, 2, 12, 10, 0.2))
    assert astuple(held[3]) == pytest.approx((10, 3, 12, 8, -0.2))
    average = (50 * 10 + 31 * 16) / 81         # a purchase adds to the average, by the shares the cash could buy
    assert astuple(held[4]) == pytest.approx((average, 4, 16, 8, 16 / average - 1))
    assert astuple(held[5]) == pytest.approx((average, 5, 16, 8, 16 / average - 1))    # selling a part moves nothing
    assert held[6] is None and held[7] is None
    assert astuple(held[8]) == (25, 1, 25, 25, 0)                      # a new purchase starts afresh
    assert [told.sold[bar]["A"] for bar in range(10)] == [None] * 6 + [1, 2] + [None] * 2


def test_what_was_never_held_and_what_is_no_fund():
    seen = []

    def decide(data, state, params):
        assert state.position("B") is None and state.bars_since_sold("B") is None
        for ask in (state.position, state.bars_since_sold):
            with pytest.raises(KeyError, match="not a tradeable fund"):
                ask("Z")
        seen.append(state.position("A"))
        return {"A": 1.0}

    inputs = build_inputs(bars_frame({"A": [10, 10, 10], "B": [5, 5, 5]}))
    simulate(inputs, InProcessSource(inputs.market, decide), starting_cash=100)
    assert seen == [None, Position(10.0, 1, 10.0, 10.0, 0.0), Position(10.0, 2, 10.0, 10.0, 0.0)]
    with pytest.raises(AttributeError):                                # nothing to compare by mistake
        seen[0].return_since_entry


@pytest.mark.parametrize("split,after", [((1, 4), 25.0), ((5, 1), 500.0)])
def test_a_split_moves_nothing(split, after):
    """The price as traded falls to a quarter, or rises five times. Nobody gained or lost."""
    told, run = account({"A": [100.0] * 3 + [after] * 4}, {0: {"A": 1.0}, 4: {"A": 0.5}}, splits=[("A", 3, *split)])
    assert run.shares["A"].iloc[3] == 10 * split[1] / split[0]
    for bar in range(1, 7):
        position = told.positions[bar]["A"]
        assert astuple(position) == pytest.approx((100, bar, 100, 100, 0))
        assert told.prices[bar]["A"] == pytest.approx(position.entry_price)
    # shares bought after a split count for what they are: 40 old ones worth 25 each, and as many new at 50
    told, run = account({"A": [100.0] * 3 + [25, 25, 50, 50], "B": [1.0] * 7}, {0: {"A": 0.5, "B": 0.5}, 5: {"A": 1.0}},
                        splits=[("A", 3, 1, 4)], funds=("A", "B"))
    old, bought = run.fills[0].shares * 4, run.fills[-1].shares
    assert (old, bought) == (20, 10)
    assert told.positions[6]["A"].entry_price == pytest.approx((old * 100 + bought * 200) / 30)
    assert told.positions[6]["A"].highest_close == pytest.approx(200)


def test_a_split_that_leaves_less_than_a_share_ends_the_position():
    told, run = account({"A": [100.0] * 3 + [2000.0] * 3}, {0: {"A": 1.0}}, splits=[("A", 3, 20, 1)])
    assert run.shares["A"].tolist() == [0, 10, 10, 0, 0, 0] and run.cash.iloc[-1] == 1000
    assert [told.positions[bar]["A"] is None for bar in range(6)] == [True, False, False, True, True, True]
    assert [told.sold[bar]["A"] for bar in range(6)] == [None, None, None, 1, 2, 3]


def test_a_dividend_is_a_gain_and_not_a_fall():
    """100 at the close, 95 the next day with 5 paid out: the holder has lost nothing."""
    told, _ = account({"A": [100.0, 100, 95, 95, 95]}, {0: {"A": 1.0}}, dividends=[("A", 2, 5.0)])
    assert astuple(told.positions[3]["A"]) == pytest.approx((100, 3, 100, 100, 0))
    # bought at the open of the ex-dividend day: no dividend, and no gain or loss either
    told, _ = account({"A": [100.0, 100, 95, 95, 95]}, {1: {"A": 1.0}}, dividends=[("A", 2, 5.0)])
    assert told.positions[3]["A"].return_since_entry == pytest.approx(0)
    assert told.positions[3]["A"].entry_price == pytest.approx(told.prices[3]["A"])


def test_the_price_paid_has_the_spread_in_it_and_the_fill_is_the_real_one():
    closes, opens = [10.0, 11, 11, 11, 11], [10.0, 10, 12, 11, 11]
    told, run = account({"A": closes}, {0: {"A": 1.0}}, opens={"A": opens}, costs={"spread_bps": 100})
    assert told.positions[1]["A"].entry_price == pytest.approx(10.1) == run.fills[0].price
    assert told.positions[1]["A"].return_since_entry == pytest.approx(11 / 10.1 - 1)
    late, _ = account({"A": closes}, {0: {"A": 1.0}}, opens={"A": opens}, fill_delay=1)
    assert late.positions[1]["A"] is None and astuple(late.positions[2]["A"])[:2] == (12, 1)
    missed, run = account({"A": closes}, {0: {"A": 1.0}, 2: {"A": 1.0}}, opens={"A": opens},
                          missed_orders=lambda bar, fund, shares: bar == 1)
    assert [missed.positions[bar]["A"] is None for bar in range(5)] == [True, True, True, False, False]
    assert astuple(missed.positions[3]["A"])[:2] == (11, 1)
    # a sale that is missed leaves the position as it was
    kept, _ = account({"A": closes}, {0: {"A": 1.0}, 2: {}}, opens={"A": opens},
                      missed_orders=lambda bar, fund, shares: shares < 0)
    assert kept.positions[4]["A"].bars_held == 4 and kept.sold[4]["A"] is None


def test_the_engines_own_rules_do_not_have_adjusted_prices_made():
    bars, splits, dividends, clock = make_simple_5m(date(2024, 7, 2), date(2024, 7, 3), {"A": 100.0})
    inputs = build_inputs(bars, splits, dividends, clock=clock)

    class Hold:
        def decide(self, bar, holdings: Holdings):
            return {"A": 0.5}

    simulate(inputs, Hold(), starting_cash=1000, schedule="every")
    assert "close" not in inputs.market.arrays._made


# ---------- random accounts ----------

# Every use the fields have: a stop, a target, a fall from the highest close, a time exit, and a pause after a sale.
EXITS = '''PARAMS = {"stop": 0.03, "target": 0.04, "trail": 0.03, "longest": 12, "pause": 3, "weight": 0.12}
def decide(data, state, params):
    out = {}
    for i, fund in enumerate(state.shares):
        held, since = state.position(fund), state.bars_since_sold(fund)
        if held is None:
            if (since is None or since >= params["pause"]) and len(data.days) % (i + 2) == 0:
                out[fund] = params["weight"]
        elif not (held.return_since_entry < -params["stop"] or held.return_since_entry > params["target"]
                  or data.price(fund) < held.highest_close * (1 - params["trail"])
                  or held.lowest_close < held.entry_price * (1 - params["stop"])
                  or held.bars_held >= params["longest"]):
            out[fund] = params["weight"] * (1 + held.bars_held % 2)
    return out
'''


def by_the_fills(inputs, run, bar) -> tuple[dict, dict]:
    """The same answers for one bar, worked out from the run's fills alone, in money and shares as traded."""
    m, held, sold = inputs.market, {}, {}
    for fund in inputs.tradeable:
        raw, adjusted, paid_out = (m.column(fund, f) for f in ("raw_close", "close", "dividend"))
        lots, opened = [], None                       # [shares, what they cost, in money of today with dividends off]
        for b in range(run.start, bar + 1):
            ratio = float(inputs.splits.get(b, {}).get(fund, 1))
            whole = math.floor(sum(n for n, _ in lots) * ratio + 1e-9)
            if lots and not whole:
                lots, sold[fund] = [], b
            if lots and np.isfinite(raw[b]):
                before = np.flatnonzero(np.isfinite(raw[:b]))[-1]
                keep = whole / (sum(n for n, _ in lots) * ratio)
                shrink = raw[b] / (raw[b] + paid_out[b])     # a dividend reinvested at the close
                lots = [[n * ratio * keep, cost / ratio * shrink] for n, cost in lots]
                assert adjusted[b] / adjusted[before] == pytest.approx((raw[b] + paid_out[b]) * ratio / raw[before])
            for fill in (f for f in run.fills if f.bar == b and f.fund == fund):
                if fill.shares > 0:
                    opened = opened if lots else b
                    lots.append([fill.shares, fill.price])
                    sold.pop(fund, None)
                else:
                    rest = 1 + fill.shares / sum(n for n, _ in lots)
                    lots = [[n * rest, cost] for n, cost in lots] if rest > 1e-9 else []
                    if not lots:
                        sold[fund] = b
        if lots:
            closes = adjusted[opened:bar + 1][np.isfinite(adjusted[opened:bar + 1])]
            now = raw[:bar + 1][np.isfinite(raw[:bar + 1])][-1]
            average = sum(n * cost for n, cost in lots) / sum(n for n, _ in lots)
            held[fund] = (average * closes[-1] / now, bar - opened + 1, closes.max(), closes.min(), now / average - 1)
    return held, {fund: bar - b + 1 for fund, b in sold.items()}


class Listening:
    """A source that also keeps what each decision was told."""

    def __init__(self, inputs, source):
        self.inputs, self.source, self.told = inputs, source, {}

    def decide(self, bar, holdings):
        self.told[bar] = holdings._trades()
        return self.source.decide(bar, holdings)

    def close(self):
        getattr(self.source, "close", lambda: None)()


def five_minute_market(seed: int):
    funds = {"AAA": Fund(start=50.0, dividends=[(date(2024, 7, 5), 0.35)]),
             "BBB": Fund(start=80.0, splits=[(date(2024, 7, 3), 1, 2)]),
             "CCC": Fund(start=25.0, missing=0.15, dividends=[(date(2024, 7, 3), 0.20)])}
    bars, _, splits, dividends = make_market(funds, date(2024, 6, 28), date(2024, 7, 9), seed=seed)
    return build_inputs(bars, splits, dividends, costs={"spread_bps": 3, "commission_per_order": 0.5})


CASES = [("daily", {"start": 30}), ("daily", {"fill_delay": 2}), ("daily", {"missed_orders": 0.3, "missed_seed": 4}),
         ("5m", {"schedule": "every"}), ("5m", {"schedule": ["open+6", "12:00", "close-4"], "placement_bars": 2}),
         ("5m", {"schedule": ["open+1", "close"], "missed_orders": 0.3, "missed_seed": 4})]


def prepared(interval, seed):
    return random_market(seed)[0] if interval == "daily" else five_minute_market(seed)


@pytest.mark.parametrize("interval,options", CASES)
def test_they_follow_what_was_really_filled(interval, options):
    inputs, trades = prepared(interval, 11), 0
    source = Listening(inputs, InProcessSource(inputs.market, EXITS))
    run = simulate(inputs, source, starting_cash=25_000, **options)
    for bar in list(source.told)[:: max(1, len(source.told) // 60)]:
        held, sold = by_the_fills(inputs, run, bar)
        average, since = source.told[bar]
        assert since == sold and average.keys() == held.keys()
        for fund, (price, bars) in average.items():
            assert (price, bars) == pytest.approx(held[fund][:2])
            trades += 1
    assert trades > 10 and any(f.shares < 0 for f in run.fills)


@needs_sandbox
@pytest.mark.parametrize("interval,options", CASES)
def test_the_sandbox_gives_exactly_the_same(runner, interval, options):
    """The strategy refuses to go on where a field is not what the other process worked out, to the last digit."""
    inputs = prepared(interval, 12)
    said = []

    def note(data, state, params):
        held = {f: state.position(f) for f in state.shares}
        said.append({f: p and astuple(p) for f, p in held.items()} | {f"{f} sold": state.bars_since_sold(f) for f in held})
        return decide(data, state, params)

    decide = InProcessSource(inputs.market, EXITS).function
    declared = trusted_factory(inputs.market, EXITS)[1]
    here = simulate(inputs, InProcessSource(inputs.market, note, params=declared), starting_cash=25_000, **options)
    checked = EXITS + f'''
SAID = {said!r}
own, turn = decide, iter(SAID)
def decide(data, state, params):
    now = {{}}
    for f in state.shares:
        p = state.position(f)
        now[f] = p and (p.entry_price, p.bars_held, p.highest_close, p.lowest_close, p.return_since_entry)
        now[f + " sold"] = state.bars_since_sold(f)
    assert now == next(turn), now
    return own(data, state, params)
'''
    source = sandbox_factory(runner, checked, inputs.market)[0](declared)
    try:
        there = simulate(inputs, source, starting_cash=25_000, **options)
    finally:
        source.close()
    assert here.fills == there.fills and here.equity.equals(there.equity) and len(here.fills) > 10


@pytest.mark.parametrize("interval,options", [CASES[0], CASES[3], CASES[4]])
def test_no_later_bar_is_in_them(interval, options):
    """Cut the data at a bar, or change everything after it: what was told up to that bar stays, to the last digit."""
    inputs = prepared(interval, 13)
    whole = Listening(inputs, InProcessSource(inputs.market, EXITS))
    simulate(inputs, whole, starting_cash=25_000, **options)
    asked = [bar for bar in whole.told if whole.told[bar][0]]
    for stop in (asked[len(asked) // 3] + 1, asked[-2] + 1):
        for field in ("raw_open", "raw_close", "close"):               # what an account and the details are worked out from
            inputs.market.arrays[field][stop:] *= 3.7
        after = Listening(inputs, InProcessSource(inputs.market, EXITS))
        simulate(inputs, after, starting_cash=25_000, **options)
        cut = Listening(inputs, InProcessSource(inputs.market, EXITS))
        simulate(inputs, cut, starting_cash=25_000, stop=stop, **options)
        for bar, told in whole.told.items():
            if bar < stop:
                assert after.told[bar] == cut.told[bar] == told
        assert after.told != whole.told
        whole = after                                                  # the next, later cut starts from this market


@needs_sandbox
def test_walk_forward_and_nearby_values_have_them_too_and_each_run_starts_with_nothing(runner):
    inputs = random_market(14)[0]
    fresh = EXITS.replace("    out = {}\n", "    out = {}\n    global begun\n    if not begun:\n        assert not any("
                          "state.position(f) or state.bars_since_sold(f) for f in state.shares)\n    begun = True\n")
    fresh = fresh.replace("def decide", "begun = False\ndef decide", 1)
    options = dict(starting_cash=10_000, train_bars=60, test_bars=30, gap=3, grid={"longest": [4, 12]})
    sandboxed, trusted = sandbox_factory(runner, fresh, inputs.market), trusted_factory(inputs.market, fresh)
    a, b = walk_forward(inputs, *sandboxed, parallel=2, **options), walk_forward(inputs, *trusted, **options)
    assert [x.run.fills for x in a.blocks] == [x.run.fills for x in b.blocks] and a.stats == b.stats
    near = [nearby_parameters(inputs, *pair, starting_cash=10_000) for pair in (sandboxed, trusted)]
    assert near[0].rows == near[1].rows
    assert len({row["stats"]["sharpe"] for row in near[0].rows}) > 1


def test_a_paper_account_knows_them_after_every_restart(tmp_path, monkeypatch):
    """Updated every evening, each time by a new process, or once at the end: the same decisions on the same trades."""
    sessions = sessions_between(START, START + timedelta(days=80))[:45]
    events = {"dividends": [("AAA", sessions[10], 0.4)], "splits": [("BBB", sessions[20], 1, 2)]}
    for name in ("daily", "once"):
        World(tmp_path / name, monkeypatch).strategy(EXITS)
    for day in sessions:
        assert not any(o.failed for o in World(tmp_path / "daily", monkeypatch).evening(day, **events))
    once = World(tmp_path / "once", monkeypatch)
    once.evening(sessions[-1], **events)
    daily = World(tmp_path / "daily", monkeypatch)
    assert timeless(daily.files()) == timeless(once.files())
    sales = [f for d in daily.record().days for f in d["fills"] if f["shares"] < 0]
    assert len(daily.record().days) == 45 and len(sales) > 5
