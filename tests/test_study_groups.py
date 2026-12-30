"""`study` over several funds: a group ranked each day, as test_signal ranks it, and a pool, one formula in
each fund. The figures are the engine's own, luck is stated honestly for funds that move together, and
nothing of a later day reaches a value."""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from engine import measure, outcomes, tools
from engine.groups import daily_correlations, group_baselines, group_outcomes, measure_beyond, measure_group, remainder
from engine.runs import end_run, start_run
from engine.sandbox import later, lockdown, study, ta
from engine.sandbox.market import MarketData
from engine.storage import open_storage
from tests import study_luck as luck
from tests.agentkit import make_instance
from tests.test_study import FIVE, four, gappy, rows_of

needs_sandbox = pytest.mark.skipif(not lockdown.support()["ok"], reason="runner isolation is not available here")

M = gappy(luck.market(np.random.default_rng(5), 500, funds=7, late=(0.4, 0.1)))
D = M.view()
CLOSE = D.frame()
X = ta.roc(CLOSE, 10).round(2)                         # rounded: ties within a day
GROUP = {"kind": outcomes.GROUP_KIND, "symbols": D.symbols[::-1], "horizon": 5}
EACH = {"kind": "forward_return", "symbol": D.symbols, "horizon": 5}
Y = study.outcome(D, EACH)


def measured(values: pd.DataFrame, horizon: int, m: MarketData = M) -> dict:
    spec = outcomes.parse_outcome({**GROUP, "horizon": horizon}, m.symbols)
    return measure_group(values[list(spec.symbols)].to_numpy(), group_outcomes(m, spec), group_baselines(m, spec), m.labels(),
                         m.calendar, spec, samples=1000)


# ---------- the same figures as test_signal ----------

def test_a_days_ranks_are_average_ranks_among_the_funds_in_use():
    rng = np.random.default_rng(1)
    for shape in ((0, 5), (1, 1), (300, 5), (200, 12)):
        x = rng.normal(size=shape).round(1)
        x[rng.random(shape) < 0.1] = np.nan
        use = np.isfinite(x) & (rng.random(shape) < 0.9)
        plain = pd.DataFrame(np.where(use, x, np.nan)).rank(axis=1).to_numpy()
        assert np.array_equal(later.centred_ranks(x, use),
                              np.where(use, plain - (use.sum(axis=1, keepdims=True) + 1) / 2, 0.0))


def test_the_figures_of_a_group_are_those_of_test_signal_to_the_last_bit():
    assert later.MIN_BLOCK == measure.MIN_BLOCK and later.MIN_GROUP == outcomes.MIN_GROUP
    values = {"past": X, "level": CLOSE, "slow": CLOSE.rolling(60).std()}
    t = study.screen(D, values, {**GROUP, "horizon": [1, 5, 20]})
    assert len(t) == 9 and set(t["tried"]) == {9} and t["rank_correlation"].abs().is_monotonic_decreasing
    for name, row in t.iterrows():
        h = int(row["outcome"].removeprefix("group h"))
        theirs = measured(values[name], h)
        assert row["rank_correlation"] == theirs["rank_correlation"] and row["days"] == theirs["usable_bars"]
        # `study` divides the days by the horizon; test_signal counts the windows as they lie, of which gaps leave more
        assert row["independent"] == round(row["days"] / h, 1) <= theirs["independent_observations"]
    t = study.screen(D, values, {**GROUP, "horizon": [1, 5, 20]}, beyond="baseline")
    assert len(t) == 9 and t["partial_rank_correlation"].abs().is_monotonic_decreasing
    known = study.baseline(D, GROUP)["trailing_volatility"].notna()
    for name, row in t.iterrows():
        h = int(row["outcome"].removeprefix("group h"))
        assert row["partial_rank_correlation"] == measured(values[name], h)["baseline"]["partial_rank_correlation"] is not None
        both = known & study.baseline(D, {**GROUP, "horizon": h})["trailing_return"].notna()
        plain = study.screen(D, values[name].where(both), {**GROUP, "horizon": h}).iloc[0]            # on the same days and funds
        assert (row["rank_correlation"], row["days"]) == (plain["rank_correlation"], plain["days"])
    spec = outcomes.parse_outcome(GROUP, D.symbols)
    # `beyond` of test_signal, which always takes the baseline out too, against `beyond` here
    slow = CLOSE.rolling(60).std()
    both = study.screen(D, X, GROUP, beyond={"engine": "baseline", "other": slow}).iloc[0]
    value, other = (v[list(spec.symbols)].to_numpy() for v in (X, slow))
    simple = list(group_baselines(M, spec).values())
    tested = measure_beyond(value, group_outcomes(M, spec), [*simple, other], M.labels(), M.calendar, spec, samples=50)
    assert tested["partial_rank_correlation"] == pytest.approx(both["partial_rank_correlation"], abs=1e-12)
    assert tested["usable_bars"] == both["days"] and tested["partial_rank_correlation_range_90"][0] < both["partial_rank_correlation"]
    whole, alone = (measured(X, 5), measure_beyond(value, group_outcomes(M, spec), simple, M.labels(), M.calendar, spec, samples=1000))
    assert all(alone[k] == whole["baseline"][k] for k in ("usable_bars", "partial_rank_correlation", "partial_rank_correlation_range_90"))
    assert [r["partial_rank_correlation"] for r in alone["periods"] if r["usable_bars"]] == [
        r["partial_rank_correlation"] for r in whole["stability"]["periods"] if r["usable_bars"]]
    assert np.array_equal(later.group_values(M, len(M), spec.symbols, 5), group_outcomes(M, spec), equal_nan=True)


def test_a_group_by_period_is_measured_on_the_days_of_the_period():
    t = study.screen(D, X, GROUP, periods=4)
    a, b = X[sorted(D.symbols)].to_numpy(), Y[sorted(D.symbols)].to_numpy()
    assert len(t) == 4 and t["days"].sum() == measured(X, 5)["usable_bars"]
    for _name, row in t.iterrows():
        first, last = (D.days.get_loc(day) for day in row["period"].split(" to "))
        assert row["rank_correlation"] == daily_correlations(a[first:last + 1], b[first:last + 1]).mean()
    other = CLOSE[sorted(D.symbols)].to_numpy()                       # beyond a table of the caller's own
    for _name, row in study.screen(D, X, GROUP, periods=4, beyond=CLOSE).iterrows():
        first, last = (D.days.get_loc(day) for day in row["period"].split(" to "))
        days = remainder(a[first:last + 1], b[first:last + 1], [other[first:last + 1]])
        assert row["partial_rank_correlation"] == days.mean() and row["days"] == len(days)


def test_the_luck_of_one_ranking_is_the_range_test_signal_gives():
    """One comparison, with nothing there: the 90% range is 1.645 sizes to each side, and luck, which a
    figure passes one time in twenty on either side, 1.96."""
    m = luck.market(np.random.default_rng(2), 2000, funds=8)
    d = m.view()
    for h in (1, 5, 20):
        x = ta.roc(d.frame(), 30)
        low, high = measured_range = measured_on(m, x, h)
        assert measured_range and study.screen(d, x, luck.group(d, h))["luck"].iloc[0] == pytest.approx(
            (high - low) / 2 * 1.96 / 1.645, rel=0.12)


def measured_on(m, values, h):
    spec = outcomes.parse_outcome(luck.group(m.view(), h), m.symbols)
    return measure_group(values.to_numpy(), group_outcomes(m, spec), group_baselines(m, spec), m.labels(), m.calendar, spec,
                         samples=2000)["rank_correlation_range_90"]


def test_a_pool_has_the_figure_of_each_fund_and_their_average_by_bars():
    t = study.screen(D, {"x": X, "same": CLOSE["AAA"].diff()}, EACH, pool=True)
    assert list(t["outcome"]) == ["pool"] * 2 + D.symbols * 2 and set(t["tried"]) == {16}
    for name in ("x", "same"):
        lines = t.loc[name].set_index("outcome")
        for fund in D.symbols:
            x = X[fund] if name == "x" else CLOSE["AAA"].diff()
            alone = study.screen(D, x, {**EACH, "symbol": fund})
            assert lines.loc[fund, "rank_correlation"] == alone["rank_correlation"].iloc[0]
            assert lines.loc[fund, "bars"] == alone["bars"].iloc[0]
            assert lines.loc[fund, "independent"] == round(alone["bars"].iloc[0] / 5, 1)
        funds, pool = lines.loc[D.symbols], lines.loc["pool"]
        assert pool["bars"] == funds["bars"].sum()
        assert pool["rank_correlation"] == pytest.approx(np.average(funds["rank_correlation"], weights=funds["bars"]))
    for beyond in ("baseline", CLOSE["AAA"], {"own": CLOSE, "engine": "baseline"}):
        left = study.screen(D, X, EACH, pool=True, beyond=beyond).set_index("outcome")
        for fund in D.symbols:
            mine = {k: v[fund] if isinstance(v, pd.DataFrame) else v for k, v in beyond.items()} if isinstance(beyond, dict) else beyond
            alone = study.screen(D, X[fund], {**EACH, "symbol": fund}, beyond=mine).iloc[0]
            assert all(left.loc[fund, c] == alone[c] for c in ("rank_correlation", "partial_rank_correlation", "bars"))
        for c in ("rank_correlation", "partial_rank_correlation"):
            assert left.loc["pool", c] == pytest.approx(np.average(left[c].iloc[1:], weights=left["bars"].iloc[1:]))
    only = study.screen(D, X, {**EACH, "horizon": [1, 5]}, pool="only", periods=2)
    assert list(only["outcome"]) == ["pool h1", "pool h5"] * 2 and set(only["tried"]) == {4}
    own = study.screen(D, X, Y, pool=True)                            # the caller's own outcomes, a column per fund
    assert own["rank_correlation"].tolist() == t.loc["x", "rank_correlation"].tolist()


@pytest.fixture(scope="module")
def inst(tmp_path_factory):
    return make_instance(tmp_path_factory.mktemp("study") / "inst")


@pytest.fixture(scope="module")
def finder(inst):
    rid = start_run(inst, open_storage(inst), "finder", "disguised")["id"]
    yield rid
    end_run(inst, rid)


@needs_sandbox
def test_explore_gives_each_fund_of_a_pool_the_figures_of_test_signal(inst, finder):
    """For a group: tests/test_groups.py, whose store has the funds for one."""
    m = tools.list_universe(inst, finder)["result"]
    funds = [s["symbol"] for s in m["symbols"]]
    assert "forward_group_return" in m["interface"]["study"]["groups"] and "pool=True" in m["interface"]["study"]["pools"]
    outcome = {"kind": "forward_return", "symbol": funds, "horizon": 5}
    doc = tools.explore(inst, finder, {"code": "def explore(data):\n"
                                       f"    return study.screen(data, ta.roc(data.frame(), 10), {outcome}, pool=True)\n"})
    assert doc["status"] == "ok" and doc["trials"] == 1, doc
    t = doc["result"]["table"]
    lines = {r[t["columns"].index("outcome")]: dict(zip(t["columns"], r)) for r in t["rows"]}
    for fund in funds:
        code = f"def signal(data):\n    return ta.roc(data.series('{fund}'), 10)\n"
        theirs = tools.test_signal(inst, finder, {"code": code, "outcome": {**outcome, "symbol": fund}})["result"]["measurements"]
        assert lines[fund]["rank_correlation"] == theirs["rank_correlation"] and lines[fund]["bars"] == theirs["usable_bars"]
        assert lines[fund]["independent"] == round(theirs["independent_observations"], 1)


# ---------- against a plain calculation ----------

def days_that_count(x: pd.DataFrame) -> list:
    out = []
    for day in D.days:
        a, b = x.loc[day], Y.loc[day]
        both = a.notna() & b.notna()
        if both.sum() >= 4 and a[both].nunique() > 1 and b[both].nunique() > 1:
            out.append((a[both], b[both]))
    return out


def test_levels_of_a_group_are_parts_of_each_days_ranking():
    days = days_that_count(X)
    t = study.levels(D, X, GROUP, 3)
    assert list(t.index) == ["1 of 3", "2 of 3", "3 of 3", "all"] and set(t["tried"]) == {3}
    cut = study.levels(D, X, GROUP, [0.01])
    for table, levels, place in ((t, 3, lambda a: np.minimum(2, np.floor(3 * (a.rank() - 1) / len(a)))),
                                 (cut, 2, lambda a: (a > 0.01) * 1.0)):
        for k in range(levels):
            means, less = [], []
            for a, b in days:
                chosen = place(a) == k
                if chosen.any() and not chosen.all():
                    means.append(b[chosen].mean())
                    less.append(b[chosen].mean() - b.mean())
            row = table.loc[f"{k + 1} of {levels}"]
            assert (row["days"], row["mean"], row["difference"]) == (len(less), four(np.mean(means)), four(np.mean(less)))
            assert row["above_group"] == round(np.mean(np.array(less) > 0), 4) and row["luck"] > 0
        assert table.loc["all", "days"] == len(days) and table.loc["all", "mean"] == four(np.mean([b.mean() for _a, b in days]))
    both = study.levels(D, {"x": X, "slow": CLOSE.rolling(60).std()}, GROUP, {"x": 2, "slow": [0.4]}, periods=2)
    assert list(both.index[:5]) == ["x 1, slow 1", "x 1, slow 2", "x 2, slow 1", "x 2, slow 2", "all"] and len(both) == 10


def test_levels_of_a_pool_are_parts_of_each_funds_own_values():
    t = study.levels(D, X, EACH, 3, pool=True)
    assert list(t["outcome"]) == [line for line in ["pool", *D.symbols] for _ in range(4)] and set(t["tried"]) == {24}
    inside, less = {k: [] for k in range(3)}, {k: [] for k in range(3)}
    for fund in D.symbols:
        alone = study.levels(D, X[fund], {**EACH, "symbol": fund}, 3)
        lines = t[t["outcome"] == fund]
        for column in ("bars", "mean", "above_zero"):
            assert lines[column].tolist() == alone[column].tolist()
        assert all(1.0 < a / b < 1.8 for a, b in zip(lines["luck"][:3], alone["luck"][:3]))            # more were tried
        both = X[fund].notna() & Y[fund].notna()
        a, b = X[fund][both], Y[fund][both]
        place = np.minimum(2, np.floor(3 * (a.rank() - 1) / len(a)))
        for k in range(3):
            inside[k] += b[place == k].tolist()
            less[k] += (b[place == k] - b.mean()).tolist()
    for k in range(3):
        row = t.iloc[k]
        assert (row["bars"], row["mean"], row["difference"]) == (len(inside[k]), four(np.mean(inside[k])), four(np.mean(less[k])))


def test_states_of_a_group_and_of_a_pool():
    on = CLOSE["AAA"] > ta.sma(CLOSE["AAA"], 30)
    a, b = X[sorted(D.symbols)].to_numpy(), Y[sorted(D.symbols)].to_numpy()
    t = study.states(D, on, GROUP, value=X)
    figures = [daily_correlations(a[at], b[at]) for at in (on.to_numpy(), ~on.to_numpy())]
    assert t["rank_correlation"].tolist() == [figures[0].mean(), figures[1].mean(), figures[0].mean() - figures[1].mean()]
    assert t["days"].tolist()[:2] == [len(f) for f in figures] and t["luck"].notna().all() and set(t["tried"]) == {3}

    each = CLOSE > ta.sma(CLOSE, 30)
    t = study.states(D, each, EACH, value=X, pool=True).set_index("outcome", append=True)
    gaps, weights = [], []
    for fund in D.symbols:
        alone = study.states(D, each[fund], {**EACH, "symbol": fund}, value=X[fund])
        for row in ("inside", "outside", "difference"):
            assert t.loc[(row, fund), "rank_correlation"] == alone.loc[row, "rank_correlation"]
            assert t.loc[(row, fund), "mean"] == alone.loc[row, "mean"]
        bars = alone["bars"].tolist()[:2]
        gaps.append(alone.loc["difference", "rank_correlation"])
        weights.append(bars[0] * bars[1] / sum(bars))
    assert t.loc[("inside", "pool"), "bars"] == sum(t.loc[("inside", f), "bars"] for f in D.symbols)
    assert t.loc[("difference", "pool"), "rank_correlation"] == pytest.approx(np.average(gaps, weights=weights))
    alone = study.states(D, each, EACH, pool="only")
    assert list(alone.index) == ["inside", "outside", "difference"] and "rank_correlation" not in alone


# ---------- how much evidence there is ----------

def test_similar_funds_are_counted_as_little_more_than_one():
    seen = {}
    for alike in (0.0, 0.75, 0.97, 1.0):
        rng = np.random.default_rng(3)
        d = luck.market(rng, 3000, funds=10, alike=alike).view()
        t = study.screen(d, ta.roc(d.frame(), 10), luck.ret(d, 5), pool=True)
        windows = t[t["outcome"] != "pool"]["independent"].mean()
        seen[alike] = t["independent"].iloc[0] / windows, t["luck"].iloc[0] / t["luck"].iloc[1:].mean()
    worth, room = zip(*seen.values())
    assert worth[0] > 7 and 1.5 < worth[1] < 5 and worth[2] < 1.5 and worth[3] == pytest.approx(1.0, abs=0.01)
    assert room[0] < 0.45 and room[1] > 0.45 and room[2] > 0.8 and room[3] == pytest.approx(1.0, abs=0.05)


@pytest.mark.parametrize("name, most", [("group_own", 0.15), ("group_slow:alike", 0.15), ("group_fixed", 0.15), ("group_levels", 0.15),
                                        ("group_states", 0.15), ("pool_own", 0.17), ("pool_own_only:alike", 0.17),
                                        ("pool_levels_only", 0.17), ("pool_ownstates_only", 0.17), ("pool_slow_only:late", 0.15),
                                        ("group_beyond", 0.15), ("pool_beyond_only", 0.17)])
def test_with_nothing_there_the_best_seldom_passes_its_luck(name, most):
    """As in tests/test_study.py, for ten funds that move together: about 5% should pass."""
    assert luck.share_passing(name, 60, 700, 5) <= most


def planted(rng, size: float, n: int = 2500):
    """A market of ten funds that move together, and values of which `size` is the correlation with the
    part of each fund's next move that is its own."""
    r = luck.returns(rng, n, 10)
    own = r - r.mean(axis=1, keepdims=True)
    x = rng.normal(size=r.shape)
    x[:-1] = np.sqrt(1 - size ** 2) * x[:-1] + size * (own / own.std(axis=0))[1:]
    close = 50 * np.exp(np.cumsum(r, axis=0))
    arrays = {f: close.copy() for f in M.arrays}
    arrays["open"] = np.vstack([close[:1], close[:-1]])              # so that the next move is open to open
    return MarketData(np.arange(n), False, luck.FUNDS[:10], arrays, "disguised").view(), x


def test_an_effect_too_weak_for_each_fund_is_found_over_all_of_them():
    rng, found = np.random.default_rng(6), {"group": 0, "pool": 0, "a fund": 0, "a level": 0}
    for _ in range(10):
        d, x = planted(rng, 0.05)
        frame = luck.per_fund(d, x)
        noise = {f"n{i}": luck.per_fund(d, rng.normal(size=x.shape)) for i in range(5)}
        ranked = study.screen(d, {"x": frame, **noise}, luck.group(d, 1))
        found["group"] += ranked.index[0] == "x" and luck.passes(ranked.iloc[:1])
        pool = study.screen(d, frame, luck.ret(d, 1), pool=True)
        found["pool"] += luck.passes(pool.iloc[:1])
        found["a fund"] += (pool["rank_correlation"].abs() > pool["luck"]).iloc[1:].sum() / 10
        levels = study.levels(d, frame, luck.group(d, 1), 5)
        found["a level"] += levels.loc["1 of 5", "difference"] < -levels.loc["1 of 5", "luck"]
    assert found["group"] >= 9 and found["pool"] >= 5 and found["a level"] >= 7 and found["a fund"] <= 3, found


# ---------- nothing of a later day ----------

def test_a_call_reads_no_further_than_the_bars_the_code_was_given():
    """The same tables from a longer market seen up to a bar and from one that ends there."""
    short = MarketData(M.keys[:350], M.calendar, M.symbols, {f: a[:350] for f, a in M.arrays.items()})
    for call in (lambda d, x: study.screen(d, x, {**GROUP, "horizon": [1, 5]}), lambda d, x: study.levels(d, x, GROUP, 3),
                 lambda d, x: study.states(d, d.series("AAA") > 50, GROUP, value=x), lambda d, x: study.screen(d, x, EACH, pool=True),
                 lambda d, x: study.levels(d, x, EACH, 3, pool="only"),
                 lambda d, x: study.states(d, d.frame() > 50, EACH, value=x, pool=True)):
        seen, ends = (call(d, ta.roc(d.frame(), 10)) for d in (M.view(349), short.view()))
        pd.testing.assert_frame_equal(seen, ends)


def test_what_a_value_is_later_changes_nothing_earlier():
    """The first half of the history gives the same figures whatever the values and prices of the second half."""
    arrays = {f: a.copy() for f, a in M.arrays.items()}
    rng = np.random.default_rng(4)
    for f, a in arrays.items():
        a[260:] *= rng.uniform(0.5, 2.0, size=a[260:].shape)
    other = MarketData(M.keys, M.calendar, M.symbols, arrays).view()
    for table in (lambda d, x: study.screen(d, x, GROUP, periods=2), lambda d, x: study.levels(d, x, GROUP, 3, periods=2),
                  lambda d, x: study.states(d, d.series("AAA") > 50, GROUP, value=x, periods=2),
                  lambda d, x: study.screen(d, x, EACH, periods=2, pool=True), lambda d, x: study.levels(d, x, EACH, 3, periods=2, pool="only")):
        a, b = (table(d, ta.roc(d.frame(), 10)) for d in (D, other))
        first = a["period"] == a["period"].iloc[0]
        assert first.sum() == len(a) / 2 and a["period"].iloc[0].split(" to ")[1] < str(D.days[255])
        figures = [c for c in a if c not in ("luck", "note", "independent", "tried")]         # those are of the whole call
        pd.testing.assert_frame_equal(a.loc[first, figures], b.loc[first, figures])


def test_a_value_is_set_against_what_came_after_it():
    d, _x = planted(np.random.default_rng(7), 0.0, 1500)
    moves = d.frame().pct_change()
    for outcome, more in ((luck.group(d, 1), {}), (luck.ret(d, 1), {"pool": "only"})):
        t = study.screen(d, {"today": moves, "tomorrow": moves.shift(-1)}, outcome, **more)
        assert t.loc["tomorrow", "rank_correlation"] > 0.999 and abs(t.loc["today", "rank_correlation"]) < t.loc["today", "luck"]
        assert 0 < t.loc["tomorrow", "luck"] < 0.5


# ---------- limits, and what is said when a call is wrong ----------

def test_nothing_to_compare_gives_empty_figures_and_not_an_error():
    nothing, early = X * np.nan, luck.market(np.random.default_rng(1), 12, funds=6).view()
    for t in (study.screen(D, {"none": nothing, "flat": CLOSE * 0 + 1}, GROUP), study.levels(D, nothing, GROUP, 2),
              study.states(D, CLOSE["AAA"] > 1e9, GROUP, value=X), study.states(D, CLOSE["AAA"] * np.nan, GROUP, value=nothing),
              study.screen(D, {"none": nothing, "flat": CLOSE * 0 + 1}, EACH, pool=True), study.levels(D, nothing, EACH, 2, pool=True),
              study.states(D, CLOSE > 1e9, EACH, value=X, pool=True), study.states(D, CLOSE > 1e9, EACH, value=nothing, pool="only"),
              study.screen(early, early.frame(), luck.group(early, 5)), study.screen(early, early.frame(), luck.ret(early, 5), pool=True),
              study.levels(early, early.frame(), luck.group(early, 5), 2, periods=3)):
        numbers = t.select_dtypes("number").to_numpy(dtype=float)
        assert len(t) and not np.isinf(numbers).any()


def test_a_ranking_that_is_the_same_every_day_still_has_a_size_by_luck():
    size, _pull, _freedom, alike = study._over_days([study._Daily(np.ones(300), 1, 0.03), study._Daily(np.ones(300), 1, 0.0)])
    assert size.tolist() == [0.03, 0.0] and np.diag(alike).tolist() == [1.0, 0.0]


def test_a_fund_may_not_be_called_like_the_line_of_its_pool():
    after = CLOSE.pct_change().rename(columns={D.symbols[0]: "pool"})
    with pytest.raises(ValueError, match="would both be called 'pool'"):
        study.screen(D, X.rename(columns={D.symbols[0]: "pool"}), after, pool=True)


def test_every_table_fits_a_reply_and_keeps_its_strongest_rows():
    many = {f"v{i}": X.shift(i) for i in range(60)}
    for t in (study.screen(D, many, GROUP), study.screen(D, many, EACH, rows=500, pool="only"), study.levels(D, X, GROUP, 5, periods=6),
              study.states(D, X > 0, EACH, value=X, pool=True), study.levels(D, X, EACH, 4, pool=True)):
        assert t.size <= 400
    for t, together in ((study.levels(D, X, GROUP, 5, periods=9), 6), (study.levels(D, X, EACH, 9, pool=True), 10),
                        (study.screen(D, X, EACH, pool=True, periods=9), 9), (study.states(D, X > 0, EACH, value=X, pool=True, periods=3), 3)):
        assert 200 < t.size <= 400 and len(t) % together == 0 and t["tried"].iloc[0] > len(t)


@needs_sandbox
def test_the_reply_says_which_values_of_a_pool_were_taken(inst, finder):
    doc = tools.explore(inst, finder, {"code": "def explore(data):\n    values = {f'v{i}': data.frame().shift(i) for i in range(110)}\n"
                                               "    o = {'kind': 'forward_return', 'symbol': data.symbols, 'horizon': [1, 2, 3, 4, 5]}\n"
                                               "    return study.screen(data, values, o, pool=True, rows=5)\n"})
    fit = 2000 // (5 * (len(tools.list_universe(inst, finder)["result"]["symbols"]) + 1))
    assert doc["status"] == "ok" and fit < 110, doc
    assert doc["result"]["left_out"] == [f"study.screen took the first {fit} of 110 values, each with all its funds, the most one call may take; "
                                         "tried and luck cover those. Ask for the others in another call"]


def test_a_group_or_pool_over_the_limit_takes_the_first_values_with_all_their_funds(monkeypatch):
    funds, many = len(D.symbols), {f"v{i}": X.shift(i) for i in range(12)}
    for limits, call, fits, each in (
            ({"MAX_TRIED": 15}, lambda v: study.screen(D, v, {**GROUP, "horizon": [1, 3]}), 7, 2),                 # comparisons bind
            ({"MAX_COLUMNS": 5 * funds}, lambda v: study.screen(D, v, {**GROUP, "horizon": [1, 3]}), 5, 2),        # ranked once for both
            ({"MAX_COLUMNS": 5 * funds}, lambda v: study.screen(D, v, {**GROUP, "horizon": [1, 3]}, beyond="baseline"), 2, 2),
            ({"MAX_COLUMNS": 9 * funds}, lambda v: study.screen(D, v, EACH, pool="only", periods=2), 4, 2),
            ({"MAX_TRIED": 3 * (funds + 1) + 1}, lambda v: study.screen(D, v, EACH, pool=True, rows=400), 3, funds + 1)):
        with monkeypatch.context() as m:
            m.setattr(study, "_not_made", [])
            m.setattr(study, "MAX_TRIED_INTRADAY", 1)
            for name, value in limits.items():
                m.setattr(study, name, value)
            t = call(many)
            assert study._not_made == [{"call": "screen", "values": fits, "of": 12}] and set(t["tried"]) == {fits * each}
            assert set(t.index) == {f"v{i}" for i in range(fits)}
            alone = call({f"v{i}": many[f"v{i}"] for i in range(fits)})                    # as if only those had been asked for
            pd.testing.assert_frame_equal(t, alone)
            assert len(study._not_made) == 1
    with monkeypatch.context() as m:                                                       # the first value alone is too much
        m.setattr(study, "MAX_COLUMNS", funds)
        with pytest.raises(ValueError, match=f"that is {24 * funds} columns .* at most {funds} are taken in one call. Ask for fewer"):
            study.screen(D, many, EACH, pool="only", periods=2)
    with monkeypatch.context() as m:
        m.setattr(study, "MAX_TRIED", 1)
        m.setattr(study, "MAX_TRIED_INTRADAY", 1)
        with pytest.raises(ValueError, match="that is 24 comparisons; at most 1 are made in one call. Ask for fewer values, outcomes or periods"):
            study.screen(D, many, {**GROUP, "horizon": [1, 3]})


FIVES = FIVE.view()


@pytest.mark.parametrize("call, said", [
    (lambda: study.screen(D, X["AAA"], GROUP), "must be a DataFrame with a column for every fund of symbols"),
    (lambda: study.screen(D, X.drop(columns=["BBB", "CCC"]), GROUP), "missing: BBB, CCC"),
    (lambda: study.screen(D, X, {**GROUP, "symbols": D.symbols[:3]}), "symbols must name 5 to 30 funds; it names 3"),
    (lambda: study.screen(D, X, [GROUP, EACH]), "ask for forward_group_return on its own"),
    (lambda: study.screen(D, X, {**GROUP, "claim": "payoff"}), "claim must be order"),
    (lambda: study.screen(D, X, GROUP, pool=True), "takes its funds together already"),
    (lambda: study.levels(D, X, GROUP, 9), "a group of 7 funds has at most 7 equal parts"),
    (lambda: study.states(D, X > 0, GROUP, value=X), "state must be one condition for each day"),
    (lambda: study.states(D, X["AAA"] > 0, GROUP), "states needs a value"),
    (lambda: study.lags(D, X["AAA"], GROUP, [0, 1]), "forward_group_return goes with study.screen, levels, states and baseline"),
    (lambda: study.screen(D, X, {**EACH, "symbol": "AAA"}, pool=True), "a pool needs the outcomes of two funds or more"),
    (lambda: study.screen(D, X[["AAA"]], EACH, pool=True), "missing: BBB, CCC"),
    (lambda: study.screen(D, X, EACH, pool="each"), 'pool must be True, False or "only"'),
    (lambda: study.states(D, X, EACH, pool=True), "state must be a condition"),
    (lambda: study.screen(FIVES, FIVES.frame(), {"kind": "forward_return", "symbol": FIVES.symbols, "window": "to_close"}, pool=True),
     "pool works on daily bars only"),
    (lambda: study.screen(FIVES, FIVES.frame(), {**GROUP, "symbols": FIVES.symbols}), "measured on daily bars only"),
])
def test_a_mistake_is_answered_with_what_was_wrong_and_a_correct_call(call, said):
    with pytest.raises((TypeError, ValueError)) as e:
        call()
    assert said in str(e.value) and "A correct call: study." in str(e.value) and len(str(e.value)) <= 600


def test_the_interface_says_where_several_funds_are_not_covered():
    from engine.tools.library import study_section
    daily, five = study_section(), study_section("5m")
    assert {"groups", "pools"} <= set(daily) and not {"groups", "pools"} & set(five)
    assert "luck covers all of them" in five["pairs"] and '"window"' in five["pairs"] and "pool" not in five["pairs"]
    assert '"AAA-BBB"' in daily["pairs"] and "pool takes pairs" in daily["pairs"] and "every fund's outcome" in daily["across_funds"]
    assert "daily bars only" in five["several_funds"] and str(study.MAX_COLUMNS) not in json.dumps(five)
