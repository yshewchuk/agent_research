"""`study`: the same figures as the engine's own, tables checked against plain calculations, luck that is
stated honestly, and nothing of it where code may not see what comes later."""
from __future__ import annotations

import inspect
import json
import math

import numpy as np
import pandas as pd
import pytest

from engine import measure, outcomes, tools
from engine.agents.toolserver import tool_definitions
from engine.runner import JobData, Limits, Runner, RunnerConfig
from engine.runs import end_run, start_run
from engine.sandbox import later, lockdown, study, ta
from engine.sandbox.tables import readable
from engine.staticcheck import check_code
from engine.storage import open_storage
from tests import study_luck as luck
from tests.agentkit import make_instance
from tests.synth import two_fund_market

needs_sandbox = pytest.mark.skipif(not lockdown.support()["ok"], reason="runner isolation is not available here")


def gappy(m, seed=3):
    """Bars missing in one fund, and one bar on which nothing traded at all."""
    rng = np.random.default_rng(seed)
    for a in m.arrays.values():
        a[rng.random(len(m)) < 0.05, 1] = np.nan
    m.arrays["volume"][40:44, 0] = 0.0
    return m


DAILY = gappy(luck.market(np.random.default_rng(1), 300, funds=3, late=(0.4,)))
FIVE = gappy(luck.market(np.random.default_rng(2), funds=3, sessions=62))
MARKETS = {"1d": DAILY, "5m": FIVE}


# ---------- the same figures as test_signal ----------

def menu(interval):
    """Every outcome the engine's own menu offers, for the first fund (against the second)."""
    for kind in outcomes.outcome_menu(20, interval)["kinds"]:
        name = kind["kind"]
        if name == outcomes.GROUP_KIND:
            continue                                   # measured day by day across funds: tests/test_study_groups.py
        pair = {"symbol_b": "BBB"} if name == "forward_relative_return" else {}
        for window in kind.get("windows", [None]):
            for h in ((1, 2, 5, 20) if interval == "1d" else (2, 3, 77, 78)) if window in (None, "bars") else (None,):
                yield {"kind": name, "symbol": "AAA", **pair, **({"window": window} if window else {}),
                       **({"horizon": h} if h else {})}


@pytest.mark.parametrize("interval", ["1d", "5m"])
def test_every_outcome_of_the_menu_is_the_engines_own_to_the_last_bit(interval):
    m, seen = MARKETS[interval], set()
    for doc in menu(interval):
        for fund in m.symbols:
            doc = {**doc, "symbol": fund, **({"symbol_b": "BBB" if fund != "BBB" else "AAA"} if "symbol_b" in doc else {})}
            theirs = outcomes.outcome_values(m, outcomes.parse_outcome(doc, m.symbols, 78, interval))
            ours = study.outcome(m.view(), doc)
            assert ours.index.equals(m.view().days)
            theirs = np.where(np.isfinite(theirs), theirs, np.nan)          # neither uses an infinite one
            assert np.array_equal(ours.to_numpy(), theirs, equal_nan=True), doc
            seen.add(doc["kind"])
    assert seen == set(outcomes.OUTCOME_KINDS) == set(later.KINDS), "engine/sandbox/later.py must follow the engine's menu"


def test_a_quicker_entry_is_the_engines_own_too():
    m, seen = MARKETS["5m"], []
    for doc in ({"window": "bars", "horizon": 1}, {"window": "bars", "horizon": 6}, {"window": "to_close"}, {"window": "overnight"}):
        doc = {"kind": "forward_relative_return", "symbol": "AAA", "symbol_b": "BBB", "entry": "next_open", **doc}
        theirs = outcomes.outcome_values(m, outcomes.parse_outcome(doc, m.symbols, 78, "5m"))
        assert np.array_equal(study.outcome(m.view(), doc).to_numpy(), theirs, equal_nan=True) and np.isfinite(theirs).any()
        seen.append(theirs)
    both = study.outcome(m.view(), {"kind": "forward_return", "symbol": "AAA", "window": "to_close", "entry": ["by_hand", "next_open"]})
    assert both.shape[1] == 2 and [c.split()[-1] for c in both.columns] == ["by_hand", "next_open"]
    for doc, problem in (({"kind": "forward_return", "horizon": 1}, "horizon must be 2"),
                         ({"kind": "forward_return", "horizon": 1, "entry": ["by_hand", "next_open"]}, "horizon must be 2"),
                         ({"kind": "forward_volatility", "horizon": 3, "entry": "next_open"}, "for returns only"),
                         ({"kind": "forward_return", "horizon": 3, "entry": "soon"}, "entry must be one of")):
        with pytest.raises(ValueError, match=problem):
            study.outcome(m.view(), {"symbol": "AAA", "window": "bars", **doc})
    with pytest.raises(ValueError, match="five-minute returns"):
        study.outcome(DAILY.view(), {"kind": "forward_return", "symbol": "AAA", "horizon": 1, "entry": "next_open"})


def test_an_outcome_object_with_a_claim_is_taken_as_test_signal_takes_it():
    doc = {"kind": "forward_return", "symbol": "AAA", "horizon": 5}
    for claim in outcomes.CLAIMS:
        assert outcomes.parse_outcome({**doc, "claim": claim}, DAILY.symbols, 20).horizon == 5
        assert study.outcome(DAILY.view(), {**doc, "claim": claim}).equals(study.outcome(DAILY.view(), doc))


def test_an_outcome_never_reaches_past_the_bars_the_code_was_given():
    whole = study.outcome(DAILY.view(), {"kind": "forward_return", "symbol": "AAA", "horizon": 5})
    cut = study.outcome(DAILY.view(200), {"kind": "forward_return", "symbol": "AAA", "horizon": 5})
    assert cut.iloc[-6:].isna().all() and cut.iloc[:-6].equals(whole.iloc[:195])


def test_rank_correlation_is_the_engines_own():
    rng = np.random.default_rng(4)
    for n in (0, 1, 2, 3, 10, 500):
        for x, y in ((rng.normal(size=n), rng.normal(size=n)), (np.round(rng.normal(size=n)), rng.integers(0, 3, n) * 1.0),
                     (np.ones(n), rng.normal(size=n))):
            theirs, ours = measure.spearman(x, y), later.spearman(x, y)
            assert ours == theirs or (theirs is None and math.isnan(ours))


VALUE = "ta.zscore(data.series('AAA') / data.series('BBB'), 20)"


@pytest.fixture(scope="module")
def inst(tmp_path_factory):
    return make_instance(tmp_path_factory.mktemp("study") / "inst")


@pytest.fixture(scope="module")
def finder(inst):
    rid = start_run(inst, open_storage(inst), "finder", "disguised")["id"]
    yield rid
    end_run(inst, rid)


def rows_of(doc) -> dict:
    assert doc["status"] == "ok", doc
    t = doc["result"]["table"]
    return {i: dict(zip(t["columns"], r)) for i, r in zip(t["index"], t["rows"])}


@pytest.mark.parametrize("interval, horizon", [("1d", {"horizon": 5}), ("5m", {"window": "to_close"})])
def test_what_the_tools_text_says_of_several_formulas_at_once_is_so(interval, horizon):
    """In the text on `beyond` of test_signal, on either track."""
    for store in ("curated", "intraday"):
        said, = (t.input_schema["properties"]["beyond"]["description"] for t in tool_definitions("finder", store) if t.name == "test_signal")
        assert said.endswith(f"To take out several formulas at once, use `beyond` of study.screen, study.lags or study.nearby in explore: it takes up to "
                             f"{study.MAX_BEYOND} columns for an outcome, your own and \"baseline\" if you name it.")
    d = MARKETS[interval].view()
    x, after = d.series("AAA").pct_change(), {"kind": "forward_return", "symbol": "AAA", **horizon}
    calls = (lambda b: study.screen(d, x, after, beyond=b), lambda b: study.lags(d, x, after, [0, 1], beyond=b),
             lambda b: study.nearby(d, lambda n: ta.sma(x, n), [3, 4], after, beyond=b))
    formulas = {f"f{k}": d.series("BBB").pct_change(k + 2) for k in range(study.MAX_BEYOND)}
    for most in (formulas, {**dict(list(formulas.items())[1:]), "engine": "baseline"}):
        assert all(np.isfinite(call(most)["partial_rank_correlation"]).all() for call in calls)
    for call in calls:
        with pytest.raises(ValueError, match="columns for an outcome"):
            call({**formulas, "engine": "baseline"})


@needs_sandbox
def test_explore_and_test_signal_give_the_same_figures(inst, finder):
    outcome = {"kind": "forward_relative_return", "symbol": "AAA", "symbol_b": "BBB", "horizon": 5}
    tested = tools.test_signal(inst, finder, {"code": f"def signal(data):\n    return {VALUE}\n", "outcome": outcome})
    m = tested["result"]["measurements"]
    doc = tools.explore(inst, finder, {"code": f"def explore(data):\n    return study.screen(data, {{'x': {VALUE}}}, {outcome})\n"})
    row = rows_of(doc)["x"]
    assert row["rank_correlation"] == m["rank_correlation"] and row["bars"] == m["usable_bars"]
    assert doc["trials"] == 1 and row["tried"] == 1 and row["luck"] > 0
    doc = tools.explore(inst, finder, {"code": f"def explore(data):\n    return study.screen(data, {{'x': {VALUE}}}, {outcome}, beyond='baseline')\n"})
    row, base = rows_of(doc)["x"], m["baseline"]
    assert row["partial_rank_correlation"] == base["partial_rank_correlation"] is not None and row["bars"] == base["usable_bars"]
    assert row["rank_correlation"] is not None and doc["trials"] == 1 and row["luck"] > 0
    table = rows_of(tools.explore(inst, finder, {"code": f"def explore(data):\n    return study.levels(data, {VALUE}, {outcome}, 5)\n"}))
    assert [table[f"{k} of 5"]["bars"] for k in range(1, 6)] == m["quintiles"]["counts"]
    assert [table[f"{k} of 5"]["mean"] for k in range(1, 6)] == [float(f"{v:.4g}") for v in m["quintiles"]["mean_outcome"]]


@needs_sandbox
def test_the_figures_agree_on_five_minute_bars_too(tmp_path):
    """The engine's five-minute measurement and `study`, on the same bars (the tools add nothing to either)."""
    d = FIVE.view()
    x = d.series("AAA").pct_change(6)
    for doc in ({"kind": "forward_return", "symbol": "AAA", "window": "to_close"},
                {"kind": "forward_volatility", "symbol": "BBB", "window": "bars", "horizon": 12},
                {"kind": "forward_return", "symbol": "CCC", "window": "overnight"}):
        spec = outcomes.parse_outcome(doc, FIVE.symbols, 78, "5m")
        after, base = outcomes.intraday_values(FIVE, spec)[0], outcomes.baseline_values(FIVE, spec)
        sessions, ends = outcomes.session_spans(FIVE, spec)
        m = measure.measure_signal(x.to_numpy(), after, base, [FIVE.session_label(i) for i in range(len(FIVE))], True,
                                   spec.horizon or 1, samples=20, sessions=sessions, end_sessions=ends)
        row = study.screen(d, {"x": x}, doc).iloc[0]
        assert row["rank_correlation"] == m["rank_correlation"] and row["bars"] == m["usable_bars"]
        assert m["rank_correlation"] is not None and row["sessions"] == m["usable_sessions"]
        row = study.screen(d, {"x": x}, doc, beyond="baseline").iloc[0]
        assert row["partial_rank_correlation"] == m["baseline"]["partial_rank_correlation"] is not None
        assert row["bars"] == m["baseline"]["usable_bars"] and row["sessions"] == m["baseline"]["usable_sessions"]


# ---------- each table against a plain calculation ----------

D = DAILY.view()
A = D.series("AAA")
X = ta.zscore(A, 10)
RET = {"kind": "forward_return", "symbol": "AAA", "horizon": 3}
AFTER = study.outcome(D, RET)


def four(v):
    return float(f"{v:.4g}")


def test_screen_covers_every_pair_and_sorts_by_strength():
    values = {"x": X, "closes": D.frame()}
    t = study.screen(D, values, {**RET, "symbol": D.symbols, "horizon": [1, 3]})
    assert len(t) == 4 * 6 and set(t["tried"]) == {24} and t["rank_correlation"].abs().is_monotonic_decreasing
    assert set(t.index) == {"x", "closes AAA", "closes BBB", "closes CCC"} and set(t["outcome"]) == {
        f"{s} h{h}" for s in D.symbols for h in (1, 3)}
    own = study.screen(D, D.frame(), {**RET, "symbol": D.symbols}, same_fund=True)
    assert len(own) == 3 and all(i == o for i, o in zip(own.index, own["outcome"]))
    assert len(study.screen(D, values, {**RET, "symbol": D.symbols}, rows=5)) == 5
    split = study.screen(D, {"x": X}, RET, periods=2)
    both = X.notna() & AFTER.notna()
    first = both & (pd.Series(range(len(X)), X.index) < len(X) / 2)
    assert split["bars"].sum() == both.sum() and list(split["tried"]) == [2, 2]
    assert split["rank_correlation"].iloc[0] == later.spearman(X[first].to_numpy(), AFTER[first].to_numpy())


PAIRS = {"kind": "forward_relative_return", "pairs": [("AAA", "BBB"), ("CCC", "AAA"), ("BBB", "CCC")], "horizon": 5}


def of_pairs(data, make):
    return pd.DataFrame({f"{a}-{b}": make(data.series(a) / data.series(b)) for a, b in PAIRS["pairs"]})


@pytest.mark.parametrize("beyond", [None, "baseline"])
def test_one_call_over_many_pairs_gives_the_figures_of_each_and_one_luck_for_all(beyond):
    values = {"near": of_pairs(D, lambda r: r.pct_change(3)), "far": of_pairs(D, lambda r: ta.zscore(r, 20))}
    t = study.screen(D, values, {**PAIRS, "horizon": [1, 5]}, same_fund=True, beyond=beyond)
    figure = "partial_rank_correlation" if beyond else "rank_correlation"
    assert len(t) == 2 * 3 * 2 and set(t["tried"]) == {12} and t[figure].abs().is_monotonic_decreasing
    for name, row in t.iterrows():
        (value, pair), (of, h) = name.split(), row["outcome"].split()
        a, b = pair.split("-")
        alone = study.screen(D, values[value][pair], {"kind": "forward_relative_return", "symbol": a, "symbol_b": b, "horizon": int(h[1:])},
                             beyond=beyond).iloc[0]
        assert pair == of and row["bars"] == alone["bars"] and row["rank_correlation"] == alone["rank_correlation"]
        assert row[figure] == alone[figure] and row["luck"] > alone["luck"]            # the strongest of 12 reaches further by chance
    # Series named after the pairs do as well as a frame, and without same_fund every value meets every pair
    columns = {c: values["near"][c] for c in values["near"]}
    assert study.screen(D, columns, PAIRS, same_fund=True).equals(study.screen(D, values["near"], PAIRS, same_fund=True))
    assert set(study.screen(D, columns, PAIRS)["tried"]) == {9} and list(study.outcome(D, PAIRS)) == list(columns)


def test_pairs_go_with_a_pool_levels_states_and_columns_to_look_beyond():
    x, slow = of_pairs(D, lambda r: r.pct_change(3)), of_pairs(D, lambda r: ta.zscore(r, 20))
    single = {"kind": "forward_relative_return", "symbol": "CCC", "symbol_b": "AAA", "horizon": 5}
    pooled, each = study.screen(D, x, PAIRS, pool=True), study.screen(D, x, PAIRS, same_fund=True).set_index("outcome")
    assert list(pooled["outcome"]) == ["pool", *(f"{a}-{b}" for a, b in PAIRS["pairs"])]
    funds = pooled.set_index("outcome").drop("pool")
    assert (funds["rank_correlation"] == each["rank_correlation"].reindex(funds.index)).all()
    assert pooled["rank_correlation"].iloc[0] == pytest.approx(np.average(funds["rank_correlation"], weights=funds["bars"]))
    levels, states = study.levels(D, x, PAIRS, 3, pool=True), study.states(D, x > 0, PAIRS, pool=True)
    assert levels[levels["outcome"] == "CCC-AAA"]["mean"].tolist() == study.levels(D, x["CCC-AAA"], single, 3)["mean"].tolist()
    alone = study.states(D, x["CCC-AAA"] > 0, single)
    assert states[states["outcome"] == "CCC-AAA"]["mean"].tolist() == pytest.approx(alone["mean"].drop("luck").tolist())
    # an empty `pairs` beside symbol and symbol_b is none at all: the outcome goes with its first fund's column
    empty, funds = {**single, "pairs": None}, D.frame().diff(3)
    assert study.screen(D, funds, empty, same_fund=True).equals(study.screen(D, funds, single, same_fund=True))
    # with same_fund a pair's column of `beyond` goes with that pair
    t = study.screen(D, x, PAIRS, same_fund=True, beyond=slow)
    assert t.loc["CCC-AAA", "partial_rank_correlation"] == study.screen(D, x["CCC-AAA"], single, beyond=slow["CCC-AAA"])["partial_rank_correlation"].iloc[0]


def test_all_pairs_of_many_funds_fit_in_one_call_also_on_five_minute_bars():
    many = luck.market(np.random.default_rng(4), 400, funds=22).view()
    every = luck.every_pair(many, 5)
    values = {f"v{n}": luck.of_pairs(every, lambda a, b: (many.series(a) / many.series(b)).pct_change(n)) for n in range(1, 9)}
    t = study.screen(many, values, every, same_fund=True)
    assert set(t["tried"]) == {231 * 8} and len(t) == 40 and all(i.split()[1] == o for i, o in zip(t.index, t["outcome"]))
    five = FIVE.view()
    t = study.screen(five, of_pairs(five, lambda r: r.pct_change(3)), {**PAIRS, "window": ["bars", "to_close"], "horizon": 6}, same_fund=True)
    assert set(t["tried"]) == {6} and set(t.index) == {f"{a}-{b}" for a, b in PAIRS["pairs"]}


def test_every_funds_values_with_every_funds_outcome_in_one_call():
    x = D.frame().diff(3)
    t = study.screen(D, x, {**RET, "symbol": D.symbols})
    assert set(zip(t.index, t["outcome"])) == {(a, b) for a in D.symbols for b in D.symbols} and set(t["tried"]) == {9}
    for a, row in t.iterrows():
        assert row["rank_correlation"] == study.screen(D, x[a], {**RET, "symbol": row["outcome"]})["rank_correlation"].iloc[0]


def test_every_row_is_labelled_with_what_it_was_worked_out_from():
    """Sorted, cut to `rows`, pooled, by period, and cut to fit a reply: each row's figure, once more from its labels."""
    frames = {"move": D.frame().pct_change(5), "level": D.frame(), "gap": D.frame("open") / D.frame().shift(1)}
    single = {f"{n} {f}": v[f] for n, v in frames.items() for f in v}
    asked, checked = {**RET, "symbol": D.symbols, "horizon": [1, 5]}, 0
    after = {f"{f} h{h}": study.outcome(D, {**RET, "symbol": f, "horizon": h}) for f in D.symbols for h in (1, 5)}
    for periods, rows in ((1, 7), (3, 400)):
        tables = study.screen(D, single, asked, periods=periods, rows=rows), study.screen(D, frames, asked, periods=periods, rows=rows, pool=True)
        for pooled, table in enumerate(readable({"a": tables[0], "b": tables[1]}, D, {"max_text": 40, "max_cells": 400})["tables"].values()):
            for name, cells in zip(table["index"], table["rows"]):
                row = dict(zip(table["columns"], cells))
                if row["outcome"].startswith("pool") or row["rank_correlation"] is None:
                    continue
                x, y = single[f"{name} {row['outcome'].split()[0]}" if pooled else name], after[row["outcome"]]
                if periods > 1:
                    x = x[[row["period"][:10] <= str(d)[:10] <= row["period"][-10:] for d in x.index]]
                both = pd.concat([x, y], axis=1, join="inner").dropna()
                assert row["bars"] == len(both) and row["rank_correlation"] == pytest.approx(both.iloc[:, 0].rank().corr(both.iloc[:, 1].rank()))
                checked += 1
    assert checked > 40


def test_levels_by_cut_points_and_of_two_values():
    t = study.levels(D, X, RET, [-1, 0.5])
    both = X.notna() & AFTER.notna()
    for name, at in (("1 of 3", X <= -1), ("2 of 3", (X > -1) & (X <= 0.5)), ("3 of 3", X > 0.5), ("all", both)):
        y, row = AFTER[at & both], t.loc[name]
        assert (row["bars"], row["mean"], row["median"], row["spread"]) == (
            len(y), four(y.mean()), four(y.median()), four(y.std(ddof=0)))
        assert row["above_zero"] == round((y > 0).mean(), 4)
    other = D.series("CCC").diff()
    t = study.levels(D, {"x": X, "up": other}, RET, {"x": 2, "up": [0]})
    both &= other.notna()
    half = X[both].rank(method="average").le((both.sum() + 1) / 2 - 0.25).reindex(X.index, fill_value=False)
    assert t.loc["x 1, up 2", "bars"] == (half & both & (other > 0)).sum() and t.loc["all", "bars"] == both.sum()
    assert list(t.index) == ["x 1, up 1", "x 1, up 2", "x 2, up 1", "x 2, up 2", "all"]


def test_levels_of_values_with_long_names_can_be_told_apart():
    names = ["distance from the average", "volume against its usual", "place among the funds"]
    for k, parts in ((2, 5), (3, 2)):
        t = study.levels(D, dict(zip(names, (X, A.diff(), D.series("CCC").diff()))) if k == 3 else
                         dict(zip(names, (X, A.diff()))), RET, parts)
        assert t.index.is_unique and len(t) == parts ** k + 1 and max(map(len, t.index)) <= 40
        assert t.index[-2] == ("distance from th 5, volume against i 5" if k == 2 else "distance 2, volume ag 2, place amo 2")
    wide = study.levels(D, {"a" * 16: X, "b" * 16: A.diff()}, {**RET, "symbol": "AAA"}, {"a" * 16: 12, "b" * 16: [0]})
    assert max(map(len, wide.index)) <= 40 and wide.index[-2] == "a" * 16 + " 12, " + "b" * 16 + " 2"


def test_states_against_a_plain_calculation():
    on = A > ta.sma(A, 30)
    t = study.states(D, on, RET, value=X)
    both = X.notna() & AFTER.notna()
    figures = {}
    for name, at in (("inside", on & both), ("outside", ~on & both)):
        x, y = X[at].to_numpy(), AFTER[at].to_numpy()
        figures[name] = y.mean(), later.spearman(x, y)
        flags, counted = (on if name == "inside" else ~on).tolist(), at.tolist()
        runs, run = [], []
        for f, c in zip(flags + [False], counted + [False]):
            run = run + [c] if f else (runs.append(run) if run else None) or []
        spells = sum(any(r) for r in runs)
        assert (t.loc[name, "bars"], t.loc[name, "spells"], t.loc[name, "mean"]) == (len(y), spells, four(y.mean()))
        assert t.loc[name, "rank_correlation"] == figures[name][1]
    assert t.loc["difference", "mean"] == four(figures["inside"][0] - figures["outside"][0])
    assert t.loc["difference", "rank_correlation"] == figures["inside"][1] - figures["outside"][1]
    assert t.loc["luck", "mean"] > 0 and t.loc["luck", "rank_correlation"] > 0 and set(t["tried"]) == {2}


def test_a_missing_outcome_neither_joins_two_spells_nor_makes_an_unknown_bar_a_known_one():
    n = len(X)
    y = pd.Series(np.arange(n) * 1.0, index=X.index)
    on = pd.Series(np.arange(n) % 10 != 5, index=X.index)             # one bar off in ten
    y[~on] = np.nan
    assert study.states(D, on, y).loc["inside", "spells"] == 31       # 0-4, 6-14, ... , 296-299
    some = on.astype(float).where(np.arange(n) % 10 < 7)              # unknown on three bars in ten, which split nothing
    assert study.states(D, some, y).loc["inside", "spells"] == 31
    few = pd.Series([0.0, 1.0], index=X.index[[50, 60]])              # known on two bars: one event, one other
    t = study.path(D, few, "AAA", 0, 1, "return")
    assert t.loc[1, "events"] == 1 and t.loc[1, "others"] == four(A.iloc[51] / A.iloc[50] - 1)


def test_path_against_a_plain_calculation():
    event = X < -1.5
    t = study.path(D, event, "AAA", 2, 4, "return")
    starts = [i for i in range(len(X)) if event.iloc[i] and not (i and event.iloc[i - 1])]
    prices = A.tolist()
    for k in range(-2, 5):
        moves = {i: prices[i + k] / prices[i] - 1 for i in range(len(prices)) if 0 <= i + k < len(prices)}
        moves = {i: v for i, v in moves.items() if v == v}
        here, others = [v for i, v in moves.items() if i in starts], [v for i, v in moves.items() if i not in starts]
        assert t.loc[k, "events"] == len(here)
        assert t.loc[k, "mean"] == pytest.approx(np.mean(here), rel=1e-3, abs=1e-12)
        assert t.loc[k, "others"] == pytest.approx(np.mean(others), rel=1e-3, abs=1e-12)
    assert t["luck"].notna().tolist() == [False] * 3 + [True] * 4 and set(t["tried"]) == {4}
    levels = study.path(D, event, X, 0, 1, "level")
    assert levels.loc[0, "mean"] == four(X[[X.index[i] for i in starts]].mean())


def test_lags_and_nearby_are_screens_of_the_moved_and_recalculated_values():
    t = study.lags(D, X, RET, [-1, 0, 4])
    assert list(t.index) == ["lag -1", "lag 0", "lag 4"]
    for k in (-1, 0, 4):
        assert t.loc[f"lag {k}", "rank_correlation"] == study.screen(D, X.shift(k), RET)["rank_correlation"].iloc[0]
    t = study.nearby(D, lambda a, b: ta.sma(A, a) / ta.sma(A, b), [(3, 10), (4, 10)], RET)
    assert list(t.index) == ["(3, 10)", "(4, 10)"] and set(t["tried"]) == {2}
    assert t["rank_correlation"].iloc[1] == study.screen(D, ta.sma(A, 4) / ta.sma(A, 10), RET)["rank_correlation"].iloc[0]


def test_few_cases_and_few_spells_are_marked_and_not_hidden():
    assert "few cases" in study.levels(D, X, RET, [-2.6])["note"].iloc[0]
    long = pd.Series(np.arange(len(X)) > 150, index=X.index)
    t = study.states(D, long, RET)
    assert "few spells" in t.loc["inside", "note"] and t.loc["inside", "spells"] == 1
    rare = pd.Series(np.arange(len(X)) % 100 == 50, index=X.index)
    assert set(study.path(D, rare, "AAA", 1, 2, "return")["note"]) == {"few events"}
    assert study.screen(D, A.rolling(150).mean(), RET)["note"].iloc[0] == "few swings"


def test_nothing_to_compare_gives_empty_figures_and_not_an_error():
    nothing = pd.Series(np.nan, index=X.index)
    for t in (study.screen(D, {"x": nothing, "flat": nothing * 0 + 1}, RET), study.levels(D, nothing, RET, 3),
              study.states(D, X > 99, RET, value=X), study.path(D, X > 99, "AAA", 1, 1, "return"),
              study.lags(D, nothing, RET, [0, 1]), study.screen(DAILY.view(3), {"x": X.iloc[:4]}, RET)):
        numbers = t.select_dtypes("number").to_numpy(dtype=float)
        assert len(t) and not np.isinf(numbers).any()


# ---------- limits, and what is said when a call is wrong ----------

@pytest.fixture
def left_out():
    """What `study` says it left out since the test began (a job has a process of its own)."""
    study._made.clear()
    study._not_made.clear()
    return study._left_out


def test_every_table_fits_a_reply_and_keeps_its_strongest_rows(left_out):
    many = {f"v{i}": X.shift(i) for i in range(60)}
    everything = {**RET, "symbol": D.symbols}
    for t in (study.screen(D, many, everything), study.screen(D, many, everything, rows=500), study.levels(D, X, everything, 9),
              study.path(D, X < -1, "AAA", 120, 120, "return"), study.states(D, X > 0, everything, value=X, periods=2)):
        assert t.size <= 400
    assert left_out() == [{"call": "screen", "shown": 66, "of": 180}]  # 500 rows were asked for; the others fit, or show what was
    study._made.clear()
    # by period: every pair is there for all of its periods or for none, and the ones kept are the strongest
    t = study.screen(D, many, everything, periods=2)
    assert t.size <= 400 and set(t["tried"]) == {60 * 3 * 2} and left_out() == [{"call": "screen", "shown": len(t), "of": 360}]
    assert set(zip(t.index, t["outcome"], t["period"])) == {(v, o, p) for v, o in zip(t.index, t["outcome"]) for p in set(t["period"])}

    def strengths(table):
        table = table.assign(weighted=table["rank_correlation"] * table["bars"]).reset_index(names="value")
        of = table.groupby(["value", "outcome"])[["weighted", "bars"]].sum()
        return (of["weighted"] / of["bars"]).abs()

    parts = [study.screen(D, dict(list(many.items())[k:k + 9]), everything, periods=2) for k in range(0, 60, 9)]
    every = strengths(pd.concat(parts)).sort_values(ascending=False)
    assert len(every) == 180 and set(strengths(t).index) == set(every.index[:len(t) // 2])
    t = study.lags(D, X, everything, range(60))
    assert t.size <= 400 and set(t["tried"]) == {180} and list(t["outcome"]) == sorted(t["outcome"])       # in the order asked for


def test_levels_too_many_to_show_keep_whole_tables_or_the_strongest_cells_and_the_row_of_all(left_out, monkeypatch):
    many = {**RET, "symbol": D.symbols, "horizon": [1, 3, 5]}
    t = study.levels(D, X, many, 9)
    assert t.size <= 400 and set(t["tried"]) == {81} and list(t.index) == [*(f"{k} of 9" for k in range(1, 10)), "all"] * (len(t) // 10)
    grid = {"a": X, "b": A, "c": D.series("CCC")}
    t = study.levels(D, grid, RET, 9)
    assert t.size <= 400 and t.index[-1] == "all" and len(t) == 400 // t.shape[1]
    assert left_out() == [{"call": "levels", "shown": 30, "of": 90}, {"call": "levels", "shown": len(t), "of": 730}]
    monkeypatch.setattr(study, "MAX_CELLS", 10 ** 6)
    whole = study.levels(D, grid, RET, 9)
    strongest = ((whole["mean"] - whole.loc["all", "mean"]).abs() / whole["luck"]).sort_values(ascending=False).index[:len(t) - 1]
    assert t.equals(whole[whole.index.isin([*strongest, "all"])])


def test_luck_counts_what_a_cut_table_does_not_show(monkeypatch, left_out):
    many = {f"v{i}": X.shift(i) for i in range(60)}
    monkeypatch.setattr(study, "MAX_CELLS", 10 ** 6)
    whole = study.screen(D, many, RET, periods=2)
    monkeypatch.undo()
    cut = study.screen(D, many, RET, periods=2)
    assert len(cut) < len(whole) == 120 and set(cut["tried"]) == {120}
    pd.testing.assert_frame_equal(cut.reset_index(), whole.reset_index().merge(cut.reset_index()[["index", "period"]]), check_dtype=False)


def test_more_comparisons_than_one_call_may_make_are_made_as_far_as_it_goes(monkeypatch, left_out):
    everything, many = {**RET, "symbol": D.symbols}, {f"v{i}": X.shift(i) for i in range(30)}
    monkeypatch.setattr(study, "MAX_TRIED", 40)
    t = study.screen(D, many, everything)
    assert len(t) == 40 and set(t["tried"]) == {40} and set(t.index) == {f"v{i}" for i in range(14)}
    first = study.screen(D, dict(list(many.items())[:13]), everything)
    assert t.loc["v5", "rank_correlation"].tolist() == first.loc["v5", "rank_correlation"].tolist()
    assert list(study.lags(D, X, RET, range(100)).index) == [f"lag {k}" for k in range(40)]
    asked = []
    assert len(study.nearby(D, lambda n: asked.append(n) or X.shift(n), range(100), RET, periods=5)) == 40 and asked == list(range(8))
    assert left_out() == [{"call": "screen", "made": 40, "asked": 90}, {"call": "lags", "made": 40, "asked": 100},
                          {"call": "nearby", "made": 40, "asked": 500}]


def test_a_table_leaves_room_for_the_smallest_part_another_can_be_shown_in(left_out):
    many = {f"v{i}": X.shift(i) for i in range(50)}
    wide = study.screen(D, many, RET, rows=50)                         # 50 rows of 6 columns
    long = study.screen(D, X, RET, periods=40)                         # one comparison: shown for all of its periods or not at all
    assert (wide.size, long.size) == (300, 280)
    one, two = study._fitted([wide, long], 400)
    assert len(one) == 20 and len(two) == 40 and left_out() == [{"call": "screen", "shown": 20, "of": 50}]
    assert study._fitted([long, study.screen(D, A, RET, periods=40)], 400) is None      # two that cannot be cut


def test_a_call_makes_fewer_comparisons_on_a_long_history():
    assert [study._most(n, False) for n in (90, 2500, 5000, 8400, 40_000)] == [2000, 2000, 1000, 595, 500]
    assert study._most(90, True) == study._most(10 ** 6, True) == 500


def test_settings_no_call_could_ever_try_are_not_written_out_first(left_out):
    t = study.nearby(D, lambda n: X.shift(n % 7), range(10 ** 12), RET, periods=5)
    assert set(t["tried"]) == {2000} and left_out()[-1] == {"call": "nearby", "made": 2000, "asked": 5 * 10 ** 12}


def test_a_grid_too_large_is_refused_before_it_is_worked_out(monkeypatch):
    monkeypatch.setattr(study, "_Ask", None)                          # nothing may be compared
    with pytest.raises(ValueError, match="8000 comparisons; at most 2000 are made in one call. Ask for fewer levels, outcomes or periods"):
        study.levels(D, {"a": X, "b": A, "c": D.series("CCC")}, RET, 20)


def test_two_outcomes_that_would_share_a_name_are_not_merged():
    d = luck.market(np.random.default_rng(1), 100, funds=5)
    d.symbols[:4] = ["A-B", "C", "A", "B-C"]
    m = type(d)(d.keys, d.calendar, d.symbols, d.arrays)
    pair = {"kind": "forward_relative_return", "horizon": 1}
    both = [{**pair, "symbol": "A-B", "symbol_b": "C"}, {**pair, "symbol": "A", "symbol_b": "B-C"}]
    assert study.outcome(m.view(), both[0]).notna().any()
    with pytest.raises(ValueError, match="would have the same name in the table"):
        study.outcome(m.view(), both)


@pytest.mark.parametrize("call, said", [
    (lambda: study.screen(D, X), "missing a required argument: 'outcome'"),
    (lambda: study.screen(X, X, RET), "the first argument must be data"),
    (lambda: study.screen(D, [X], RET), "values must be a Series, a DataFrame, or a dict of names to Series"),
    (lambda: study.screen(D, X, "forward_return"), '"kind": "forward_return", "symbol": "...", "horizon": 5'),
    (lambda: study.screen(D, X, {**RET, "symbol": "ZZZ"}), "symbol must be a symbol of data.symbols"),
    (lambda: study.outcome(D, {"kind": outcomes.GROUP_KIND, "symbols": D.symbols, "horizon": 3}),
     "forward_group_return goes with study.screen, levels, states and baseline, on its own and not in a list with other "
     "outcomes; here give forward_return and a list of funds as symbol. A correct call"),
    (lambda: study.screen(D, X, {**RET, "window": "to_close"}), "window is for five-minute bars"),
    (lambda: study.screen(FIVE.view(), FIVE.view().series("AAA"), {"kind": "forward_return", "symbol": "AAA"}), "horizon is needed"),
    (lambda: study.screen(D, D.series("AAA").reset_index(drop=True), RET), "must be indexed by data.days"),
    (lambda: study.screen(D, X, RET, same_fund=True), "same_fund needs values as a DataFrame"),
    (lambda: study.screen(D, D.frame(), PAIRS, same_fund=True), "with pairs same_fund needs one column for each pair, named after its two "
     "funds in the order given, such as 'AAA-BBB'; missing: AAA-BBB, CCC-AAA, BBB-CCC; the name of no pair: AAA, BBB, CCC"),
    (lambda: study.screen(D, of_pairs(D, abs).rename(columns={"CCC-AAA": "AAA-CCC"}), PAIRS, same_fund=True),
     "missing: CCC-AAA; the name of no pair: AAA-CCC"),
    (lambda: study.screen(D, of_pairs(D, abs), PAIRS, same_fund=True, beyond=D.frame()), "a column for each fund or pair, named after it; missing: AAA-BBB"),
    # two frames that each lack a pair are not one whole frame together
    (lambda: study.screen(D, of_pairs(D, abs), PAIRS, same_fund=True, beyond={"a": of_pairs(D, abs)[["AAA-BBB"]], "b": of_pairs(D, abs)[["CCC-AAA", "BBB-CCC"]]}),
     "named after it; missing: CCC-AAA, BBB-CCC"),
    (lambda: study.screen(D, D.frame(), PAIRS, pool=True), "missing: AAA-BBB"),
    (lambda: study.screen(D, X, {**PAIRS, "pairs": [("AAA", "AAA")]}), 'give pairs: a list of two different symbols of data.symbols each, such as [("'),
    (lambda: study.screen(D, X, {**PAIRS, "pairs": "AAA-BBB"}), "give pairs: a list of two different symbols"),
    (lambda: study.screen(D, X, {**PAIRS, "symbol": "AAA"}), "in place of symbol and symbol_b"),
    (lambda: study.screen(D, X, {**RET, "pairs": PAIRS["pairs"]}), "pairs goes with forward_relative_return alone"),
    (lambda: study.screen(D, X, {"kind": "forward_relative_return", "symbol": ["AAA"], "symbol_b": ["BBB"], "horizon": 5}), "for several pairs give"),
    (lambda: study.levels(D, X, RET, [1, 0]), "increasing numbers"),
    (lambda: study.states(D, X, RET), "state must be a condition"),
    (lambda: study.path(D, X > 1, "AAA", 1, 1, "price"), "measure must be one of return, change, level"),
    (lambda: study.nearby(D, 5, [1], RET), "calculate must be a function"),
])
def test_a_mistake_is_answered_with_what_was_wrong_and_a_correct_call(call, said):
    with pytest.raises((TypeError, ValueError)) as e:
        call()
    message = str(e.value)
    assert said in message and "A correct call: study." in message and len(message) <= 600
    assert type(e.value).__name__ in ("TypeError", "ValueError")


def test_a_table_returned_twice_is_cut_once_and_one_changed_since_is_the_codes_own(left_out):
    many = {f"v{i}": X.shift(i) for i in range(50)}
    t = study.screen(D, many, RET)
    assert t.size > 200
    one, two = study._fitted([t, t], 400)
    assert one is two and 100 < one.size <= 200
    changed, other = study.screen(D, many, RET), study.screen(D, many, RET)
    changed.loc[:, "rank_correlation"] = changed["rank_correlation"].to_numpy()[::-1]          # its rows are no longer what they were
    assert changed.size + other.size > 400
    first, second = study._fitted([other, changed], 400)
    assert second is changed and 1 < len(first) < len(other) and first.size + second.size <= 400
    assert study._fitted([changed, pd.DataFrame(np.zeros((25, 10)))], 400) is None


def test_settings_that_share_a_name_stay_rows_of_their_own(left_out):
    t = study.nearby(D, lambda n: X.shift(n), [1] * 100, RET)
    assert t is not None and 1 < len(t) < 100 and t.size <= 400 and t["tried"].iloc[0] == 100


@needs_sandbox
def test_a_reply_says_what_was_left_out_and_several_tables_share_its_room(inst, finder):
    outcome = {"kind": "forward_return", "symbol": ["AAA", "BBB", "CCC"], "horizon": [1, 5]}
    many = f"{{f'v{{i}}': {VALUE}.shift(i) for i in range(20)}}"
    doc = tools.explore(inst, finder, {"code": f"def explore(data):\n    return study.screen(data, {many}, {outcome}, periods=3)\n"})
    table = doc["result"]["table"]
    assert doc["status"] == "ok" and len(table["rows"]) == 57 and {r[table["columns"].index("tried")] for r in table["rows"]} == {360}
    assert doc["result"]["left_out"] == ["study.screen shows the strongest 57 of 360 rows, as many as fit; tried and luck cover "
                                         "everything it worked out"]
    code = (f"def explore(data):\n    v = {many}\n    return {{'a': study.screen(data, v, {outcome}), 'b': study.levels(data, v['v1'], {outcome}, 5),\n"
            f"            'c': study.screen(data, v['v0'], {outcome}, rows=2), 'n': 7}}\n")
    doc = tools.explore(inst, finder, {"code": code})
    tables = doc["result"]["tables"]
    cells = {k: len(t["rows"]) * len(t["columns"]) for k, t in tables.items()}
    assert sum(cells.values()) <= 400 and len(tables["c"]["rows"]) == 2 and cells["a"] > 150 and len(tables["b"]["rows"]) == 12
    assert [s.split(",")[0] for s in doc["result"]["left_out"]] == [f"study.screen shows the strongest {len(tables['a']['rows'])} of 40 rows",
                                                                    "study.levels shows the strongest 12 of 36 rows"]
    kept = [abs(r[tables["a"]["columns"].index("rank_correlation")]) for r in tables["a"]["rows"]]
    assert kept == sorted(kept, reverse=True)
    # a pair in 40 periods is shown whole or not at all, and leaves its room to the 50 single rows beside it
    code = (f"def explore(data):\n    v = {{f'v{{i}}': {VALUE}.shift(i) for i in range(50)}}\n    one = {{**{outcome}, 'symbol': 'AAA', 'horizon': 1}}\n"
            "    return {'periods': study.screen(data, v['v0'], one, periods=40), 'rows': study.screen(data, v, one, rows=50)}\n")
    doc = tools.explore(inst, finder, {"code": code})
    assert {k: len(t["rows"]) for k, t in doc["result"]["tables"].items()} == {"periods": 40, "rows": 20}
    assert [s.split(",")[0] for s in doc["result"]["left_out"]] == ["study.screen shows the strongest 20 of 50 rows"]
    # a table of the code's own keeps its first rows beside them, unless its rows are bars
    code = (f"def explore(data):\n    own = pd.DataFrame({{c: range(90) for c in 'abcde'}})\n"
            f"    return {{'own': own, 'study': study.screen(data, {many}, {outcome})}}\n")
    doc = tools.explore(inst, finder, {"code": code})
    tables, said = doc["result"]["tables"], doc["result"]["left_out"]
    assert sum(len(t["rows"]) * len(t["columns"]) for t in tables.values()) <= 400 and min(len(t["rows"]) for t in tables.values()) > 25
    assert len(said) == 2 and said[0].startswith("study.screen shows the strongest ")
    assert f"table 'own' shows its first {len(tables['own']['rows'])} of 90 rows, in the order the code gave them (not the strongest), as many as fit" in said
    assert tables["own"]["rows"][:2] == [[0] * 5, [1] * 5]
    doc = tools.explore(inst, finder, {"code": "def explore(data):\n    t = data.frame().iloc[:60]\n    return {'a': t, 'b': t * 2, 'c': t * 3}\n"})
    assert doc["status"] == "error" and "at most 400 are returned, and one with a row for each bar is not cut" in doc["error"]["message"]
    assert "left_out" not in str(doc)


@needs_sandbox
def test_a_name_a_table_does_not_have_is_answered_with_those_it_has(inst, finder):
    states = f"study.states(data, {VALUE} > 0, {RET})"
    for code, said in ((f"{states}['difference']", "its rows (read with .loc) are inside, outside, difference, luck"),
                       (f"{states}.loc['difference']['bars_inside']", "The labels of this Series are bars, spells, mean,"),
                       (f"study.screen(data, {VALUE}, {dict(RET, symbol=['AAA', 'CCC'])}).pivot_table(index='fund', values='luck')",
                        "The columns of this table are outcome, rank_correlation, bars, luck, tried, note; its rows (read with .loc) are value")):
        doc = tools.explore(inst, finder, {"code": f"def explore(data):\n    return {code}\n"})
        assert doc["status"] == "error" and doc["error"]["type"] == "KeyError" and doc["error"]["line"] == 2
        assert said in doc["error"]["message"], doc["error"]
    kept = f"def explore(data):\n    try:\n        return {states}['difference']\n    except KeyError as e:\n        return {{'said': str(e)}}\n"
    assert rows_of(tools.explore(inst, finder, {"code": kept}))["said"]["value"] == "'difference'"      # nothing the code sees is changed


# ---------- beyond the baseline, or beyond columns ----------

def test_beyond_other_columns_is_what_test_signal_gives_beyond_registered_signals():
    other, third = A.diff(4), ta.zscore(D.series("CCC"), 15)
    labels = [str(day) for day in D.days]
    m = measure.measure_signal(X.to_numpy(), AFTER.to_numpy(), study.baseline(D, RET).to_numpy(), labels, True, 3, samples=20, registered=[
        {"signal_id": f"sig-000{k}", "title": "", "values": v.to_numpy(), "same_outcome": True} for k, v in enumerate((other, third))])
    theirs = m["registered"]["partial_rank_correlation"]
    for beyond in ({"a": other, "b": third}, pd.DataFrame({"a": other, "b": third})):
        assert study.screen(D, X, RET, beyond=beyond)["partial_rank_correlation"].iloc[0] == theirs is not None
    both = study.screen(D, X, RET, beyond={"engine": "baseline", "other": other}).iloc[0]
    known = X.notna() & AFTER.notna() & other.notna() & study.baseline(D, RET).notna()
    assert both["bars"] == known.sum() and both["partial_rank_correlation"] == pytest.approx(measure.partial_spearman(
        X[known].to_numpy(), AFTER[known].to_numpy(), [other[known].to_numpy(), study.baseline(D, RET)[known].to_numpy()]), abs=1e-12)
    # and the same as `beyond` of test_signal, which always takes the baseline out too
    tested = measure.measure_beyond(X.to_numpy(), AFTER.to_numpy(), [study.baseline(D, RET).to_numpy(), other.to_numpy()], labels, True, 3, samples=20)
    assert tested["usable_bars"] == both["bars"] and tested["partial_rank_correlation"] == pytest.approx(both["partial_rank_correlation"], abs=1e-12)


def test_beyond_goes_with_every_outcome_period_lag_and_setting():
    everything = {"kind": ["forward_return", "forward_volatility"], "symbol": D.symbols, "horizon": 3}
    t = study.screen(D, D.frame().diff(3), everything, beyond="baseline")
    assert len(t) == 18 and set(t["tried"]) == {18} and t["partial_rank_correlation"].abs().is_monotonic_decreasing
    for name, row in t.iterrows():                                     # each outcome has a baseline of its own
        fund, kind = row["outcome"].split()
        alone = study.screen(D, D.series(name).diff(3), {"kind": f"forward_{kind}", "symbol": fund, "horizon": 3}, beyond="baseline")
        assert alone["partial_rank_correlation"].iloc[0] == row["partial_rank_correlation"]
    # with same_fund a fund's column of `beyond` goes with that fund
    t = study.screen(D, D.frame().diff(3), {**RET, "symbol": D.symbols}, same_fund=True, beyond=D.frame())
    assert t.loc["CCC", "partial_rank_correlation"] == study.screen(
        D, D.series("CCC").diff(3), {**RET, "symbol": "CCC"}, beyond=D.series("CCC"))["partial_rank_correlation"].iloc[0]
    # an outcome that no value is compared with needs no column of its own
    one = D.frame()[["AAA"]]
    t = study.screen(D, one.diff(3), {**RET, "symbol": ["AAA", "BBB"]}, same_fund=True, beyond=one)
    assert len(t) == 1 and t["partial_rank_correlation"].iloc[0] == study.screen(
        D, D.series("AAA").diff(3), {**RET, "symbol": "AAA"}, beyond=D.series("AAA"))["partial_rank_correlation"].iloc[0]
    split = study.screen(D, X, RET, periods=2, beyond="baseline")
    first, base = (D.days >= split["period"].iloc[0][:10]) & (D.days <= split["period"].iloc[0][-10:]), study.baseline(D, RET)
    use = first & X.notna() & AFTER.notna() & base.notna()
    assert split["partial_rank_correlation"].iloc[0] == measure.partial_spearman(X[use].to_numpy(), AFTER[use].to_numpy(), [base[use].to_numpy()])
    lags = study.lags(D, X, RET, [0, 2], beyond="baseline")
    near = study.nearby(D, lambda n: X.shift(n), [0, 2], RET, beyond="baseline")
    alone = study.screen(D, X.shift(2), RET, beyond="baseline")["partial_rank_correlation"].iloc[0]
    assert lags["partial_rank_correlation"].tolist() == near["partial_rank_correlation"].tolist() and lags["partial_rank_correlation"].iloc[1] == alone


def test_beyond_gives_the_plain_figure_too_and_goes_by_the_partial_one():
    values, base = {"x": X, "own": A.diff(), "slow": ta.sma(A, 60)}, study.baseline(D, RET)
    t = study.screen(D, values, {**RET, "horizon": [3]}, beyond="baseline")
    assert list(t.columns[:3]) == ["outcome", "rank_correlation", "partial_rank_correlation"]
    for name, row in t.iterrows():
        same_bars = study.screen(D, values[name].where(base.notna()), RET).iloc[0]
        assert row["rank_correlation"] == same_bars["rank_correlation"] and row["bars"] == same_bars["bars"]
    # what code written in one go does with the table
    wide = study.screen(D, values, {**RET, "horizon": [1, 3]}, beyond="baseline")
    for figure in ("rank_correlation", "partial_rank_correlation"):
        assert wide.reset_index().pivot_table(index="outcome", columns="index", values=figure).shape == (2, 3)
        assert wide[[figure, "luck"]].notna().all(axis=None)
    # the order, and the strength by which a table that does not fit is cut, are those of the partial figure
    rows = [{"value": n, "outcome": "o", "rank_correlation": r, "partial_rank_correlation": p, "bars": 9, "luck": 0.1} for n, r, p in
            (("a", 0.9, 0.0), ("b", 0.0, 0.5))]
    assert list(study._strongest(rows, 1, 40).index) == ["b", "a"] and list(study._made.values())[-1].strength == [0.5, 0.0]


def test_beyond_itself_nothing_is_left_and_a_mistake_is_answered():
    t = study.screen(D, {"same": study.baseline(D, RET) * 2, "x": X}, RET, beyond="baseline")
    assert math.isnan(t.loc["same", "partial_rank_correlation"]) and math.isnan(t.loc["same", "luck"]) and t.loc["x", "luck"] > 0
    assert t.loc["same", "rank_correlation"] == study.screen(D, study.baseline(D, RET), RET)["rank_correlation"].iloc[0]
    for beyond, outcome, said in (("engine", RET, 'beyond must be "baseline", a Series, a DataFrame'), ({}, RET, "beyond must be"),
                                  ("baseline", AFTER, "a baseline for outcomes of its menu only"),
                                  ({f"v{k}": X.shift(k) for k in range(11)}, RET, "from 1 to 10 columns for an outcome; it gives 11"),
                                  ({1: X, "1": X.shift(1)}, RET, "two of beyond have the same name")):
        with pytest.raises(ValueError, match=said):
            study.screen(D, X, outcome, beyond=beyond)


def test_what_is_known_already_is_gone_beyond_it_and_what_is_new_is_found():
    """A value that only repeats what a column says falls below its luck beyond that column; one that adds to it does not."""
    rng = np.random.default_rng(12)
    d = luck.market(rng, 2000).view()
    after = study.outcome(d, luck.ret(d, 1, "AAA"))
    after = after / after.std()
    known, new = (luck.series(d, rng.normal(size=2000)) for _ in range(2))
    y = after + 0.3 * known + 0.15 * new
    x = {"repeats": known + 0.5 * luck.series(d, rng.normal(size=2000)), "adds": known + new}
    plain, beyond = study.screen(d, x, y), study.screen(d, x, y, beyond=known)
    assert (plain["rank_correlation"] > plain["luck"]).all()
    assert abs(beyond.loc["repeats", "partial_rank_correlation"]) < beyond.loc["repeats", "luck"]
    assert beyond.loc["adds", "partial_rank_correlation"] > beyond.loc["adds", "luck"]


# ---------- luck ----------

@pytest.mark.parametrize("name, most", [("unrelated_slow", 0.15), ("own_past", 0.17), ("levels", 0.17), ("path", 0.17),
                                        ("states_60", 0.15), ("states_250", 0.15), ("late_starts", 0.15), ("beyond_own", 0.17),
                                        ("beyond_volatility", 0.17), ("pairs_own", 0.17), ("funds_across", 0.17)])
def test_with_nothing_there_the_best_seldom_passes_its_luck(name, most):
    """About 5% should pass; with 60 markets, more than `most` would come up less than once in 200.
    docs/measurements.md has the figures from many more markets (tests/study_luck.py)."""
    assert luck.share_passing(name, 60, 700, 5) <= most


def test_a_state_in_long_spells_fools_a_plain_test_and_not_this_one():
    rng, plain, ours = np.random.default_rng(8), 0, 0
    for _ in range(80):
        d = luck.market(rng, 800).view()
        on = luck.series(d, luck.spells(rng, 800, 100.0))
        y = study.outcome(d, luck.ret(d, 20, "AAA"))
        a, b = y[on].dropna(), y[~on].dropna()
        plain += abs(a.mean() - b.mean()) > 1.96 * math.sqrt(a.var() / len(a) + b.var() / len(b))
        t = study.states(d, on, luck.ret(d, 20, "AAA"))
        ours += abs(t.loc["difference", "mean"]) > t.loc["luck", "mean"]
    assert plain / 80 > 0.3 and ours / 80 <= 0.14


def test_a_table_that_states_no_luck_is_not_counted_as_one_that_did_not_pass():
    with pytest.raises(ValueError, match="no luck level is stated"):
        luck.share_passing("five_minute_bars", 1, 2000, 6)            # 25 sessions are too few to say


def test_what_is_there_is_found():
    rng = np.random.default_rng(9)
    d = luck.market(rng, 2000).view()
    y = study.outcome(d, luck.ret(d, 1, "AAA"))
    x = {f"v{i}": luck.series(d, rng.normal(size=2000)) for i in range(20)}
    x["v7"] = x["v7"] + 0.15 * y / y.std()
    t = study.screen(d, x, luck.ret(d, 1))
    assert t.index[0] == "v7" and t["outcome"].iloc[0] == "AAA" and luck.passes(t.iloc[:1]) and not luck.passes(t[t.index != "v7"])


# ---------- where it may be used ----------

READS = "study.outcome(data, {'kind': 'forward_return', 'symbol': 'AAA', 'horizon': 1})"


@needs_sandbox
def test_study_is_refused_in_a_signal_and_a_strategy_before_any_code_runs(inst, finder):
    before = tools.list_universe(inst, finder)
    code = f"def signal(data):\n    return {READS}\n"
    doc = tools.test_signal(inst, finder, {"code": code, "outcome": RET})
    assert doc["status"] == "rejected" and doc["trials"] == 0
    assert "'study' works in explore and chart only" in json.dumps(doc) and before["status"] == "ok"
    rid = start_run(inst, open_storage(inst), "developer", "disguised")["id"]
    code = "PARAMS = {'weight': 0.5}\n\n\ndef decide(data, state, params):\n" + \
        f"    return {{'AAA': params['weight']}} if {READS}.iloc[-2] > 0 else {{}}\n"
    for tool in (tools.check_constraints, tools.run_research_backtest):
        doc = tool(inst, rid, {"code": code})
        assert doc["status"] == "rejected" and doc["trials"] == 0 and "'study' works in explore" in json.dumps(doc)
    end_run(inst, rid)


@needs_sandbox
def test_the_sandbox_hands_study_to_explore_and_chart_alone(tmp_path):
    """Whatever the static check lets through: the process that runs a signal has no `study` to give."""
    runner = Runner(RunnerConfig(jobs_dir=tmp_path / "jobs", limits=Limits(wall_seconds=30)))
    data = JobData.from_frames(*two_fund_market(80), "real")
    r = runner.run("signal", f"def signal(data):\n    return {READS}\n", data)
    assert not r.ok and r.error["type"] == "NameError"
    assert runner.run("explore", f"def explore(data):\n    return {READS}.describe()\n", data).ok
    chart = runner.run("chart", f"def chart(data):\n    return {{'after': {READS}}}\n", data)
    assert chart.ok, chart.error
    every = ("def explore(data):\n    x, o = ta.zscore(data.series('AAA'), 5), {'kind': 'forward_return', 'symbol': data.symbols, 'horizon': 2}\n"
             "    made = [study.screen(data, x, o), study.levels(data, x, o, 3), study.states(data, x > 0, o, x),\n"
             "            study.path(data, x > 1, 'AAA', 2, 3, 'return'), study.lags(data, x, o, [0, 1]),\n"
             "            study.nearby(data, lambda n: ta.roc(data.series('AAA'), n), [2, 3], o)]\n"
             "    return {'rows': sum(len(t) for t in made)}\n")
    r = runner.run("explore", every, data)
    assert r.ok, r.error


def test_the_static_check_knows_the_library_from_a_name_of_the_codes_own():
    assert [p.rule for p in check_code("def signal(data):\n    return study.outcome(data, {})\n")] == ["reads_later"]
    assert check_code("def explore(data):\n    return study.outcome(data, {})\n", reads_later=True) == []
    for own in ("def signal(data):\n    study = data.series('AAA')\n    return study\n",
                "def signal(data):\n    return data.frame().apply(lambda study: study.mean())\n",
                "def study(x):\n    return x\n\ndef signal(data):\n    return study(data.series('AAA'))\n",
                "def signal(data):\n    try:\n        return data.series('AAA')\n    except KeyError as study:\n        raise study\n",
                "def signal(data):\n    match data.symbols:\n        case [first, *study]:\n            return data.series(study[0])\n"):
        assert check_code(own) == []


# ---------- what an agent is told ----------

def test_every_function_is_described_by_the_call_it_takes():
    names = [call.split("(")[0] for call in study.CATALOGUE]
    assert names == study.__all__ == ["outcome", "baseline", "screen", "levels", "states", "path", "lags", "nearby"]
    for name, call in zip(names, study.CATALOGUE):
        assert call == f"{name}{inspect.signature(getattr(study, name))}".replace("'", '"')


@needs_sandbox
def test_list_universe_describes_both_libraries_to_those_who_may_use_them(inst, finder):
    for role in ("finder", "developer", "evaluator"):
        rid = finder if role == "finder" else start_run(inst, open_storage(inst), role, "disguised")["id"]
        said = tools.list_universe(inst, rid)["result"]["interface"]
        calls = [c.split("(")[0] for family, c in said["ta"].items() if family != "about" for c in c]
        assert len(calls) == len(ta.__all__) - 4 and ta.INTRADAY_FAMILY not in said["ta"]
        assert ("study" in said) == (role != "evaluator")
        if role != "finder":
            end_run(inst, rid)
