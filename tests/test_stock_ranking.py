"""What a ranking of single stocks is worth, measured on made-up stocks only."""
from types import SimpleNamespace

import numpy as np
import pytest

from engine import stock_ranking as ranking
from engine.curated import load_index_document
from engine.groups import date_range
from engine.lookahead import test_bands
from engine.runner import Runner, RunnerConfig
from engine.sandbox.stock_groups import SCORES, Program, compute
from engine.stock_groups import GroupError
from engine.stock_table import REASONS
from engine.storage import LocalStorage
from tests.stock_panels import made_up, sessions
from tests.test_stock_groups import needs_sandbox

VOLUME = """def select(s): return s.close > 0
def score(s): return rank(mean(log(s.volume), 3) - mean(log(s.volume), 60))"""


def scored(storage, days, truth, values, ids=None):
    """Scores as the engine holds them, from a table of days by the made-up stocks."""
    keys, year = days.astype(np.int64), days.astype("datetime64[Y]").astype(int)
    blocks = [(int(a), int(b), truth["ids"]) for a, b in (np.searchsorted(year, [y, y + 1]) for y in np.unique(year))]
    return ranking.Scores(keys, np.where(np.arange(len(days))[:, None] < truth["last"], values, np.nan), blocks)


def measured(storage, scores, outcomes, when=None, **rules):
    labels = [str(d) for d in scores.keys.astype("datetime64[D]")]
    return ranking.measure(storage, load_index_document(storage)[1], scores, outcomes, {**ranking.RULES, **rules}, labels, when=when)


# ---------- the formulas ----------

def panel(**columns):
    shape = next(iter(columns.values())).shape
    return {"is_member": np.ones(shape, dtype=bool), **columns}


def evaluated(score, data, select="s.close > 0", cutoffs=()):
    code = f"def select(s): return {select}\ndef score(s): return {score}"
    days, stocks = data["is_member"].shape
    return compute(code, {"combine": SCORES, "minimum": 0, "bars": days, "columns": stocks, "blocks": [(0, 0)],
                          "cutoffs": list(cutoffs)}, [data])


def test_rank_places_the_days_members_from_0_to_1():
    close = np.array([[3., 1, 2, 9, 2], [1, np.nan, 1, 1, 5], [np.nan, 4, np.nan, np.nan, np.nan]])
    data = panel(close=close)
    data["is_member"][0, 3] = data["is_member"][1, 4] = False
    got = evaluated("rank(s.close)", data)
    np.testing.assert_array_equal(got, [[1, 0, .5, np.nan, .5], [.5, np.nan, .5, .5, np.nan], [np.nan, .5, np.nan, np.nan, np.nan]])
    # who is selected does not change who is compared
    np.testing.assert_array_equal(evaluated("rank(s.close)", data, "s.close > 1")[0], [1, np.nan, .5, np.nan, .5])


def test_the_new_words_belong_to_scores_alone():
    for code, combine in (("def select(s): return s.close > 0\ndef value(s): return rank(s.close)", "mean"),
                          ("def select(s): return s.close > 0\ndef value(s): return s.dividend", "mean"),
                          ("def select(s): return s.close > 0\ndef score(s): return s.close", "mean"),
                          ("def select(s): return s.close > 0\ndef value(s): return s.close", SCORES),
                          ("def select(s): return s.close > 0\ndef score(s): return rank(s.close, s.open)", SCORES)):
        with pytest.raises(ValueError):
            Program(code, combine)
    program = Program("def select(s): return s.close > 0\ndef score(s): return mean(rank(s.close + s.dividend), 5)", SCORES)
    assert program.history == 5 and program.ranks_past and program.fields == {"close", "dividend"}
    assert not Program("def select(s): return s.close > 0\ndef score(s): return rank(mean(s.close, 5))", SCORES).ranks_past


@pytest.mark.parametrize("change", ["an earlier day", "another column"])
def test_the_repeats_compare_every_cell_of_the_scores(monkeypatch, change):
    """A cell that depends on later rows or on its column's place stops the job, even where a day's mean would not move."""
    data = panel(close=np.random.default_rng(1).uniform(1, 2, (30, 8)))
    assert np.isfinite(evaluated("s.close", data, cutoffs=[10])).all()
    real = Program.arrays

    def leaky(self, panel):
        select, score = real(self, panel)
        score = score.copy()
        if change == "an earlier day":                 # the two cells keep their sum
            score[5, 0] += score[-1, 0] - score[-1, 1]
            score[5, 1] -= score[-1, 0] - score[-1, 1]
        else:
            score[5, 0], score[5, 1] = score[5, 1], score[5, 0]
        return [select, score]

    monkeypatch.setattr(Program, "arrays", leaky)
    with pytest.raises(ValueError, match="repeat or shorter"):
        evaluated("s.close", data, cutoffs=[10])


def run(storage, days, code, runner=None, tmp_path=None):
    runner = runner or Runner(RunnerConfig(tmp_path / "jobs"))
    return ranking.compute_scores(storage, load_index_document(storage)[1], runner, "test", days.astype(np.int64), code, test_bands(1))[0]


@needs_sandbox
def test_each_score_comes_back_to_its_own_stock(tmp_path):
    """Two years with other members, a fifth of them new, and a rank that reaches back into the year before."""
    storage, days = LocalStorage(tmp_path / "lake"), sessions(2)
    members = {2001: np.arange(60) < 50, 2002: np.arange(60) >= 10}
    truth = made_up(storage, days, 60, 4, members=members)
    scores = run(storage, days, "def select(s): return s.close > 0\ndef score(s): return s.close", tmp_path=tmp_path)
    ids, got = scores.table(np.arange(len(days)))
    place = np.searchsorted(ids, truth["ids"])
    year = days.astype("datetime64[Y]").astype(int) + 1970
    for y, who in members.items():
        now = year == y
        np.testing.assert_array_equal(got[now][:, place[who]], truth["close"][now][:, who])
        assert np.isnan(got[now][:, place[~who]]).all()
    past = run(storage, days, "def select(s): return s.close > 0\ndef score(s): return lag(rank(s.close), 1)", tmp_path=tmp_path)
    first = np.flatnonzero(year == 2002)[0]
    got = past.table(np.array([first]))[1][0, place]
    before = truth["close"][first - 1]
    expected = np.where(members[2001], [(before[members[2001]] < c).sum() / 49 for c in before], np.nan)     # among that day's 50
    np.testing.assert_allclose(got, np.where(members[2002], expected, np.nan))


@pytest.mark.parametrize("bad", [np.inf, "a cell of no stock"])
def test_an_array_that_says_more_than_scores_is_refused(tmp_path, bad):
    storage, days = LocalStorage(tmp_path / "lake"), sessions(1)
    made_up(storage, days, 55, 4)

    class Child:
        def stock_group(self, code, combine, minimum, panels, bars, cutoffs, tag):
            daily = np.full((bars, max(p["is_member"].shape[1] for _, _, p in panels) + 1), np.nan)
            daily[3, 2 if bad == np.inf else -1] = bad if bad == np.inf else 1.0
            return SimpleNamespace(ok=True, arrays={"daily": daily}, error=None)

    with pytest.raises(GroupError):
        run(storage, days, "def select(s): return s.close > 0\ndef score(s): return s.close", Child())


# ---------- the outcomes, beside the same thing written out stock by stock ----------

def told_of(monkeypatch, storage, scores, outcome, **rules):
    """Each stock's outcome, and who took part."""
    seen, real = {}, ranking._Days.add

    def add(self, start, end, ids, score, value, part, left_out, *rest):
        seen.setdefault("rows", []).append((start, end, ids, np.where(part, value, np.nan), {k: v & part for k, v in left_out.items()}))
        return real(self, start, end, ids, score, value, part, left_out, *rest)

    monkeypatch.setattr(ranking._Days, "add", add)
    seen["measured"] = measured(storage, scores, [outcome], **rules)[outcome]
    return seen


def test_returns_count_dividends_last_prices_and_falls_and_leave_doubtful_rows_out(tmp_path, monkeypatch):
    storage, days = LocalStorage(tmp_path / "lake"), sessions(2)
    flagged, gap, splits, calm, fallen = 5, 6, 7, 8, 9

    def change(rows, there):
        rows["dividend"][40::45] = 0.01
        rows["reason"][300, flagged] = REASONS.index("split_mismatch")
        rows["close_return"][300, flagged] = np.nan
        there[310, gap] = False
        rows["close_return"][311, gap] = rows["close"][311, gap] / rows["close"][309, gap] - 1
        rows["overnight_return"][311, gap] = rows["open"][311, gap] / rows["close"][309, gap] - 1
        for name in ("open", "high", "low", "close"):
            rows[name][320:, splits] /= 4
        rows["volume"][320:, splits] *= 4
        rows["close_return"][281:346, fallen] = np.expm1(np.log(0.4) / 65)
        there[346:, fallen] = there[346:, calm] = False

    truth = made_up(storage, days, 60, 4, change=change)
    rows, h = truth["rows"], 10
    scores = scored(storage, days, truth, truth["q"])
    seen = told_of(monkeypatch, storage, scores, f"return_{h}", least_close=1.0)
    start, end, ids, value, left = seen["rows"][1]
    there = np.ones(rows.shape, dtype=bool)
    change(rows.copy(), there)
    checked = 0
    for column, i in ((np.flatnonzero(ids == truth["ids"][i])[0], i) for i in range(0, 20)):
        for t in range(start, end):
            window = range(t + 2, t + h + 1)
            expected = np.nan
            if t + h + 1 < len(days) and there[t, i] and there[t + 1, i]:
                expected = 1 + rows["intraday_return"][t + 1, i]
                for d in window:
                    expected *= 1 + rows["close_return"][d, i] + rows["dividend"][d, i] if there[d, i] else 1
                if there[t + h + 1, i]:
                    expected *= 1 + rows["overnight_return"][t + h + 1, i] + rows["dividend"][t + h + 1, i]
                if i == fallen and t + h + 1 >= 346:
                    expected *= 0.7
                expected -= 1
                if i == flagged and t + 1 <= 300 <= t + h + 1:
                    expected = np.nan
            np.testing.assert_allclose(value[t - start, column], expected, rtol=1e-5, atol=1e-7, err_msg=f"{i} on day {t}")
            checked += np.isfinite(expected)
    assert checked > 4000
    counts = seen["measured"]["took_part"]
    # one window for every day before the last on which the two that vanished could still be bought
    assert counts["vanished"] == 2 * (h + 1) and counts["vanished_after_a_fall"] == h + 1
    assert counts["flagged"] == h + 1 and counts["not_traded_next_day"] == 3 and seen["measured"]["usable_bars"] > 480


def test_a_stock_takes_part_by_what_was_known_at_the_close(tmp_path, monkeypatch):
    storage, days = LocalStorage(tmp_path / "lake"), sessions(1)

    def change(rows, there):
        rows["close"][100:, 0] = 4.99
        rows["traded_value"][:, 1] = 1.9e6
        rows["traded_value"][150:, 2] = np.nan
        rows["part"][:, 3] = 0

    truth = made_up(storage, days, 60, 4, change=change)
    seen = told_of(monkeypatch, storage, scored(storage, days, truth, truth["q"]), "return_3")
    _, _, ids, value, _ = seen["rows"][0]
    has = np.isfinite(value)[:, np.searchsorted(ids, truth["ids"])]
    # the first ten days have no eleven sessions of trading behind them
    assert not has[:10].any() and has[10:99, 0].all() and not has[100:, 0].any()
    assert not has[:, 1].any() and has[10:159, 2].all() and not has[160:, 2].any()
    assert measured(storage, scored(storage, days, truth, truth["q"]), ["return_3"], least_stocks=61)["return_3"]["usable_bars"] == 0


@pytest.mark.parametrize("kind", ["volatility", "volume"])
def test_volatility_and_volume_are_what_the_stocks_own_past_does_not_say(tmp_path, monkeypatch, kind):
    """A later level that is one power law of the stock's own past levels leaves nothing, a split changes nothing, and the order
    of what is left is that of a fit across the day's stocks."""
    storage, days = LocalStorage(tmp_path / "lake"), sessions(2)

    def change(rows, there):
        for name in ("open", "high", "low", "close"):
            rows[name][320:, 7] /= 4
        rows["volume"][320:, 7] *= 4

    plain, split = LocalStorage(tmp_path / "plain"), storage
    truth = made_up(plain, days, 60, 4)
    made_up(split, days, 60, 4, change=change)
    scores, h = scored(plain, days, truth, truth["q"]), 10
    one, two = (told_of(monkeypatch, s, scores, f"{kind}_{h}", least_close=1.0) for s in (plain, split))
    np.testing.assert_allclose(one["rows"][-1][3], two["rows"][-1][3], rtol=1e-4, atol=1e-4)
    start, _, ids, left, _ = one["rows"][1]
    t, at = 400, np.searchsorted(ids, truth["ids"])
    change_, volume = np.log1p(truth["rows"]["close_return"].astype(float)), truth["rows"]["volume"]
    ranges = np.log(truth["rows"]["high"] / truth["rows"]["low"]) ** 2

    def level(days_):
        return np.log(np.maximum(change_[days_].std(axis=0, ddof=1) * np.sqrt(252), ranking.QUIET)) if kind == "volatility" else np.log(volume[days_].mean(axis=0))

    past = [level(slice(t + 1 - n, t + 1)) for n in ranking.LEVELS if n > 1 or kind == "volume"]
    if kind == "volatility":
        past += [np.log(np.sqrt(ranges[t + 1 - n:t + 1].mean(axis=0) * 252)) for n in ranking.RANGES]
    x = np.column_stack([np.ones(60), *past])
    later = level(slice(t + 1, t + h + 1))
    expected = later - x @ np.linalg.lstsq(x, later, rcond=None)[0]
    np.testing.assert_allclose(left[t - start, at], expected, atol=1e-4)


# ---------- the figures ----------

def test_a_days_that_do_not_count_keep_their_place_in_the_range():
    rng = np.random.default_rng(3)
    daily = np.convolve(rng.normal(size=620), np.ones(20) / 20, mode="valid")[:600] + 0.1
    whole = date_range(daily, 10)
    edges = np.concatenate([np.full(50, np.nan), daily, np.full(9, np.nan)])
    assert date_range(edges, 10) == whole                                       # nothing outside the days that count matters
    gaps = np.where((np.arange(600) // 60) % 2 == 0, daily, np.nan)
    low, high = date_range(gaps, 10)
    assert low < np.nanmean(gaps) < high and high - low > 1.2 * (whole[1] - whole[0])
    one_stretch = np.where(np.arange(600) < 39, daily, np.nan)
    assert date_range(one_stretch, 10) is None                                  # as 39 days alone
    # two far stretches of 30 are two or three blocks, whatever lies between them, and not 60 days in a row
    far = np.where((np.arange(600) < 30) | (np.arange(600) >= 570), daily, np.nan)
    found = date_range(far, 10)
    assert found is None or found[1] - found[0] > high - low


def test_an_order_that_holds_is_found_and_the_figures_agree(tmp_path):
    storage, days = LocalStorage(tmp_path / "lake"), sessions(3)
    truth = made_up(storage, days, 120, 2, edge=0.002)
    when = (np.arange(len(days)) // 30 % 2).astype(float)
    when[:40] = np.nan
    scores = scored(storage, days, truth, truth["q"])
    whole = measured(storage, scores, ["return_5"])["return_5"]
    assert whole["rank_correlation_range_90"][0] > 0.05 and whole["fifths"][0] < whole["fifths"][2] < whole["fifths"][4]
    assert whole["best"]["5"] > whole["best"]["30"] > 0 and abs(sum(whole["fifths"])) < 1e-4
    assert whole["stability"]["periods_same_sign"] == 3 and 0 < whole["best_30_replaced"]["next_day"] < whole["best_30_replaced"]["over_the_horizon"] < 1
    assert 0 < whole["ten_best_picks"]["share_of_gain"] < 1 and whole["took_part"]["stocks_per_day"] > 119
    parts = measured(storage, scores, ["return_5"], when)["return_5"]
    other = parts["other_days"]
    assert parts["usable_bars"] + other["usable_bars"] == whole["usable_bars"] - (40 - 10)
    assert parts["days_chosen"] == (when == 1).sum() and parts["independent_observations"] < parts["usable_bars"] / 5 + 20
    backwards = scored(storage, days, truth, -truth["q"])
    np.testing.assert_allclose(measured(storage, backwards, ["return_5"])["return_5"]["rank_correlation"], -whole["rank_correlation"])


def test_what_comes_from_the_market_alone_goes_when_its_movement_is_taken_out(tmp_path):
    storage, days = LocalStorage(tmp_path / "lake"), sessions(4)
    truth = made_up(storage, days, 150, 5, spread=0.5, drift=0.002, alike=True)
    out = measured(storage, scored(storage, days, truth, np.tile(truth["beta"], (len(days), 1))), ["return_10"])["return_10"]
    plain = out["without_market"]
    assert out["rank_correlation_range_90"][0] > 0.05 and plain["rank_correlation_range_90"][0] < 0 < plain["rank_correlation_range_90"][1]
    assert out["best"]["30"] > 0.01 and abs(plain["best_30"]) < 0.1 * out["best"]["30"]
    best, rest = out["best_fifth_and_rest"]["moves_with_market"]
    assert best > 1.5 and rest < 1


def test_two_scores_are_alike_when_they_order_the_stocks_alike(tmp_path):
    storage, days = LocalStorage(tmp_path / "lake"), sessions(2)
    truth = made_up(storage, days, 100, 2)
    rng = np.random.default_rng(1)
    same, other = (ranking.order(scored(storage, days, truth, x)) for x in (np.exp(truth["q"]), rng.normal(size=truth["q"].shape)))
    mine = ranking.order(scored(storage, days, truth, truth["q"]))
    assert mine.dtype == np.uint8 and mine.shape == ranking.order_shape(scored(storage, days, truth, truth["q"]))
    assert ranking.alike(mine, same) == {"rank_correlation": pytest.approx(1, abs=1e-4), "share_of_this": 1, "share_of_other": 1}
    assert abs(ranking.alike(mine, other)["rank_correlation"]) < 0.1
    half = (np.arange(len(days)) < len(days) / 2).astype(float)
    assert ranking.alike(mine, same, half)["share_of_other"] == pytest.approx(0.5, abs=0.02)
    assert ranking.alike(mine, same, half, 1 - half)["rank_correlation"] is None


def test_the_rules_are_checked():
    assert ranking.check_rules(None) == ranking.RULES and ranking.check_rules({"least_close": 3})["least_close"] == 3.0
    for bad in ({"least_close": -1}, {"least_stocks": 10}, {"vanished_loss": 1.5}, {"least_close": True}, {"floor": 1}, [1]):
        with pytest.raises(ValueError):
            ranking.check_rules(bad)
