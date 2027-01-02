"""What a ranking of single stocks is worth, measured on made-up stocks only."""
import os
import pickle
import time
from types import SimpleNamespace

import numpy as np
import pytest

from engine import groups, stock_ranking as ranking, stock_table
from engine.curated import load_index_document
from engine.lookahead import test_bands as bands
from engine.runner import Limits, Runner, RunnerConfig, _BadOutput, _validate
from engine.sandbox.stock_groups import SCORES, Program, compute
from engine.stock_groups import TOO_LONG, GroupError
from engine.stops import NotFinished, stopped, twice
from engine.storage import LocalStorage
from tests.stock_panels import made_up, persistent, sessions
from tests.test_stock_groups import InProcess, needs_sandbox, observations, write_year

VOLUME = """def select(s): return s.close > 0
def score(s): return rank(mean(log(s.volume), 3) - mean(log(s.volume), 60))"""
RULES = ranking.RULES


def scored(storage, days, truth, values):
    """Scores as the engine holds them, from a table of days by the made-up stocks."""
    keys, year = days.astype(np.int64), days.astype("datetime64[Y]").astype(int)
    blocks = [(int(a), int(b), truth["ids"]) for a, b in (np.searchsorted(year, [y, y + 1]) for y in np.unique(year))]
    return ranking.Scores(keys, np.where(np.arange(len(days))[:, None] < truth["last"], values, np.nan), blocks)


def measured(storage, scores, outcomes, when=None, **rules):
    labels = [str(d) for d in scores.keys.astype("datetime64[D]")]
    return ranking.measure(storage, load_index_document(storage)[1], scores, outcomes, {**RULES, **rules}, labels, when=when)


def formulas(score, select="s.close > 0"):
    return f"def select(s): return {select}\ndef score(s): return {score}"


# ---------- the small language ----------

def run(code, panel, warm=0, cutoffs=()):
    job = {"combine": SCORES, "minimum": 0, "bars": len(panel["is_member"]) - warm, "blocks": [(0, warm)], "cutoffs": list(cutoffs)}
    return compute(code, job, [panel])[0]


def test_a_rank_is_among_the_days_members_alone_and_ties_share_it():
    close = np.array([[4., 1., 1., 9., np.nan], [1., 2., 3., 4., 5.]])
    member = np.array([[True, True, True, False, True], [True, True, True, True, True]])
    got = run(formulas("rank(s.close)"), {"close": close, "is_member": member})
    assert np.array_equal(got, [[1, .25, .25, np.nan, np.nan], [0, .25, .5, .75, 1]], equal_nan=True)
    lagged = run(formulas("lag(rank(s.close), 1)"), {"close": close, "is_member": member})
    assert np.array_equal(lagged, [[np.nan] * 5, [1, .25, .25, np.nan, np.nan]], equal_nan=True)


def test_rank_is_for_stock_groups_too_and_score_and_dividend_are_not():
    Program(formulas("s.dividend + rank(s.close)"), SCORES)
    assert Program(formulas("mean(rank(s.close), 5)"), SCORES).ranks_past and not Program(formulas("rank(mean(s.close, 5))"), SCORES).ranks_past
    group = formulas("rank(s.close)", "lag(rank(s.close), 1) > 0.5").replace("score", "value")
    assert Program(group, "mean").ranks_past and not Program(group.replace("lag(rank(s.close), 1)", "rank(lag(s.close, 1))"), "mean").ranks_past
    with pytest.raises(ValueError):
        Program(formulas("s.dividend").replace("score", "value"), "mean")
    for code in (formulas("s.close").replace("score", "value"), formulas("rank(s.close, 5)"), formulas("s.close[0]"), formulas("s.stock_id")):
        with pytest.raises(ValueError):
            Program(code, SCORES)


@pytest.mark.parametrize("where", [(1, 3), (3, 0)])
def test_the_repeat_covers_every_cell_and_not_a_days_mean(monkeypatch, where):
    """One cell that changes on a shorter or a reversed history stops the job, wherever it is."""
    panel = {"close": np.random.default_rng(1).uniform(size=(6, 5)), "is_member": np.ones((6, 5), bool)}
    assert np.isfinite(run(formulas("s.close"), panel, cutoffs=[3])).all()
    plain = Program.arrays

    def leaky(self, given):
        select, score = plain(self, given)
        score = score.copy()
        if len(score) == 6 and given["close"][0, 0] == panel["close"][0, 0]:
            score[where] += 1e-9
        return [select, score]

    monkeypatch.setattr(Program, "arrays", leaky)
    with pytest.raises(ValueError, match="repeat or shorter"):
        run(formulas("s.close"), panel, cutoffs=[3])


@pytest.fixture
def lake(tmp_path):
    return LocalStorage(tmp_path / "lake")


def through(storage, keys, code, tmp_path, **limits):
    runner = Runner(RunnerConfig(tmp_path / "jobs", limits=Limits(**limits)))
    return ranking.compute_scores(storage, load_index_document(storage)[1], runner, "test", keys, code, bands())


@needs_sandbox
def test_nothing_is_left_of_a_job_and_what_a_killed_engine_left_goes_with_the_next_one(lake, tmp_path):
    days = np.array(["2021-01-04", "2021-01-05"], "datetime64[D]")
    write_year(lake, observations(days, 60).ravel())
    jobs = tmp_path / "jobs"
    for name, table, hours in (("job-old", "stocks_0", 3), ("job-new", "stocks_0", 0), ("job-other", "bars", 3)):
        (folder := jobs / name / "input").mkdir(parents=True)
        (folder / f"{table}.npz").write_bytes(b"x")
        os.utime(folder / f"{table}.npz", (time.time() - 3600 * hours,) * 2)
    through(lake, days.astype(np.int64), formulas("s.close"), tmp_path)
    assert {p.name for p in jobs.iterdir()} == {"job-new", "job-other"}
    with pytest.raises(GroupError):
        through(lake, days.astype(np.int64), formulas("s.sample_part + 1"), tmp_path)
    assert {p.name for p in jobs.iterdir()} == {"job-new", "job-other"}


@needs_sandbox
def test_the_shuffled_columns_find_their_stocks_again(lake, tmp_path):
    """Members change from one year to the next, and a stock that has left is still ranked on the days it was there."""
    days = np.array(["2020-12-29", "2020-12-30", "2020-12-31", "2021-01-04", "2021-01-05"], "datetime64[D]")
    rows = observations(days, 60)
    rows["close"] += np.arange(5)[:, None] / 100
    rows["part"][:3, 50:] = 0                      # members of the second year alone
    rows["part"][3:, :10] = 0                      # of the first
    write_year(lake, rows[:3].ravel())
    write_year(lake, rows[3:].ravel())
    scores, screen = through(lake, days.astype(np.int64), formulas("s.close", "s.close > 12"), tmp_path)
    assert screen["cutoffs"]
    ids, table = scores.table(np.arange(5))
    assert np.array_equal(ids, rows["stock_id"][0])
    member = rows["part"] > 0
    assert np.array_equal(table, np.where(member & (rows["close"] > 12), rows["close"], np.nan), equal_nan=True)
    # on the first day of the second year, yesterday's rank is among yesterday's members
    ids, table = through(lake, days.astype(np.int64), formulas("lag(rank(s.close), 1)"), tmp_path)[0].table(np.arange(5))
    assert np.allclose(table[3, 10:50], np.arange(10, 50) / 49) and np.isnan(table[3, 50:]).all()


class Returns:
    """A runner that gives back tables of its own."""

    def __init__(self, change):
        self.change = change

    def stock_group(self, code, combine, minimum, panels, bars, cutoffs, tag):
        tables = {f"scores_{i}": np.full((len(p["is_member"]) - warm, p["is_member"].shape[1]), np.nan) for i, (_, warm, p) in enumerate(panels)}
        self.change(tables)
        return SimpleNamespace(ok=True, arrays=tables)


@pytest.mark.parametrize("change,passes", [
    (lambda t: t["scores_0"].__setitem__((0, 3), 1.0), True), (lambda t: t["scores_0"].__setitem__((0, 3), np.inf), False),
    (lambda t: t.update(scores_0=np.ones((1, 60))), False), (lambda t: t.pop("scores_1"), False)])
def test_the_engine_takes_only_finite_numbers_where_a_stock_can_be(lake, change, passes):
    days = np.array(["2020-12-31", "2021-01-04"], "datetime64[D]")
    rows = observations(days, 60)
    write_year(lake, rows[0, :50])
    write_year(lake, rows[1])
    args = lake, load_index_document(lake)[1], Returns(change), "test", days.astype(np.int64), formulas("s.close"), bands()
    if passes:
        assert np.isfinite(ranking.compute_scores(*args)[0].values).sum() == 1
    else:
        with pytest.raises(GroupError):
            ranking.compute_scores(*args)


# ---------- a file of scores for each year ----------

def years_of(storage, stocks, years=4):
    """The sessions of these years, whose members change: a year of scores takes 2 KB for each stock."""
    rng, days = np.random.default_rng(3), sessions(years)
    for year in np.unique(days.astype("datetime64[Y]")):
        rows = observations(days[days.astype("datetime64[Y]") == year], stocks + 20)
        rows["close"] = rng.uniform(5, 100, rows.shape)
        rows["part"][:, rng.permutation(stocks + 20)[:20]] = 0
        write_year(storage, rows.ravel())
    return days.astype(np.int64)


RANKS = formulas("std(rank(s.close), 60)", "s.close > 20")


@needs_sandbox
def test_years_of_scores_that_fit_in_no_single_file_come_back_to_the_last_bit(lake, tmp_path):
    keys = years_of(lake, 220)
    scores, _ = through(lake, keys, RANKS, tmp_path, file_size_mb=1)
    assert scores.values.nbytes > 1.6 * 2 ** 20 and len(scores.blocks) == 4
    plain, _ = ranking.compute_scores(lake, load_index_document(lake)[1], InProcess(), "", keys, RANKS, bands())
    for got, want in zip(scores.table(np.arange(len(keys))), plain.table(np.arange(len(keys)))):
        assert np.array_equal(got, want, equal_nan=True)
    assert np.isfinite(scores.values).sum() > 100_000 and not list((tmp_path / "jobs").iterdir())


@needs_sandbox
@pytest.mark.parametrize("stocks,limits,said", [
    (620, {"file_size_mb": 1}, "the scores of one year take more than the 1 MB that a file may have"),
    (220, {"output_total_mb": 1}, "the code wrote more than 1 MB to its output folder"),
    (20, {"output_files": 4}, "the code created more than 4 files in its output folder")])
def test_scores_that_do_not_fit_are_a_stop_by_the_machine_that_says_so(lake, tmp_path, stocks, limits, said):
    keys = years_of(lake, stocks)
    with pytest.raises(GroupError) as caught:
        through(lake, keys, RANKS, tmp_path, **limits)
    assert not list((tmp_path / "jobs").iterdir())                               # nor is anything left of what it wrote
    for e in (caught.value, pickle.loads(pickle.dumps(caught.value))):
        assert e.too_long and str(e) == TOO_LONG and "may be right" in str(e) and "history is too long" in str(e)
        assert stopped(e).startswith("OutputLimit: ") and said in stopped(e)

    def again():
        raise caught.value

    with pytest.raises(NotFinished, match="the history is too long for them"):
        twice(again)
    # a formula that fails is its own fault
    with pytest.raises(GroupError) as caught:
        through(lake, keys, formulas("s.sample_part + 1"), tmp_path)
    assert not caught.value.too_long and stopped(caught.value) is None and str(caught.value) != TOO_LONG


def _link(folder):
    (folder / "scores_1.npy").rename(folder.parent / "elsewhere.npy")
    (folder / "scores_1.npy").symlink_to(folder.parent / "elsewhere.npy")


def _folder(folder):
    (folder / "scores_1.npy").unlink()
    (folder / "scores_1.npy").mkdir()


@pytest.mark.parametrize("spoil", [
    lambda f: (f / "scores_1.npy").unlink(), lambda f: np.save(f / "scores_2.npy", np.ones((2, 4))), lambda f: (f / "daily.npy").write_bytes(b""),
    lambda f: (f / "scores_1.npy").rename(f / "scores_01.npy"), lambda f: (f / ".hidden").write_bytes(b""),
    lambda f: np.save(f / "scores_1.npy", np.ones((3, 2))), lambda f: np.save(f / "scores_1.npy", np.ones((2, 4))),
    lambda f: np.save(f / "scores_1.npy", np.ones(12)), lambda f: np.save(f / "scores_1.npy", np.ones((3, 4), np.float32)),
    lambda f: np.save(f / "scores_1.npy", np.ones((3, 4), object)), lambda f: (f / "scores_1.npy").write_bytes(b"no array"),
    lambda f: (f / "scores_1.npy").write_bytes(b"x" * 10_000), _link, _folder])
def test_the_runner_takes_exactly_the_files_it_expects(tmp_path, spoil):
    (folder := tmp_path / "output").mkdir()
    (folder / "result.json").write_text('{"ok": true}')
    shapes = [(2, 4), (3, 4)]
    for i, shape in enumerate(shapes):
        np.save(folder / f"scores_{i}.npy", np.full(shape, i + .5))
    good = _validate("stock_group", {"ok": True}, folder, 5, shapes)
    assert good.ok and [a.shape for a in good.arrays.values()] == shapes and list(good.arrays) == ["scores_0", "scores_1"]
    spoil(folder)
    with pytest.raises(_BadOutput):
        _validate("stock_group", {"ok": True}, folder, 5, shapes)


# ---------- what a stock did next ----------

def block(storage, days, truth, longest=10):
    keys = days.astype(np.int64)
    ids = np.sort(truth["ids"])
    years = ranking._Years(storage, load_index_document(storage)[0], keys, ids)
    return ranking._Block(years, 0, len(days), ids, np.ones((len(days), len(ids)), bool), longest)


def test_returns_hold_dividends_and_end_in_cash_when_a_stock_is_gone(lake):
    days = sessions(1)[:120]
    truth = made_up(lake, days, 6, 4)
    rows = truth["rows"]
    rows["dividend"][50, 0] = 0.02                                            # inside the window of day 45
    rows["dividend"][56, 1] = 0.05                                            # on the day it is sold, before the open
    rows["reason"][50, 2] = stock_table.REASONS.index("suspected_split")
    rows["close_return"][20:51, 3] = np.expm1(-0.05)                          # and then it is gone
    rows["close_return"][50:, 4] = 0.0
    there = np.ones(rows.shape, bool)
    there[51:, 3:5] = False
    there[46, 5] = False
    other = LocalStorage(lake.root.parent / "other")
    write_year(other, rows[there])
    b, h, t = block(other, days, truth), 10, 45
    order = np.argsort(truth["ids"])
    value, why = ranking._returns(b, h, 0.30)
    got = dict(zip(order, value[t]))
    r, day, night = (rows[f].astype(float) for f in ("close_return", "intraday_return", "overnight_return"))

    def held(i, paid=()):
        out = 1 + day[46, i]
        for d in range(47, 56):
            out *= 1 + r[d, i] + dict(paid).get(d, 0)
        return out * (1 + night[56, i] + dict(paid).get(56, 0)) - 1

    assert got[0] == pytest.approx(held(0, [(50, 0.02)])) and got[1] == pytest.approx(held(1, [(56, 0.05)]))
    assert np.isnan(got[2]) and np.isnan(got[5])
    last = (1 + day[46, 3]) * np.prod(1 + r[47:51, 3])
    assert got[3] == pytest.approx(last * 0.7 - 1)                            # it had lost more than half
    assert got[4] == pytest.approx((1 + day[46, 4]) * np.prod(1 + r[47:51, 4]) - 1)
    counts = {k: [int(i) for i in order[np.flatnonzero(v[t])]] for k, v in why.items()}
    assert {k: sorted(v) for k, v in counts.items()} == {"flagged": [2], "not_traded_next_day": [5], "vanished": [3, 4], "vanished_after_a_fall": [3]}
    assert np.isnan(value[len(days) - h - 1:]).all()                          # windows that the data does not hold


def test_a_split_is_no_change_in_volume(lake):
    days = sessions(1)[:80]
    truth = made_up(lake, days, 3, 4)
    b = block(lake, days, truth)
    rows = {k: v.copy() for k, v in b.rows.items()}
    plain, _ = b.volume(b.t + 1, b.t + 11)
    rows["close"][40:, 1] /= 4
    rows["volume"][40:, 1] *= 4
    split = block(lake, days, truth)
    split.rows, split.close = rows, np.log(rows["close"])
    got, _ = split.volume(split.t + 1, split.t + 11)
    assert np.allclose(got[:69], plain[:69], rtol=1e-4)
    assert (split.rows["volume"][45, 1] / b.rows["volume"][45, 1]) == 4


def test_only_stocks_that_cost_and_trade_enough_take_part(lake):
    days = sessions(1)[:60]
    truth = made_up(lake, days, 60, 4)
    b = block(lake, days, truth)
    b.rows["close"][:, 0] = 4.99
    b.rows["traded_value"][:, 1] = 1.9e6
    b.rows["traded_value"][:, 2:] = 2e6
    b.rows["traded_value"][30:, 3] = 1e6
    part = b.eligible(RULES)
    assert not part[:, :2].any() and not part[:10].any() and part[11:, 4:].all()
    assert part[38, 3] and not part[39, 3]                                    # ten of the last twenty sessions are no more than half


# ---------- the daily return of the best stocks ----------

ANY = {**RULES, "least_close": 0.0, "least_traded_value": 0.0, "least_stocks": 30}


def daily_returns(storage, scores, *held, **rules):
    daily = ranking.DailyReturns(len(scores.keys), held, {**ANY, **rules})
    labels = [str(d) for d in scores.keys.astype("datetime64[D]")]
    ranking.measure(storage, load_index_document(storage)[1], scores, [f"return_{max(held)}"], ANY, labels, daily=daily, samples=20)
    return {h: daily.table(h) for h in held}


def broken(rows, there):
    """Dividends, doubtful returns, missing sessions, and stocks that fall and are gone, or come back."""
    rng = np.random.default_rng(1)
    rows["dividend"] = np.where(rng.random(rows.shape) < 0.01, 0.02, 0)
    rows["reason"][1:][rng.random((len(rows) - 1, rows.shape[1])) < 0.01] = stock_table.REASONS.index("suspected_split")
    there &= rng.random(there.shape) > 0.02
    rows["close_return"][240:260, :6] = np.expm1(-0.05)
    there[260:, :3] = False
    there[260:263, 3:6] = False


def test_one_days_picks_earn_what_the_measurement_says_they_do(lake):
    days = sessions(1)[:120]
    truth = made_up(lake, days, 45, 4, change=lambda rows, there: rows["dividend"].__setitem__(slice(None), 0.001))
    values = np.full((len(days), 45), np.nan)
    values[60] = np.random.default_rng(3).normal(size=45)
    scores = scored(lake, days, truth, values)
    b = block(lake, days, truth, 20)
    order = np.argsort(truth["ids"])
    for h in (3, 20):
        table = daily_returns(lake, scores, h)[h]
        assert np.isfinite(table).all(axis=1).nonzero()[0].tolist() == list(range(61, 60 + h + 2))
        earned, best = ranking._returns(b, h, 0.30)[0][60], np.argsort(-values[60, order])
        assert np.nanprod(1 + table, axis=0) - 1 == pytest.approx([*(earned[best[:k]].mean() for k in (5, 10, 20, 30)), earned.mean()])


def test_the_daily_returns_are_those_of_the_parts_in_hand_and_never_know_what_comes_later(lake):
    days = sessions(2)
    truth = made_up(lake, days, 45, 6, change=broken)
    values = persistent(np.random.default_rng(2), (len(days), 45), 0.9)
    values[300] = np.nan                                                      # no picks on this day
    kept, rows = broken_there(days, truth), truth["rows"]
    scores = scored(lake, days, truth, np.where(kept, values, np.nan))
    held = daily_returns(lake, scores, 3, 5)

    # the same by hand, one stock after another
    sound = kept & (rows["reason"] == 0) & np.isfinite(rows["close_return"])
    change, day, night, paid = (rows[f].astype(float) for f in ("close_return", "intraday_return", "overnight_return", "dividend"))
    size = np.cumsum(np.where(sound, np.log1p(np.where(sound, change + paid, 0)), 0), axis=0)

    def worth(t, i, h, d):
        """One dollar put into stock i at the open after day t, at the close of day d (at the open of the day it is sold)."""
        out = 1 + day[t + 1, i]
        for e in range(t + 2, d + 1):
            if sound[e, i]:
                out *= 1 + (night if e == t + h + 1 else change)[e, i] + paid[e, i]
        if not kept[d, i]:
            last = max(e for e in range(d) if kept[e, i])
            if size[last, i] - (size[last - 63, i] if last >= 63 else 0) < np.log(0.5):
                out *= 0.7
        return out

    order = np.argsort(truth["ids"])                                          # equal scores never happen here
    for h in (3, 5):
        for d in (12, 150, 259, 260, 261, 264, 265, 268, 301, 305, 400, len(days) - 1):
            gains = []
            for t in range(max(10, d - h - 1), d):
                stocks = [i for i in order if kept[t, i] and sound[t + 1, i] and np.isfinite(values[t, i])]
                if len(stocks) < 30:
                    continue
                stocks.sort(key=lambda i: -values[t, i])
                now, before = (np.array([worth(t, i, h, e) if e > t else 1.0 for i in stocks]) for e in (d, d - 1))
                gains.append([now[:k].mean() / before[:k].mean() - 1 for k in (5, 10, 20, 30, None)])
            assert held[h][d] == pytest.approx(np.mean(gains, axis=0), abs=1e-6), (h, d)

    for end in (262, 400):                                                    # the same numbers with the later days not there
        short = ranking.Scores(scores.keys[:end], scores.values[:end], [(a, min(b, end), ids) for a, b, ids in scores.blocks if a < end])
        for h, table in daily_returns(lake, short, 3, 5).items():
            assert np.allclose(table, held[h][:end], rtol=0, atol=1e-12, equal_nan=True)


def test_too_few_stocks_for_a_pick_give_no_number_and_no_error(lake):
    days = sessions(1)[:60]
    truth = made_up(lake, days, 20, 4)
    assert np.isnan(daily_returns(lake, scored(lake, days, truth, truth["q"]), 3)[3]).all()


def test_picks_that_are_worth_nothing_have_lost_it_once_and_are_then_left_out(lake):
    days = sessions(1)[:150]

    def gone(rows, there):
        """The five best fall, are not seen for three days, and come back."""
        rows["close_return"][80:100, :5] = np.expm1(-0.05)
        there[100:103, :5] = False

    truth = made_up(lake, days, 45, 4, change=gone)
    values = np.tile(-np.arange(45.0), (len(days), 1))
    values[100:103, :5] = np.nan
    table = daily_returns(lake, scored(lake, days, truth, values), 5, vanished_loss=1.0)[5]
    assert np.isfinite(table[12:]).all()
    # five parts lose all on the first day, beside the one just bought, and none of them counts after it
    assert table[100, 0] == pytest.approx(-5 / 6, abs=0.02) and table[100, 4] > -0.15
    assert (table[12:100] > -0.1).all() and (np.abs(table[101:]) < 0.1)[:, 0].all()


def broken_there(days, truth):
    there = np.arange(len(days))[:, None] < truth["last"]
    broken(truth["rows"].copy(), there)
    return there


# ---------- the order, and how sure it is ----------

def test_gaps_keep_their_place_in_the_range_and_without_one_nothing_changes():
    rng = np.random.default_rng(3)
    daily = np.convolve(rng.normal(size=1200), np.ones(5) / 5, "valid")[:1000] * 0.1
    whole = groups.date_range(daily, 5)
    assert groups.date_range(np.r_[np.nan, daily, np.nan, np.nan], 5) == whole
    n, block = len(daily), 10                                                 # as it was worked out before days could be missing
    starts = np.random.default_rng(groups.BOOTSTRAP_SEED).integers(0, n - block + 1, size=(1000, 100))
    total = np.concatenate(([0.0], np.cumsum(daily)))
    means = (total[starts + block] - total[starts]).sum(axis=1) / n - daily.mean()
    low, high = np.quantile(groups.widening(n, 5, block) * means, [.05, .95])
    assert whole == [daily.mean() + low, daily.mean() + high]
    half = np.where(np.arange(1000) // 50 % 2, daily, np.nan)
    wider = groups.date_range(half, 5)
    assert np.diff(wider) > 1.2 * np.diff(whole)
    assert groups.date_range(np.where(np.arange(1000) < 12, daily, np.nan), 5) is None
    assert groups.date_range(np.full(50, np.nan), 5) is None


def test_a_planted_order_shows_on_the_days_it_holds_and_what_it_earns(lake):
    days = sessions(3)
    truth = made_up(lake, days, 120, 5, edge=0.0015)
    other = np.arange(len(days)) % 120 < 60
    values = np.where(other[:, None], truth["q"], persistent(np.random.default_rng(1), truth["q"].shape, 0.9))
    out = measured(lake, scored(lake, days, truth, values), ["return_5"], when=np.where(np.arange(len(days)) < 20, np.nan, other))["return_5"]
    rest = out["other_days"]
    assert out["rank_correlation_range_90"][0] > 0.05 and abs(rest["rank_correlation"]) < 0.04
    assert out["fifths"] == sorted(out["fifths"]) and out["best"]["5"] > out["best"]["30"] > 0
    assert 0 < out["ten_best_picks"]["share_of_gain"] < 1 and out["days_chosen"] == other[20:].sum()
    assert 0 < out["best_30_replaced"]["next_day"] < out["best_30_replaced"]["over_the_horizon"] < 1
    assert out["usable_bars"] + rest["usable_bars"] <= len(days) - 20
    assert [p["period"] for p in out["stability"]["periods"]] == ["2001", "2002", "2003"]
    assert out["independent_observations"] == pytest.approx(out["usable_bars"] / 5, rel=0.05)


def test_fewer_stocks_than_needed_is_no_day(lake):
    days = sessions(1)[:100]
    truth = made_up(lake, days, 60, 5)
    values = truth["q"].copy()
    values[:, 45:] = np.nan
    assert measured(lake, scored(lake, days, truth, values), ["return_5"])["return_5"]["usable_bars"] == 0
    assert measured(lake, scored(lake, days, truth, values), ["return_5"], least_stocks=40)["return_5"]["usable_bars"] > 50


def test_two_scores_are_alike_by_the_order_they_give(lake):
    days = sessions(1)[:200]
    truth = made_up(lake, days, 80, 5)
    one, same, turned, other = (ranking.order(scored(lake, days, truth, v)) for v in (
        truth["q"], np.exp(truth["q"]), -truth["q"], persistent(np.random.default_rng(1), truth["q"].shape, 0.9)))
    assert one.shape == ranking.order_shape(scored(lake, days, truth, truth["q"])) == (20, 80)
    assert ranking.alike(one, same)["rank_correlation"] == pytest.approx(1)
    assert ranking.alike(one, turned)["rank_correlation"] == pytest.approx(-1, abs=1e-3)
    assert abs(ranking.alike(one, other)["rank_correlation"]) < 0.2
    when = np.arange(200) < 50
    assert ranking.alike(one, same, when.astype(float)) | {"rank_correlation": 0} == {
        "rank_correlation": 0, "share_of_this": 1.0, "share_of_other": 0.25}
    assert ranking.alike(one, same, when.astype(float), (~when).astype(float))["rank_correlation"] is None


def test_the_rules_are_checked():
    assert ranking.check_rules(None) == ranking.check_rules(False) == {}
    assert ranking.check_rules(True) == ranking.check_rules({}) == RULES and ranking.check_rules({"least_close": 3}) == {**RULES, "least_close": 3.0}
    for bad in (3, {"least": 3}, {"least_stocks": 20}, {"least_stocks": 50.0}, {"vanished_loss": 1.5}, {"least_close": True}):
        with pytest.raises(ValueError):
            ranking.check_rules(bad)
