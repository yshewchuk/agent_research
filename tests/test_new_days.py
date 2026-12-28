"""Registered signals on new days. The hard part: nothing of the days that are held back may come out."""
import json
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine import cli
from engine.ranking import evidence, new_days
from engine.ranking.new_days import Refused, measure, report, since
from engine.sandbox.market import FIELDS, MarketData
from engine.sessions import sessions_between
from paperkit import SEEN, World, bars

TODAY = date(2026, 12, 18)
START = date(2026, 9, 1)
REGISTERED = "2026-06-03T15:00:00+00:00"
# reads its own day only, so that no earlier price may change its value
OWN_DAY = "def signal(data):\n    return data.series('AAA', 'close') / data.series('AAA', 'open')\n"
TELLS = ("def signal(data):\n    c = data.series('AAA', 'close')\n    raise ValueError('held back: ' + ' '.join(map(str, c.tail(90))))\n")
ORDER = {"rank_correlation": 0.05, "rank_correlation_range_90": [0.01, 0.09], "usable_bars": 1600}


def made_bars() -> pd.DataFrame:
    """The made-up store's bars, with a volume that changes from day to day."""
    frame = bars(TODAY)
    frame["volume"] = np.round(1e6 * np.exp(np.random.default_rng(9).normal(0, 0.3, len(frame))))
    return frame


@pytest.fixture
def world(tmp_path, monkeypatch):
    w = World(tmp_path / "inst", monkeypatch)
    w.store(TODAY, made_bars())
    monkeypatch.setattr("engine.runs.runner_for", lambda inst: w.runner)
    monkeypatch.setattr("engine.ledger.now_utc", lambda: REGISTERED)
    return w


def register(w, code=OWN_DAY, kind="forward_return", horizon=1, registered=REGISTERED, **more):
    run = "run-made-up"
    if run not in {r["id"] for r in w.ledger.runs()}:
        w.ledger.write_run({"id": run, "role": "finder", "store": "curated", "store_kind": "real", "cap": SEEN.isoformat(), "status": "ended"})
    w.monkeypatch.setattr("engine.ledger.now_utc", lambda: registered)
    return w.ledger.write_signal({"title": "made up", "store": "curated", "seen_through": SEEN.isoformat(), "run": run,
                                  "outcome": {"kind": kind, "symbol": "AAA", "horizon": horizon},
                                  "measurements": dict(ORDER), **more}, code)["signal_id"]


def set_start(w, day):
    f = w.inst.config_dir / "data.yaml"
    text = "\n".join(line for line in f.read_text().splitlines() if not line.startswith("new_days_from"))
    f.write_text(text + ("" if day is None else f"\nnew_days_from: {day}") + "\n")


def everything(w, found, capsys):
    """All that anyone could read of a run: the page, what is kept, the ledger's history, stdout and stderr."""
    page = "\n".join(report(found, {c["signal_id"]: c for c in w.ledger.signals()}))
    kept = "".join(f.read_text() for f in sorted((w.ledger.path / "new_days").glob("*")))
    said = capsys.readouterr()
    return page + kept + "\n".join(w.ledger.commit_messages()) + said.out + said.err


# ---------- what is refused ----------

@pytest.mark.parametrize("day", [None, SEEN.isoformat(), (SEEN - timedelta(days=400)).isoformat()])
def test_nothing_runs_without_a_start_or_with_one_that_is_held_back(world, day, monkeypatch):
    register(world)
    set_start(world, day)
    monkeypatch.setattr(evidence, "rebuilt", lambda *a, **k: pytest.fail("it read data"))
    with pytest.raises(Refused, match="new_days_from"):
        new_days.new_days(world.inst, TODAY)
    assert not (world.ledger.path / "new_days").exists()


def test_a_start_inside_a_final_test_is_refused(world):
    register(world)
    set_start(world, START)
    (world.inst.config_dir / "evaluation.yaml").write_text(
        (world.inst.config_dir / "evaluation.yaml").read_text().replace("holdout_last_day:", f"holdout_last_day: {START} #"))
    with pytest.raises(Refused, match="held back for final tests"):
        new_days.new_days(world.inst, TODAY)


def test_a_start_inside_a_recorded_test_is_refused_and_a_made_up_stores_day_numbers_are_passed_over(world, monkeypatch):
    set_start(world, START)
    monkeypatch.setattr(type(world.ledger), "evaluations", lambda self, sid=None: [{"holdout": {"last_day": 912}}, {"holdout": None}])
    cap = date(2020, 1, 1)
    assert new_days.start_of(world.inst, world.ledger, cap) == START
    monkeypatch.setattr(type(world.ledger), "evaluations", lambda self, sid=None: [{"holdout": {"last_day": START.isoformat()}}])
    with pytest.raises(Refused):
        new_days.start_of(world.inst, world.ledger, cap)


# ---------- nothing held back comes out ----------

def spoiled(frame: pd.DataFrame, first: date, last: date) -> pd.DataFrame:
    """The same bars with wild prices from `first` to the day before `last`."""
    out, rng = frame.copy(), np.random.default_rng(5)
    hit = (out["date"] >= first) & (out["date"] < last)
    for name in ("open", "high", "low", "close", "vwap"):
        if name in out:
            out.loc[hit, name] = np.round(out.loc[hit, name] * np.exp(rng.normal(0, 0.6, hit.sum())), 2)
    out.loc[hit, "volume"] = out.loc[hit, "volume"] * 50
    return out


@pytest.mark.parametrize("kind", ["forward_return", "forward_volatility", "forward_volume"])
def test_wild_prices_on_every_held_back_day_change_nothing(world, kind, capsys):
    register(world, kind=kind, horizon=5)
    set_start(world, START)
    before = new_days.new_days(world.inst, TODAY)
    assert before.rows and before.rows[0]["first_day"] == START.isoformat() and before.rows[0]["days"] > 60
    world.store(TODAY, spoiled(made_bars(), SEEN + timedelta(days=1), START))
    after = new_days.new_days(world.inst, TODAY)
    assert json.dumps(before.rows) == json.dumps(after.rows) and repr(before.groups) == repr(after.groups)


def test_the_first_day_that_counts_is_the_start_itself_and_no_day_before(world):
    register(world)
    set_start(world, START)
    first = new_days.new_days(world.inst, TODAY).rows[0]
    world.store(TODAY, spoiled(made_bars(), START, START + timedelta(days=1)))              # the start's own bar
    assert new_days.new_days(world.inst, TODAY).rows[0]["average_day"] != first["average_day"]


def test_outcomes_are_only_ever_worked_out_on_a_market_cut_at_the_start(world, monkeypatch):
    register(world), register(world, horizon=10, registered="2026-10-01T15:00:00+00:00")
    set_start(world, START)
    seen, right = [], new_days.outcome_values
    monkeypatch.setattr(new_days, "outcome_values", lambda market, spec: seen.append(market.label(0)) or right(market, spec))
    rows = new_days.new_days(world.inst, TODAY).rows
    assert seen == [START.isoformat(), "2026-10-01"] == [r["first_day"] for r in rows]       # the later of the two days


def test_a_registration_late_in_the_evening_in_new_york_counts_from_that_day(world):
    register(world, registered="2026-10-02T01:30:00+00:00")                                  # 21:30 on 1 October there
    set_start(world, START)
    assert new_days.new_days(world.inst, TODAY).rows[0]["first_day"] == "2026-10-01"


def test_a_signal_that_knew_the_held_back_years_shows_nothing(world):
    """Perfect on every held-back day and blind afterwards: a leak of one day would show."""
    peeks = ("def signal(data):\n    o = data.series('AAA', 'open')\n    x = (o.shift(-2) / o.shift(-1) - 1).fillna(0.0)\n"
             f"    noise = pd.Series(np.random.default_rng(3).normal(size=len(o)), index=o.index)\n"
             f"    return x.where(data.days < pd.Timestamp('{START}'), noise)\n")
    register(world, peeks)
    set_start(world, START)
    row = new_days.new_days(world.inst, TODAY).rows[0]
    assert row["range_90"][0] < 0 < row["range_90"][1]


def test_what_failing_code_says_is_never_shown(world, capsys):
    register(world, TELLS)
    good = register(world)
    set_start(world, START)

    def run(entry, code, data, tag="", limits=None, group=None):
        from engine.runner import JobResult
        try:
            return right(entry, code, data, tag, limits, group)
        except ValueError as e:
            return JobResult(False, error={"type": "ValueError", "message": str(e), "line": 3})

    right = world.runner.run
    world.runner.run = run
    found = new_days.new_days(world.inst, TODAY)
    assert [r["signal_id"] for r in found.rows] == [good] and len(found.failed) == 1
    text = everything(world, found, capsys)
    prices = made_bars().query("ticker == 'AAA'").set_index("date")["close"]
    assert "held back:" not in text and "could not be computed" in text
    assert not [p for p in prices[(prices.index > SEEN)] if f"{p:.2f}" in text]


def test_an_error_while_measuring_gives_its_kind_and_not_its_words(world, monkeypatch, capsys):
    register(world)
    set_start(world, START)
    monkeypatch.setattr(new_days, "measure", lambda *a: (_ for _ in ()).throw(ValueError("close was 123.45")))
    found = new_days.new_days(world.inst, TODAY)
    text = everything(world, found, capsys)
    assert "123.45" not in text and "could not be measured (ValueError)" in text and not found.rows


# ---------- what is kept, and who sees it ----------

def test_one_summary_row_a_signal_for_each_run_and_no_daily_values(world, capsys):
    ids = [register(world), register(world, horizon=5), register(world, kind="forward_volatility", horizon=5)]
    cards = [world.ledger.read_signal(i) for i in ids]
    set_start(world, START)
    for n in (1, 2):
        assert new_days.new_days(world.inst, TODAY).kept == f"new_days/{n:04d}.jsonl"
    rows = [json.loads(line) for line in (world.ledger.path / "new_days" / "0002.jsonl").read_text().splitlines()]
    assert [r["signal_id"] for r in rows] == ids
    for row in rows:
        assert set(row) == {"signal_id", "outcome", "first_day", "last_day", "days", "average_day", "range_90", "ranked", "written"}
        assert row["range_90"] is None or len(row["range_90"]) == 2
    assert [world.ledger.read_signal(i) for i in ids] == cards                               # no card has changed


def test_no_agent_tool_or_prompt_knows_of_it():
    engine = Path(new_days.__file__).parents[1]
    for file in [*(engine / "tools").rglob("*.py"), *(engine / "agents").rglob("*.py"), *(engine.parent / "templates" / "roles").rglob("*")]:
        if file.is_file():
            assert "new_days" not in file.read_text(errors="ignore") and "new-days" not in file.read_text(errors="ignore"), file


def test_the_command(world, capsys, monkeypatch):
    register(world)
    assert cli.main(["signals", "new-days", "--instance", str(world.inst.path)]) == 1
    assert "Not run: new_days_from is not set" in capsys.readouterr().out
    set_start(world, START)
    assert cli.main(["signals", "new-days", "--instance", str(world.inst.path)]) == 0
    out = capsys.readouterr().out
    assert "ranked high" in out and "One by one, for the record only" in out and "a lucky one in 50%" in out


def test_with_no_new_days_yet_it_says_so_and_keeps_nothing(world):
    register(world)
    set_start(world, TODAY + timedelta(days=30))
    found = new_days.new_days(world.inst, TODAY)
    assert not found.rows and "No signal has 10 days" in "\n".join(report(found, {}))
    assert not (world.ledger.path / "new_days").exists()


# ---------- the measurement ----------

def market_of(closes_and_opens, days):
    o, c = closes_and_opens
    keys = np.array([(d - date(1970, 1, 1)).days for d in days])
    arrays = {f: (o if f.endswith("open") else np.full_like(c, 1e6) if "volume" in f else np.zeros_like(c) if f == "dividend" else c)[:, None]
              for f in FIELDS}
    return MarketData(keys, True, ["AAA"], arrays)


DAYS = sessions_between(date(2020, 1, 2), date(2024, 12, 20))


def card(horizon, kind="forward_return", **outcome):
    return {"signal_id": "sig-0001", "seen_through": "2023-12-29", "measurements": {**ORDER, "high_low": {
        "mean_difference": 0.01, "mean_difference_range_90": [0.001, 0.02]}}, "outcome": {"kind": kind, "symbol": "AAA", "horizon": horizon, **outcome}}


def tried(seed, horizon, start, effect=0.0, **outcome):
    """A slow signal made of past prices, which leans below zero when set against its own stretch."""
    rng = np.random.default_rng(seed)
    n = len(DAYS)
    move = rng.normal(0.0002, 0.01, n)
    push = np.zeros(n)
    for t in range(1, n):
        push[t] = 0.98 * push[t - 1] + rng.normal()
    push /= push.std()
    move[1:] += effect * push[:-1]
    close = 100 * np.exp(np.cumsum(move))
    opens = np.concatenate(([100.0], close[:-1]))
    slow = pd.Series(close).pct_change(60).fillna(0.0).to_numpy()
    return measure(card(horizon, **outcome), market_of((opens, close), DAYS), push if effect else slow, start)


@pytest.mark.parametrize("horizon,claim", [(1, None), (5, None), (5, "payoff")])
def test_a_lucky_signal_is_told_from_luck_about_one_time_in_ten_and_does_not_lean(horizon, claim):
    start, outside, means = date(2024, 7, 1), 0, []
    calendar = np.array([(d - date(1970, 1, 1)).days for d in DAYS])
    more = {"claim": claim} if claim else {}
    for seed in range(400):
        m = tried(seed, horizon, start, **more)
        if m is None:                                   # a payoff signal that was on neither of its sides
            continue
        mean, half = new_days.together([m], calendar)
        outside += abs(mean) > half
        means.append(mean)
    assert len(means) > 300 and 0.05 < outside / len(means) < 0.16
    assert abs(np.mean(means)) < 3 * np.std(means) / math.sqrt(len(means))


def test_many_signals_that_move_together_are_no_more_certain_than_one_and_a_real_group_is_seen():
    calendar = np.array([(d - date(1970, 1, 1)).days for d in DAYS])
    start = date(2024, 3, 1)
    one = tried(1, 5, start)
    assert new_days.together([one] * 30, calendar) == pytest.approx(new_days.together([one], calendar))
    lucky = [tried(s, 5, start) for s in range(40)]
    real = [tried(s, 5, start, effect=0.0015) for s in range(40)]
    mean, half = new_days.together(lucky, calendar)
    assert abs(mean) < 2 * half and half < new_days.together(lucky[:1], calendar)[1] / 3
    mean, half = new_days.together(real, calendar)
    assert mean > half


def test_too_few_days_give_no_figure_or_no_range():
    calendar = np.array([(d - date(1970, 1, 1)).days for d in DAYS])
    assert tried(1, 5, date(2024, 12, 9)) is None and tried(1, 5, date(2025, 3, 3)) is None
    short = tried(1, 5, date(2024, 11, 20))
    assert new_days.together([short], calendar)[1] is None


def test_the_market_is_cut_at_the_start():
    market = market_of((np.arange(1.0, len(DAYS) + 1), np.arange(1.0, len(DAYS) + 1)), DAYS)
    saturday = date(2024, 9, 7)
    first, new = since(market, saturday)
    assert new.label(0) == "2024-09-09" and len(new) == len(DAYS) - first
    assert all(len(v) == len(new) for v in new.arrays.values())
