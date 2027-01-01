"""Paper trading (engine/paper.py, engine/paper_page.py), on made-up funds with real session dates."""
from __future__ import annotations

import json
import multiprocessing
import os
import signal
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from engine import cli, paper, paper_page
from engine.ledger import Ledger
from engine.sessions import closes, last_completed, next_session, opens, sessions_between
from engine.sim.accounting import build_inputs, simulate
from engine.sim.decisions import InProcessSource
from tests.paperkit import (CASH, FIRST, FUNDS, HOLD, HOLDOUT, START, SWITCH, World, bars, closes_of, revised,
                            timeless)
from tests.stores import made_up_entry
from tests.synth import two_fund_market

GROUP = '''def signal(data):
    return data.frame("close", ["AAA", "BBB", "CCC"]).pct_change(5)
'''
BEST = '''PARAMS = {"weight": 0.9}
SIGNALS = ["sig-0002"]
def decide(data, state, params):
    today = {fund: state.signal(f"sig-0002:{fund}").iloc[-1] for fund in ["AAA", "BBB", "CCC"]}
    return {max(today, key=today.get): params["weight"]}
'''


@pytest.fixture
def world(tmp_path, monkeypatch):
    return World(tmp_path / "instance", monkeypatch)


def three(world):
    """A strategy that trades on a signal and on its own memory, one that holds, one that ranks a group."""
    world.signal()
    world.signal(GROUP, {"kind": "forward_group_return", "symbols": ["AAA", "BBB", "CCC"], "horizon": 1})
    return [world.strategy(code) for code in (SWITCH, HOLD, BEST)]


def days_from(count: int, start=START) -> list[date]:
    return sessions_between(start, start + timedelta(days=2 * count + 10))[:count]


# ---------- the calendar ----------

def test_sessions_know_holidays_and_early_closes():
    assert next_session(date(2026, 2, 13)) == date(2026, 2, 17)          # over a weekend and a holiday
    assert date(2026, 11, 26) not in sessions_between(date(2026, 11, 20), date(2026, 11, 30))
    early = date(2026, 11, 27)
    assert closes(early).astimezone(timezone.utc) == datetime(2026, 11, 27, 18, 0, tzinfo=timezone.utc)
    assert last_completed(datetime(2026, 11, 27, 18, 0, tzinfo=timezone.utc)) == early
    assert last_completed(datetime(2026, 11, 27, 17, 59, tzinfo=timezone.utc)) == date(2026, 11, 25)
    assert opens(date(2026, 7, 1)).astimezone(timezone.utc).hour == 13 and opens(date(2026, 1, 5)).astimezone(
        timezone.utc).hour == 14                                          # summer and winter time


# ---------- the record ----------

def test_day_by_day_equals_all_at_once(tmp_path, monkeypatch):
    """60 sessions with a dividend, a split and a fund without a bar among them."""
    sessions = days_from(60)
    frame = revised(bars(sessions[-1]), "BBB", sessions[20])
    events = {"dividends": [("AAA", sessions[10], 0.4)], "splits": [("BBB", sessions[30], 1, 2)]}
    daily, once = World(tmp_path / "daily", monkeypatch), World(tmp_path / "once", monkeypatch)
    names = three(daily)
    assert three(once) == names
    for day in sessions:
        assert not any(o.failed for o in daily.evening(day, frame, **events))
    once.evening(sessions[-1], frame, **events)
    assert {k: v for k, v in timeless(daily.files()).items() if "/notes/" not in k} == timeless(once.files())
    for sid in names:
        record = daily.record(sid)
        assert [d["day"] for d in record.days] == [d.isoformat() for d in sessions]
        assert all(d["adjustment"] == 0 for d in record.days)
        # each waited an evening for the bar of BBB that never came, and nothing else was noted
        assert [d["day"] for d in record.days if not d["in_time"]] == [str(sessions[20])]
        assert [n["kind"] for n in record.notes] == ["problem"]
        assert [d["in_time"] for d in once.record(sid).days] == [False] * 59 + [True]
    assert len({len(d["fills"]) for d in daily.record(names[0]).days}) > 1      # it really trades


def test_old_paper_accounts_keep_dividends_in_cash_on_replay(world, monkeypatch):
    sessions = days_from(30)
    frame = bars(sessions[-1])
    events = {"dividends": [("CCC", sessions[5], 2.0)]}
    older = world.strategy(HOLD)
    opened = paper._Update.opened

    def legacy(*args):
        account = opened(*args)
        del account["reinvest_dividends"]
        return account

    with monkeypatch.context() as patch:
        patch.setattr(paper._Update, "opened", legacy)
        world.evening(sessions[24], frame, **events)
    before = world.record(older).days
    newer = world.strategy(CASH)
    world.evening(sessions[-1], frame, **events)
    old, new = world.record(older), world.record(newer)
    assert old.days[:25] == before and new.account["reinvest_dividends"]
    assert old.days[25]["comparisons"]["buy_and_hold"]["adjustment"] == 0
    values = [[d["comparisons"]["buy_and_hold"]["equity"] for d in r.days] for r in (old, new)]
    assert values[0][:22] == values[1][:22] and values[0][22:] != values[1][22:]


def test_no_look_ahead(tmp_path, monkeypatch):
    sessions = days_from(30)
    cut = sessions[17]
    frame = bars(sessions[-1])
    changed = frame.copy()
    later = changed["date"] > cut
    changed.loc[later, ["open", "high", "low", "close", "vwap"]] *= 1.7
    changed.loc[later, "volume"] *= 3
    worlds = []
    for name, data in (("one", frame), ("two", changed)):
        world = World(tmp_path / name, monkeypatch)
        three(world)
        world.evening(sessions[-1], data)
        worlds.append(world.files())
    split = {f: worlds[0][f] == worlds[1][f] for f in worlds[0]}
    for name, same in split.items():
        day = name.split("/")[-1].removesuffix(".json")
        assert same == (day == "account" or date.fromisoformat(day) <= cut), name


def test_a_second_update_adds_nothing(world):
    three(world)
    end = days_from(5)[-1]
    world.evening(end)
    before, commits = world.files(), world.ledger.commit_count()
    outcomes = world.update()
    assert [o.text for o in outcomes] == [f"nothing to add, recorded through {end}"] * 3
    assert world.files() == before and world.ledger.commit_count() == commits


def test_each_record_says_when_it_was_written(world):
    world.strategy(HOLD)
    world.store(START)
    world.now = opens(next_session(START)) - timedelta(seconds=1)
    world.update()
    second = next_session(START)
    world.store(second)
    world.now = opens(next_session(second))
    world.update()
    one, two = world.record().days
    assert one["in_time"] and not two["in_time"]
    assert one["next_open"] == "2026-02-03T14:30:00Z" and one["written"] == "2026-02-03T14:29:59Z"
    assert one["checksum"] == world.ledger.read_strategy("str-0001")["checksum"]


# ---------- nothing is rewritten ----------

def test_a_revised_price_changes_no_record(world):
    names = three(world)
    sessions = days_from(12)
    frame = bars(sessions[-1])
    world.evening(sessions[7], frame)
    before = world.files()
    frame = revised(frame, "AAA", sessions[4], close=61.0)
    assert not any(o.failed for o in world.evening(sessions[9], frame))
    after = world.files()
    assert {k: after[k] for k in before} == before
    for sid in names:
        note, = world.record(sid).notes
        assert note["kind"] == "revision" and note["through"] == sessions[7].isoformat()
        assert {"day": sessions[4].isoformat(), "what": "AAA close", "was": closes_of(sessions[-1])["AAA"][
            len(sessions_between(FIRST, sessions[4])) - 1], "now": 61.0} in note["changes"]
    # the note is made once, and the days go on
    world.evening(sessions[11], frame)
    assert all(len(world.record(sid).notes) == 1 and len(world.record(sid).days) == 12 for sid in names)
    assert "Revised data" in world.page() and "data revised under recorded sessions" in world.page()


def _killed(folder, now, after_links: int):
    """In a process of its own: an update that is killed after creating so many files."""
    world = World(folder, pytest.MonkeyPatch())
    world.now = now
    link, count = os.link, [0]

    def dying(*args, **kwargs):
        if count[0] == after_links:
            os.kill(os.getpid(), signal.SIGKILL)
        count[0] += 1
        link(*args, **kwargs)

    paper.os.link = dying
    world.update()


@pytest.mark.parametrize("links", [0, 1, 2, 4])
def test_a_killed_update_leaves_whole_records(tmp_path, monkeypatch, links):
    world, whole = World(tmp_path / "killed", monkeypatch), World(tmp_path / "whole", monkeypatch)
    sessions = days_from(6)
    for w in (world, whole):
        w.strategy(HOLD)
        w.store(sessions[-1])
        w.at(sessions[-1])
    whole.update()
    child = multiprocessing.get_context("spawn").Process(target=_killed, args=(world.inst.path, world.now, links))
    child.start()
    child.join(100)
    assert child.exitcode == -signal.SIGKILL
    left = world.files()
    assert len(left) == links and all(json.loads(text) for text in left.values())
    world.now += timedelta(hours=1)
    assert not any(o.failed for o in world.update())
    after = world.files()
    assert {k: after[k] for k in left} == left
    assert timeless(after) == timeless(whole.files())
    assert not paper.altered(world.ledger, "str-0001") and not world.ledger._git("status", "--porcelain").strip()


def test_a_revision_seen_by_a_killed_update_is_measured_once(world):
    """Killed between the note and the new day. The next update adds the day and no second note."""
    world.strategy(HOLD)
    d = days_from(4)
    frame = flat_bars(d[-1])
    world.evening(d[2], frame)
    world.store(d[3], revised(frame, "AAA", d[1], open=101.0, high=101.5))
    world.at(d[3])
    child = multiprocessing.get_context("spawn").Process(target=_killed, args=(world.inst.path, world.now, 1))
    child.start()
    child.join(100)
    assert child.exitcode == -signal.SIGKILL
    note, = world.record().notes
    assert note["equity"]["recorded"] == 99_999 and note["equity"]["corrected"] == 99_499
    world.update()
    assert world.record().notes == [note] and world.record().days[3]["adjustment"] == -500


def _together(folder, now, barrier, results):
    world = World(folder, pytest.MonkeyPatch())
    world.now = now
    barrier.wait()
    results.put([o.failed for o in world.update()])


def test_two_updates_at_once_write_each_day_once(world):
    three(world)
    end = days_from(20)[-1]
    world.store(end)
    world.at(end)
    own = multiprocessing.get_context("spawn")
    barrier, results = own.Barrier(2), own.Queue()
    both = [own.Process(target=_together, args=(world.inst.path, world.now, barrier, results)) for _ in range(2)]
    for p in both:
        p.start()
    assert [results.get(timeout=100) for _ in both] == [[False] * 3] * 2
    for p in both:
        p.join(60)
    added = world.ledger._git("log", "--no-renames", "--format=", "--name-status", "--", "paper").split("\n")
    added = [line for line in added if line]
    assert all(line.startswith("A\t") for line in added)
    assert len(added) == len(set(added)) == 3 * 21 == len(world.files())


def test_looking_at_the_ledger_takes_no_lock_another_writer_needs(world, monkeypatch):
    world.strategy(HOLD)
    world.evening(START)
    real, asked = Ledger._git, []
    monkeypatch.setattr(Ledger, "_git", lambda ledger, *args: asked.append(args) or real(ledger, *args))
    world.page()
    paper._status(world.ledger)
    looks = [args for args in asked if "status" in args]
    assert looks and all(args[0] == "--no-optional-locks" for args in looks)


@pytest.mark.parametrize("which,content", [
    (1, b"{"), (0, b"\xff\xfe\x00"),                                              # a new file, and a recorded one
    (1, b"{}"), ("note", b"{}"), ("note", b'{"kind": "revision"}'),
    ("note", b'{"kind": []}'), ("note", b'{"kind": {}}'), ("note", b'{"kind": "other"}'),
    ("note", b'{"kind": "revision", "through": "2026-01-02", "changes": [], "equity": {}}'),
    ("note", b'{"kind": "problem", "after": null, "message": "x"}'),                # readable, but not a record
    ("account", b"{}"), ("account", b'{"start": "2026-01-02", "simulator": {}}')])  # readable, but not an account
def test_a_record_that_cannot_be_read_stops_only_its_strategy(world, which, content):
    broken, fine = world.strategy(HOLD), world.strategy(CASH)
    world.evening(START)
    second = days_from(2)[-1]
    names = {"account": "account.json", "note": "notes/0001.json"}
    file = world.ledger.path / "paper" / broken / (names.get(which) or f"days/{days_from(2)[which]}.json")
    file.parent.mkdir(exist_ok=True)
    file.write_bytes(content)
    outcomes = {o.strategy_id: o for o in world.evening(second)}
    assert outcomes[broken].failed and not outcomes[fine].failed
    text = world.page()
    assert f"{broken} is not traded on paper: its paper record cannot be read" in text and f"## {fine}" in text


@pytest.mark.parametrize("damage", ["day", "note", "signal"])
def test_damage_inside_a_record_costs_only_its_strategy_the_page(world, damage):
    """Every field is there, and one holds something the page or the ledger cannot use."""
    world.signal()
    broken, fine = world.strategy(SWITCH), world.strategy(HOLD)
    world.evening(START)
    folder = world.ledger.path / "paper" / broken
    if damage == "signal":
        card = world.ledger.path / "signals" / "sig-0001" / "card.json"
        card.write_text(json.dumps({**json.loads(card.read_text()), "code_sha256": "bad"}))
    elif damage == "day":
        file = folder / "days" / f"{START}.json"
        file.write_text(json.dumps({**json.loads(file.read_text()), "shares": None}))
        world.ledger._git("add", "-A")
        world.ledger._git("commit", "--amend", "-q", "--no-edit")           # as it was first recorded
    else:
        (folder / "notes").mkdir(exist_ok=True)
        (folder / "notes" / "0001.json").write_text(json.dumps(
            {"kind": "revision", "through": str(START), "changes": [], "equity": {}, "written": "2026-01-01"}))
    text = world.page()
    assert f"- {broken} is not " in text and f"## {broken}" not in text and f"## {fine}" in text
    outcomes = {o.strategy_id: o for o in world.evening(days_from(2)[-1])}
    assert not outcomes[fine].failed


def test_a_file_that_exists_is_never_replaced(world):
    world.strategy(HOLD)
    world.evening(START)
    before = world.files()
    up = paper._Update(world.inst, None, world.ledger, None, lambda: world.now, START)
    with pytest.raises(FileExistsError), world.ledger._writing("again"):
        up.create(f"paper/str-0001/days/{START}.json", {"day": "other"})
    assert world.files() == before


def test_a_record_changed_by_hand_is_reported(world):
    sid, other = world.strategy(HOLD), world.strategy(CASH)
    sessions = days_from(3)
    world.evening(sessions[0])
    f = world.ledger.path / "paper" / sid / "days" / f"{sessions[0]}.json"
    f.write_text(f.read_text().replace('"in_time": true', '"in_time": false'))
    outcomes = {o.strategy_id: o for o in world.evening(sessions[1])}
    assert outcomes[sid].failed and "changed after it was written" in outcomes[sid].text
    assert not outcomes[other].failed and len(world.record(other).days) == 2 and len(world.record(sid).days) == 1
    # also once the change was committed, by whatever wrote to the ledger next
    assert paper.altered(world.ledger, sid) == [f"paper/{sid}/days/{sessions[0]}.json"]
    assert f"{sid} is not traded on paper: its paper record was changed" in world.page()
    assert f"## {sid}" not in world.page()


# ---------- which strategies ----------

def test_only_passed_strategies(world):
    kept = world.strategy(HOLD, title="kept")
    for verdict in (None, "rejected", "insufficient_evidence", "holdout_not_released", "error"):
        world.strategy(f"# {verdict}\n{HOLD}", title=f"left out {verdict}", verdict=verdict)
    replaced = world.strategy(f"# replaced\n{HOLD}", title="left out later")
    world.evaluated(replaced, "rejected")
    assert [o.strategy_id for o in world.evening(START)] == [kept]
    assert {name.split("/")[0] for name in world.files()} == {kept}
    assert "left out" not in world.page()


@pytest.mark.parametrize("what", ["code", "params", "signal", "not text"])
def test_changed_code_is_reported_and_not_run(world, what):
    world.signal()
    broken, fine = world.strategy(SWITCH), world.strategy(HOLD)
    world.evening(START)
    before = world.files()
    folder = world.ledger.path / "strategies" / broken
    if what == "code":
        (folder / "code.py").write_text(SWITCH.replace("0.7", "0.6"))
    elif what == "not text":
        (folder / "code.py").write_bytes(b"\xff\xfe")
    elif what == "params":
        spec = json.loads((folder / "spec.json").read_text())
        (folder / "spec.json").write_text(json.dumps({**spec, "params": {"high": 0.6, "low": 0.2}}))
    else:
        f = world.ledger.path / "code" / f"{world.ledger.read_signal('sig-0001')['code_sha256']}.py"
        f.write_text(f.read_text() + "\n# changed\n")
    outcomes = {o.strategy_id: o for o in world.evening(days_from(2)[-1])}
    assert outcomes[broken].failed and not outcomes[fine].failed
    assert {k: v for k, v in world.files().items() if k.startswith(broken)} == {
        k: v for k, v in before.items() if k.startswith(broken)}
    text = world.page()
    assert f"{broken} is not traded on paper" in text and f"## {broken}" not in text and f"## {fine}" in text


def test_kinds_it_does_not_cover_are_refused(world):
    world.strategy(HOLD, store="intraday")
    world.strategy(HOLD, store="disguised")
    outcomes = world.evening(START)
    assert not any(o.failed for o in outcomes) and "five-minute bars" in outcomes[0].text
    assert "made-up day numbers" in outcomes[1].text
    assert not world.files() and "five-minute bars" in world.page()


def test_with_none_passed_the_commands_say_so(world, capsys):
    sid = world.strategy(HOLD)
    world.evening(START)
    page = world.inst.reports_dir / "paper" / "latest.md"
    assert cli.main(["paper", "show", "--instance", str(world.inst.path)]) == 0 and sid in page.read_text()
    world.evaluated(sid, "rejected")
    capsys.readouterr()
    assert cli.main(["paper", "update", "--instance", str(world.inst.path)]) == 0
    assert capsys.readouterr().out.strip() == paper_page.NONE_PASSED
    # the page is replaced too: one left from before would still list trades
    assert cli.main(["paper", "show", "--instance", str(world.inst.path)]) == 0
    assert page.read_text() == f"# Paper trading\n\n{paper_page.NONE_PASSED}\n"


def test_the_commands(world, capsys, monkeypatch):
    world.strategy(HOLD)
    world.store(days_from(3)[-1])
    world.at(days_from(4)[-1])
    monkeypatch.setattr(paper_page, "now", lambda: world.now)
    monkeypatch.setattr(paper.update, "__kwdefaults__", {**paper.update.__kwdefaults__, "clock": lambda: world.now})
    monkeypatch.setattr(paper_page.build, "__kwdefaults__", {**paper_page.build.__kwdefaults__, "clock": lambda: world.now})
    assert cli.main(["paper", "update", "--instance", str(world.inst.path)]) == 0
    text = capsys.readouterr().out
    assert "data ends on 2026-02-04; the last completed session is 2026-02-05" in text
    assert "research ingest funds" in text and "research build-curated" in text and "3 sessions added" in text
    assert cli.main(["paper", "show", "--instance", str(world.inst.path)]) == 0
    assert (world.inst.reports_dir / "paper" / "latest.md").read_text().startswith("# Paper trading")
    assert "# Paper trading" in capsys.readouterr().out


# ---------- when it starts ----------

def test_it_starts_after_the_holdout_and_after_the_rules_were_fixed(world):
    spec = {"submitted": "2026-02-10T02:00:00Z"}                   # the evening of the 9th in New York
    evaluation = {"holdout": {"last_day": "2026-01-30"}}
    assert paper.first_session(spec, evaluation) == date(2026, 2, 10)
    assert paper.first_session({"submitted": "2026-01-05T02:00:00Z"}, evaluation) == date(2026, 2, 2)
    world.strategy(HOLD)
    outcome, = world.evening(HOLDOUT)
    assert outcome.text == f"starts on {START}; no session to record yet" and not world.files()
    assert f"Starts on {START}" in world.page()
    world.store(HOLDOUT)
    world.at(START)
    assert "the store's data ends on 2026-01-30" in world.update()[0].text and not world.files()
    world.evening(START)
    first, = world.record().days
    assert first["equity"] == first["cash"] == 100_000 and not first["shares"] and first["orders"]


def test_the_account_keeps_the_settings_it_opened_with(world):
    from tests.stores import set_config

    world.strategy(HOLD)
    world.evening(START)
    write = world.store

    def dearer(*args, **kwargs):
        write(*args, **kwargs)
        set_config(world.inst, "costs", commission_per_order=50.0)
        set_config(world.inst, "constraints", starting_cash=5_000.0)

    world.store = dearer
    world.evening(days_from(3)[-1])
    assert sum(f["cost"] for d in world.record().days for f in d["fills"]) == 1.0
    assert "it keeps those it opened with" in world.page()


# ---------- cases worked by hand ----------

def flat(last: date, **steps) -> dict[str, np.ndarray]:
    """Every fund at 100, but for {fund: [(day, close from then on), ...]}."""
    sessions = sessions_between(FIRST, last)
    out = {f: np.full(len(sessions), 100.0) for f in FUNDS}
    for fund, changes in steps.items():
        for day, close in changes:
            out[fund][sessions.index(day):] = close
    return out


def flat_bars(last: date, **steps):
    prices = flat(last, **steps)
    return bars(last, prices, opens_by_fund=prices)


def test_a_dividend(world):
    """500 shares bought at 100 (half of 100,000); 1.50 a share is 750 in cash on the ex-date."""
    world.strategy(HOLD)
    d = days_from(4)
    frame = flat_bars(d[-1], AAA=[(d[2], 98.5)])
    for day in d:
        world.evening(day, frame, dividends=[("AAA", d[2], 1.5)])
    one, two, three_, four = world.record().days
    assert one["orders"] == {"AAA": 500} and two["fills"] == [{"fund": "AAA", "shares": 500, "price": 100.0, "cost": 1.0}]
    assert two["cash"] == 49_999 and two["equity"] == 99_999
    assert three_["dividends"] == 750 and three_["cash"] == 50_749 and three_["equity"] == 99_999
    assert three_["prices"]["AAA"] == {"open": 98.5, "close": 98.5, "dividend": 1.5, "split": None}
    assert four["shares"] == {"AAA": 500} and four["equity"] == 99_999
    assert not world.record().notes                        # it arrived normally: no false alarm


def test_a_split(world):
    """500 shares become 1,000 at half the price, and nothing else moves."""
    world.strategy(HOLD)
    d = days_from(4)
    frame = flat_bars(d[-1], AAA=[(d[2], 50.0)])
    for day in d:
        world.evening(day, frame, splits=[("AAA", d[2], 1, 2)])
    days = world.record().days
    assert [x["shares"].get("AAA") for x in days] == [None, 500, 1000, 1000]
    assert [x["equity"] for x in days] == [100_000, 99_999, 99_999, 99_999]
    assert days[2]["prices"]["AAA"]["split"] == 2.0 and not world.record().notes


def test_a_split_the_vendor_reports_late(world):
    """The record shows the fall it saw; the next new session puts the account right."""
    world.strategy(HOLD)
    d = days_from(5)
    frame = flat_bars(d[-1], AAA=[(d[2], 50.0)])
    for day in d[:4]:
        world.evening(day, frame)
    before = world.files()
    assert world.record().days[3]["equity"] == 74_999 and world.record().days[3]["shares"] == {"AAA": 500}
    world.evening(d[3], frame, splits=[("AAA", d[2], 1, 2)])        # noted at once, with no new session to add
    assert len(world.record().days) == 4 and "largest fall is of the equity as recorded" in world.page()
    world.evening(d[4], frame, splits=[("AAA", d[2], 1, 2)])
    assert {k: world.files()[k] for k in before} == before
    last = world.record().days[4]
    assert last["shares"] == {"AAA": 1000} and last["equity"] == 99_999 and last["adjustment"] == 25_000
    note, = world.record().notes
    assert note["changes"] == [{"day": d[2].isoformat(), "what": "AAA split", "was": None, "now": 2.0}]
    assert note["equity"] == {"recorded": 74_999, "corrected": 99_999, "decided_again": 99_999}
    text = world.page()
    assert "$74,999.00 as recorded, $99,999.00 corrected (+25,000.00)" in text
    assert "| Strategy, return | -0.00% | -0.00% |" in text
    assert "| Strategy, largest fall | 25.00% | 25.00% |" in text and "largest fall is of the equity as recorded" in text


def test_a_holiday_and_an_early_close(world):
    """Thanksgiving has no record. The short day after it is recorded that afternoon, in time for Monday."""
    before, short, monday = date(2026, 11, 25), date(2026, 11, 27), date(2026, 11, 30)
    world.strategy(HOLD, holdout=date(2026, 11, 20))
    frame = flat_bars(monday)
    world.evening(before, frame)
    world.store(short, frame)
    world.now = datetime(2026, 11, 27, 17, 30, tzinfo=timezone.utc)      # 12:30 in New York, still open
    world.update()
    assert world.record().days[-1]["day"] == before.isoformat()
    world.now = datetime(2026, 11, 27, 18, 5, tzinfo=timezone.utc)       # five minutes after the early close
    assert world.update()[0].text == f"1 session added, through {short}"
    last = world.record().days[-1]
    assert last["day"] == short.isoformat() and last["in_time"] and last["next_open"] == "2026-11-30T14:30:00Z"
    world.evening(monday, frame)
    assert [d["day"] for d in world.record().days][-3:] == [str(before), str(short), str(monday)]


def test_a_fund_with_a_missing_bar(world):
    """The newest session waits for the fund's bar; once a later session is there, it is recorded without.
    A strategy that does not name the fund waits as well: it could read it all the same."""
    waits, other = world.strategy(HOLD), world.strategy(HOLD.replace("AAA", "BBB"), allowed=["BBB"])
    d = days_from(4)
    frame = revised(flat_bars(d[-1]), "AAA", d[1])
    world.evening(d[0], frame)
    outcomes = {o.strategy_id: o for o in world.evening(d[1], frame)}
    assert "no bar for AAA" in outcomes[waits].text and not outcomes[waits].failed
    assert len(world.record(waits).days) == len(world.record(other).days) == 1
    text = world.page()
    assert "no bar for AAA" in text and f"the record ends on {d[0]}" in text
    world.evening(d[2], frame)
    days = world.record(waits).days
    assert [x["day"] for x in days] == [x.isoformat() for x in d[:3]]
    assert days[1]["unfilled"] == [{"fund": "AAA", "shares": 500, "reason": "missing_bar"}] and not days[1]["fills"]
    assert days[1]["prices"]["AAA"]["close"] is None
    # the bar turns up afterwards: noted, and the order it missed stays missed
    world.evening(d[3], flat_bars(d[-1]))
    assert {c["what"] for c in world.record(waits).notes[-1]["changes"]} >= {"AAA open", "AAA close"}
    assert world.record(waits).days[:3] == days


def test_a_series_whose_newest_value_is_not_there_yet(world):
    """A daily series that is a day behind: the session waits, and nothing looks revised afterwards. One
    with a value now and then is not waited for."""
    daily, rare = (f'def signal(data):\n    return data.ref("{name}").ffill() - 20\n' for name in ("MOOD", "RARE"))
    world.signal(daily)
    world.signal(rare)
    waits = world.strategy(SWITCH)
    goes = world.strategy(SWITCH.replace("sig-0001", "sig-0002"))
    d = days_from(3)
    all_days = sessions_between(FIRST, d[-1])
    values = pd.DataFrame([{"ticker": name, "date": day, "known_date": day, "value": 20.0 + i % 7}
                           for name, step in (("MOOD", 1), ("RARE", 6)) for i, day in enumerate(all_days) if i % step == 0])

    def until(last):
        return values[values["date"] <= last]

    world.evening(d[0], series=until(d[0]))
    outcomes = {o.strategy_id: o for o in world.evening(d[1], series=until(d[0]))}
    assert f"no value for MOOD on {d[1]} yet" in outcomes[waits].text and not outcomes[waits].failed
    assert len(world.record(waits).days) == 1 and len(world.record(goes).days) == 2
    assert world.evening(d[1], series=until(d[1]))[0].text == f"1 session added, through {d[1]}"
    world.evening(d[2], series=until(d[2]))
    assert [n["kind"] for n in world.record(waits).notes] == ["problem"] and not world.record(goes).notes
    assert world.record(waits).days[1]["signals"]["sig-0001"] == (len(all_days) - 2) % 7


def test_a_series_that_pauses_by_definition_waits_for_the_day_it_was_worked_out_for(world):
    """It has a value for six sessions, then none for three: no gap is a delay, and only its catalogue entry says whether the
    newest session has been looked at."""
    world.signal('def signal(data):\n    return data.ref("COUNT").fillna(9) - 3\n')
    sid = world.strategy(SWITCH)
    d = days_from(9)
    days = sessions_between(FIRST, d[-1])
    values = pd.DataFrame([{"ticker": "COUNT", "date": day, "known_date": day, "value": 5.0 - i % 9} for i, day in enumerate(days) if i % 9 < 6])

    def evening(day, worked_out):
        entry = {**made_up_entry(values), "last_day": str(worked_out), "pauses": True}
        return world.evening(day, series=values[values["date"] <= day], catalogue={"COUNT": entry})[0]

    for before, day in zip([HOLDOUT, *d], d):
        if day != d[0]:
            assert f"no value for COUNT on {day} yet" in evening(day, before).text
        assert evening(day, day).text == f"1 session added, through {day}"
    assert len({day.isoformat() for day in d} - set(values["date"].astype(str))) == 3
    assert not any(n["kind"] == "revision" for n in world.record(sid).notes)


def test_a_series_several_days_behind_holds_back_only_the_newest_session(world):
    """Without a value for days running, each newest session still waits, and is recorded without it once the
    next one is in the store. A series silent for longer has stopped, and is not waited for."""
    world.signal('def signal(data):\n    return data.ref("MOOD").ffill() - 20\n')
    sid = world.strategy(SWITCH)
    d = days_from(paper.DAILY + 2)
    values = pd.DataFrame([{"ticker": "MOOD", "date": day, "known_date": day, "value": 20.0 + i % 7}
                           for i, day in enumerate(sessions_between(FIRST, d[0]))])
    world.evening(d[0], series=values)
    for n, day in enumerate(d[1:-1], start=1):
        outcome, = world.evening(day, series=values)
        assert f"no value for MOOD on {day} yet" in outcome.text and not outcome.failed
        assert len(world.record(sid).days) == n
    world.evening(d[-1], series=values)
    assert len(world.record(sid).days) == len(d)


def test_a_missing_day_stops_the_record_before_it(world):
    world.strategy(HOLD)
    d = days_from(5)
    frame = bars(d[-1])
    world.evening(d[1], frame)
    outcome, = world.evening(d[4], frame[frame["date"] != d[2]])
    assert outcome.failed and f"no bar of any fund for the session of {d[2]}" in outcome.text
    assert len(world.record().days) == 2 and str(d[2]) in world.page()
    outcome, = world.evening(d[4], frame)
    assert not outcome.failed and len(world.record().days) == 5
    # a store that no longer holds a recorded session: nothing is changed
    before = {k: v for k, v in world.files().items() if "/days/" in k}
    for shorter in (frame[frame["date"] <= d[3]], frame[frame["date"] != d[1]]):
        outcome, = world.evening(d[4], shorter)
        assert outcome.failed and "every session already recorded" in outcome.text
    assert {k: v for k, v in world.files().items() if "/days/" in k} == before


def test_a_strategy_that_stays_in_cash(world):
    world.strategy(CASH)
    d = days_from(3)
    for day in d:
        world.evening(day)
    for x in world.record().days:
        assert x["equity"] == x["cash"] == 100_000 and x["shares"] == {} == x["orders"] == x["decision"]
        assert not x["fills"] and x["late"]["equity"] == 100_000
    assert "No trades: it keeps what it holds." in world.page()


def test_a_signal_that_ranks_a_group(world):
    """AAA rises most, then BBB: the strategy holds the first, and each value is recorded by fund."""
    world.signal()
    world.signal(GROUP, {"kind": "forward_group_return", "symbols": ["AAA", "BBB", "CCC"], "horizon": 1})
    world.strategy(BEST)
    d = days_from(3)
    frame = flat_bars(d[-1], AAA=[(d[0], 110.0)], BBB=[(d[1], 120.0)])
    for day in d:
        world.evening(day, frame)
    one, two, three_ = world.record().days
    assert one["signals"]["sig-0002"] == {"AAA": pytest.approx(0.1), "BBB": 0.0, "CCC": 0.0}
    assert one["decision"] == {"AAA": 0.9} and two["decision"] == {"BBB": 0.9}
    assert two["fills"][0]["shares"] == 818 == int(0.9 * 100_000 / 110)
    assert [f["fund"] for f in three_["fills"]] == ["AAA", "BBB"]


# ---------- revisions ----------

def test_orders_stand_when_the_data_behind_them_changes(world):
    """A revised close would have bought more shares. The recorded order stands, the later price is
    corrected, and what the strategy would have done afresh is stated beside it."""
    world.strategy(HOLD)
    d = days_from(4)
    frame = flat_bars(d[-1])
    world.evening(d[2], frame)
    world.evening(d[3], revised(frame, "AAA", d[0], close=80.0))
    record = world.record()
    assert record.days[0]["orders"] == {"AAA": 500} and record.days[3]["shares"] == {"AAA": 500}
    note, = record.notes
    assert note["changes"] == [{"day": d[0].isoformat(), "what": "AAA close", "was": 100.0, "now": 80.0}]
    assert note["equity"]["recorded"] == note["equity"]["corrected"] == 99_999
    # afresh: 625 shares (50,000 / 80) bought at 100
    assert note["equity"]["decided_again"] == 99_999 and record.days[3]["adjustment"] == 0


def test_a_revised_price_that_moves_equity(world):
    world.strategy(HOLD)
    d = days_from(4)
    frame = flat_bars(d[-1])
    world.evening(d[2], frame)
    world.evening(d[3], revised(frame, "AAA", d[1], open=101.0, high=101.5))
    record = world.record()
    assert record.days[3]["adjustment"] == -500 and record.days[3]["equity"] == 99_499     # 500 shares, a dollar dearer
    text = world.page()
    assert "| Of the return, corrections of revised data | -0.50% | -0.50% |" in text
    assert "| Strategy, return | -0.50% | -0.50% |" in text


def test_what_it_would_have_done_afresh_is_worked_out_and_not_copied(world):
    """The close the order was sized at was 80, and the open it filled at 101. As placed: 500 shares cost
    50,500 and are worth 50,000. Afresh: 625 shares (50,000 / 80) cost 63,125 and are worth 62,500."""
    world.strategy(HOLD)
    d = days_from(4)
    frame = flat_bars(d[-1])
    world.evening(d[2], frame)
    world.evening(d[3], revised(revised(frame, "AAA", d[0], close=80.0), "AAA", d[1], open=101.0, high=101.5))
    assert world.record().notes[0]["equity"] == {"recorded": 99_999, "corrected": 99_499, "decided_again": 99_374}


def test_a_signal_that_comes_out_differently(world):
    """The same bars, another value: the signal of a recorded day is compared too."""
    world.signal()
    world.strategy(SWITCH)
    d = days_from(4)
    world.evening(d[2])
    honest = world.runner.run

    def other(entry, code, data, tag="", limits=None, group=None):
        out = honest(entry, code, data, tag, limits, group)
        out.arrays["signal"] = out.arrays["signal"] + 0.5
        return out

    world.runner.run = other
    world.evening(d[3])
    note, = world.record().notes
    assert {c["what"] for c in note["changes"]} >= {"sig-0001"} and len(note["changes"]) >= 3


def test_rounding_is_not_a_revision(world):
    world.strategy(HOLD)
    d = days_from(4)
    frame = bars(d[-1])
    world.evening(d[2], frame)
    noisy = frame.copy()
    noisy[["open", "close"]] *= 1 + 1e-8
    world.evening(d[3], noisy)
    assert not world.record().notes


# ---------- failures stay contained ----------

FAILS = '''PARAMS = {"weight": 0.5}
def decide(data, state, params):
    if data.price("DDD") > 150:
        raise ValueError("no idea what to do")
    return {"AAA": params["weight"]} if not state.shares["AAA"] else None
'''
MARGIN = '''PARAMS = {"weight": 0.5}
def decide(data, state, params):
    return {"AAA": 2 if data.price("DDD") > 150 else params["weight"]}
'''


@pytest.mark.parametrize("code,said", [(FAILS, "no idea what to do"), (MARGIN, "margin")])
def test_one_failure_does_not_stop_the_others(world, code, said):
    failing, fine = world.strategy(code), world.strategy(HOLD)
    d = days_from(6)
    frame = flat_bars(d[-1], DDD=[(d[3], 200.0)])
    outcomes = {o.strategy_id: o for o in world.evening(d[4], frame)}
    assert outcomes[failing].failed and said in outcomes[failing].text and str(d[3]) in outcomes[failing].text
    assert "3 sessions added" in outcomes[failing].text and not outcomes[fine].failed
    assert [x["day"] for x in world.record(failing).days] == [x.isoformat() for x in d[:3]]
    assert len(world.record(fine).days) == 5
    before = world.files()
    world.evening(d[5], frame)                      # it fails again: said again, noted once
    assert len(world.record(failing).notes) == 1 and {k: world.files()[k] for k in before} == before
    text = world.page()
    assert f"{failing} stands at {d[2]}: it stopped on {d[3]}" in text and "None listed: the record ends on" in text


def test_a_failure_of_the_engine_is_contained_too(world, monkeypatch):
    failing, fine = world.strategy(HOLD), world.strategy(CASH)
    add = paper._Paper.days

    def broken(self, *args):
        if self.spec["strategy_id"] == failing:
            raise OSError("disk went away")
        return add(self, *args)

    monkeypatch.setattr(paper._Paper, "days", broken)
    outcomes = {o.strategy_id: o for o in world.evening(START)}
    assert outcomes[failing].failed and not outcomes[fine].failed
    assert not world.record(failing).days and world.record(failing).account is None
    assert f"{failing} has no record yet: disk went away" in world.page()


# ---------- the page ----------

def test_old_data_lists_no_trades(world):
    world.strategy(HOLD)
    d = days_from(3)
    world.evening(d[0])
    fresh = world.page()
    assert f"## Trades for the next open, {d[1]} 09:30 New York" in fresh and "| AAA | buy |" in fresh
    world.at(d[1])                                  # a session later, and the store was not brought up to date
    world.update()
    stale = world.page()
    assert "| AAA | buy |" not in stale and f"the data ends on {d[0]}, and the last completed session is {d[1]}" in stale
    assert "The data does not include the last completed session" in stale and "`research ingest funds" in stale
    world.now = opens(d[1]) + timedelta(minutes=1)  # the open those trades were for is over
    assert "| AAA | buy |" not in world.page() and "that open has passed" in world.page()


def test_the_trades_and_holdings_shown(world):
    world.strategy(HOLD)
    d = days_from(2)
    frame = flat_bars(d[-1])
    world.evening(d[0], frame)
    assert "| AAA | buy | 500 | $50,000 |" in world.page()
    world.evening(d[1], frame)
    text = world.page()
    assert "| AAA | 500 | $50,000.00 | 50.0% |" in text and "| Cash |  | $49,999.00 | 50.0% |" in text
    assert "| Trades | 1 | 1 |" in text and "| Costs | $1.00 | $1.00 |" in text


def test_totals_for_the_sessions_recorded_in_time():
    def day(equity, in_time, adjustment=0.0):
        return {"equity": equity, "adjustment": adjustment, "in_time": in_time}

    days = [day(100.0, True), day(110.0, False), day(99.0, True), day(108.9, True, 9.9), day(108.9, True)]
    kept = paper_page.in_time(days)
    assert kept.tolist() == [True, True, False, True, True]        # the third rests on a decision written late
    every = paper_page.result(days, 100.0, np.ones(5, bool))
    assert every["return"] == pytest.approx(0.089) and every["fall"] == pytest.approx(0.1)
    assert paper_page.result(days, 100.0, kept)["return"] == pytest.approx(1.1 * (1 + 9.9 / 99.0) - 1)
    assert paper_page.result([*days, None], 100.0, np.ones(6, bool)) is None


def test_the_expected_range():
    """Half of an edge of 5% a year, measured at t 2.0 over 1,600 sessions."""
    evaluation = {"thresholds": {"bars_per_year": 250, "evidence": {"edge_share": 0.5}}, "report": {"gates": [
        {"name": "audit", "numbers": {"edge": {"annual_edge": 0.05, "t": 2.0, "returns": 1600}}},
        {"name": "stress", "checks": [{"name": "benchmarks", "numbers": {"report": {"strategy": {
            "annualised_return": 0.10, "annualised_volatility": 0.16}}}}]}]}}
    found = paper_page.expectation(evaluation, 25)
    spread = 0.0002 / 2.0 * 40                                     # 0.4% a session
    assert found["empty"] == pytest.approx((-1.645 * spread * 5, 1.645 * spread * 5))
    assert np.mean(found["works"]) == pytest.approx(0.0001 * 25)
    assert found["needed"] == int(np.ceil((2.487 * spread / 0.0001) ** 2)) == 9897
    assert found["return"][0] < 0 < found["return"][1]
    assert paper_page.expectation(evaluation, 0) is None


# ---------- the simulator's one new option ----------

def test_placed_orders_take_the_place_of_the_decisions():
    inputs = build_inputs(two_fund_market(40)[0], costs={"spread_bps": 10})
    source = InProcessSource(inputs.market, lambda data, state, params: {"AAA": 0.5})
    plain = simulate(inputs, source, starting_cash=10_000)
    assert len(plain.orders) == len(plain.equity)
    again = simulate(inputs, source, starting_cash=10_000, placed=dict(enumerate(plain.orders)))
    assert again.equity.equals(plain.equity) and again.fills == plain.fills
    other = simulate(inputs, source, starting_cash=10_000, placed={0: {"AAA": 7}, 1: {"AAA": -50}})
    assert [f.shares for f in other.fills if f.bar in (1, 2)] == [7, -7]       # never sells more than it holds
