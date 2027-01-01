"""What follows a session: checks, paper accounts and strengths of what it registered (engine/registered.py). The
evaluations here are made up. One real one is in tests/test_registered_check.py."""
import dataclasses
import json
import re
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from engine import cli, daily, ledger_copies, paper, registered, runs, tools
from engine.agents import launcher
from engine.config import ConfigError
from engine.evaluation import EvaluationNotFinished
from engine.intraday import TRACK
from engine.ledger import Ledger, read_ledger
from engine.ranking.for_sessions import strengths
from engine.ranking.listing import believed
from engine.ranking.strategies import expect, strategy_list
from engine.registered import Settings, settings_of, standing, waiting
from engine.runner import NotReady
from engine.sim.schedule import read_schedule
from engine.storage import Unreachable, open_storage
from engine.tools.strategies import code_checksum
from tests.paperkit import FIXED, HOLD, SEEN
from tests.stores import set_config
from tests.test_rank_strategies import WEAK, evaluation, world  # noqa: F401 - the fixture: an instance with a made-up store
from tests.test_ranking import card

SINCE = FIXED[:10]
FAULT = {"account_fit": {"account_rules": {"breach": "no_margin"}}}


@pytest.fixture
def step(world, monkeypatch):  # noqa: F811
    """The instance with the step on, and stand-ins for the evaluator and for the machine's memory and load."""
    set_config(world.inst, "data", **{registered.SETTING: {"since": SINCE, "wait_minutes": 0}})
    out = SimpleNamespace(world=world, inst=world.inst, ledger=world.ledger, checked=[], said=[], found={}, tries=[], raises=None, free=8.0, load=0.1)

    def evaluate(inst, sid, **options):
        assert options == {"release": False}                     # the one way a check is ever started from here
        out.checked.append(sid)
        out.tries.append(registered._tries(inst))
        if out.raises:
            raise out.raises
        world.ledger.write_evaluation(evaluation(world.ledger.read_strategy(sid), **out.found.get(sid, {})))

    monkeypatch.setattr(registered, "evaluate_strategy", evaluate)
    monkeypatch.setattr(registered, "_free_gb", lambda: out.free)
    monkeypatch.setattr(registered, "_load", lambda: out.load)
    out.run = lambda **more: registered.run(world.inst, settings_of(world.inst), out.said.append, **more)
    out.lines = lambda: {row["id"]: row for row in world.ledger.strengths()}
    return out


def strategy(world, code=HOLD, **more):  # noqa: F811
    """A strategy as a session leaves it: submitted, and never evaluated."""
    return world.strategy(code, verdict=None, run=world.run, claim="return", development={"full_period": {
        "annualised_return": 0.12, "annualised_volatility": 0.1, "sharpe": 1.0, "max_drawdown": 0.2, "orders": 400, "turnover": 50.0}}, **more)


def signal(world, number=1, finder_t=3.0, later_t=1.0, **more):  # noqa: F811
    return world.ledger.write_signal({k: v for k, v in card(number, finder_t, later_t, **more).items() if k != "signal_id"},
                                     f"def signal(data): return {number}")["signal_id"]


# ---------- the setting ----------

def test_it_is_off_without_the_line_and_never_on_in_a_copy_or_on_a_made_up_market(world, capsys):  # noqa: F811
    inst, on = world.inst, {"since": SINCE}
    template = yaml.safe_load((Path(registered.REPO_ROOT) / "templates/config/data.yaml").read_text())
    assert registered.SETTING not in template and settings_of(inst) is None
    assert cli.main(["score-registered", "--instance", str(inst.path)]) == 1 and "Off" in capsys.readouterr().out
    set_config(inst, "data", **{registered.SETTING: on})
    assert settings_of(inst) == Settings(datetime.fromisoformat(SINCE).date())
    for changed in ({"trial_copy_of": "/somewhere"}, {"kind": "calibration"}):
        set_config(inst, "instance", **{"kind": "research", "trial_copy_of": None, **changed})
        assert settings_of(inst) is None


@pytest.mark.parametrize("since", ["2026-12-01", date(2026, 12, 1)])
def test_since_is_a_day(world, since):  # noqa: F811
    set_config(world.inst, "data", **{registered.SETTING: {"since": since}})
    assert settings_of(world.inst) == Settings(since=date(2026, 12, 1)) and str(settings_of(world.inst).since) == "2026-12-01"


@pytest.mark.parametrize("since", [datetime(2026, 12, 1, tzinfo=timezone.utc), datetime(2026, 12, 1), "2026-12-01T00:00:00Z", "2026-12-01 00:00", "20261201",
                                   20261201, True, ["2026-12-01"]])
def test_anything_but_a_plain_day_is_refused(world, since):  # noqa: F811
    set_config(world.inst, "data", **{registered.SETTING: {"since": since}})
    with pytest.raises(ConfigError, match="must be a day, YYYY-MM-DD"):
        settings_of(world.inst)


@pytest.mark.parametrize("raw", [True, {}, {"since": "soon"}, {"since": SINCE, "sinse": 1}, {"since": SINCE, "tries": 0}, {"since": SINCE, "tries": 1.5},
                                 {"since": SINCE, "most_load": "low"}, {"since": SINCE, "least_free_gb": -1}, {"since": SINCE, "wait_minutes": True}])
def test_a_setting_that_makes_no_sense_is_refused(world, raw):  # noqa: F811
    set_config(world.inst, "data", **{registered.SETTING: raw})
    with pytest.raises(ConfigError, match=registered.SETTING):
        settings_of(world.inst)


# ---------- the step ----------

def test_a_new_strategy_is_checked_followed_and_scored_by_the_ranking(step):
    first = signal(step.world)
    sid = strategy(step.world, f"SIGNALS = ['{first}']\n" + HOLD)
    step.found[sid] = {"failed": WEAK}
    assert step.run() and step.checked == [sid] and not step.ledger.holdout_releases()
    (follow,) = (step.ledger.path / "paper" / "forward" / sid).glob("*/follow.json")
    assert json.loads(follow.read_text())["reason"] == registered.REASON
    row = step.lines()[sid]
    listed = strategy_list(step.inst, cards_only=True)
    found = expect(listed.jobs["return"][0].strategy, listed.settings)
    assert (row["strength"], row["range_90"], row["parts"]) == (found.expected, [found.low, found.high], found.parts)
    assert sum(row["parts"].values()) == pytest.approx(row["strength"]) and row["parts"]["support"] > 0
    assert 0 < row["chance_above_zero"] < 1 and (row["chance_above_zero"] > 0.5) == (row["strength"] > 0)
    assert row["evaluation_id"] == "ev-0001" and row["weaknesses"] and row["paper"] == "started" and row["claim"] == "return"
    assert row["settings"] == {"strategy_ranking": dataclasses.asdict(listed.settings), "ranking": dataclasses.asdict(believed(step.inst)[1])}
    assert row["engine_commit"] == runs.engine_commit()[0] and row["registered"] == FIXED and row["written"]
    # a second step finds nothing to do and writes nothing
    commits, said = step.ledger.commit_count(), len(step.said)
    assert step.run() and step.checked == [sid] and step.ledger.commit_count() == commits and len(step.said) == said


def test_a_new_signal_is_scored_from_the_cards_alone(step):
    ids = [signal(step.world, n, finder_t=2.0 + n, later_t=later, symbol=fund) for n, later, fund in ((1, 2.0, "AAA"), (2, -1.0, "BBB"), (3, None, "CCC"))]
    bare = step.ledger.write_signal({"title": "t", "store": "curated", "seen_through": str(SEEN), "outcome": {
        "kind": "forward_return", "symbol": "DDD", "horizon": 5}}, "def signal(data): return 9")["signal_id"]
    assert step.run() and not step.checked
    rows, right = step.lines(), strengths(step.ledger.signals(), believed(step.inst)[1])
    for sid in ids:
        assert [round(x, 3) + 0.0 for x in (rows[sid]["strength"], *rows[sid]["range_90"])] == [right[sid]["strength"], *right[sid]["range_90"]]
    assert rows[ids[0]]["parts"]["unseen"]["t"] == pytest.approx(2.0) and rows[ids[2]]["parts"]["unseen"] is None
    assert rows[ids[1]]["strength"] < rows[ids[1]]["parts"]["searched"]["strength"]         # its unseen years spoke against it
    assert rows[bare]["strength"] is None and "no range" in rows[bare]["why_none"] and rows[bare]["settings"].keys() == {"ranking"}


def test_a_line_stays_as_it_was_written_when_more_is_known(step):
    first = signal(step.world)
    step.run()
    before = (step.ledger.path / "strengths" / "log.jsonl").read_text()
    signal(step.world, 2, 6.0, 5.0, symbol="BBB")
    step.run()
    after = (step.ledger.path / "strengths" / "log.jsonl").read_text()
    assert after.startswith(before) and len(after.splitlines()) == 2 and first in before


def test_only_what_was_registered_since_the_day_waits(step):
    old, sid = strategy(step.world, title="old", submitted="x"), strategy(step.world, HOLD + "# new\n")
    spec = step.ledger.path / "strategies" / old / "spec.json"
    spec.write_text(spec.read_text().replace(FIXED, "2025-11-30T23:59:59Z"))
    made_up = step.ledger.write_signal({"store": "disguised", "title": "t"}, "def signal(data): return 1")["signal_id"]
    signals, strategies = waiting(step.ledger, settings_of(step.inst))
    assert [s["strategy_id"] for s in strategies] == [sid] and made_up not in [s["signal_id"] for s in signals]


def test_a_strategy_with_a_fault_gets_no_account_and_no_strength(step):
    sid = strategy(step.world)
    step.found[sid] = {"failed": FAULT}
    assert step.run()
    row = step.lines()[sid]
    assert row["strength"] is None and "a fault was found" in row["why_none"] and row["paper"].startswith("none: ")
    assert not (step.ledger.path / "paper").exists()


def test_the_five_minute_track_goes_the_same_way(step):
    first = signal(step.world, store=TRACK)
    code = f"DECISIONS = ['close-4']\nSIGNALS = ['{first}']\n" + HOLD
    timing = {"store": TRACK, "interval": "5m", "schedule": read_schedule(code).as_dict(), "placement_bars": 1}
    sid = strategy(step.world, code, **timing, checksum=code_checksum(code, {"weight": 0.5}, [first], timing))
    assert step.run() and step.checked == [sid]
    rows = step.lines()
    assert rows[first]["store"] == rows[sid]["store"] == TRACK and rows[first]["strength"] > 0 and rows[sid]["parts"]["support"] > 0
    assert rows[sid]["paper"] == "started"


def test_what_the_owner_did_by_hand_stands(step):
    sid = strategy(step.world)
    step.ledger.write_evaluation(evaluation(step.ledger.read_strategy(sid)))
    paper.follow(step.inst, sid, "by hand")
    paper.follow(step.inst, sid, "enough seen", stop=True)
    assert step.run() and not step.checked                       # a new evaluation would have ended an account
    assert len(list((step.ledger.path / "paper" / "forward" / sid).iterdir())) == 1
    assert step.lines()[sid]["paper"] == "it had one before" and step.lines()[sid]["strength"] is not None


# ---------- a busy machine ----------

def test_a_check_that_breaks_off_leaves_no_record_and_is_tried_a_set_number_of_times(step):
    sid, other = strategy(step.world), strategy(step.world, HOLD.replace("AAA", "BBB"))
    step.raises = EvaluationNotFinished("the machine was too busy")
    commits = step.ledger.commit_count()
    for n in (1, 2, 3):
        assert not step.run() and registered._tries(step.inst) == {sid: n, other: n}
    assert step.tries[0] == {sid: 1} and step.tries[1] == {sid: 1, other: 1}      # noted before it starts: a check that is killed counts too
    assert not step.run() and len(step.checked) == 6 and step.ledger.commit_count() == commits
    counts, given_up = standing(step.inst, settings_of(step.inst), datetime.now(timezone.utc))
    assert given_up == [sid, other] and "0 and 0 waiting" in counts
    step.raises = None
    assert step.run(again=True) and set(step.lines()) == {sid, other} and registered._tries(step.inst) == {}


def test_a_sandbox_that_is_not_ready_says_nothing_of_the_strategy(step):
    strategy(step.world)
    step.raises = NotReady("no sandbox")
    with pytest.raises(NotReady):
        step.run()
    assert registered._tries(step.inst) == {}


def test_an_outage_uses_up_no_try_and_leaves_the_rest_to_the_next_step(step):
    strategies = [strategy(step.world), strategy(step.world, HOLD.replace("AAA", "BBB"))]
    step.raises, commits = Unreachable("the data storage could not be reached (ReadTimeoutError)"), step.ledger.commit_count()
    for _ in range(4):
        assert not step.run()
    assert registered._tries(step.inst) == {} and step.checked == strategies[:1] * 4 and step.ledger.commit_count() == commits
    assert "2 left for the next step: Unreachable: the data storage could not be reached" in step.said[-1]
    step.raises = None
    assert step.run() and set(step.lines()) == set(strategies)


@pytest.mark.parametrize("name, value", [("free", 1.0), ("load", 2.0)])
def test_no_check_starts_without_memory_or_on_a_busy_machine(step, name, value):
    sid, first = strategy(step.world), signal(step.world)
    setattr(step, name, value)
    assert not step.run() and not step.checked and set(step.lines()) == {first}
    assert "1 left for the next step" in step.said[-1]
    setattr(step, name, 5.0 if name == "free" else 0.5)
    assert step.run() and step.checked == [sid]


def test_it_waits_a_while_for_room(step, monkeypatch):
    strategy(step.world)
    step.free, slept = 0.0, []

    def sleep(seconds):
        slept.append(seconds)
        step.free = 9.0

    # the step's own clock alone: subprocess waits for a slow git with time.sleep too
    monkeypatch.setattr(registered, "time", SimpleNamespace(monotonic=time.monotonic, sleep=sleep))
    settings = dataclasses.replace(settings_of(step.inst), wait_minutes=5)
    assert registered.run(step.inst, settings, step.said.append) and slept == [registered.LOOK_AGAIN]


def test_one_step_at_a_time_and_it_takes_up_what_comes_meanwhile(step, monkeypatch):
    sid, late = strategy(step.world), []
    check = registered._check

    def meanwhile(inst, ledger, spec):
        if not late:
            assert not registered.run(inst, settings_of(inst), step.said.append)              # what a second session's step meets
            assert "Another step is at work" in step.said[-1]
            late.append(strategy(step.world, HOLD.replace("AAA", "BBB")))
        return check(inst, ledger, spec)

    monkeypatch.setattr(registered, "_check", meanwhile)
    assert step.run() and step.checked == [sid, *late]


# ---------- the session it follows ----------

def test_nothing_that_goes_wrong_here_reaches_the_session(step, monkeypatch, capsys):
    summary = {"run": "r", "ended": "finished", "strategies_submitted": [{"strategy_id": "str-0001"}], "summary_file": "s", "transcript_file": "t"}
    monkeypatch.setattr(launcher, "run_agent", lambda *args, **more: dict(summary))
    command = ["agent", "run", "--instance", str(step.inst.path), "--role", "developer", "--store", "curated", "--assignment", "developer_open.md"]
    started = []
    monkeypatch.setattr(registered.subprocess, "Popen", lambda cmd, **more: started.append((cmd, more)))
    assert cli.main(command) == 0
    whole = capsys.readouterr()
    ((cmd, more),) = started
    assert cmd == [sys.executable, "-m", "engine.cli", "score-registered", "--instance", str(step.inst.path)] and more["start_new_session"]

    def broken(*args, **more):
        raise MemoryError("no memory left")

    monkeypatch.setattr(registered.subprocess, "Popen", broken)
    assert cli.main(command) == 0
    failed = capsys.readouterr()
    assert failed.out == whole.out and "no memory left" in failed.err
    set_config(step.inst, "data", **{registered.SETTING: "nonsense"})
    assert cli.main(command) == 0 and capsys.readouterr().out == whole.out
    # nothing is started for a session that registered nothing, or where the line is absent
    monkeypatch.setattr(registered.subprocess, "Popen", lambda cmd, **more: started.append(cmd))
    set_config(step.inst, "data", **{registered.SETTING: None})
    assert cli.main(command) == 0
    set_config(step.inst, "data", **{registered.SETTING: {"since": SINCE}})
    summary["strategies_submitted"] = []
    assert cli.main(command) == 0 and len(started) == 1 and not capsys.readouterr().err


def test_the_process_does_the_work_and_keeps_what_it_said(step):
    first = signal(step.world)
    assert registered.start(step.inst).wait(timeout=120) == 0
    assert list(step.lines()) == [first]
    assert f"{first}: +" in (step.inst.reports_dir / registered.FOLDER / "log.txt").read_text()


# ---------- the daily update ----------

def test_the_daily_report_counts_and_names(step, monkeypatch):
    update = daily.Daily(step.inst, SEEN, SEEN)
    seen = []

    def start(inst):
        seen.append(step.run())
        return SimpleNamespace(wait=lambda: 0)

    monkeypatch.setattr(registered, "start", start)
    now = datetime.now(timezone.utc)
    signal(step.world), signal(step.world, 2, symbol="BBB")
    strategy(step.world)
    step.load = 9.0
    monkeypatch.setattr("engine.ledger.now_utc", lambda: now.strftime("%Y-%m-%dT%H:%M:%SZ"))
    update.score_registered(lambda: now)
    assert "0 strategies checked and 2 signals scored in the last 24 hours, 1 and 0 waiting" in update.page.lines[-1] and not update.attention
    step.load = 0.1
    update.score_registered(lambda: now + timedelta(days=2))
    assert "0 strategies checked and 0 signals scored" in update.page.lines[-1] and seen == [False, True]
    step.raises, sid = EvaluationNotFinished("never-print-this"), strategy(step.world, HOLD.replace("AAA", "BBB"))
    for _ in range(3):
        update.score_registered(lambda: now)
    assert [a for a in update.attention if sid in a and "after 3 tries" in a] and "never-print-this" not in str(update.attention) + str(update.page.lines)


def test_a_step_that_broke_off_is_named_and_the_report_is_written(step, monkeypatch):
    update = daily.Daily(step.inst, SEEN, SEEN)
    monkeypatch.setattr(registered, "start", lambda inst: SimpleNamespace(wait=lambda: -9))
    update.step(daily.SCORES, lambda: update.score_registered(lambda: datetime.now(timezone.utc)))
    assert "broke off" in update.attention[0]
    set_config(step.inst, "data", **{registered.SETTING: None})
    quiet = daily.Daily(step.inst, SEEN, SEEN)
    quiet.score_registered(None)
    assert not quiet.attention and daily.SCORES not in str(quiet.page.lines)


def test_a_copy_of_the_ledger_holds_the_lines(step, tmp_path_factory):
    signal(step.world)
    step.run()
    storage = open_storage(step.inst)
    copy = ledger_copies.make(step.inst, storage, datetime.now(timezone.utc))
    folder, _ = ledger_copies.unpack(step.inst, storage, copy.name, tmp_path_factory.mktemp("out"))
    with read_ledger(folder / "ledger") as ledger:
        assert ledger.strengths() == step.ledger.strengths() != []


# ---------- the agents ----------

def test_no_agent_is_shown_the_lines_or_that_there_are_any(step):
    first = signal(step.world, predicts="p", reason="r")
    sid = strategy(step.world, f"SIGNALS = ['{first}']\n" + HOLD, description="d", rationale="r")
    step.ledger.write_evaluation(evaluation(step.ledger.read_strategy(sid)))
    storage = open_storage(step.inst)
    sessions = {role: runs.start_run(step.inst, storage, role, "curated")["id"] for role in ("finder", "developer", "evaluator")}

    calls = {"finder": [("search_ledger", args) for args in ({}, {"id": first}, {"query": "strength"}, {"query": "signal"})],
             "evaluator": [("list_submissions", {}), ("read_submission", {"strategy_id": sid})]}
    calls["developer"] = [*calls["finder"], ("search_ledger", {"id": sid})]

    def replies(rid):
        found = [tools.call_tool(step.inst, rid, name, args) for name, args in calls[role]]
        assert all(doc["status"] == "ok" for doc in found), found
        return [json.dumps(doc["result"], sort_keys=True) for doc in found]

    for role, rid in sessions.items():
        before = replies(rid)
        assert any(first in r for r in before), role
        step.ledger.add_strengths([{"id": first, "kind": "signal", "strength": 77.123}, {"id": sid, "kind": "strategy", "strength": 77.123}])
        assert replies(rid) == before and "77.123" not in "".join(before)
    for rid in sessions.values():
        runs.end_run(step.inst, rid)
        assert "77.123" not in json.dumps(step.ledger.read_run(rid))
    assert "77.123" not in json.dumps([step.ledger.read_signal(first), step.ledger.read_strategy(sid), step.ledger.index()])


def test_nothing_an_agent_can_reach_names_the_step():
    """No tool, role, assignment or session code knows of it, but for the command that starts a session."""
    root = Path(registered.__file__).resolve().parents[1]
    words = re.compile(r"strength_at_registration|score.registered|add_strengths|\.strengths\(\)|strengths/|\bregistered import|import registered")
    seen = [f for folder in ("engine/tools", "engine/agents", "engine/sandbox", "templates") for f in (root / folder).rglob("*")
            if f.is_file() and f.suffix in (".py", ".md", ".yaml") and words.search(f.read_text())]
    assert sorted(f.relative_to(root).as_posix() for f in seen) == ["engine/agents/cli.py", "templates/config/data.yaml"]
