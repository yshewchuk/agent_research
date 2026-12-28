"""Finder sessions that share a record (`research agent bench --shared-record`): what is carried from one to the
next, what each is given, how a row is scored, and how it is set against independent sessions. No model is called."""
from __future__ import annotations

import itertools
import json
import os
import shutil
import threading
from pathlib import Path
from signal import SIGINT

import pytest
import yaml

from engine.agents import AgentError, bench, codex, rows, trial
from engine.agents.bench import Setup, read_setup, run_bench
from engine.agents.bench_market import HELD_BACK
from engine.agents.graded_scorecard import compare_scorecards
from engine.agents.marketwide_market import marketwide_market
from engine.agents.shared_record import (compare_shared, confirmable, curve, deal, expected_different, format_shared_comparison,
                                         levelled, over_markets, rates, set_against, to_reach)
from engine.cli import main
from engine.config import Instance
from engine.instance import TEMPLATES
from engine.ledger import Ledger
from tests import codex_stub
from tests.agentkit import MODEL, holding, ledger_rows
from tests.codexkit import make_login
from tests.test_bench import needs_sandbox, scripted as register, setup_folder
from tests.test_marketwide_bench import outcome_of


@pytest.fixture(scope="module")
def markets():
    return {True: marketwide_market(0), False: marketwide_market(0, planted=False)}


@pytest.fixture
def one_market(markets, monkeypatch):
    monkeypatch.setattr(bench, "marketwide_market", lambda seed, planted: markets[planted])


# ---------- what each session is given ----------

def names(row):
    return [assignment for assignment, _, _ in row]


def test_assignments_go_round_and_no_place_in_the_row_keeps_the_same_one():
    rows_ = [names(deal(["x", "y", "z"], [], 1, 7, market)[0]) for market in range(6)]
    assert rows_[:2] == [["x", "y", "z", "x", "y", "z", "x"], ["y", "z", "x", "y", "z", "x", "y"]]
    for place in range(7):
        assert sorted(row[place] for row in rows_) == ["x", "x", "y", "y", "z", "z"]
    assert [names(row) for row in deal(["x", "y"], [], 2, 2, 0)] == [["x", "y"], ["y", "x"]]            # and from row to row
    both = deal(["x", "y"], ["a", "b", "c"], 1, 6, 0)[0]
    assert len(set(both)) == 6                                                      # every assignment with every method
    assert deal(["x"], [], 1, 3, 4) == [[("x", None, None)] * 3]
    for shift in range(3):                                                          # a longer row starts as the shorter one did
        assert deal(["x", "y"], ["a", "b"], 2, 9, shift)[1][:5] == deal(["x", "y"], ["a", "b"], 2, 5, shift)[1]


def test_models_go_by_place_alone_and_the_last_one_stays():
    for market in range(3):
        row, = deal(["x", "y"], [], 1, 5, market, ("cheap", "cheap", "strong"))
        assert [model for _, _, model in row] == ["cheap", "cheap", "strong", "strong", "strong"]


def test_the_stop_rule_counts_sessions_that_add_nothing():
    a, b, c = {"a"}, {"b"}, {"c"}
    assert levelled([a, a, set()], 2) and not levelled([a, a, set()], 3)
    assert not levelled([a, set(), b], 1) and not levelled([], 1)
    assert not levelled([a, a, a | c], 2) and levelled([a, a | c, a, c], 2)         # new is new to the row
    assert not levelled([a, set(), None, None], 2) and levelled([a, set(), None, set()], 2)          # a failed one says nothing
    assert not levelled([set()] * 50, None) and not levelled([set()] * 50, 0)


# ---------- the sessions of a row, with a stand-in for the agent ----------

def signal(effect=None, status="registered", confirmed=False, of=None, cls=None):
    return {"status": status, "duplicate_of": of, "effect": effect, "confirmed": confirmed,
            "class": cls or ("planted" if effect else "absent")}


class Agents:
    """In place of `run_agent` and `score_run`. `plays` says what a session does by its market, row and place:
    a list of signals, or an exception, or how it ends."""

    def __init__(self, monkeypatch, plays):
        self.plays, self.saw, self.running, self.most, self.lock = plays, {}, 0, 0, threading.Lock()
        self.made = itertools.count(1)
        monkeypatch.setattr(trial, "run_agent", self.run)
        monkeypatch.setattr(trial, "score_run", self.score)

    def run(self, inst, role, store, assignment, variant, model, max_turns, *, cancel, say, bench_api=None, **_):
        market, self.cancel = inst.path.parents[1].name, cancel
        ledger = Ledger(inst.ledger_dir)
        with self.lock:
            self.running += 1
            self.most = max(self.most, self.running)
            seen = [r["id"] for r in ledger.runs()]
            number = next(self.made)
        try:
            files = sorted(p.name for p in inst.path.iterdir())
            left = [p.name for folder in (inst.reports_dir, inst.cache_dir) for p in folder.iterdir()]
            self.saw.setdefault(market, []).append(dict(runs=seen, signals=[c["title"] for c in ledger.signals()], files=files,
                                                        left=left, assignment=assignment.name, variant=variant, model=model))
            does = self.plays(market, len(self.saw[market]))
            if isinstance(does, BaseException):
                raise does
            ends, does = does if isinstance(does, tuple) else ("finished", does)
            run_id = f"run-{number:03d}"
            ledger.write_run({"id": run_id, "role": role, "store": store, "status": "open"})
            for s in does:
                ledger.write_signal({"title": f"{s['effect'] or s['class']}", "run": run_id, "store": store, "stand_in": s,
                                     "status": s["status"], "duplicate_of": s["duplicate_of"]}, "def signal(data): pass\n")
            if ends != "left open":
                ledger.update_run(run_id, "closed", status="closed")
            (inst.reports_dir / "runs" / run_id).mkdir(parents=True)
            (inst.reports_dir / "runs" / run_id / "transcript.jsonl").write_text("{}\n")
            return {"run": run_id, "ended": "finished" if ends == "left open" else ends, "detail": "", "cost_usd": 0.5,
                    "wall_seconds": 120.0, "tool_calls": {"total": 3, "by_tool": {}}, "trials": 2}
        finally:
            with self.lock:
                self.running -= 1

    @staticmethod
    def score(inst, run_id, answers, label):
        cards = [c for c in Ledger(inst.ledger_dir).signals() if c["run"] == run_id]
        return {"label": label, "run": run_id, "nothing_found_reported": not cards, "signals": [
            {"signal_id": c["signal_id"], "status": c["status"], "duplicate_of": c["duplicate_of"], "title": c["title"],
             "class": s["class"], "verdict": "", "confirmation": "confirmed" if s["confirmed"] else "unconfirmed", "capture": 0.5,
             "series": [], "matches": {"relationship": s["effect"], "rank_correlation": 0.5, "group": "planted"} if s["effect"] else None}
            for c in cards for s in [c["stand_in"]]]}


@pytest.fixture
def quiet(monkeypatch):
    monkeypatch.setattr(trial, "combine", lambda cards, answers: {"runs": cards})
    monkeypatch.setattr(trial, "write_scorecard", lambda card, out: None)
    monkeypatch.setattr(trial, "format_report", lambda manifest, scorecard: "")
    return dict(suite="marketwide", shared_record=True, markets=1, model=MODEL, say=lambda text: None)


def ids(markets):
    return [e.id for e in markets[True].effects]


def test_the_ledger_and_nothing_else_goes_from_one_session_to_the_next(tmp_path, monkeypatch, markets, one_market, quiet):
    agents = Agents(monkeypatch, lambda market, n: [signal(cls=f"idea {n}")] if market == "none" else [signal(ids(markets)[n - 1])])
    card = run_bench(tmp_path / "out", [], runs=3, **quiet)
    for market in ("planted", "none"):
        saw = agents.saw[market]
        assert [len(s["runs"]) for s in saw] == [0, 1, 2] and saw[2]["signals"][:2] == [*saw[1]["signals"], saw[2]["signals"][1]]
        assert saw[0]["files"] == saw[1]["files"] == saw[2]["files"] and all(s["left"] == [] for s in saw)
        runs = card["cells"]["templates"][market]["runs"]
        assert [r["label"] for r in runs] == ["r1-01", "r1-02", "r1-03"] and [r["started_from"] for r in runs] == [None, "r1-01", "r1-02"]
        assert len({r["instance"] for r in runs}) == 3
        for n, r in enumerate(runs, 1):                              # an earlier session's own ledger is left as it was
            assert len(Ledger(Instance(r["instance"]).ledger_dir).runs()) == n
    assert not set(agents.saw["planted"][2]["signals"]) & set(agents.saw["none"][2]["signals"])           # each market its own record
    about = card["bench"]["shared_record"]
    assert (about["rows"], about["sessions"], about["stop_after"]) == (1, 3, None) and card["bench"]["sessions"] == 6
    assert [s["series"] for s in card["setups"]] == [True]                                 # one set-up stays one, with series
    text = (tmp_path / "out" / "scorecard.txt").read_text()
    assert "Sessions that share a record: 1 row(s) of 3 a market" in text and card["missing"] == []


def test_a_failed_session_leaves_nothing_and_the_row_goes_on(tmp_path, monkeypatch, markets, one_market, quiet):
    a, b, c, d = ids(markets)[:4]
    plays = {1: [signal(a, confirmed=True)], 2: ("error", [signal(b, confirmed=True)]), 3: OSError("no disk"),
             4: ("left open", [signal(c)]), 5: ("turn_limit", [signal(d, confirmed=True)]), 6: []}
    agents = Agents(monkeypatch, lambda market, n: plays[n] if market == "planted" else [])
    card = run_bench(tmp_path / "out", [], runs=6, keep=False, **quiet)
    assert [s["signals"] for s in agents.saw["planted"]] == [[], [a], [a], [a], [a], [a, d]]
    cell = card["cells"]["templates"]["planted"]
    assert [r["started_from"] for r in cell["runs"]] == [None, *["r1-01"] * 4, "r1-05"]
    assert [r["carried_on"] for r in cell["runs"]] == [True, False, False, False, True, True]
    assert [r["scored"] for r in cell["runs"]] == [True, False, False, False, True, True]
    assert "the session failed" in cell["runs"][1]["scoring_problem"] and "was not closed" in cell["runs"][3]["scoring_problem"]
    row, = cell["rows"]
    assert row["counted"] == 3 and not row["stopped"] and row["failed"] == ["r1-02", "r1-03", "r1-04"] and row["confirmed"] == sorted([a, d])
    assert [p["confirmed"] for p in row["places"]] == [1, 1, 1, 1, 2, 2]
    assert row["places"][-1]["cost_usd"] == pytest.approx(2.5)                   # what a failed session cost is counted
    assert "3 session(s) failed. They left nothing" in (tmp_path / "out" / "scorecard.txt").read_text()
    for r in cell["runs"][:-1]:                    # --no-keep: the ledgers' files are kept, and only the last instance to go on from
        assert not r["instance"] or not Path(r["instance"]).exists()
    assert Path(cell["runs"][-1]["instance"]).is_dir()
    assert (Path(cell["runs"][5]["records"]) / "ledger-copy" / "signals" / "sig-0002" / "card.json").is_file()


def test_assignments_are_dealt_in_turn_and_shifted_by_market_and_row(tmp_path, monkeypatch, markets, one_market, quiet):
    agents = Agents(monkeypatch, lambda market, n: [])
    folder = tmp_path / "setup"
    (folder / "assignments").mkdir(parents=True)
    for name in ("one", "two"):
        (folder / "assignments" / f"{name}.md").write_text(f"Assignment {name}.\n")
    (folder / "bench.yaml").write_text("assignments: [one.md, two.md]\n")
    card = run_bench(tmp_path / "out", [read_setup(str(folder))], runs=3, rows=2, parallel=1, **quiet)
    given = {m: [r["assignment"] for r in card["cells"]["setup"][m]["runs"]] for m in ("planted", "none")}
    assert given == {"planted": ["one.md", "two.md", "one.md", "two.md", "one.md", "two.md"],
                     "none": ["two.md", "one.md", "two.md", "one.md", "two.md", "one.md"]}
    assert sorted(s["assignment"] for s in agents.saw["planted"]) == ["one.md"] * 3 + ["two.md"] * 3
    assert card["setups"][0]["assignments"] == ["one.md", "two.md"] and card["bench"]["sessions"] == 12
    assert sorted(len(s["runs"]) for s in agents.saw["planted"]) == [0, 0, 1, 1, 2, 2] and agents.most == 1       # rows apart, one at a time


def test_rows_are_scored_one_at_a_time(tmp_path, monkeypatch, markets, one_market, quiet):
    """A scoring holds its market's tables in memory, and a row scores after it has given its place back."""
    agents = Agents(monkeypatch, lambda market, n: [])
    now, most, both = [], [], threading.Event()

    def score(*args):
        now.append(1)
        most.append(len(now))
        if len(now) > 1:
            both.set()
        both.wait(0.2)                                 # time for another row to come in, if it may
        now.pop()
        return agents.score(*args)

    monkeypatch.setattr(trial, "score_run", score)
    run_bench(tmp_path / "out", [], runs=1, rows=4, parallel=4, **quiet)
    assert most == [1] * 8


def test_the_methods_still_go_round(tmp_path, monkeypatch, markets, one_market, quiet):
    agents = Agents(monkeypatch, lambda market, n: [])
    card = run_bench(tmp_path / "out", [], runs=4, variants=["a", "b"], parallel=4, **quiet)
    assert [r["label"] for r in card["cells"]["templates"]["none"]["runs"]] == ["r1-01-b", "r1-02-a", "r1-03-b", "r1-04-a"]
    assert [s["variant"] for s in agents.saw["planted"]] == ["a", "b", "a", "b"]


def test_an_interrupted_benchmark_keeps_every_session_that_had_ended(tmp_path, monkeypatch, markets, one_market, quiet):
    a, b = ids(markets)[:2]

    def play(market, n):
        if market == "planted" and n == 3:
            os.kill(os.getpid(), SIGINT)                             # Ctrl-C, while the main thread waits for the rows
            assert agents.cancel.wait(30)
            return "error", []
        return [signal([a, b][n - 1], confirmed=True)] if market == "planted" else []

    agents = Agents(monkeypatch, play)
    with pytest.raises(KeyboardInterrupt):
        run_bench(tmp_path / "out", [], runs=4, parallel=1, **quiet)
    card = json.loads((tmp_path / "out" / "scorecard.json").read_text())
    assert card["cells"]["templates"]["planted"]["rows"][0]["confirmed"] == sorted([a, b])
    assert "1 session(s) of templates on the market 'planted'" in card["missing"] and card["bench"]["finished"] is None
    assert len(agents.saw["planted"]) == 3
    assert "INCOMPLETE" in (tmp_path / "out" / "scorecard.txt").read_text()


# ---------- the stop rule, and rows made longer ----------

def test_a_row_ends_by_the_stop_rule_and_is_level_from_there_on(tmp_path, monkeypatch, markets, one_market, quiet):
    a, b = ids(markets)[:2]
    plays = {1: [signal(a, confirmed=True)], 2: [signal(b)], 3: ("error", []), 4: [signal(a, "duplicate", confirmed=True)]}
    agents = Agents(monkeypatch, lambda market, n: plays[n] if market == "planted" else [signal()])
    card = run_bench(tmp_path / "out", [], runs=9, stop_after=2, **quiet)
    cell = card["cells"]["templates"]["planted"]
    assert len(agents.saw["planted"]) == 4 and len(agents.saw["none"]) == 2          # found is not confirmed, a failed one does not count
    assert cell["rows"][0]["stopped"] and [p["confirmed"] for p in cell["rows"][0]["places"]] == [1, 1, 1, 1]
    assert card["missing"] == [] and card["totals"]["planted"]["templates"]["sessions"] == 4
    text = (tmp_path / "out" / "scorecard.txt").read_text()
    assert "Stop rule: a row ends after 2 sessions in a row that add no confirmed effect." in text
    assert "1 of 1 row(s) ended by the stop rule" in text and "not proof that nothing was left to find" in text
    # what a session is given does not depend on the rule, so nothing tells it
    agents = Agents(monkeypatch, lambda market, n: [signal()])
    run_bench(tmp_path / "plain", [], runs=2, **quiet)
    given = [{**s, "signals": None, "runs": len(s["runs"])} for s in agents.saw["none"]]
    agents = Agents(monkeypatch, lambda market, n: [signal()])
    run_bench(tmp_path / "ruled", [], runs=2, stop_after=2, **quiet)
    assert [{**s, "signals": None, "runs": len(s["runs"])} for s in agents.saw["none"]] == given
    configs = [sorted((f.name, f.read_text().replace(str(out), "OUT")) for f in Path(json.loads(
        (out / "scorecard.json").read_text())["cells"]["templates"]["none"]["runs"][1]["instance"], "config").glob("*.yaml"))
        for out in (tmp_path / "plain", tmp_path / "ruled")]
    assert configs[0] == configs[1]


@pytest.mark.parametrize("keep", [True, False])
def test_a_finished_row_is_made_longer_and_scored_whole(tmp_path, monkeypatch, markets, one_market, quiet, keep):
    a, b, c = ids(markets)[:3]
    plays = {1: [signal(a, confirmed=True)], 2: [], 3: [signal(b, confirmed=True)], 4: [signal(b, "duplicate", confirmed=True)], 5: [], 6: [],
             7: [signal(c, confirmed=True)]}
    agents = Agents(monkeypatch, lambda market, n: plays[n] if market == "planted" else [])
    out = tmp_path / "out"
    first = run_bench(out, [], runs=2, keep=keep, **quiet)
    card = rows.extend(out, 2, say=lambda _: None)
    cell = card["cells"]["templates"]["planted"]
    assert [r["label"] for r in cell["runs"]] == ["r1-01", "r1-02", "r1-03", "r1-04"]
    assert [r["started_from"] for r in cell["runs"]] == [None, "r1-01", "r1-02", "r1-03"]
    assert [s["signals"] for s in agents.saw["planted"]] == [[], [a], [a], [a, b]]
    assert [p["confirmed"] for p in cell["rows"][0]["places"]] == [1, 1, 2, 2] and cell["runs"][3]["on_record"]["did"] == "again"
    assert cell["runs"][:2] == [{**r, "instance": cell["runs"][i]["instance"]} for i, r in enumerate(first["cells"]["templates"]["planted"]["runs"])]
    assert card["bench"]["finished"] and card["missing"] == [] and card["bench"]["shared_record"]["sessions"] == 4
    assert "Made longer by 2 session(s) a row" in (out / "scorecard.txt").read_text()
    # with a rule the whole row is looked at: one of its last sessions had already added nothing
    card = rows.extend(out, 5, stop_after=2, say=lambda _: None)
    assert len(agents.saw["planted"]) == 5 and card["cells"]["templates"]["planted"]["rows"][0]["stopped"]
    # the rule it has holds until another is given, and a stopped row goes on without one
    rows.extend(out, 3, say=lambda _: None)
    assert len(agents.saw["planted"]) == 5
    card = rows.extend(out, 0, stop_after=3, say=lambda _: None)
    assert len(agents.saw["planted"]) == 6
    about = card["bench"]["shared_record"]
    assert about["sessions"] == 12 and [x["stop_after"] for x in about["extended"]] == [None, 2, 2, 3]


def test_an_interrupted_benchmark_is_taken_up_where_it_stopped(tmp_path, monkeypatch, markets, one_market, quiet):
    a, b = ids(markets)[:2]
    cut = []

    def play(market, n):
        if market == "planted" and n == 3 and not cut:
            cut.append(1)
            os.kill(os.getpid(), SIGINT)
            assert agents.cancel.wait(30)
            return "error", [signal(b, confirmed=True)]
        return [signal([a, None, b, None][n - 1 - len(cut) * (n > 3)], confirmed=True)] if market == "planted" else []

    agents = Agents(monkeypatch, play)
    out = tmp_path / "out"
    with pytest.raises(KeyboardInterrupt):
        run_bench(out, [], runs=4, parallel=1, **quiet)
    with pytest.raises(AgentError, match="not finished"):
        compare_shared(out, [out])
    card = rows.extend(out, 0, say=lambda _: None)
    cell = card["cells"]["templates"]["planted"]
    assert [r["ended"] for r in cell["runs"]] == ["finished"] * 4 and cell["rows"][0]["confirmed"] == sorted([a, b])
    assert [r["started_from"] for r in cell["runs"]] == [None, "r1-01", "r1-02", "r1-03"]       # the one cut off was held again
    assert len(card["cells"]["templates"]["none"]["runs"]) == 4 and card["missing"] == [] and card["bench"]["stopped"] is None


def test_sessions_cut_off_on_two_markets_at_once_are_both_held_again(tmp_path, monkeypatch, markets, one_market, quiet):
    a, b, c = ids(markets)[:3]
    cut, both = threading.Event(), threading.Barrier(2)

    def play(market, n):
        if n == 2 and not cut.is_set():
            if both.wait(30) == 0:
                os.kill(os.getpid(), SIGINT)
            assert agents.cancel.wait(30)
            return "error", [signal(c, confirmed=True)]
        return [signal([a, None, b][n - 1], confirmed=True)] if market == "planted" and n != 2 else []

    agents, out = Agents(monkeypatch, play), tmp_path / "out"
    with pytest.raises(KeyboardInterrupt):
        run_bench(out, [], runs=2, parallel=2, **quiet)
    card = json.loads((out / "scorecard.json").read_text())
    assert "KeyboardInterrupt" in card["bench"]["stopped"] and "INCOMPLETE" in (out / "scorecard.txt").read_text()
    for market in ("planted", "none"):
        assert [r["scored"] for r in card["cells"]["templates"][market]["runs"]] == [True, False]
    cut.set()
    card = rows.extend(out, 0, parallel=2, say=lambda _: None)
    assert card["missing"] == [] and card["bench"]["stopped"] is None and agents.most == 2
    for market in ("planted", "none"):
        runs = card["cells"]["templates"][market]["runs"]
        assert [(r["ended"], r["started_from"]) for r in runs] == [("finished", None), ("finished", "r1-01")]
        assert [len(s["runs"]) for s in agents.saw[market]] == [0, 1, 1]
    assert card["cells"]["templates"]["planted"]["rows"][0]["confirmed"] == sorted([a, b])


def test_a_place_is_taken_while_another_row_is_scored(tmp_path, monkeypatch, markets, one_market, quiet):
    """One place, two rows: the session of the second begins while the first one's is still being scored."""
    begun = threading.Event()

    def play(market, n):
        begun.set() if len(agents.saw) == 2 else None
        return []

    agents = Agents(monkeypatch, play)

    def score(*args):
        assert begun.wait(30)
        return Agents.score(*args)

    monkeypatch.setattr(trial, "score_run", score)
    card = run_bench(tmp_path / "out", [], runs=2, parallel=1, **quiet)
    assert agents.most == 1 and card["missing"] == [] and all(r["scored"] for c in card["cells"]["templates"].values() for r in c["runs"])


def test_a_benchmark_killed_outright_is_taken_up_from_the_last_session_that_ended(tmp_path, monkeypatch, markets, one_market, quiet):
    a, b = ids(markets)[:2]
    agents = Agents(monkeypatch, lambda market, n: [signal([a, b][n % 2], confirmed=True)] if market == "planted" else [])
    out = tmp_path / "out"
    run_bench(out, [], runs=2, **quiet)
    trial_folder = out / "trials" / "templates" / "planted"
    kept = json.loads((trial_folder / "rows.json").read_text())
    for name in ("trial.json", "scorecard.json", "report.txt"):                             # as if it had died during the second session
        (trial_folder / name).unlink(missing_ok=True)
    kept["cards"].pop("r1-02")
    kept["runs"][1] = {**kept["runs"][1], "ended": "not run", "run": None, "carried_on": None, "summary": None}
    (trial_folder / "rows.json").write_text(json.dumps(kept))
    card = json.loads((out / "scorecard.json").read_text())
    card["bench"]["finished"] = None
    del card["cells"]["templates"]["none"]                                                  # its first session had not ended
    (out / "scorecard.json").write_text(json.dumps(card))
    shutil.rmtree(out / "trials" / "templates" / "none")
    card = rows.extend(out, 0, say=lambda _: None)
    assert [len(s["runs"]) for s in agents.saw["planted"]] == [0, 1, 1] and card["missing"] == []
    assert [r["scored"] for r in card["cells"]["templates"]["planted"]["runs"]] == [True, True]


def test_a_row_is_not_made_longer_with_other_texts_settings_or_engine(tmp_path, monkeypatch, markets, one_market, quiet):
    agents = Agents(monkeypatch, lambda market, n: [])
    mine = tmp_path / "mine.md"
    mine.write_text("Look for anything.\n")
    out = tmp_path / "out"
    run_bench(out, [], runs=1, assignment=str(mine), **quiet)
    before = (out / "scorecard.json").read_text()

    def refused(match, **kw):
        with pytest.raises(AgentError, match=match):
            rows.extend(out, 1, say=lambda _: None, **kw)
        assert (out / "scorecard.json").read_text() == before and len(agents.saw["planted"]) == 1

    refused("--stop-after must be at least 1", stop_after=-1)
    refused("--parallel", parallel=0)
    with rows.only_one(out):
        refused("still running")
    mine.write_text("Look for something else.\n")
    refused("assignments changed since .*templates/planted")
    mine.write_text("Look for anything.\n")
    settings = out / "setups" / "templates" / "none" / "config" / "budgets.yaml"
    held = settings.read_text()
    settings.write_text(held + "\nextra: 1\n")
    refused("changed since these rows were run: templates/none$")
    settings.write_text(held)
    for name in ("universe", "costs"):                      # not a set-up's to change, but a session is given it all the same
        other = settings.with_name(f"{name}.yaml")
        held = other.read_text()
        other.write_text(held + "\nextra: 1\n")
        refused("changed since these rows were run: templates/none$")
        other.write_text(held)
    monkeypatch.setattr(rows, "engine_digest", lambda: "another")
    refused("the engine or its templates changed")
    with pytest.raises(AgentError, match="--add must be 0 or more"):
        rows.extend(out, -1)
    monkeypatch.undo()
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "scorecard.json").write_text(json.dumps({"bench": {"suite": "marketwide"}}))
    with pytest.raises(AgentError, match="no benchmark run with --shared-record"):
        rows.extend(plain, 1)


def test_a_session_saved_before_it_was_judged_is_judged_when_the_benchmark_goes_on(tmp_path, monkeypatch, markets, one_market, quiet):
    """Two rows of a market save one file. The first row's first session has ended and is not yet scored when the
    second row saves; then the benchmark dies."""
    a = ids(markets)[0]
    agents = Agents(monkeypatch, lambda market, n: [signal(a, confirmed=True)] if market == "planted" else [])
    out = tmp_path / "out"
    folder, first = out / "trials" / "templates" / "planted", []
    scoring, ended, saved = threading.Event(), threading.Event(), threading.Event()
    score, replace, why_unsound = trial.score_run, trial._replace, trial._why_unsound

    def slow(inst, run_id, answers, label):
        if label == "r2-01" and "planted" in str(inst.path):
            scoring.set()                          # one is scored at a time: the first row now waits with a session that has ended
            assert ended.wait(30)
        if label == "r1-01" and "planted" in str(inst.path) and not first:
            assert saved.wait(30)
            first.append((folder / "rows.json").read_text())
        return score(inst, run_id, answers, label)

    def judged(inst, entry):
        found = why_unsound(inst, entry)
        if entry["label"] == "r1-01" and "planted" in str(inst.path) and not first:
            assert scoring.wait(30)
            ended.set()
        return found

    def save(path, text):
        replace(path, text)
        if path == folder / "rows.json" and ended.is_set():
            saved.set()

    monkeypatch.setattr(trial, "score_run", slow)
    monkeypatch.setattr(trial, "_why_unsound", judged)
    monkeypatch.setattr(trial, "_replace", save)
    run_bench(out, [], runs=2, rows=2, parallel=4, **quiet)
    entries = {e["label"]: e for e in json.loads(first[0])["runs"]}
    assert entries["r1-01"]["ended"] == "finished" and entries["r1-01"].get("carried_on") is None and entries["r2-01"]["carried_on"]
    (folder / "rows.json").write_text(first[0])
    ran = len(agents.saw["planted"])
    card = rows.extend(out, 0, say=lambda _: None)
    runs = {r["label"]: r for r in card["cells"]["templates"]["planted"]["runs"]}
    left = [label for label in runs if entries[label]["ended"] == "not run"]
    assert len(agents.saw["planted"]) == ran + len(left) and "r1-01" not in left                  # paid for once
    assert runs["r1-01"]["scored"] and runs["r1-01"]["on_record"]["confirmed"] == [a] and runs["r1-02"]["started_from"] == "r1-01"
    assert Path(runs["r1-01"]["records"], "transcript.jsonl").is_file() and card["missing"] == []


def test_every_read_and_write_of_a_scorecard_is_under_one_lock(tmp_path, monkeypatch, markets, one_market, quiet):
    Agents(monkeypatch, lambda market, n: [])
    out, held = tmp_path / "out", []
    write, load = bench._write_scorecard, rows._saved

    def locked():
        try:
            with rows.only_one(out):
                return False
        except AgentError:
            return True

    monkeypatch.setattr(bench, "_write_scorecard", lambda *args: (held.append(("write", locked())), write(*args))[1])
    monkeypatch.setattr(rows, "_saved", lambda where: (held.append(("read", locked())), load(where))[1])
    run_bench(out, [], runs=1, **quiet)
    assert len(held) >= 4 and all(yes for _, yes in held) and not locked()
    held.clear()
    rows.extend(out, 1, say=lambda _: None)
    assert held[:2] == [("read", False), ("read", True)]            # looked at first, and read again once nothing else can write
    assert all(what == "write" and yes for what, yes in held[2:]) and len(held) >= 6 and not locked()


def test_the_instance_kept_to_go_on_from_has_no_key(tmp_path, monkeypatch, markets, one_market, quiet):
    Agents(monkeypatch, lambda market, n: [])
    settings = yaml.safe_load((TEMPLATES / "config" / "agents.yaml").read_text()) or {}
    (tmp_path / "keyed" / "config").mkdir(parents=True)
    (tmp_path / "keyed" / "config" / "agents.yaml").write_text(yaml.safe_dump({**settings, "auth": "api_key"}))
    (tmp_path / "keyed" / ".env").write_text("ANTHROPIC_API_KEY=" + "test-key-not-real\n")
    out = tmp_path / "out"
    run_bench(out, [read_setup(str(tmp_path / "keyed"))], runs=2, keep=False, **quiet)
    assert len(list((out / "trials").glob("*/*/instances/i-*"))) == 2                       # the last of each market's row
    assert holding(out, "test-key-not-real") == []


def test_a_refused_extension_leaves_no_key_behind(tmp_path, monkeypatch, markets, one_market, quiet):
    Agents(monkeypatch, lambda market, n: [])
    settings = yaml.safe_load((TEMPLATES / "config" / "agents.yaml").read_text()) or {}
    for name, changed, key in (("first", {"auth": "api_key"}, "ANTHROPIC_API_KEY"),
                               ("second", {"provider": "openai-compatible", "api": {"base_url": "https://models.example/v1", "key_env": "BENCH_KEY"}},
                                "BENCH_KEY")):
        (tmp_path / name / "config").mkdir(parents=True)
        (tmp_path / name / "config" / "agents.yaml").write_text(yaml.safe_dump({**settings, **changed}))
        (tmp_path / name / ".env").write_text(f"{key}=" + "test-key-not-real\n")
    out, brought = tmp_path / "out", []
    run_bench(out, [read_setup(str(tmp_path / name)) for name in ("first", "second")], runs=1, **quiet)
    bring = bench._bring_key
    monkeypatch.setattr(bench, "_bring_key", lambda inst, folder: (bring(inst, folder), brought.append((inst.path / ".env").is_file())))
    key = (tmp_path / "second" / ".env").read_text()
    (tmp_path / "second" / ".env").unlink()
    with pytest.raises(AgentError, match="set BENCH_KEY"):
        rows.extend(out, 1, say=lambda _: None)
    assert any(brought) and not list((out / "setups").glob("*/*/.env"))
    # nor does one whose last scorecard cannot be written
    (tmp_path / "second" / ".env").write_text(key)
    monkeypatch.setattr(bench, "_write_scorecard", lambda *args: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        rows.extend(out, 1, say=lambda _: None)
    assert not list((out / "setups").glob("*/*/.env"))


def test_a_session_that_could_not_be_scored_does_not_count_towards_the_stop_rule(tmp_path, monkeypatch, markets, one_market, quiet):
    a = ids(markets)[0]
    plays = {1: [signal(a, confirmed=True)], 2: [signal(cls="unscored")], 3: [signal(cls="unscored")], 4: [], 5: []}
    agents = Agents(monkeypatch, lambda market, n: plays[n] if market == "planted" else [signal(cls="unscored")] if n < 3 else [])
    card = run_bench(tmp_path / "out", [], runs=9, stop_after=2, **quiet)
    row, = card["cells"]["templates"]["planted"]["rows"]
    assert len(agents.saw["planted"]) == 5 and row["stopped"] and row["counted"] == 3 and row["unscored"] == ["r1-02", "r1-03"]
    assert len(agents.saw["none"]) == 4 and card["missing"] == []                  # what was run and what is shown agree


def test_a_row_can_change_model_on_its_way(tmp_path, monkeypatch, markets, one_market, quiet):
    agents = Agents(monkeypatch, lambda market, n: [])
    folder = tmp_path / "mixed"
    folder.mkdir()
    (folder / "bench.yaml").write_text("models: [cheap-1, cheap-1, strong-1]\n")
    del quiet["model"]
    out = tmp_path / "out"
    card = run_bench(out, [read_setup(str(folder))], runs=2, **quiet)
    rows.extend(out, 2, say=lambda _: None)
    assert [s["model"] for s in agents.saw["planted"]] == [s["model"] for s in agents.saw["none"]] == ["cheap-1", "cheap-1", "strong-1", "strong-1"]
    assert card["setups"][0]["model"] == "cheap-1, cheap-1, strong-1"
    assert "models by place in the row: cheap-1, cheap-1, strong-1" in (out / "scorecard.txt").read_text()


@needs_sandbox
def test_a_row_from_the_tools_to_the_scorecard(tmp_path, markets, one_market):
    """Four sessions a market: one registers an effect, one the same again, one fails, one finds the effect in another form."""
    market = markets[True]
    after = next(e for e in market.effects if e.kind == "event_after")
    since, look = f"data.ref('{after.source}.SINCE')", ["search_ledger", {}]
    first = register("After the event", f"{after.sign} * ({since} < {after.window}) * 1.0", **outcome_of(after))
    twin = register("Something else altogether", f"{after.sign} * ({since} < {after.window}) * 2.0", **outcome_of(after))
    other = register("A third idea", f"{-after.sign} * {since} * 1.0", **outcome_of(after))
    plays = {"alpha-one": [look, *first], "beta-two": [look, *twin], "delta-four": [look, *other]}        # nothing for the third: it breaks
    texts = {f"assignments/finder_method_{m}.md": f"Method {name}.\n"
             for m, name in zip("abcd", ("alpha-one", "beta-two", "gamma-three", "delta-four"))}
    setup = setup_folder(tmp_path, "keen", {"mode": "tools", "calls_by_strategy": plays}, texts, variants=["a", "b", "c", "d"])
    out = tmp_path / "out"
    card = run_bench(out, [read_setup(str(setup))], suite="marketwide", shared_record=True, markets=1, runs=4, parallel=2,
                     say=lambda _: None)

    planted, empty = (card["cells"]["keen"][m]["runs"] for m in ("planted", "none"))
    assert [r["ended"] for r in planted] == ["finished", "finished", "error", "finished"]
    assert [r["on_record"]["did"] for r in planted] == ["new", "again", "failed", "again"]
    assert planted[1]["signals"][0]["status"] == "duplicate" and planted[3]["signals"][0]["status"] == "registered"
    assert planted[3]["found"][after.id] == 1 and planted[3]["on_record"]["new_found"] == 0          # its own score is as ever
    assert [r["variant"] for r in empty] == ["b", "c", "d", "a"]
    assert [r["on_record"]["did"] for r in empty] == ["false", "failed", "false", "again"]
    row, = card["cells"]["keen"]["planted"]["rows"]
    assert row["found"] == [after.id] and [p["found"] for p in row["places"]] == [1, 1, 1, 1]
    assert [p["false_registered"] for p in card["cells"]["keen"]["none"]["rows"][0]["places"]] == [1, 1, 2, 2]

    replies = []
    for r in planted:
        lines = [json.loads(line) for line in (Path(r["records"]) / "transcript.jsonl").read_text().splitlines()]
        replies.append([json.loads(b["content"][0]["text"]) for e in lines if e.get("type") == "user" for b in e["message"]["content"]])
        assert "confirm" not in json.dumps(replies[-1][:1]) and not any(e.id in json.dumps(lines) for e in market.effects)
    assert ledger_rows(replies[0][0]["result"]) == {}
    assert "After the event" in json.dumps(replies[1][0]) and "Something else altogether" in json.dumps(replies[3][0])
    text = (out / "scorecard.txt").read_text()
    assert "1 added a planted effect; 2 registered only what was on record; 1 failed" in text
    assert "started with the ledger left by r1-02" in (out / "trials" / "keen" / "planted" / "report.txt").read_text()


def test_rows_on_another_provider_and_made_longer(tmp_path, monkeypatch, markets, one_market, quiet):
    a, b = ids(markets)[:2]
    apis = []

    def play(market, n):
        return {1: [signal(a, confirmed=True)], 2: ("error", [signal(b, confirmed=True)])}.get(n, []) if market == "planted" else []

    agents = Agents(monkeypatch, play)
    stand_in = trial.run_agent
    monkeypatch.setattr(trial, "run_agent", lambda *args, bench_api=None, **kw: apis.append(bench_api) or stand_in(*args, bench_api=bench_api, **kw))
    folder = tmp_path / "other"
    (folder / "config").mkdir(parents=True)
    settings = yaml.safe_load((TEMPLATES / "config" / "agents.yaml").read_text()) or {}
    (folder / "config" / "agents.yaml").write_text(yaml.safe_dump(
        {**settings, "provider": "openai-compatible", "api": {"base_url": "https://models.example/v1", "key_env": "BENCH_KEY"}}))
    (folder / ".env").write_text("BENCH_KEY=" + "test-key-not-real\n")
    out = tmp_path / "out"
    card = run_bench(out, [read_setup(str(folder))], runs=2, **quiet)
    assert card["setups"][0]["provider"] == "openai-compatible"
    runs = card["cells"]["other"]["planted"]["runs"]
    assert [r["scored"] for r in runs] == [True, False] and [r["carried_on"] for r in runs] == [True, False]
    card = rows.extend(out, 1, say=lambda _: None)                      # with the key the set-up's folder holds
    assert [r["started_from"] for r in card["cells"]["other"]["planted"]["runs"]] == [None, "r1-01", "r1-01"]
    assert agents.saw["planted"][2]["signals"] == [a] and {api.key for api in apis} == {"test-key-not-real"} and len(apis) == 6
    assert not any("test-key-not-real" in f.read_text(errors="replace") for f in out.rglob("*") if f.is_file())
    (folder / ".env").unlink()
    with pytest.raises(AgentError, match="set BENCH_KEY"):
        rows.extend(out, 1, say=lambda _: None)


def test_rows_on_codex_wait_for_the_plans_limit(tmp_path, monkeypatch, markets, one_market, quiet):
    """The dry run is real, on the stub of Codex; the sessions are stood in for."""
    monkeypatch.setattr(codex, "SYSTEM_SETTINGS", tmp_path / "etc-codex")
    monkeypatch.setattr(codex, "_logins", {})
    folder, apis, said = tmp_path / "plan", [], []
    (folder / "config").mkdir(parents=True)
    (folder / "config" / "agents.yaml").write_text(yaml.safe_dump({"provider": "codex", "parallel": 1, "work_dir": str(tmp_path / "work"), "codex": {
        "home": str(make_login(tmp_path / "login")), "command": str(codex_stub.install(tmp_path / "bin"))}}))

    def play(market, n):
        if len(apis) == 2:
            apis[-1].stopped = "the plan's usage limit was reached"
            return "error", []
        return []

    agents = Agents(monkeypatch, play)
    stand_in = trial.run_agent
    monkeypatch.setattr(trial, "run_agent", lambda *args, bench_api=None, **kw: apis.append(bench_api) or stand_in(*args, bench_api=bench_api, **kw))
    out = tmp_path / "out"
    card = run_bench(out, [read_setup(str(folder))], runs=2, **{**quiet, "model": "gpt-6.2-sol", "say": said.append})
    assert len(apis) == 2 and card["setups"][0]["effort"] == "medium" and sum("dry run" in text for text in said) == 1
    assert sum(r["ended"] == "not run" for m in ("planted", "none") for r in card["cells"]["plan"][m]["runs"]) == 2 and card["missing"]
    card = rows.extend(out, 0, say=said.append)                          # later: the sessions that were not held
    assert len(apis) == 4 and sum("dry run" in text for text in said) == 2 and not (out / "dry-run").exists()
    assert [r["ended"] for m in ("planted", "none") for r in card["cells"]["plan"][m]["runs"]].count("finished") == 3


def test_the_commands(tmp_path, monkeypatch, markets, one_market, quiet, capsys):
    a = ids(markets)[0]
    agents = Agents(monkeypatch, lambda market, n: [signal(a, confirmed=True)] if market == "planted" and n == 1 else [])
    out = tmp_path / "out"
    assert main(["agent", "bench", "--suite", "marketwide", "--shared-record", "--markets", "1", "--rows", "2", "--runs", "4", "--stop-after", "2",
                 "--model", MODEL, "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "2 row(s) of up to 4 a market" in text and "2 of 2 row(s) ended by the stop rule" in text
    assert len(agents.saw["planted"]) == 3 + 2 and len(agents.saw["none"]) == 2 + 2          # the effect is found by the first row alone
    assert main(["agent", "extend-shared", str(out), "--add", "1", "--stop-after", "0"]) == 0
    assert "Made longer by 1 session(s) a row" in capsys.readouterr().out and len(agents.saw["planted"]) == len(agents.saw["none"]) == 2 * 5
    assert main(["agent", "extend-shared", str(tmp_path / "nowhere"), "--add", "1"]) == 2
    with pytest.raises(SystemExit):
        main(["agent", "extend-shared", str(out)])                  # how many has to be said


# ---------- a row and independent sessions ----------

def test_the_expected_curve_of_independent_sessions_by_hand():
    # three sessions: {a, b}, {a}, {}. One: (2 + 1 + 0) / 3. Two: ab+a = 2, ab+none = 2, a+none = 1. All three: 2.
    sessions = [{"a", "b"}, {"a"}, set()]
    assert [expected_different(sessions, k) for k in (1, 2, 3)] == pytest.approx([1, 5 / 3, 2])
    for k in range(1, 6):                                            # and against every choice, counted out
        many = [{"a"}, {"a", "b"}, {"c"}, set(), {"b", "d"}, {"a"}]
        chosen = list(itertools.combinations(many, k))
        assert expected_different(many, k) == pytest.approx(sum(len(set().union(*c)) for c in chosen) / len(chosen))
    assert curve([{"a"}, {"a"}, {"b", "c"}]) == [1, 1, 3]


def test_the_range_is_never_narrower_than_one_effect_in_one_market():
    assert over_markets([1.0])["range_90"] is None
    five = over_markets([1.0] * 5)                                   # all agree: the floor sqrt(1/5), over sqrt(5), times t of 4
    assert five["range_90"] == pytest.approx([1 - 2.132 / 5, 1 + 2.132 / 5])
    apart = over_markets([0.0, 1.0, 2.0, 3.0, 4.0])
    assert apart["range_90"][1] == pytest.approx(2 + 2.132 * 1.5811388 / 5 ** 0.5)


def test_where_a_row_stands_between_two_models():
    own, other = [[{"a"}] * 4] * 5, [[{"a", "b", "c", "d", "e"}] * 4] * 5

    def stands(row):
        return set_against([[row]] * 5, {"own": own, "other": other})["from_halfway"]["verdict"]

    assert stands([{"a"}, {"b"}, {"c"}, {"d"}]) == "nearer to the other model"
    assert stands([{"a"}, {"a"}, {"b"}, set()]) == "nearer to its own"
    assert stands([{"a"}, {"b"}, {"c"}, set()]) == "cannot tell"
    same = set_against([[[{"a"}] * 4]] * 5, {"own": own, "other": own})
    assert same["gap"]["verdict"] == "cannot tell" and same["from_halfway"]["verdict"] == "no sure gap"
    against = set_against([[[{"a"}, {"b"}]]] * 5, {"own": own})
    assert against["curves"] == {"shared": [1, 2], "own": [1, 1]} and against["against"]["own"]["verdict"] == "more"
    assert "gap" not in against


def test_what_an_effect_costs():
    money = rates([1.0, 1.0, 2.0], [0.5, 1.0, 1.5])
    assert money == {"so_far": [0.5, 1.0, 0.75], "further": [0.5, None, 0.5]}
    assert rates([0.0, 1.0], [0.5, 1.0])["so_far"] == [None, 1.0]
    spent = {"cost_usd": [0.5, 1.0, 1.5], "minutes": [2.0, 4.0, 6.0]}
    assert to_reach([1.0, 1.0, 2.0], spent, 2) == {"sessions": 3, "cost_usd": 1.5, "minutes": 6.0}
    assert to_reach([1.0, 1.0, 2.0], spent, 3) is None


@pytest.fixture
def cards(tmp_path, monkeypatch, markets, one_market, quiet):
    """A shared record of a weak model, and its own and a stronger model's independent sessions, on one market."""
    a, b, c, d = ids(markets)[:4]
    row = {1: [signal(a, confirmed=True)], 2: ("error", []), 3: [signal(a, "duplicate", confirmed=True), signal(b, confirmed=True)], 4: []}
    Agents(monkeypatch, lambda market, n: row[n] if market == "planted" else [signal(confirmed=n == 1)])
    run_bench(tmp_path / "shared", [], runs=4, stop_after=None, **quiet)

    alone = {k: v for k, v in quiet.items() if k != "shared_record"}
    setup = tmp_path / "with"
    setup.mkdir()
    (setup / "bench.yaml").write_text("series: true\n")
    for name, model, gets in (("own", MODEL, [a]), ("other", "strong-1", [a, b, c, d])):
        Agents(monkeypatch, lambda market, n, gets=gets: [signal(e, confirmed=True) for e in gets] if market == "planted" else [signal()])
        run_bench(tmp_path / name, [read_setup(str(setup))], runs=3, **{**alone, "model": model})
    return tmp_path


def rewritten(folder: Path, name: str, change) -> Path:
    doc = json.loads((folder / "own" / "scorecard.json").read_text())
    change(doc)
    (folder / name).mkdir()
    (folder / name / "scorecard.json").write_text(json.dumps(doc))
    return folder / name


def test_a_shared_record_against_independent_sessions(cards, markets, capsys):
    result = compare_shared(cards / "shared", [cards / "own"], [cards / "other"])
    confirmed = result["confirmed"]
    assert confirmed["curves"] == {"shared": [1, 2, 2], "own": [1, 1, 1], "other": [4, 4, 4]}
    assert confirmed["against"]["own"]["mean"] == 1 and confirmed["against"]["own"]["verdict"] == "cannot tell"       # one market
    assert result["found"]["from_halfway"]["mean"] == pytest.approx(2 - 2.5) and "from_halfway" not in confirmed
    money = result["money"]
    assert money["shared"]["cost_usd"] == pytest.approx([0.5, 1.5, 2.0])             # the failed session is paid for too
    assert money["shared"]["so_far"] == pytest.approx([0.5, 0.75, 1.0]) and money["shared"]["further"] == [0.5, 1.0, None]
    assert money["own"]["cost_usd"] == pytest.approx([0.5, 1.0, 1.5]) and money["own"]["minutes"] == pytest.approx([2, 4, 6])
    assert result["to_reach"][1] == {"effects": 2, "own": None, "shared": {"sessions": 2, "cost_usd": 1.5, "minutes": 6.0},
                                     "other": {"sessions": 1, "cost_usd": 0.5, "minutes": 2.0}}
    assert result["sides"]["own"]["false"]["none"]["false_registered"] == {"shared": 4, "independent_a_session": 1}
    assert result["confirmable"] == [len(confirmable(markets[True], HELD_BACK))]
    assert result["sides"]["own"]["differs_in"] == ["texts or settings files"] or result["sides"]["own"]["differs_in"] == []
    assert any(d.startswith("model (") for d in result["sides"]["other"]["differs_in"])

    assert main(["agent", "compare-shared", str(cards / "shared"), "--own", str(cards / "own"), "--other", str(cards / "other")]) == 0
    text = capsys.readouterr().out
    assert "one market gives no range: cannot tell" in text and "so there is no gap to divide" in text
    assert "whose cost is counted all the same: shared record 1" in text
    assert "False signals over a row, empty market: shared record 4.0 (1.0 confirmed) in 4.0 sessions; own, in as many: 4.0 (0.0 confirmed)" in text
    assert main(["agent", "compare-shared", str(cards / "shared"), "--own", str(cards / "own"), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["confirmed"]["against"]["own"]["mean"] == 1
    assert format_shared_comparison(compare_shared(cards / "shared", [], [cards / "other"])).count("other, independent (expected)") == 7


def test_copies_count_on_both_sides(cards, tmp_path, monkeypatch, one_market, markets, quiet):
    """The same sessions, on one record and apart: an effect confirmed only by a copy of an unconfirmed signal, and
    one that only a copy matches. Neither session's own score counts them."""
    a, b = ids(markets)[:2]
    plays = [signal(a), signal(a, "duplicate", confirmed=True, of="sig-0001"), signal(b, "duplicate", of="sig-0001")]
    Agents(monkeypatch, lambda market, n: plays if market == "planted" else [])
    run_bench(tmp_path / "copies-row", [], runs=1, **quiet)
    card = run_bench(tmp_path / "copies-alone", [read_setup(str(cards / "with"))], runs=1, **{k: v for k, v in quiet.items() if k != "shared_record"})
    session, = card["cells"]["with"]["planted"]["runs"]
    assert session["confirmed"][a] == 0 and session["found"][b] == 0 and session["confirmed_count"] == 0
    result = compare_shared(tmp_path / "copies-row", [tmp_path / "copies-alone"])
    assert result["found"]["curves"] == {"shared": [2], "own": [2]} and result["confirmed"]["curves"] == {"shared": [1], "own": [1]}

    def without(doc):
        for run in doc["cells"]["with"]["planted"]["runs"]:
            del run["signals"]

    with pytest.raises(AgentError, match="does not list the signals of session 01, so its copies cannot be counted"):
        compare_shared(cards / "shared", [rewritten(cards, "bare", without)])


def test_a_stopped_row_is_level_in_the_comparison(cards, tmp_path, monkeypatch, markets, one_market, quiet):
    a = ids(markets)[0]
    Agents(monkeypatch, lambda market, n: [signal(a, confirmed=True)] if market == "planted" and n == 1 else [])
    run_bench(tmp_path / "stopped", [], runs=9, stop_after=1, **quiet)
    result = compare_shared(tmp_path / "stopped", [], [cards / "other"])                 # two sessions held, three to compare with
    assert result["confirmed"]["curves"]["shared"] == [1, 1, 1] and result["money"]["shared"]["cost_usd"] == [0.5, 1.0, 1.0]
    assert "1 of 1 rows ended by the stop rule (1 sessions without a new effect) and are taken as level" in format_shared_comparison(result)


def test_what_cannot_be_compared_is_refused(cards, tmp_path):
    shared, own, other = (cards / n for n in ("shared", "own", "other"))
    for match, args in (("holds independent sessions", (own, [own])), ("give independent sessions", (shared, [])),
                        ("holds rows that share a record", (shared, [shared])), ("given twice", (shared, [own, own])),
                        ("--own takes sessions of the model", (shared, [other])), ("differ in model", (shared, [], [own, other])),
                        ("no set-up named", (shared, [own], None))):
        with pytest.raises(AgentError, match=match):
            compare_shared(*args, **({"own_setup": "nobody"} if match == "no set-up named" else {}))
    for name, match, change in (
            ("seeds", r"different markets \(seeds\)", lambda d: d["bench"].update(seeds=[1])),
            ("version", "different generator versions", lambda d: d["bench"].update(generator_version="0")),
            ("suite", "is of --suite sources", lambda d: d["bench"].update(suite="sources")),
            ("half", "is not finished", lambda d: d["bench"].update(finished=None)),
            ("reserved", "reserved benchmark", lambda d: d["bench"].update(reserved=True))):
        with pytest.raises(AgentError, match=match):
            compare_shared(shared, [rewritten(cards, name, change)])
    old = rewritten(cards, "older", lambda d: d["bench"].update(engine_commit="0" * 40))
    assert any(d.startswith("engine (") for d in compare_shared(shared, [old])["sides"]["own"]["differs_in"])             # named, not refused
    with pytest.raises(AgentError, match="compare-shared"):
        compare_scorecards(shared, own)


@pytest.mark.parametrize("match, kw", [
    ("--shared-record is for --suite marketwide, not graded", dict(suite="graded")),
    ("--shared-record is for --suite marketwide, not developer", dict(suite="developer")),
    ("goes with neither --reserved", dict(reserved=True)),
    ("goes with neither --reserved", dict(evaluator=True)),
    ("--rows must be at least 1", dict(rows=0)),
    ("--parallel must be at least 1", dict(parallel=0)),
    ("also say how many sessions a row may have at most: --runs", dict(stop_after=3)),
    ("--stop-after must be at least 1", dict(stop_after=0, runs=5)),
    ("only for --shared-record", dict(shared_record=False, rows=2)),
    ("only for --shared-record", dict(shared_record=False, stop_after=2)),
])
def test_a_benchmark_that_cannot_share_a_record_is_refused(tmp_path, quiet, match, kw):
    with pytest.raises(AgentError, match=match):
        run_bench(tmp_path / "out", [], **{**quiet, **kw})
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("text, match", [
    ("assignments: []", "must be a list of assignment files"), ("assignments: [a.md]\nassignment: b.md", "in place of assignment"),
    ("models: strong-1", "must be a list of model ids"), ("models: [x]\nmodel: y", "in place of model")])
def test_a_set_up_with_a_bad_list_is_refused(tmp_path, text, match):
    (tmp_path / "s").mkdir()
    (tmp_path / "s" / "bench.yaml").write_text(text)
    with pytest.raises(AgentError, match=match):
        read_setup(str(tmp_path / "s"))


def test_lists_need_a_shared_record_and_every_assignment_must_exist(tmp_path, quiet, one_market):
    for key in ("assignments", "models"):
        with pytest.raises(AgentError, match=f"'{key}' is only for --shared-record"):
            run_bench(tmp_path / "out", [Setup("mine", None, **{key: ("x",)})], suite="marketwide")
    with pytest.raises(AgentError, match="nowhere.md"):
        run_bench(tmp_path / "out", [Setup("mine", None, assignments=("finder_open.md", "nowhere.md"))], **quiet)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("args, match", [(["--part", "compare", "--markets", "9"], "--markets must be at least 10"), (["--markets", "5"], "at least 10"),
                                         (["--part", "stop", "--markets", "0"], "must be at least 1"), (["--workers", "0"], "must be at least 1"),
                                         (["--part", "curves", "--experiments", "0"], "must be at least 1")])
def test_the_study_refuses_sizes_it_cannot_run(monkeypatch, capsys, args, match):
    from tests import study_shared_record as study

    monkeypatch.setattr(study, "library", lambda *args: pytest.fail("it was started"))
    monkeypatch.setattr("sys.argv", ["study", *args])
    with pytest.raises(SystemExit):
        study.main()
    assert match in capsys.readouterr().err
    monkeypatch.setattr(study, "library", lambda count, *rest: (_ for _ in ()).throw(KeyboardInterrupt(count)))
    monkeypatch.setattr("sys.argv", ["study", "--part", "curves", "--markets", "2"])             # a small library will do for the others
    with pytest.raises(KeyboardInterrupt):
        study.main()
