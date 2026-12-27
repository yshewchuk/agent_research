"""Finder sessions that share a record (`research agent bench --shared-record`): what is carried from one to the
next, what each is given, how a row is scored, and how it is set against independent sessions. No model is called."""
from __future__ import annotations

import copy
import itertools
import json
import os
import threading
from pathlib import Path
from signal import SIGINT

import pytest

from engine.agents import AgentError, bench, shared_record, trial
from engine.agents.bench import Setup, read_setup, run_bench
from engine.agents.bench_market import HELD_BACK
from engine.agents.graded_scorecard import compare_scorecards
from engine.agents.marketwide_market import marketwide_market
from engine.agents.shared_record import (add_record_scores, compare_shared, confirmable, curve, deal, expected_different,
                                         format_shared_comparison, over_markets, side_of_zero)
from engine.cli import main
from engine.config import Instance
from engine.ledger import Ledger
from tests.agentkit import MODEL, ledger_rows
from tests.test_bench import needs_sandbox, scripted as register, setup_folder
from tests.test_marketwide_bench import outcome_of


@pytest.fixture(scope="module")
def markets():
    return {True: marketwide_market(0), False: marketwide_market(0, planted=False)}


@pytest.fixture
def one_market(markets, monkeypatch):
    monkeypatch.setattr(bench, "marketwide_market", lambda seed, planted: markets[planted])


# ---------- what each session is given ----------

def test_assignments_go_round_and_no_place_in_the_row_keeps_the_same_one():
    rows = [deal(["x", "y", "z"], [], 1, 7, market)[0] for market in range(6)]
    assert [a for a, _ in rows[0]] == ["x", "y", "z", "x", "y", "z", "x"]
    assert [a for a, _ in rows[1]] == ["y", "z", "x", "y", "z", "x", "y"]
    for place in range(7):
        assert sorted(row[place][0] for row in rows) == ["x", "x", "y", "y", "z", "z"]
    assert deal(["x", "y"], [], 2, 2, 0) == [[("x", None), ("y", None)], [("y", None), ("x", None)]]      # and from row to row
    both = deal(["x", "y"], ["a", "b", "c"], 1, 6, 0)[0]
    assert len(set(both)) == 6                                                      # every assignment with every method
    assert deal(["x"], [], 1, 3, 4) == [[("x", None)] * 3]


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
                                                        left=left, assignment=assignment.name, variant=variant))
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
    assert card["bench"]["shared_record"] == {"rows": 1, "sessions": 3} and card["bench"]["sessions"] == 6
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
    assert row["counted"] == 3 and row["failed"] == ["r1-02", "r1-03", "r1-04"] and row["confirmed"] == sorted([a, d])
    assert [p["confirmed"] for p in row["places"]] == [1, 1, 1, 1, 2, 2]
    assert row["places"][-1]["cost_usd"] == pytest.approx(2.5)                   # what a failed session cost is counted
    assert "3 session(s) failed. They left nothing" in (tmp_path / "out" / "scorecard.txt").read_text()
    for r in cell["runs"]:                                          # --no-keep: the ledgers' files are kept, not the instances
        assert not r["instance"] or not Path(r["instance"]).exists()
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
    assert [len(s["runs"]) for s in agents.saw["planted"]] == [0, 1, 2] * 2 and agents.most == 1       # rows apart, one at a time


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
