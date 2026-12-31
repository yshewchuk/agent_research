"""Evaluating a five-minute strategy from the ledger, end to end on a made-up real store: `evaluate_strategy`, the
owner's command and the evaluator's tools, with the strategy's code in the sandbox.

The blocks are shortened to fit: discovery is 2019, the signal test the first half of 2020, and the
strategies' final test the second half. The last bars of a session echo its first ones in FABLE-01, which a finder's
run registers as a signal and a developer's run trades. The tests share one instance and run in order: a
final test, once released, stays released."""
import json
import re
from datetime import date, timedelta

import numpy as np
import pytest
import yaml

import engine.evaluation as wiring
from engine import paper
from engine.cli import main
from engine.config import ConfigError, Instance
from engine.evaluation import SIGNAL_CHANGED, EvaluationError, checked_spec, code_checksum, evaluate_strategy, holdout_span, web_discount
from engine.instance import init_instance
from engine.gates.part_of_stress import replays
from engine.intraday import session_schedule
from engine.intraday_market import Fund, make_market, write_market
from engine.ledger import Ledger
from engine.ranking import for_developers, kept_runs
from engine.ranking.strategies import add_support, expect, report, strategy_list
from engine.ranking.strategies import settings_of as ranking_settings
from engine.ranking.strategy_evidence import development_side, read
from engine.runs import end_run, start_run
from engine.sandbox import lockdown
from engine.sessions import closes, sessions_between
from engine.storage import open_storage
from engine.tools import call_tool, how_strong
from engine.tools import intraday as intraday_tools
from tests.stores import set_config

SUPPORT = lockdown.support()
pytestmark = [pytest.mark.heavy, pytest.mark.skipif(
    not SUPPORT["ok"], reason="runner isolation needs x86_64 Linux with Landlock and seccomp: " + "; ".join(SUPPORT["missing"]))]

FIRST, SEEN, LAST = date(2019, 1, 1), "2020-06-30", "2020-12-31"
BLOCKS = {"discovery_start": "2019-01-01", "signal_test_start": "2020-01-01", "strategy_test_start": "2020-07-01",
          "walk_forward_train_sessions": 120, "walk_forward_test_sessions": 60}
SIGNAL = '''def signal(data):
    c = data.clock()
    x = data.series("FABLE-01") / data.series("FABLE-01", "open").shift(5) - 1
    early = x.where(c.bars_since_open == 6).groupby(c.session).ffill()
    out = early.where(c.bars_to_close == 7)
'''
# One early value differs a little on a long history: too little to change a trade. Registration would refuse it.
PEEKS = SIGNAL + '''    if len(data.days) > 25000:
        out = out.copy()
        out.iloc[int(np.flatnonzero(out.notna())[9])] *= 1.001
    return out
'''
HONEST = SIGNAL + "    return out\n"
# The same in the final test: a value of its first weeks is another one once nearly all of the test is known.
PEEKS_LATER = SIGNAL + '''    if len(data.days) > 37000:
        out = out.copy()
        given = np.flatnonzero(out.notna())
        out.iloc[int(given[given > 30000][0])] *= 1.001
    return out
'''
CODE = '''PARAMS = {"size": 0.9}
SIGNALS = ["sig-0001"]
DECISIONS = ["close-7", "close-2"]
FLAT = True


def decide(data, state, params):
    reading = data.signal("sig-0001", bars=1).iloc[-1]
    return {"FABLE-01": params["size"]} if reading > 0 else {}
'''
FORM = {"title": "Echo", "description": "Holds FABLE-01 into the close after a good opening.", "rationale": "The close echoes the opening."}


# the comparison with the holding spread over the whole day is for the owner alone (engine/gates/whole_day.py)
WHOLE_DAY = ("whole_day", "whole day", "time_of_day_brought", "spread over")


def use(inst, run, name, **args):
    reply = call_tool(inst, run, name, args)
    assert reply["status"] == "ok", str(reply)
    return reply


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    inst = Instance(init_instance(tmp_path_factory.mktemp("intraday-evaluation") / "inst", "calibration"))
    funds = {"FABLE-01": Fund(planted=2.5), "FABLE-02": Fund(beta=0.0)}
    write_market(inst, *make_market(funds, FIRST, date(2020, 12, 31), 0), blocks=BLOCKS)
    set_config(inst, "research", bootstrap_samples=100, lookahead_bands=1, lookahead_bands_at_registration=2, strength_shown=True)
    f = inst.config_dir / "evaluation.yaml"
    settings = yaml.safe_load(f.read_text())
    settings["intraday"]["stress"].update(missed_order_seeds=5, resampling_samples=200)
    settings["intraday"]["evidence"].update(samples=500)
    f.write_text(yaml.safe_dump(settings))
    finder = start_run(inst, open_storage(inst), "finder", "intraday")["id"]
    test = use(inst, finder, "test_signal", code=HONEST, outcome={"kind": "forward_return", "symbol": "FABLE-01", "window": "to_close"})
    use(inst, finder, "register_signal", trial_id=test["trial_id"], title="Opening return", predicts="FABLE-01 to the close", reason="planted")
    end_run(inst, finder)
    developer = start_run(inst, open_storage(inst), "developer", "intraday")["id"]
    ids = {}
    for name, code in (("good", CODE), ("again", CODE.replace("0.9", "0.8")), ("followed", CODE.replace("0.9", "0.7"))):
        shown = use(inst, developer, "run_research_backtest", code=code)
        assert not [word for word in WHOLE_DAY if word in json.dumps(shown)]
        assert list(shown["result"])[-1] == "expected_from_here" and "expected" in shown["result"]["expected_from_here"], shown["result"]["expected_from_here"]
        ids[name] = use(inst, developer, "submit_strategy", code=code, **FORM)["result"]["strategy_id"]
    end_run(inst, developer)
    return inst, ids


@pytest.fixture
def loads(monkeypatch):
    seen, real = [], wiring._load

    def spy(inst, storage, store, cap, symbols=None):
        seen.append(str(cap))
        return real(inst, storage, store, cap, symbols)

    monkeypatch.setattr(wiring, "_load", spy)
    return seen


def gate(record, name):
    return next(g for g in record["report"]["gates"] if g["name"] == name)


def set_last_day(inst, track, daily=None):
    settings = yaml.safe_load((inst.config_dir / "evaluation.yaml").read_text())
    settings["intraday"]["holdout_last_day"] = track
    settings["holdout_last_day"] = daily
    (inst.config_dir / "evaluation.yaml").write_text(yaml.safe_dump(settings))


def test_the_evaluation_reads_no_bar_after_development_unless_released(setup, loads):
    inst, ids = setup
    record = evaluate_strategy(inst, ids["good"], release=False)
    assert record["verdict"] == "holdout_not_released", record["failure"]
    assert loads == [SEEN] and not Ledger(inst.ledger_dir).holdout_releases()
    audit = gate(record, "audit")
    assert audit["numbers"]["bars"] == len(sessions_between(FIRST, date(2020, 6, 30)))
    assert record["holdout"]["bars"] == len(sessions_between(date(2020, 7, 1), date(2020, 12, 31)))
    # the audit agrees with the developer's backtest: one simulator, one comparison
    outlook = Ledger(inst.ledger_dir).read_strategy(ids["good"])["development"]["outlook"]["edge"]
    assert [c["passed"] for c in audit["checks"] if c["name"] == "reproduces_report"] == [True]
    assert audit["numbers"]["edge"]["t"] == pytest.approx(outlook["t"])
    # signals were worked out again on histories cut inside sessions and between them
    assert [c["passed"] for c in audit["checks"] if c["name"] == "development_signals_unchanged"] == [True]
    assert len(record["development_check"]["signal_cutoffs"]) >= 3
    assert (record["interval"], record["counted_in"], record["placement_bars"]) == ("5m", "sessions", 1)
    assert record["schedule"] == {"decisions": ["close-7", "close-2"], "flat": True}
    assert set(record["sizes_by_time_of_day"]) == {"78"}         # its three short sessions opened lower, so nothing was held
    with open(record["report_path"]) as page:
        text = page.read()
    assert "decides at close-7, close-2" in text and "sessions to 2020-12-31" in text


def test_a_backtest_showed_what_its_evaluation_gives(setup):
    """The figure of what is expected from here, with the first of the late fills as the run one bar late. The evaluation counts the
    session's later backtests as well, so the tries are set to those of the time."""
    inst, ids = setup
    ledger, spec = Ledger(inst.ledger_dir), Ledger(inst.ledger_dir).read_strategy(ids["good"])
    record = evaluate_strategy(inst, ids["good"], release=False)
    trial = next(t for t in ledger.trials(spec["run"]) if t["tool"] == "run_research_backtest")
    shown, settings = trial["backtest"]["expected_from_here"], ranking_settings(inst)
    s = read(spec, {**development_side(record), "tries": 2}, settings.return_weight)              # the finder's one and this one
    add_support(s, for_developers.signals_known(inst, ledger, "intraday", spec["seen_through"]))
    e = expect(s, settings, unseen=False)
    assert [shown["expected"], *shown["range_90"]] == pytest.approx([e.expected, e.low, e.high], abs=5e-5)
    assert shown["claim"] == "return" and trial["from_here_seconds"] < 120


def test_replays_side_by_side_give_what_one_after_another_does(setup, monkeypatch):
    inst, ids = setup
    used, real = [], wiring.Processes
    monkeypatch.setattr(wiring, "Processes", lambda *args: used.append(args) or real(*args))
    f = inst.config_dir / "runner.yaml"
    was, reports = f.read_text(), []
    try:
        for parallel in (3, 1):
            set_config(inst, "runner", parallel_simulations=parallel)
            reports.append(evaluate_strategy(inst, ids["good"], release=False)["report"])
    finally:
        f.write_text(was)
    assert reports[0] == reports[1] and len(used) == 1


def test_a_signal_that_changes_an_earlier_value_later_on_is_rejected(setup, loads, monkeypatch):
    inst, ids = setup
    monkeypatch.setattr(wiring, "signal_codes", lambda _ledger, _spec: {"sig-0001": PEEKS})
    record = evaluate_strategy(inst, ids["good"])
    assert (record["verdict"], record["failure_category"]) == ("rejected", SIGNAL_CHANGED)
    assert record["failure"] == {"gate": "audit", "checks": ["development_signals_unchanged"]}
    assert loads == [SEEN] and not Ledger(inst.ledger_dir).holdout_releases()


def test_histories_are_cut_inside_sessions_and_at_their_closes():
    clock = session_schedule(FIRST, date(2020, 12, 31))
    first = int(np.flatnonzero(clock["to_close"] == 0)[300]) + 1

    class Bars:
        def __init__(self, clock):
            self.clock = clock

        def __len__(self):
            return len(clock["to_close"])

    for _ in range(20):
        cuts = wiring._cutoffs(Bars(clock), first)
        closes = [clock["to_close"][cut] == 0 for cut in cuts]
        assert min(cuts) >= first and any(closes) and not all(closes)
    assert len(wiring._cutoffs(Bars(None), first)) >= 3          # daily bars keep the draw as it is


def test_the_track_has_a_last_day_of_its_own(setup):
    inst, _ids = setup
    storage = open_storage(inst)

    def span():
        return holdout_span(inst, storage, "intraday", SEEN, wiring._config(inst, "intraday")[1], None)

    try:
        for track, daily, expected in ((None, "2020-08-31", LAST), ("2020-09-30", None, "2020-09-30"), ("2020-09-30", "2020-08-31", "2020-09-30")):
            set_last_day(inst, track, daily)
            assert span() == (expected, len(sessions_between(date(2020, 7, 1), date.fromisoformat(expected))))
            assert str(wiring.evaluation_config(inst)[1]) == str(daily)
        for bad, error in (("2021-01-31", "end on 2020-12-31"), (SEEN, "not after the seen-through day")):
            set_last_day(inst, bad)
            with pytest.raises(EvaluationError, match=error):
                span()
        set_last_day(inst, "soon")
        with pytest.raises(ConfigError, match="intraday.holdout_last_day"):
            span()
    finally:
        set_last_day(inst, None)


def test_a_web_source_is_counted_in_sessions(setup):
    inst, _ids = setup
    idea = {"date": "2020-08-14", "dated": True, "source_years": 5, "from": "strategy"}
    found = web_discount(inst, open_storage(inst), idea, SEEN, LAST, 128, "intraday")
    assert found["seen_bars"] == len(sessions_between(date(2020, 7, 1), date(2020, 8, 14)))


def test_a_spec_that_does_not_match_its_code_or_makes_another_claim_is_refused(setup, monkeypatch):
    inst, ids = setup
    ledger = Ledger(inst.ledger_dir)
    spec, code = checked_spec(ledger, ids["good"])
    for change, error in (({"schedule": {"decisions": ["close-9", "close-2"], "flat": True}}, "decision times differ"),
                          ({"claim": "lower_risk"}, "only the claim `return`"), ({"max_risk": 0.2}, "no maximum risk can be declared")):
        other = {**spec, **change}
        other["checksum"] = code_checksum(code, other["params"], other["signals"], other)
        monkeypatch.setattr(ledger, "read_strategy", lambda _sid, other=other: other)
        with pytest.raises(EvaluationError, match=error):
            checked_spec(ledger, ids["good"])


def test_an_evaluator_reviews_and_judges_a_strategy_of_the_track(setup, loads, capsys):
    inst, ids = setup
    run = start_run(inst, open_storage(inst), "evaluator", "intraday", strategy_id=ids["again"])
    assert run["submissions"] == [ids["again"]] and run["cap"] == SEEN
    view = use(inst, run["id"], "list_universe")["result"]
    assert "gates" in view and not {"study", "explore_and_chart"} & set(view["interface"])
    listed = use(inst, run["id"], "list_submissions")["result"]["submissions"]
    assert [s["strategy_id"] for s in listed] == [ids["again"]]
    read = use(inst, run["id"], "read_submission", strategy_id=ids["again"])["result"]
    assert read["schedule"] == {"decisions": ["close-7", "close-2"], "flat": True} and read["placement_bars"] == 1
    use(inst, run["id"], "review_code", strategy_id=ids["again"], finding="clean")
    result = use(inst, run["id"], "evaluate", strategy_id=ids["again"])["result"]
    assert result["verdict"] == "holdout_not_released" and loads == [SEEN]        # only the owner opens a final test
    assert not Ledger(inst.ledger_dir).holdout_releases()
    # the owner has its figures in the record and on the hand-off page, and the agent nothing of them
    (record,) = Ledger(inst.ledger_dir).evaluations(ids["again"])[-1:]
    assert set(record["whole_day"]) == {"development"}
    assert not [word for word in WHOLE_DAY if word in json.dumps([run, view, listed, read, result])]
    assert "whole_day" not in json.dumps(record["report"])
    end_run(inst, run["id"])
    assert main(["handoff", "--instance", str(inst.path), "--run", run["id"]]) == 0
    page = capsys.readouterr().out
    assert "On development, beside its average holding spread over the whole day (this decides nothing):" in page
    assert f"{record['whole_day']['development']['session']['annual_edge']:+.2%} a year" in page


def test_a_strategy_that_went_through_the_gates_is_followed_on_paper(setup):
    """From a real evaluation, with the code in the sandbox: the sessions after the last day of its final test."""
    inst, ids = setup
    sid, after = ids["followed"], sessions_between(date(2020, 12, 24), date(2020, 12, 31))
    try:
        set_last_day(inst, "2020-12-23")
        assert evaluate_strategy(inst, sid, release=False)["verdict"] == "holdout_not_released"
    finally:
        set_last_day(inst, None)
    paper.follow(inst, sid, "see how it goes", clock=lambda: closes(date(2020, 12, 23)) + timedelta(hours=1))
    (outcome,) = paper.update(inst, clock=lambda: closes(date(2020, 12, 31)) + timedelta(hours=4))
    assert (outcome.added, outcome.failed, outcome.waiting) == (len(after), False, False), outcome.text
    days = paper.read_record(Ledger(inst.ledger_dir), f"forward/{sid}/0001").days
    assert [d["day"] for d in days] == [str(d) for d in after] and [d["in_time"] for d in days] == [False] * 4 + [True]
    # its two times of day, on the short session before Christmas too
    assert [[at[11:] for at in d["decision"]] for d in days] == [["12:25", "12:50"]] + [["15:25", "15:50"]] * 4
    assert any(d["fills"] for d in days) and not any(d["shares"] for d in days)
    for d in days:
        opening = [value for name, value in d["signals"].items() if name.endswith(("12:25", "15:25"))]
        assert bool(d["fills"]) == (opening[0] > 0)
    assert all(e["equity"] > 0 for d in days for e in d["comparisons"].values())


def test_the_owner_opens_the_final_test_once(setup, loads, capsys):
    inst, ids = setup
    ledger = Ledger(inst.ledger_dir)
    assert main(["evaluate", "--instance", str(inst.path), "--strategy", ids["good"]]) == 0
    printed, record = capsys.readouterr().out, ledger.evaluations(ids["good"])[-1]
    assert record["verdict"] == "tested" and record["failure_category"] is None
    test, sessions = gate(record, "holdout"), len(sessions_between(date(2020, 7, 1), date(2020, 12, 31)))
    assert test["numbers"]["bars"] == record["holdout"]["bars"] == sessions and loads == [SEEN, LAST]
    development = int(sum(session_schedule(FIRST, date(2020, 6, 30))["since_open"] > 0))
    assert test["numbers"]["first_bar"] == development <= record["holdout"]["signal_cutoffs"][0]
    assert "Gate 6: holdout: tested" in printed
    assert list(record["whole_day"]) == ["development", "holdout"]
    for period in ("On development", "In the final test, with the average sizes of development"):
        assert f"{period}, beside its average holding spread over the whole day (this decides nothing):" in printed
    assert printed.startswith(f"Opening the final test of {ids['good']}. If its edge shrank to 0.25 of what development shows, the unseen years "
                              "would show it with a chance of "), printed[:300]
    (release,) = ledger.holdout_releases()
    assert release["store"] == "intraday" and release["holdout_bars"] == sessions and release["holdout_last_day"] == LAST
    with pytest.raises(EvaluationError, match="was released already"):
        evaluate_strategy(inst, ids["good"])


def test_the_list_ranks_the_strategies_of_the_track(setup, capsys, monkeypatch):
    """With the store's own last day and replays, and the first of the late fills as the run one bar late."""
    inst, ids = setup
    found = strategy_list(inst, "intraday")
    rows = {s.strategy_id: row for row in found.jobs["return"] for s in (row.strategy, *row.strategy.copies)}
    assert set(rows) == set(ids.values()) and not found.failed and not found.unranked and found.faults == found.waiting == 0
    s = rows[ids["good"]].strategy                               # the two are near-copies of each other, and stand as one
    assert set(s.versions) == {"as built", "at the dearer costs", "filled one bar late", "median of its nearby settings"}
    record = Ledger(inst.ledger_dir).evaluations(ids["good"])[-1]
    late = next(c for c in gate(record, "stress")["checks"] if c["name"] == "late_fills")["numbers"]["delays"]
    assert late[0]["bars_late"] == 1 and s.day is not None
    if not s.copies:
        assert s.versions["filled one bar late"] == late[0]["annual_edge"]
    out = "\n".join(report(found))
    assert "Strategies of the intraday store" in out and "   1.  " in out
    assert out.count("Beside its holding spread over the whole day, on development and not counted: ") == len(ids)      # one line each
    kept = {f.name: f.stat().st_mtime_ns for f in (inst.cache_dir / kept_runs.FOLDER).iterdir()}
    assert len(kept) == len(ids) and "\n".join(report(strategy_list(inst, "intraday"))) == out          # the second time from those
    assert all(f.stat().st_mtime_ns > kept[f.name] for f in (inst.cache_dir / kept_runs.FOLDER).iterdir())
    # a record without the comparison says so, and no other word of the list moves. The paper account reads its own strategy's
    # record, which must be as it was committed
    real = Ledger.evaluations
    monkeypatch.setattr(Ledger, "evaluations", lambda self, sid=None: [
        e if sid else {k: v for k, v in e.items() if k != "whole_day"} for e in real(self, sid)])
    older = "\n".join(report(strategy_list(inst, "intraday")))
    assert older.count("Beside its holding spread over the whole day: its evaluation is older than this comparison.") == len(ids)

    def others(text):
        return [line for line in text.splitlines() if "spread over the whole day" not in line]

    assert others(older) == others(out)
    assert main(["strategies", "rank", "--instance", str(inst.path), "--store", "intraday", "--cards-only"]) == 0
    assert "Strategies of the intraday store" in capsys.readouterr().out


def test_a_signal_that_reads_later_bars_of_the_final_test_is_rejected(setup, loads, monkeypatch):
    inst, ids = setup
    monkeypatch.setattr(wiring, "signal_codes", lambda _ledger, _spec: {"sig-0001": PEEKS_LATER})
    record = evaluate_strategy(inst, ids["again"])
    assert loads == [SEEN, LAST] and gate(record, "audit")["passed"]
    assert (record["verdict"], record["failure_category"]) == ("rejected", SIGNAL_CHANGED)
    assert record["failure"] == {"gate": "holdout", "checks": ["holdout_signals_unchanged"]}


def test_the_runs_behind_the_figure_count_in_the_limit_of_decisions(setup, monkeypatch):
    """Where they do not fit beside the backtest's own, none of them starts and the rest of the reply is the same."""
    inst, _ = setup
    each, asked, budget, stress = [], [], intraday_tools._budget, how_strong.part_of_stress
    monkeypatch.setattr(intraday_tools, "_budget", lambda m, p, *more: each.append(len(p.schedule.resolve(m, p.start))) or budget(m, p, *more))
    monkeypatch.setattr(how_strong, "part_of_stress", lambda strategy, submit, nearby: asked.append(replays(strategy, nearby)) or stress(strategy, submit, nearby))

    def backtest(limit: int) -> dict:
        monkeypatch.setattr(intraday_tools, "MAX_DECISIONS", limit)
        run = start_run(inst, open_storage(inst), "developer", "intraday")["id"]
        said = call_tool(inst, run, "list_universe", {})["result"]["limits"]
        reply = call_tool(inst, run, "run_research_backtest", {"code": CODE})
        end_run(inst, run)
        return {**reply, "limits": said}

    own = int(re.search(r"budgets (\d+) scheduled decisions", backtest(1)["rejection"]["message"]).group(1))
    without, with_ = backtest(own + 2 * each[0] - 1), backtest(own + 2 * each[0])
    assert without["result"].pop("expected_from_here") == {"unavailable": how_strong.NO_ROOM.format(runs=2)}
    assert "expected" in with_["result"].pop("expected_from_here") and with_["result"] == without["result"]
    assert asked == [[("costs", 2), ("late", 1)]]                # a nearby setting above the whole account broke a rule, and is not run again
    assert with_["limits"]["decision_count"].endswith(", then the runs behind expected_from_here if they still fit")
    set_config(inst, "research", strength_shown=False)
    plain = backtest(own)
    assert plain["result"] == without["result"] and plain["limits"]["decision_count"].endswith("neighbours and three stresses")
