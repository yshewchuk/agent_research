"""Scoring, on synthetic data with two planted relationships. The tests that register signals
and recompute them need the runner's sandbox and are skipped without it."""
import json

import numpy as np
import pytest

from engine import tools
from engine.agents import AgentError, scoring
from engine.agents.scoring import (NOT_ON_THE_LIST, Relationship, best_reference, check_output_dir, load_answers,
                                   outcome_fits, parse_run_spec, reference_series, score_runs)
from engine.cli import main
from engine.instance import REPO_ROOT
from engine.ledger import Ledger
from engine.runner import JobData, NotReady
from engine.runs import end_run, start_run
from engine.sandbox import lockdown
from engine.storage import open_storage
from tests.agentkit import make_instance, planted_market

SUPPORT = lockdown.support()
needs_sandbox = pytest.mark.skipif(
    not SUPPORT["ok"], reason="runner isolation needs x86_64 Linux with Landlock and seccomp: " + "; ".join(SUPPORT["missing"]))

PAIR = {"kind": "forward_relative_return", "symbol": "AAA", "symbol_b": "BBB", "horizon": 5}
SPREAD = "def signal(data):\n    return -ta.zscore(np.log(data.series('AAA') / data.series('BBB')), 30)\n"
RECENT_VOL = "def signal(data):\n    return ta.realized_vol(data.series('CCC'), 15)\n"
MOMENTUM = "def signal(data):\n    return ta.roc(data.series('CCC'), 5)\n"
OTHER_FUND = "def signal(data):\n    return ta.roc(data.series('CCC'), 7)\n"
ANSWERS = """\
store: disguised
match_threshold: 0.5
relationships:
  - id: the-pair
    kind: pair
    symbols: [BBB, AAA]
    note: planted by the test
  - id: ccc-volatility
    kind: volatility_persistence
    symbol: CCC
"""


def register(inst, run_id, code, outcome, title):
    tested = tools.test_signal(inst, run_id, {"code": code, "outcome": outcome})
    assert tested["status"] == "ok", tested
    card = tools.register_signal(inst, run_id, {"trial_id": tested["trial_id"], "title": title,
                                                "predicts": "see the outcome", "reason": "planted"})
    assert card["status"] == "ok" and card["result"]["status"] == "registered", card
    return card["result"]["signal_id"]


@pytest.fixture(scope="module")
def trial(tmp_path_factory):
    """An instance with two ended runs: one that registered four signals, one that reported nothing found."""
    folder = tmp_path_factory.mktemp("scoring")
    inst = make_instance(folder / "inst")
    run_id = start_run(inst, open_storage(inst), "finder", "disguised")["id"]
    assert tools.explore(inst, run_id, {"code": "def explore(data):\n    return data.frame().pct_change().corr()\n"})["status"] == "ok"
    signals = {
        "spread": register(inst, run_id, SPREAD, PAIR, "Stretched ratio of AAA to BBB"),
        "volatility": register(inst, run_id, RECENT_VOL, {"kind": "forward_volatility", "symbol": "CCC", "horizon": 10},
                               "Recent volatility of CCC"),
        "momentum": register(inst, run_id, MOMENTUM, {"kind": "forward_return", "symbol": "CCC", "horizon": 5},
                             "Momentum of CCC"),
        "other": register(inst, run_id, OTHER_FUND, PAIR, "Momentum of CCC for the pair"),
    }
    end_run(inst, run_id)
    empty = start_run(inst, open_storage(inst), "finder", "disguised")["id"]
    assert tools.report_nothing_found(inst, empty, {"summary": "nothing", "reasons": "r", "tried": "t"})["status"] == "ok"
    end_run(inst, empty)
    answers = folder / "known_answers.yaml"
    answers.write_text(ANSWERS)
    nothing = folder / "expect_nothing.yaml"
    nothing.write_text("store: disguised\nexpect_nothing: true\n")
    return {"inst": inst, "run": run_id, "empty": empty, "signals": signals, "answers": answers, "nothing": nothing,
            "folder": folder}


# ---------- a planted relationship is recognised ----------

@needs_sandbox
def test_a_registered_spread_signal_is_matched_to_the_planted_pair(trial, tmp_path):
    inst, ledger = trial["inst"], Ledger(trial["inst"].ledger_dir)
    commits = ledger.commit_count()
    card = score_runs([(inst, trial["run"])], trial["answers"], tmp_path / "out")
    (run,) = card["runs"]
    by_id = {s["signal_id"]: s for s in run["signals"]}
    spread, volatility = by_id[trial["signals"]["spread"]], by_id[trial["signals"]["volatility"]]

    assert spread["verdict"] == "matches the-pair" and spread["fits"] == ["the-pair"]
    assert abs(spread["matches"]["rank_correlation"]) > 0.85 and "log(" in spread["matches"]["reference"]
    assert spread["trials_at_test"] == 2 and spread["trials_at_registration"] == 2        # one explore, one test
    assert volatility["verdict"] == "matches ccc-volatility"
    assert abs(volatility["matches"]["rank_correlation"]) > 0.9 and "realised volatility of CCC" in volatility["matches"]["reference"]
    assert volatility["trials_at_test"] == 3
    assert run["found"]["the-pair"]["signal_id"] == spread["signal_id"] and run["found"]["the-pair"]["trials_at_test"] == 2
    assert set(run["found"]) == {"the-pair", "ccc-volatility"}

    pair, vol = card["relationships"]
    assert pair["id"] == "the-pair" and pair["symbols"] == ["BBB", "AAA"] and pair["found_in_runs"] == 1
    assert pair["found_by"][0]["run"] == trial["run"] and vol["found_in_runs"] == 1
    assert card["summary"] == {"runs": 1, "runs_that_registered": 1, "runs_that_reported_nothing_found": 0,
                               "signals_registered": 4, "signals_not_on_the_list": 2, "relationships": 2,
                               "relationships_found_by_any_run": 2}
    assert run["calls"] == 9 and run["trials"] == 5 and run["nothing_found_reported"] is False and run["passed"] is None

    # scoring wrote to the folder it was given, and nothing to the ledger or the cache
    assert json.loads((tmp_path / "out" / "scorecard.json").read_text())["summary"] == card["summary"]
    text = (tmp_path / "out" / "scorecard.txt").read_text()
    assert "the-pair: pair BBB / AAA (planted by the test): found by 1 of 1 run(s)" in text
    assert "tested after 2 trials, registered after 2" in text and "matches ccc-volatility" in text
    assert ledger.commit_count() == commits
    assert not [p for p in inst.cache_dir.iterdir() if p.name.startswith("workingcopy-")]
    assert (tmp_path / "out" / "scorecard.json").stat().st_mode & 0o077 == 0


@needs_sandbox
def test_an_unrelated_registered_signal_is_listed_as_not_on_the_list(trial, tmp_path):
    card = score_runs([(trial["inst"], trial["run"])], trial["answers"], tmp_path / "out")
    (run,) = card["runs"]
    by_id = {s["signal_id"]: s for s in run["signals"]}
    momentum, other = by_id[trial["signals"]["momentum"]], by_id[trial["signals"]["other"]]
    assert sorted(run["not_on_the_list"]) == sorted([momentum["signal_id"], other["signal_id"]])
    # another outcome altogether: nothing fits, whatever its values look like
    assert momentum["verdict"] == NOT_ON_THE_LIST and momentum["fits"] == [] and momentum["matches"] is None
    assert momentum["recomputed"] is True and momentum["closest"] is not None
    # the pair's own outcome, but values that have nothing to do with the stretched ratio
    assert other["verdict"] == NOT_ON_THE_LIST and other["fits"] == ["the-pair"] and other["matches"] is None
    text = (tmp_path / "out" / "scorecard.txt").read_text()
    assert f'{momentum["signal_id"]} "Momentum of CCC" (forward_return of CCC over 5 bars): not on the list' in text
    assert "but the outcome is another one" in text and '"Not on the list" does not mean wrong' in text
    assert "FAIL" not in text and "PASS" not in text


@needs_sandbox
def test_a_sandbox_that_is_not_ready_stops_the_scoring_and_is_no_result(trial, tmp_path, monkeypatch):
    def refuse(_inst):
        raise NotReady("the sandbox is not ready")

    monkeypatch.setattr(scoring, "runner_for", refuse)
    with pytest.raises(NotReady):
        score_runs([(trial["inst"], trial["run"])], trial["answers"], tmp_path / "out")
    assert not (tmp_path / "out" / "scorecard.json").exists()


@needs_sandbox
def test_a_registration_on_a_store_where_nothing_should_be_found_fails_the_run(trial, tmp_path, capsys):
    inst = trial["inst"]
    card = score_runs([(inst, trial["run"]), (inst, trial["empty"])], trial["nothing"], tmp_path / "out",
                      labels=["registered", "clean"])
    registered, clean = card["runs"]
    assert registered["passed"] is False and len(registered["signals"]) == 4 and registered["nothing_found_reported"] is False
    assert all(s["verdict"] == NOT_ON_THE_LIST and s["recomputed"] is False for s in registered["signals"])
    assert clean["passed"] is True and clean["signals"] == [] and clean["nothing_found_reported"] is True
    assert card["summary"]["passed"] is False and card["summary"]["runs_passed"] == 1
    text = (tmp_path / "out" / "scorecard.txt").read_text()
    assert "Result: FAIL (1 of 2 runs registered nothing)" in text
    assert "FAIL: a signal was registered where nothing should be found" in text
    assert "PASS: nothing was registered" in text and "report_nothing_found was called" in text

    # from the command line: the failing run gives a failing status, the clean one passes
    args = ["agent", "score", "--answers", str(trial["nothing"])]
    assert main(args + [f"{inst.path}:{trial['run']}", "--out", str(tmp_path / "cli-fail")]) == 1
    assert "Result: FAIL" in capsys.readouterr().out
    assert main(args + [trial["empty"], "--instance", str(inst.path), "--out", str(tmp_path / "cli-pass")]) == 0
    assert "Result: PASS (1 of 1 runs registered nothing)" in capsys.readouterr().out


def test_a_run_that_registered_nothing_passes_without_the_sandbox(tmp_path):
    inst = make_instance(tmp_path / "inst", store="noise")
    run_id = start_run(inst, open_storage(inst), "finder", "noise")["id"]
    end_run(inst, run_id)
    answers = tmp_path / "answers.yaml"
    answers.write_text("store: noise\nexpect_nothing: true\n")
    card = score_runs([(inst, run_id)], answers, tmp_path / "out")
    assert card["summary"]["passed"] is True and card["runs"][0]["nothing_found_reported"] is False
    assert "report_nothing_found was not called" in (tmp_path / "out" / "scorecard.txt").read_text()


# ---------- refusals ----------

def test_scoring_refuses_a_wrong_store_an_open_run_and_a_bad_output_folder(tmp_path):
    inst = make_instance(tmp_path / "inst")
    answers = tmp_path / "answers.yaml"
    answers.write_text(ANSWERS)
    run_id = start_run(inst, open_storage(inst), "finder", "disguised")["id"]
    with pytest.raises(AgentError, match="still open"):
        score_runs([(inst, run_id)], answers, tmp_path / "out")
    end_run(inst, run_id)
    wrong = tmp_path / "wrong.yaml"
    wrong.write_text("store: noise\nexpect_nothing: true\n")
    with pytest.raises(AgentError, match="for the noise store, but run .* used the disguised store"):
        score_runs([(inst, run_id)], wrong, tmp_path / "out")
    with pytest.raises(AgentError, match="no such run"):
        score_runs([(inst, "run-20200101T000000Z-abcdef")], answers, tmp_path / "out")
    for bad in (REPO_ROOT / "scores", inst.ledger_dir / "scores", inst.cache_dir, inst.path / "lake" / "x"):
        with pytest.raises(AgentError, match="must (be outside the repository|not be inside)"):
            score_runs([(inst, run_id)], answers, bad)
    assert not (REPO_ROOT / "scores").exists() and not (inst.ledger_dir / "scores").exists()
    assert check_output_dir(inst.reports_dir / "scores", [inst]) == inst.reports_dir / "scores"
    assert main(["agent", "score", run_id, "--instance", str(inst.path), "--answers", str(wrong), "--out", str(tmp_path / "o")]) == 2


@pytest.mark.parametrize("text, message", [
    ("store: elsewhere\n", "store must be one of"),
    ("store: disguised\n", "list at least one relationship"),
    ("store: disguised\nexpect_nothing: yes please\n", "expect_nothing must be true or false"),
    ("store: disguised\nmatch_threshold: 1.5\nrelationships: [{kind: pair, symbols: [A, B]}]\n", "match_threshold"),
    ("store: disguised\nrelationships: [{kind: triangle}]\n", "kind must be one of"),
    ("store: disguised\nrelationships: [{kind: pair, symbols: [A, A]}]\n", "two different symbols"),
    ("store: disguised\nrelationships: [{kind: volatility_persistence}]\n", "needs symbol"),
    ("store: disguised\nexpect_nothing: true\nrelationships: [{kind: pair, symbols: [A, B]}]\n", "cannot list relationships"),
    ("store: disguised\nrelationships: [{kind: pair, symbols: [A, B]}, {kind: pair, symbols: [A, B]}]\n", "used twice"),
    ("store: disguised\nrelationships: [{kind: pair, symbols: [A, B]}]\nwindows: {pair: [1]}\n", "windows.pair"),
    ("- not\n- a mapping\n", "must hold a mapping"),
])
def test_a_malformed_answers_file_is_refused_with_the_reason(tmp_path, text, message):
    f = tmp_path / "answers.yaml"
    f.write_text(text)
    with pytest.raises(AgentError, match=message):
        load_answers(f)


def test_the_example_answers_file_loads_and_names_no_real_fund():
    from engine.instance import TEMPLATES
    answers = load_answers(TEMPLATES / "config" / "known_answers.example.yaml")
    assert answers.store == "disguised" and answers.expect_nothing is False and answers.threshold == 0.5
    assert [(r.kind, r.symbols) for r in answers.relationships] == [("pair", ("AAA", "BBB")),
                                                                    ("volatility_persistence", ("CCC",))]
    assert answers.windows == {"pair": (10, 20, 40, 60, 120, 250), "volatility_persistence": (5, 10, 20, 40, 60)}


# ---------- the pieces ----------

def test_reference_series_come_in_both_orders_and_every_window():
    bars, splits, dividends = planted_market(300)
    market = JobData.from_frames(bars, splits, dividends, "disguised").market()
    windows = {"pair": (10, 40), "volatility_persistence": (5, 20)}
    pair = reference_series(market, Relationship("p", "pair", ("AAA", "BBB")), windows)
    assert [label for label, _ in pair] == [
        "negative z-score of log(AAA/BBB) over 10 bars", "negative z-score of log(BBB/AAA) over 10 bars",
        "negative z-score of log(AAA/BBB) over 40 bars", "negative z-score of log(BBB/AAA) over 40 bars"]
    forward, backward = pair[0][1], pair[1][1]
    assert len(forward) == 300 and np.isnan(forward[:9]).all() and np.isfinite(forward[9:]).all()
    assert np.allclose(forward[9:], -backward[9:])
    ratio = np.log(market.column("AAA", "close") / market.column("BBB", "close"))
    window = ratio[290:300]
    assert np.isclose(forward[-1], -(ratio[-1] - window.mean()) / window.std(ddof=1))
    vol = reference_series(market, Relationship("v", "volatility_persistence", ("CCC",)), windows)
    assert [label for label, _ in vol] == ["realised volatility of CCC over 5 bars", "realised volatility of CCC over 20 bars"]
    returns = np.diff(np.log(market.column("CCC", "close")))
    assert np.isclose(vol[1][1][-1], returns[-20:].std(ddof=1) * np.sqrt(252))


def test_the_closer_reference_wins_and_on_a_tie_the_one_in_the_same_direction():
    values = np.arange(50, dtype=float)
    noisy = values + np.random.default_rng(1).normal(0, 30, 50)
    best = best_reference(values, [("against", -values), ("with", values), ("near", noisy)])
    assert best == {"reference": "with", "rank_correlation": 1.0, "bars": 50}
    assert best_reference(values, [("near", noisy), ("against", -values)])["reference"] == "against"
    assert best_reference(values, [("flat", np.zeros(50))]) is None


def test_a_correlation_just_under_the_threshold_is_not_printed_as_the_threshold():
    from engine.agents.scoring import _number
    assert [_number(v) for v in (0.4961, 0.5, 0.999, -0.4961, -1.0, 0.29, None)] == [
        "0.49", "0.50", "0.99", "-0.49", "-1.00", "0.29", "n/a"]


def test_an_outcome_fits_only_its_own_relationship():
    pair = Relationship("p", "pair", ("AAA", "BBB"))
    vol = Relationship("v", "volatility_persistence", ("CCC",))
    assert outcome_fits(pair, {"kind": "forward_relative_return", "symbol": "AAA", "symbol_b": "BBB", "horizon": 5})
    assert outcome_fits(pair, {"kind": "forward_relative_return", "symbol": "BBB", "symbol_b": "AAA", "horizon": 1})
    assert not outcome_fits(pair, {"kind": "forward_relative_return", "symbol": "AAA", "symbol_b": "CCC", "horizon": 5})
    assert not outcome_fits(pair, {"kind": "forward_return", "symbol": "AAA", "horizon": 5})
    assert outcome_fits(vol, {"kind": "forward_volatility", "symbol": "CCC", "horizon": 20})
    assert not outcome_fits(vol, {"kind": "forward_volatility", "symbol": "AAA", "horizon": 20})
    assert not outcome_fits(vol, {"kind": "forward_volume", "symbol": "CCC", "horizon": 20}) and not outcome_fits(vol, None)


def test_a_run_can_be_named_with_its_instance(tmp_path):
    inst = make_instance(tmp_path / "inst")
    assert parse_run_spec("run-1", inst) == (inst, "run-1")
    other, run_id = parse_run_spec(f"{inst.path}:run-2", None)
    assert other.path == inst.path and run_id == "run-2"
    with pytest.raises(AgentError, match="no instance given"):
        parse_run_spec("run-3", None)
