"""The outlook in run_research_backtest's reply, end to end on a made-up disguised store.

The store is a made-up market (engine.gates.market) whose reference series REF predicts the
next open-to-close return of the fund SC. A finder run registers a signal on it, developer runs
backtest and submit strategies on that signal, and `evaluate_strategy` evaluates them. The
outlook a backtest shows must equal what the evaluator then reports at gates 4 and 5. Strategy
code runs in the sandbox, so these tests need Landlock and seccomp; elsewhere they are skipped
with the reason shown. They share one instance and run in order.
"""
import json

import pytest
import yaml

import engine.evaluation as wiring
import engine.workingcopy
from engine import tools
from engine.cli import main
from engine.config import Instance
from engine.evaluation import evaluate_strategy
from engine.gates.market import Planted, synthetic_market
from engine.instance import init_instance
from engine.ledger import Ledger
from engine.runs import end_run, start_run
from engine.sandbox import lockdown
from engine.storage import open_storage
from engine.storage.base import Storage
from engine.workingcopy import STORE_ROOTS
from tests.agentkit import ledger_rows
from tests.stores import set_config, write_store
from tests.synth import FIRST_DAY_NUMBER

SUPPORT = lockdown.support()
pytestmark = [pytest.mark.heavy, pytest.mark.skipif(
    not SUPPORT["ok"], reason="runner isolation needs x86_64 Linux with Landlock and seccomp: " + "; ".join(SUPPORT["missing"]))]

BARS, DEV = 1500, 1000
CAP = FIRST_DAY_NUMBER + DEV - 1
MAPPING = {"SPY": "EQ", "IWM": "SC", "EFA": "IN", "TLT": "BD", "GLD": "REF"}   # made-up real names: store names
FORM = {"title": "t", "description": "d", "rationale": "r"}
SIGNAL = '''def signal(data):
    ref = data.series("REF")
    return ref.rolling(3).mean() - ref.rolling(250).mean()
'''
OUTCOME = {"kind": "forward_return", "symbol": "SC", "horizon": 1}
GOOD = '''PARAMS = {"weight": 0.8}
SIGNALS = ["sig-0001"]


def decide(data, state, params):
    s = state.signal("sig-0001").iloc[-1]
    if not math.isfinite(s):
        return None
    held = state.shares["SC"] > 0
    if s > 0 and not held:
        return {"SC": params["weight"]}
    if s <= 0 and held:
        return {}
    return None
'''
IDLE = '''PARAMS = {"weight": 0.5}


def decide(data, state, params):
    return None
'''
CALMER = '''PARAMS = {"high": 0.8, "low": 0.3}
SIGNALS = ["sig-0001"]


def decide(data, state, params):
    s = state.signal("sig-0001")
    if not math.isfinite(s.iloc[-1]):
        return None
    good, was_good = s.iloc[-1] > 0, s.shift(1).iloc[-1] > 0
    if state.shares["SC"] > 0 and good == was_good:
        return None
    return {"SC": params["high"] if good else params["low"]}
'''


def good(weight: float) -> str:
    return GOOD.replace('"weight": 0.8', f'"weight": {weight}')


FRESH = good(0.9)       # never submitted: the tests after the holdout release use it
INVERTED = GOOD.replace("s > 0 and", "s <= 0 and").replace("s <= 0 and held", "s > 0 and held")


def _evaluation_settings(inst: Instance, **changes) -> None:
    f = inst.config_dir / "evaluation.yaml"
    settings = yaml.safe_load(f.read_text())
    settings.update(changes)
    f.write_text(yaml.safe_dump(settings))


@pytest.fixture(scope="module")
def inst(tmp_path_factory) -> Instance:
    inst = Instance(init_instance(tmp_path_factory.mktemp("outlook") / "inst", "calibration"))
    market = synthetic_market(BARS, seed=0, planted=Planted("SC", 0.6, 0.6))
    number = {d: FIRST_DAY_NUMBER + i for i, d in enumerate(sorted(set(market.bars["date"])))}
    bars = market.bars.assign(date=market.bars["date"].map(number), known_date=market.bars["known_date"].map(number))
    splits = market.splits.assign(known_date=market.splits["known_date"].map(number))
    dividends = market.dividends.assign(known_date=market.dividends["known_date"].map(number))
    write_store(inst, "disguised", bars, splits, dividends, cap=CAP, mapping=MAPPING)
    set_config(inst, "universe", tradeable=["SPY", "IWM", "EFA", "TLT"], non_traded=["GLD"], benchmark_fund="SPY")
    set_config(inst, "costs", cash_rate_source=None, cash_rate_flat_annual=0.02)
    set_config(inst, "research", bootstrap_samples=100, walk_forward_train_bars=500, walk_forward_test_bars=250,
               walk_forward_gap=2)
    f = inst.config_dir / "evaluation.yaml"
    settings = yaml.safe_load(f.read_text())
    settings["stress"].update(missed_order_seeds=5, resampling_samples=200)
    # the share's threshold well above the template's 0.20, so that a 60-bar holdout falls short on
    # the share and the search for the length that would be enough runs
    settings["evidence"].update(samples=500, threshold=0.7)
    f.write_text(yaml.safe_dump(settings))
    runner = yaml.safe_load((inst.config_dir / "runner.yaml").read_text())
    runner["limits"].update(decision_seconds=5, simulation_seconds=120)
    runner["jobs_dir"] = str(inst.path / "jobs")
    (inst.config_dir / "runner.yaml").write_text(yaml.safe_dump(runner))

    finder = start_run(inst, open_storage(inst), "finder", "disguised")["id"]
    tested = tools.test_signal(inst, finder, {"code": SIGNAL, "outcome": OUTCOME})
    assert tested["status"] == "ok", tested
    card = tools.register_signal(inst, finder, {"trial_id": tested["trial_id"], "title": "Reference above its mean",
                                                "predicts": "SC's next day", "reason": "planted"})
    assert card["status"] == "ok", card
    end_run(inst, finder)
    return inst


def new_run(inst) -> str:
    return start_run(inst, open_storage(inst), "developer", "disguised")["id"]


def backtest(inst, rid, code, **args) -> dict:
    doc = tools.run_research_backtest(inst, rid, dict(args, code=code))
    assert doc["status"] == "ok", doc
    return doc


def gates(record: dict) -> dict:
    return {g["name"]: g for g in record["report"]["gates"]}


def assert_outlook_matches(outlook: dict, record: dict) -> None:
    """The outlook a backtest showed against the evaluator's report for the same strategy,
    field by field."""
    g = gates(record)
    audit = g["audit"]["numbers"]
    edge = outlook["edge"]
    assert {k: edge[k] for k in audit["edge"]} == audit["edge"]
    assert edge["holding_period_bars"] == audit["holding_period_bars"] and edge["block_bars"] == audit["block_bars"]
    assert edge["fair_benchmark_weights"] == audit["average_weights"]

    (t4,) = g["screen"]["checks"]
    screen = outlook["screen"]
    assert {"t": screen["t"], "level": screen["level"]} == t4["numbers"] and screen["passes"] == t4["passed"]
    assert "trials" not in screen                                   # no trial count enters the screen
    tests = outlook["family_tests"]
    assert tests["used"] == record["subject"]["prior_holdout_runs"] and tests["limit"] == 3
    assert tests["left"] == 3 - tests["used"] and tests["holdout_bar_next_test"] == outlook["evidence"]["holdout_bar"]

    shows, changes = (c["numbers"] for c in g["evidence"]["checks"])
    passed = [c["passed"] for c in g["evidence"]["checks"]]
    ev = outlook["evidence"]
    assert ev["holdout_bars"] == shows["holdout_bars"] == changes["holdout_bars"] == record["holdout"]["bars"]
    assert ev["prior_holdout_runs"] == record["subject"]["prior_holdout_runs"]
    assert {"share": ev["share"], "holdout_bars": ev["holdout_bars"], "bar": ev["holdout_bar"],
            "holdout_runs_including_this": ev["holdout_runs_including_this"],
            "holdout_bars_needed": shows["holdout_bars_needed"], "searched_up_to_bars": ev["searched_up_to_bars"],
            "samples": ev["samples"], "block_bars": ev["block_bars"]} == shows
    # the length that would be enough is searched more coarsely for the backtest, and only that
    needed, exact = ev["holdout_bars_needed"], shows["holdout_bars_needed"]
    assert (needed is None) == (exact is None) and "approximate" in ev["holdout_bars_needed_is"]
    if exact is not None:
        assert abs(needed - exact) <= max(2, exact // 10), (needed, exact)
    assert {"expected": ev["expected_position_changes"], "development_rate": ev["development_fill_rate"],
            "holdout_bars": ev["holdout_bars"],
            "holdout_bars_needed": ev["holdout_bars_needed_for_position_changes"]} == changes
    assert [ev["edge_shows"], ev["enough_position_changes"]] == passed
    thresholds = record["thresholds"]["evidence"]
    assert (ev["threshold"], ev["edge_share"], ev["min_position_changes"]) == (
        thresholds["threshold"], thresholds["edge_share"], thresholds["min_position_changes"])

    assert record["verdict"] == "holdout_not_released"              # no fault; the outlook still words weaknesses the older way
    weak = [w["check"] for w in record["weaknesses"] if w["gate"] in ("screen", "evidence")]
    assert outlook["expected_result"]["result"] == ("unlikely_to_show_in_holdout" if weak else "holdout"), weak


# ---------- the outlook equals the evaluator's numbers ----------

def test_the_outlook_equals_what_the_evaluator_reports_for_the_strategy_submitted_straight_after(inst):
    ledger = Ledger(inst.ledger_dir)
    rid = new_run(inst)
    seen = {}
    try:
        for name, code, holdout_last_day in (("to_holdout", good(0.8), None), ("short_holdout", good(0.75), CAP + 60)):
            _evaluation_settings(inst, holdout_last_day=holdout_last_day)
            doc = backtest(inst, rid, code)
            done = tools.submit_strategy(inst, rid, dict(FORM, code=code, title=name))
            assert done["status"] == "ok", done
            record = evaluate_strategy(inst, done["result"]["strategy_id"], release=False)
            seen[name] = (doc, done, record)
    finally:
        _evaluation_settings(inst, holdout_last_day=None)
    end_run(inst, rid)

    doc, done, record = seen["to_holdout"]
    outlook = doc["result"]["outlook"]
    assert record["verdict"] == "holdout_not_released"
    assert_outlook_matches(outlook, record)
    costs = gates(record)["stress"]["checks"][0]["numbers"]
    for key in ("breaks_even_at_cost_multiple", "annual_edge_at_cost_multiple", "break_even_note"):
        assert doc["result"][key] == costs[key]
    assert costs["annual_edge_at_cost_multiple"]["1"] == outlook["edge"]["annual_edge"]
    assert costs["breaks_even_at_cost_multiple"] is None and "Still an edge at 3" in costs["break_even_note"]
    assert doc["trials"] == doc["result"]["trials_counted"] == 1
    trial = next(t for t in ledger.trials(rid) if t["tool"] == "run_research_backtest")
    assert trial["trials"] == 1 and trial["break_even_simulations"] == 3 and trial["break_even_seconds"] >= 0
    # the walk-forward blocks beside the mix: compact, no trial and no strategy simulation of its own
    walk = doc["result"]["walk_forward"]
    beside, blocks = walk["beside_fixed_mix"], walk["blocks"]
    assert trial["beside_mix_seconds"] >= 0 and trial["simulations"] == 1 + len(blocks) + len(doc["result"]["nearby_parameters"])
    assert [line[0] for line in beside["rows"]] == [b["test_first_day"] for b in blocks] + ["chained"]
    shown = [dict(zip(beside["columns"], line)) for line in beside["rows"]]
    assert [line["bars"] for line in shown] == [250, 1, 251] and shown[1]["annual_edge"] is None      # a last block of one bar
    for line, own in ((shown[0], blocks[0]["test"]), (shown[-1], walk["chained"])):
        assert line["yearly_return"] == round(own["annualised_return"], 4) and line["sharpe"] == round(own["sharpe"], 2)
        assert line["worst_fall"] == round(own["max_drawdown"], 4)
    assert beside["claim_figures"]["annual_edge"] == shown[-1]["annual_edge"] and set(beside["mix_weights"]) == {"SC"}
    assert [y for y, _edge in beside["by_year"]["rows"]] == [int(y) for y in doc["result"]["full_period"]["by_year"]]
    assert sum(e for _y, e in beside["by_year"]["rows"]) / outlook["edge"]["returns"] * 252 == pytest.approx(
        outlook["edge"]["annual_edge"], abs=1e-3)
    assert len(json.dumps(beside)) < 1500 + 100 * len(blocks) + 20 * len(beside["by_year"]["rows"])
    assert set(outlook) == {"note", "claim", "figures", "maximum_risk", "edge", "screen", "evidence", "family_tests",
                            "expected_result"}
    assert outlook["claim"] == record["claim"] == "return"                                # nothing was stated
    assert {k: v for k, v in outlook["figures"].items() if k != "note"} == record["figures"]["development"]
    assert outlook["evidence"]["holdout_bars"] == BARS - DEV and outlook["evidence"]["holdout_bars_needed"] is None
    text = outlook["expected_result"]["text"]
    assert text.startswith("Would go to the holdout: the edge's t-statistic of ")
    assert "account, audit and stress checks" in outlook["expected_result"]["assumes"]
    assert "no other strategy sharing a signal" in outlook["expected_result"]["assumes"]
    assert text.endswith("The test would be the family's 1 of 3.")
    # submit stores what the developer saw, as a record only: the checksum is over code, parameters and signals
    spec = ledger.read_strategy(done["result"]["strategy_id"])
    assert spec["development"]["outlook"] == outlook
    assert gates(record)["audit"]["checks"][1]["name"] == "reproduces_report" and gates(record)["audit"]["passed"]

    doc, done, record = seen["short_holdout"]
    outlook = doc["result"]["outlook"]
    assert record["verdict"] == "holdout_not_released" and {w["gate"] for w in record["weaknesses"]} == {"evidence"}
    assert_outlook_matches(outlook, record)
    assert outlook["evidence"]["holdout_bars"] == 60
    needed = outlook["evidence"]["holdout_bars_needed"]
    assert needed is not None and needed > 60                   # the search for the length ran, as the evaluator's did
    text = outlook["expected_result"]["text"]
    assert text.startswith("Unlikely to show in the holdout: a quarter of the edge reaches the holdout bar")
    assert f"a holdout of about {needed} bars would be enough" in text and "position changes are expected" in text


def test_the_outlook_of_the_lower_risk_claim_equals_what_the_evaluator_reports(inst, capsys):
    rid = new_run(inst)
    doc = backtest(inst, rid, CALMER, claim="lower_risk")
    other = backtest(inst, rid, CALMER)["result"]["outlook"]
    done = tools.submit_strategy(inst, rid, dict(FORM, code=CALMER, title="calmer", claim="lower_risk"))
    assert done["status"] == "ok", done
    end_run(inst, rid)
    record = evaluate_strategy(inst, done["result"]["strategy_id"], release=False)
    outlook, g = doc["result"]["outlook"], gates(record)
    assert doc["result"]["breaks_even_at_cost_multiple"] is None
    assert "Does not apply to lower_risk" in doc["result"]["break_even_note"]
    assert doc["result"]["break_even_note"] == g["stress"]["checks"][0]["numbers"]["break_even_note"]
    assert outlook["claim"] == record["claim"] == g["audit"]["numbers"].get("claim", "lower_risk") == "lower_risk"
    # what it earns and what it loses, side by side, whichever claim is made
    shown = {k: v for k, v in outlook["figures"].items() if k != "note"}
    assert shown == {k: v for k, v in other["figures"].items() if k != "note"} == record["figures"]["development"]
    assert other["claim"] == "return" and "rules" not in other["screen"] and other["edge"] == outlook["edge"]

    screen = {c["name"]: c for c in g["screen"]["checks"]}
    assert set(outlook["screen"]["rules"]) == set(screen) and len(screen) == 5
    for name, check in screen.items():
        shown = outlook["screen"]["rules"][name]
        assert shown["passed"] == check["passed"] and shown["rule"] == check["rule"]
        assert {k: v for k, v in shown.items() if k not in ("passed", "rule")} == check["numbers"]
    assert outlook["screen"]["passes"] is True and outlook["screen"]["t"] == screen["downside_t"]["numbers"]["downside_t"]
    shows, changes = g["evidence"]["checks"]
    ev = outlook["evidence"]
    assert shows["name"] == "claim_shows" and ev["claim_shows"] == shows["passed"]
    assert (ev["share"], ev["holdout_bar"], ev["block_bars"]) == tuple(
        shows["numbers"][k] for k in ("share", "bar", "block_bars"))
    assert ev["expected_position_changes"] == changes["numbers"]["expected"]
    weak = [w["check"] for w in record["weaknesses"] if w["gate"] == "evidence"]
    assert outlook["expected_result"]["result"] == ("unlikely_to_show_in_holdout" if weak else "holdout")
    # the owner's pages and the text report say which claim was judged, with the figures behind it
    capsys.readouterr()
    assert main(["handoff", "--instance", str(inst.path), "--run", rid]) == 0
    page = capsys.readouterr().out
    assert "downside swings" in page and "for little or no lost return" in page
    assert main(["trace", "--instance", str(inst.path), "--strategy", done["result"]["strategy_id"]]) == 0
    assert "lower_risk" in capsys.readouterr().out
    (report,) = (inst.path / "reports" / "evaluations").glob(f"{record['evaluation_id']}-*.txt")
    text = report.read_text()
    assert "Claim:" in text and "worst 5% of months" in text


@pytest.mark.parametrize("claim", ["steady_growth", "falling_markets"])
def test_the_outlook_of_the_other_claims_equals_what_the_evaluator_reports(inst, capsys, claim):
    code = CALMER.replace("0.3", "0.35" if claim == "steady_growth" else "0.25")
    rid = new_run(inst)
    outlook = backtest(inst, rid, code, claim=claim, max_risk=0.9)["result"]["outlook"]
    done = tools.submit_strategy(inst, rid, dict(FORM, code=code, title=claim, claim=claim, max_risk=0.9))
    assert done["status"] == "ok" and done["result"]["max_risk"] == 0.9, done
    end_run(inst, rid)
    record = evaluate_strategy(inst, done["result"]["strategy_id"], release=False)
    g = gates(record)
    assert outlook["claim"] == record["claim"] == claim
    assert {k: v for k, v in outlook["figures"].items() if k != "note"} == record["figures"]["development"]
    found = record["figures"]["development"]["steady" if claim == "steady_growth" else "declines"]
    assert g["audit"]["numbers"][claim] == found
    for check in g["screen"]["checks"]:
        shown = outlook["screen"]["rules"][check["name"]]
        assert shown["passed"] == check["passed"] and {k: v for k, v in shown.items() if k not in ("passed", "rule")} == check["numbers"]
    if "enough_declines" in [w["check"] for w in record["weaknesses"]]:
        assert record["verdict"] == "holdout_not_released" and record["failure_category"] is None
        assert outlook["expected_result"]["result"] == "too_few_declines" and "falls of" in outlook["expected_result"]["text"]
    # maximum risk: the same figures, and the kinds of the funds are for the owner alone
    risk, whole = outlook["maximum_risk"], record["maximum_risk"]["development"]
    assert all(risk[k] == whole[k] for k in ("highest", "usual", "average", "return_per_highest", "highest_day"))
    assert risk["declared"] == record["max_risk"] == 0.9 and risk["within_declared"] is True
    # SC stands for a fund the settings give a kind, through the instance's private mapping
    assert whole["funds"]["SC"]["floor"] == 0.25 and not whole["funds"]["SC"]["no_entry"]
    assert "funds" not in risk and "small_or_sector" not in json.dumps(outlook) and "plain_mix" not in json.dumps(record["report"])
    capsys.readouterr()
    assert main(["handoff", "--instance", str(inst.path), "--run", rid]) == 0
    page = capsys.readouterr().out
    assert claim in page and "Maximum risk declared" in page
    assert main(["trace", "--instance", str(inst.path), "--strategy", done["result"]["strategy_id"]]) == 0
    capsys.readouterr()
    (report,) = (inst.path / "reports" / "evaluations").glob(f"{record['evaluation_id']}-*.txt")
    text = report.read_text()
    assert "maximum risk, if every holding had a terrible day at once" in text and "declared 90.0%" in text


def test_a_steady_claim_without_its_plain_mix_is_unavailable_and_not_evaluated(inst):
    f = inst.config_dir / "evaluation.yaml"
    before = f.read_text()
    code = CALMER.replace("0.3", "0.32")
    rid = new_run(inst)
    try:
        settings = yaml.safe_load(before)
        settings["steady_growth"]["plain_mix"] = {"SPY": 0.6, "LQD": 0.4}           # LQD is not in this store
        f.write_text(yaml.safe_dump(settings))
        outlook = backtest(inst, rid, code, claim="steady_growth")["result"]["outlook"]
        assert "plain mix" in outlook["unavailable"] and "LQD" not in json.dumps(outlook)
        done = tools.submit_strategy(inst, rid, dict(FORM, code=code, title="no mix", claim="steady_growth"))
        count = len(Ledger(inst.ledger_dir).evaluations())
        with pytest.raises(wiring.EvaluationError, match="cannot be judged"):
            evaluate_strategy(inst, done["result"]["strategy_id"])
        assert len(Ledger(inst.ledger_dir).evaluations()) == count
    finally:
        f.write_text(before)
        end_run(inst, rid)


def test_a_strategy_past_its_declared_risk_is_expected_to_fail_and_does(inst):
    code = good(0.65)
    rid = new_run(inst)
    outlook = backtest(inst, rid, code, max_risk=0.05)["result"]["outlook"]
    done = tools.submit_strategy(inst, rid, dict(FORM, code=code, title="over", max_risk=0.05))
    end_run(inst, rid)
    assert outlook["maximum_risk"]["within_declared"] is False and outlook["expected_result"]["result"] == "over_declared_risk"
    record = evaluate_strategy(inst, done["result"]["strategy_id"], release=False)
    assert record["verdict"] == "rejected" and record["failure_category"] == "over_declared_risk"
    assert record["failure"] == {"gate": "audit", "checks": ["maximum_risk"]}


def test_an_earlier_holdout_run_on_the_signal_raises_the_holdout_bar_in_the_outlook(inst):
    ledger = Ledger(inst.ledger_dir)
    first = next(s for s in ledger.strategies() if s["title"] == "to_holdout")
    released = evaluate_strategy(inst, first["strategy_id"])
    assert released["holdout_released"]
    rid = new_run(inst)
    doc = backtest(inst, rid, good(0.6))
    done = tools.submit_strategy(inst, rid, dict(FORM, code=good(0.6), title="after a release"))
    end_run(inst, rid)
    record = evaluate_strategy(inst, done["result"]["strategy_id"], release=False)
    outlook = doc["result"]["outlook"]
    assert outlook["evidence"]["prior_holdout_runs"] == 1 and outlook["evidence"]["holdout_runs_including_this"] == 2
    assert outlook["family_tests"]["used"] == 1 and outlook["family_tests"]["left"] == 2
    assert_outlook_matches(outlook, record)

    # the strategy whose holdout was used cannot be evaluated again, and its outlook says so
    rid = new_run(inst)
    again = backtest(inst, rid, good(0.8))["result"]["outlook"]
    end_run(inst, rid)
    assert again["evidence"]["prior_holdout_runs"] == 0                 # its own release is not an earlier run
    assert again["screen"]["passes"] is True
    assert again["expected_result"] == {"unavailable": "this exact strategy (the same code, parameters and signals) "
                                                       "has had its holdout run already, so the evaluator will not "
                                                       "evaluate it again"}


# ---------- counting ----------

def test_the_outlook_does_not_change_with_the_trials_counted(inst):
    rid = new_run(inst)
    first = backtest(inst, rid, FRESH)["result"]["outlook"]
    assert tools.check_constraints(inst, rid, {"code": FRESH})["trials"] == 1
    doc = backtest(inst, rid, FRESH, grid={"weight": [0.6, 0.7, 0.8]})
    second = doc["result"]["outlook"]
    end_run(inst, rid)
    assert doc["run_totals"]["trials"] == 1 + 1 + 3 and doc["trials"] == 3         # the outlook added no trial
    assert second["screen"] == first["screen"] and second["family_tests"] == first["family_tests"]
    assert second["expected_result"] == first["expected_result"]


def test_a_family_with_no_tests_left_is_told_so(inst):
    # A near-copy with a new id must see the test already spent on sig-0001.
    ledger = Ledger(inst.ledger_dir)
    card = ledger.read_signal("sig-0001")
    duplicate = ledger.write_signal(dict(card, trial_id=None, duplicate_of="sig-0001"), SIGNAL)
    code = good(0.7).replace("sig-0001", duplicate["signal_id"])
    f = inst.config_dir / "evaluation.yaml"
    kept = f.read_text()
    _evaluation_settings(inst, holdout={"max_tests_per_family": 1},
                         evidence=dict(yaml.safe_load(kept)["evidence"], threshold=0.2))
    try:
        rid = new_run(inst)
        doc = backtest(inst, rid, code)
        done = tools.submit_strategy(inst, rid, dict(FORM, code=code, title="no tests left"))
        end_run(inst, rid)
        record = evaluate_strategy(inst, done["result"]["strategy_id"])
    finally:
        f.write_text(kept)
    outlook = doc["result"]["outlook"]
    assert outlook["evidence"]["holdout_runs_including_this"] == 2
    assert gates(record)["evidence"]["checks"][0]["numbers"]["bar"] == outlook["evidence"]["holdout_bar"]
    assert outlook["family_tests"] == {"used": 1, "limit": 1, "left": 0,
                                       "holdout_bar_next_test": outlook["evidence"]["holdout_bar"]}
    assert outlook["expected_result"]["result"] == "no_tests_left"
    assert outlook["expected_result"]["text"].startswith("No test left: ")
    assert record["verdict"] == "holdout_not_released" and record["failure"] is None and not record["holdout_released"]
    assert "tests_left" in [w["check"] for w in record["weaknesses"]]
    assert Ledger(inst.ledger_dir).prior_holdout_runs({"signals": ["sig-0001"], "checksum": "x"}) == 1


# ---------- nothing after the cap ----------

def test_the_outlook_loads_no_bar_after_the_cap(inst, monkeypatch):
    rid = new_run(inst)                      # the run's capped working copy is built here, before the watch
    read = []

    def refuse(*args, **kwargs):
        raise AssertionError("a store's bars were loaded during a backtest")

    real_get = Storage.get

    def get(self, key, *sha256):
        read.append(key)
        return real_get(self, key, *sha256)

    monkeypatch.setattr(wiring, "_load", refuse)
    monkeypatch.setattr(wiring, "build_working_copy", refuse)
    monkeypatch.setattr(engine.workingcopy, "build_working_copy", refuse)
    monkeypatch.setattr(Storage, "get", get)
    doc = backtest(inst, rid, FRESH)
    monkeypatch.undo()
    end_run(inst, rid)
    outlook = doc["result"]["outlook"]
    # the signal, a 250-bar mean, has its first value on bar 249, where the measurement starts
    assert doc["result"]["measured_from"]["bar"] == 249
    assert outlook["evidence"]["holdout_bars"] == BARS - DEV and outlook["edge"]["returns"] == DEV - 1 - 249
    assert read == [f"{STORE_ROOTS['disguised']}/store.json"]           # the calendar, and no prices


# ---------- what cannot be worked out ----------

def test_a_strategy_that_never_trades_has_no_t_statistic_and_would_be_rejected(inst):
    rid = new_run(inst)
    doc = backtest(inst, rid, IDLE)
    end_run(inst, rid)
    assert doc["result"]["breaks_even_at_cost_multiple"] == 0
    assert doc["result"]["annual_edge_at_cost_multiple"] == {"0": 0, "1": 0, "2": 0}
    assert "No edge even" in doc["result"]["break_even_note"]
    outlook = doc["result"]["outlook"]
    assert doc["trials"] == 1 and outlook["edge"]["t"] is None and "never trades" in outlook["edge"]["t_unavailable"]
    assert outlook["screen"]["passes"] is False and outlook["screen"]["t"] is None
    assert outlook["expected_result"]["result"] == "weak_at_screen"
    text = outlook["expected_result"]["text"]
    assert text.startswith("Weak at the screen: the edge has no t-statistic")


def test_rejected_at_the_screen_names_the_t_statistic_and_the_level(inst):
    rid = new_run(inst)
    doc = backtest(inst, rid, INVERTED)              # trades against the planted relationship
    end_run(inst, rid)
    outlook = doc["result"]["outlook"]
    t, level = outlook["screen"]["t"], outlook["screen"]["level"]
    assert t < 0 < level == 2.0 and outlook["expected_result"]["result"] == "weak_at_screen"
    assert outlook["expected_result"]["text"] == (
        f"Weak at the screen: the edge's t-statistic of {t:.2f} is below the screen's level of {level:.2f}. "
        "The evaluator would record this as a weakness. It keeps the strategy, but tests it on bars you never see only if the person who runs the system asks for it.")


@pytest.mark.parametrize("last_day, reason", [
    (CAP, "the holdout's length cannot be counted: the holdout's last day must lie after the seen-through day"),
    (CAP + 1, "the holdout after this run's last day has 1 bar(s), and the evaluator needs at least 2"),
])
def test_no_bars_after_the_cap_leaves_the_evidence_unavailable_and_the_backtest_whole(inst, last_day, reason):
    _evaluation_settings(inst, holdout_last_day=last_day)
    try:
        rid = new_run(inst)
        doc = backtest(inst, rid, FRESH)
        end_run(inst, rid)
    finally:
        _evaluation_settings(inst, holdout_last_day=None)
    outlook = doc["result"]["outlook"]
    assert outlook["evidence"]["unavailable"].startswith(reason)
    assert outlook["screen"]["passes"] is True and outlook["edge"]["t"] > 0
    assert outlook["expected_result"]["unavailable"].startswith("the edge passes the screen, but the "
                                                                "evidence check cannot be worked out: " + reason)


def test_a_store_without_its_calendar_leaves_the_evidence_unavailable(inst):
    storage = open_storage(inst)
    key = f"{STORE_ROOTS['disguised']}/store.json"
    meta = storage.get(key)
    rid = new_run(inst)
    storage.delete(key)
    try:
        doc = backtest(inst, rid, FRESH)
    finally:
        storage.put(key, meta)
    end_run(inst, rid)
    outlook = doc["result"]["outlook"]
    assert outlook["evidence"]["unavailable"].startswith("the holdout's length cannot be counted: the store's calendar "
                                                         "could not be read")
    assert outlook["edge"]["t"] > 0 and outlook["screen"]["passes"] is True


def test_without_the_evaluation_settings_the_outlook_is_unavailable_and_the_backtest_whole(inst):
    f = inst.config_dir / "evaluation.yaml"
    kept = f.read_text()
    f.unlink()
    try:
        rid = new_run(inst)
        doc = backtest(inst, rid, FRESH)
        end_run(inst, rid)
    finally:
        f.write_text(kept)
    outlook = doc["result"]["outlook"]
    assert doc["trials"] == 1 and "full_period" in doc["result"]
    assert set(outlook) == {"note", "unavailable"} and "settings file is missing" in outlook["unavailable"]
    assert doc["result"]["breaks_even_at_cost_multiple"] is None
    assert "unavailable" in doc["result"]["break_even_note"]
    assert set(doc["result"]["walk_forward"]["beside_fixed_mix"]) == {"unavailable"}


def test_an_error_inside_the_outlook_never_fails_the_backtest(inst, monkeypatch):
    import engine.tools.outlook as tool_outlook

    def broken(*args, **kwargs):
        raise RuntimeError("something in the outlook broke")

    monkeypatch.setattr(tool_outlook, "development_edge", broken)
    rid = new_run(inst)
    doc = backtest(inst, rid, FRESH)
    end_run(inst, rid)
    assert doc["trials"] == 1
    assert doc["result"]["outlook"]["unavailable"] == "the outlook could not be worked out (RuntimeError)"


# ---------- what other developers see ----------

def test_search_ledger_shows_no_outlook_and_no_holdout_number(inst):
    ledger = Ledger(inst.ledger_dir)
    rid = new_run(inst)
    listing = tools.search_ledger(inst, rid)["result"]
    cards = {sid: tools.search_ledger(inst, rid, {"id": sid})["result"]["item"] for sid in ledger_rows(listing, "strategies")}
    end_run(inst, rid)
    assert cards
    for sid, card in cards.items():
        spec = ledger.read_strategy(sid)
        assert "outlook" in spec["development"] and "beside_fixed_mix" in spec["development"]["walk_forward"]
        walk = {k: v for k, v in spec["development"]["walk_forward"].items() if k != "beside_fixed_mix"}
        assert card["development"] == {k: v for k, v in dict(spec["development"], walk_forward=walk).items() if k not in ("outlook", "overlap")}
        text = json.dumps(card) + json.dumps(listing)
        assert "outlook" not in text and "holdout_bars" not in text and "prior_holdout_runs" not in text
