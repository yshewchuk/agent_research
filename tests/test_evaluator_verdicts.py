import json
from functools import lru_cache

import numpy as np
import pytest

from engine.gates import (NOT_RELEASED, REJECTED, TESTED, HoldoutAlreadyReleased, Subject, cut_inputs,
                          evaluate, in_process_factory, read, read_verdict, release_once, render, resolve_settings)
from engine.gates.calibration import Context, TargetSource, factory, known_good
from engine.gates.claims import CLAIMS
from engine.gates.findings import WEAKNESSES
from engine.gates.market import Planted, synthetic_market
from engine.gates.report import chance_line
from engine.gates.settings import default_settings
from engine.runner import RunnerError, StrategyError
from engine.sim.accounting import simulate
from engine.sim.stats import stats
from engine.stops import MESSAGE, NotFinished

CONSTRAINTS = {"long_only": True, "allow_shorting": False, "allow_margin": False, "max_orders_per_week": 20}
FAST = {"stress": {"missed_order_seeds": 5, "resampling_samples": 200}, "evidence": {"samples": 500}}
HOLDOUT = 504


@lru_cache(maxsize=None)
def good(strength=0.5):
    """A planted market of six years, the last two held out, and a strategy that uses it."""
    inputs, subject = known_good(1512, seed=3, plant=Planted("SC", strength, 0.8))
    return inputs, subject


class Release:
    def __init__(self, inputs):
        self.inputs = inputs
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return self.inputs


def run(subject, inputs, release="count", settings=FAST, constraints=CONSTRAINTS, holdout=HOLDOUT, **more):
    cap = len(inputs.market) - holdout
    if release == "count":
        release = Release(inputs)
    result = evaluate(subject, cut_inputs(inputs, cap), release_holdout=release, settings=settings,
                      constraints=constraints, starting_cash=100_000, holdout_bars=holdout, **more)
    return result, release


def constant(inputs, weights):
    """A strategy that holds the same weights throughout."""
    row = np.array([weights.get(f, 0.0) for f in inputs.tradeable])
    targets = np.tile(row, (len(inputs.market), 1))
    return Subject(lambda params, market: TargetSource(targets[:len(market)], inputs.tradeable), {})


def gate(evaluation, name):
    return next(g for g in evaluation.gates if g["name"] == name)


def check(evaluation, gate_name, check_name):
    return next(c for c in gate(evaluation, gate_name)["checks"] if c["name"] == check_name)


def weak(evaluation) -> list[str]:
    return [w["check"] for w in evaluation.weaknesses]


ALL = ["account_fit", "audit", "stress", "screen", "evidence", "holdout"]


def test_cut_inputs_ends_at_the_cap_and_shares_no_memory():
    inputs, _ = good()
    dev = cut_inputs(inputs, 1000)
    assert len(dev.market) == 1000 and len(dev.cash_returns) == 1000
    assert all(bar < 1000 for bar in dev.splits)
    for name, values in dev.market.arrays.items():
        assert values.shape[0] == 1000
        assert not np.shares_memory(values, inputs.market.arrays[name])
        np.testing.assert_array_equal(values, inputs.market.arrays[name][:1000])
    with pytest.raises(ValueError):
        cut_inputs(inputs, 0)


def test_known_good_strategy_passes_and_the_holdout_is_released_exactly_once():
    inputs, subject = good()
    evaluation, release = run(subject, inputs)
    assert evaluation.verdict == TESTED, render(evaluation)
    assert release.calls == 1 and evaluation.holdout_released
    assert [g["name"] for g in evaluation.gates] == ["account_fit", "audit", "stress", "screen",
                                                     "evidence", "holdout"]
    assert all(g["passed"] for g in evaluation.gates)
    # the figures of the final test for its reader, with the 90% range of its yearly result
    numbers, edge = evaluation.gates[-1]["numbers"], check(evaluation, "holdout", "edge_t")
    assert numbers["clears_bar"] is edge["numbers"]["clears_bar"] is True and edge["passed"] is None
    result, half = edge["numbers"]["annual_edge"], 1.6449 * edge["numbers"]["annual_edge"] / edge["numbers"]["t"]
    assert numbers["yearly_result"] == result and numbers["yearly_result_range_90"] == pytest.approx([result - half, result + half])
    assert numbers["years"] == 2 and numbers["holdout_runs_including_this"] == 1


def test_a_weak_result_is_tested_all_the_same_and_a_fault_is_rejected():
    inputs, subject = good()
    unreachable = {**FAST, "evidence": {**FAST["evidence"], "alpha_holdout": 1e-12, "threshold": 0.0}}
    short, _ = run(good(0.25)[1], good(0.25)[0], settings=unreachable)
    assert short.verdict == TESTED and short.failure is None and short.holdout_released
    assert gate(short, "holdout")["numbers"]["clears_bar"] is False
    assert "Verdict: tested" in render(short) and "edge_t: below its bar" in render(short)

    cap = len(inputs.market) - HOLDOUT

    def breaks(params, market):                       # it runs on the development bars, and raises on the first of the test
        source = subject.make_source(params, market)
        decide = source.decide
        source.decide = lambda bar, holdings: decide(bar, holdings) if bar < cap else 1 / 0
        return source

    broken, _ = run(Subject(breaks, subject.declared), inputs)
    assert broken.verdict == REJECTED and broken.failure == {"gate": "holdout", "checks": ["account_rules"]}


def test_a_strategy_with_nothing_but_weaknesses_is_worked_out_to_the_end_and_kept():
    inputs, _ = good()
    # Sitting in cash: the fair benchmark is cash too, so there is no edge at all.
    evaluation, release = run(constant(inputs, {}), inputs)
    assert evaluation.verdict == NOT_RELEASED and evaluation.failure is None
    assert weak(evaluation) == ["costs", "late_fills", "missed_orders", "benchmarks", "edge_t", "edge_shows", "position_changes"]
    assert [g["name"] for g in evaluation.gates] == ALL and gate(evaluation, "stress")["passed"] is False
    assert all(w["words"] == WEAKNESSES[w["check"]] for w in evaluation.weaknesses)
    assert evaluation.weaknesses[0]["figures"]["annual_edge"] == 0 and evaluation.weaknesses[0]["gate"] == "stress"
    assert "Weaknesses, which count in its rank: dearer costs (stress: costs), late fills" in render(evaluation)
    # its final test is the owner's to order, and is not opened without that order
    assert release.calls == 0 and not evaluation.holdout_released
    assert "not ordered" in evaluation.gates[-1]["numbers"]["note"]


def test_a_test_ordered_in_spite_of_weaknesses_is_opened_and_one_with_a_fault_never_is():
    inputs, subject = good()
    told = []
    order = {"despite_weaknesses": True, "before_release": lambda gates: told.append([g["name"] for g in gates])}
    evaluation, release = run(constant(inputs, {"EQ": 0.5}), inputs, **order)
    assert evaluation.verdict == TESTED and release.calls == 1 and "edge_t" in weak(evaluation)
    assert told == [ALL[:5]]                                  # what the test can show is known before it is opened
    wrong = Subject(subject.make_source, subject.declared, reported={"final_equity": 1.0, "total_return": 1.0, "orders": 1})
    evaluation, release = run(wrong, inputs, **order)
    assert evaluation.verdict == REJECTED and evaluation.failure == {"gate": "audit", "checks": ["reproduces_report"]}
    assert release.calls == 0 and len(told) == 1 and [g["name"] for g in evaluation.gates] == ALL[:5]


def test_a_short_holdout_is_a_weakness_with_the_share_and_the_length_needed():
    inputs, subject = good(0.25)
    # at the template's floor of 0.20 this weaker edge has no weakness; at 0.70 the unseen years are too short to show it
    floor, _ = run(subject, inputs, release=None)
    assert floor.verdict == NOT_RELEASED and not floor.weaknesses, render(floor)
    assert 0.2 <= check(floor, "evidence", "edge_shows")["numbers"]["share"] < 0.7
    evaluation, release = run(subject, inputs, settings={**FAST, "evidence": {**FAST["evidence"], "threshold": 0.7}})
    assert evaluation.verdict == NOT_RELEASED and weak(evaluation) == ["edge_shows"], render(evaluation)
    assert release.calls == 0
    shows = check(evaluation, "evidence", "edge_shows")["numbers"]
    assert shows["share"] < 0.7 and evaluation.weaknesses[0]["figures"]["share"] == shows["share"]
    assert shows["holdout_bars_needed"] is None or shows["holdout_bars_needed"] > HOLDOUT
    assert f"the unseen years would show it with a chance of {shows['share']:.0%}." in render(evaluation)


def test_a_slow_strategy_with_a_real_edge_is_kept_with_a_weakness():
    # A predictor that moves slowly (persistence 0.995) gives a real edge with few trades.
    inputs, _ = known_good(1512, seed=3, plant=Planted("SC", 0.4, 0.995))
    ctx = Context.of(inputs, "REF")
    fund = ctx.funds.index("SC")

    def build(params):
        level = np.convolve(ctx.reference, np.ones(params["lookback"]) / params["lookback"])[:len(ctx.reference)]
        level[:params["lookback"] - 1] = np.nan
        targets = np.zeros((len(level), len(ctx.funds)))
        targets[:, fund] = np.where(level > np.nanmedian(ctx.reference[:1008]), params["weight"], 0.0)
        targets[np.isnan(level)] = np.nan
        return targets

    evaluation, release = run(Subject(factory(ctx, build), {"lookback": 10, "weight": 0.8}), inputs)
    assert evaluation.verdict == NOT_RELEASED and "position_changes" in weak(evaluation), render(evaluation)
    assert check(evaluation, "evidence", "position_changes")["numbers"]["expected"] < 30
    assert release.calls == 0 and not evaluation.holdout_released


# ---------- runs that break off, and runs that the machine stops ----------

# the simulations of gates 1 to 5 in their order, with the settings of FAST
FIRST, REPEAT, COSTS_2, COSTS_3, LATE, MISSED, NEARBY, LAST = 1, 2, 3, 4, 5, 6, 11, 16
SLOW = StrategyError({"type": "TimeLimit", "line": None, "message": "the strategy took more than 10 seconds to decide on one bar and was stopped"})
NO_START = RunnerError("the sandbox did not start within 60 seconds")
CODE = StrategyError({"type": "ZeroDivisionError", "line": 3, "message": "division by zero"})


def troubled(errors: dict, count=None):
    """The known-good strategy, whose n-th simulation ends with `errors[n]`; `count` takes in each simulation's parameters."""
    inputs, subject = good()
    count = [] if count is None else count

    def make(params, market):
        source = subject.make_source(params, market)
        count.append(params)
        error, decide = errors.get(len(count)), source.decide

        def answer(bar, holdings):
            if error is not None and bar == len(market) - 1:
                raise error
            return decide(bar, holdings)

        source.decide = answer
        return source

    return Subject(make, subject.declared), inputs


@pytest.mark.parametrize("errors, name", [
    ({COSTS_2: CODE}, "costs"), ({LATE: CODE}, "late_fills"), ({MISSED: CODE, MISSED + 1: CODE}, "missed_orders")])
def test_breaking_off_at_its_own_settings_is_a_fault_and_the_rest_is_worked_out_all_the_same(errors, name):
    evaluation, release = run(*troubled(errors))
    assert evaluation.verdict == REJECTED and evaluation.failure == {"gate": "stress", "checks": [name]}
    assert not evaluation.weaknesses and [g["name"] for g in evaluation.gates] == ALL[:5] and release.calls == 0
    assert f"{name}: FAULT" in render(evaluation)


@pytest.mark.parametrize("errors, found", [({COSTS_3: CODE}, []), ({MISSED: CODE}, []), ({NEARBY + 3: CODE}, ["nearby_parameters"])])
def test_breaking_off_where_nothing_is_decided_or_at_other_settings_is_no_fault(errors, found):
    evaluation, _ = run(*troubled(errors), release=None)
    assert evaluation.verdict == NOT_RELEASED and weak(evaluation) == found


KILLED = StrategyError({"type": "Killed", "line": None, "message": "the process was killed (processor time or memory limit)"})


@pytest.mark.parametrize("at, error, tried", [(FIRST, SLOW, 2), (REPEAT, NO_START, 3), (COSTS_2, KILLED, LAST + 1), (LATE, NO_START, LAST + 1),
                                              (NEARBY, SLOW, LAST + 1)])
def test_a_run_that_the_machine_stopped_is_tried_once_more_and_alone(at, error, tried):
    made, whole = [], []
    evaluation, _ = run(*troubled({at: error}, made), release=None)
    same, _ = run(*troubled({}, whole), release=None)
    assert evaluation.verdict == NOT_RELEASED and evaluation.as_dict() == same.as_dict()
    # a replay waits until the others are done
    assert len(made) == len(whole) + 1 and made[tried - 1] == whole[at - 1]


@pytest.mark.parametrize("at, tried", [(FIRST, 2), (REPEAT, 3), (LATE, LAST + 1), (NEARBY, LAST + 1)])
def test_a_run_that_the_machine_stops_twice_ends_the_evaluation_without_a_verdict(at, tried):
    made = []
    subject, inputs = troubled({at: SLOW, tried: NO_START}, made)
    release = Release(inputs)
    with pytest.raises(NotFinished, match=MESSAGE):
        run(subject, inputs, release=release)
    assert release.calls == 0 and len(made) == tried


def test_an_error_of_the_code_in_the_second_try_is_the_strategys_own():
    evaluation, _ = run(*troubled({FIRST: SLOW, FIRST + 1: CODE}))
    assert evaluation.verdict == REJECTED and evaluation.failure == {"gate": "account_fit", "checks": ["account_rules"]}


def test_a_final_test_that_the_machine_stopped_is_neither_a_fault_nor_a_result():
    subject, inputs = troubled({LAST + 1: SLOW})                   # the run after those of gates 1 to 5
    evaluation, release = run(subject, inputs)
    assert evaluation.verdict == "not_finished" and evaluation.failure is None and evaluation.holdout_released and release.calls == 1
    assert evaluation.gates[-1]["passed"] is None and "neither a fault nor a result" in evaluation.gates[-1]["numbers"]["note"]
    assert set(evaluation.figures) == set(evaluation.maximum_risk) == {"development"}
    assert evaluation.as_dict()["stopped"] == evaluation.stopped == str(f"StrategyError: {SLOW}")
    assert "Verdict: not_finished" in render(evaluation) and "Holdout released: yes" in render(evaluation)
    broken, _ = run(*troubled({LAST + 1: CODE}))
    assert broken.verdict == REJECTED and broken.failure == {"gate": "holdout", "checks": ["account_rules"]}


# the words of the runner itself, raised by the strategy: its error names a line of its code
WORDS = StrategyError({"type": "TimeLimit", "line": 6, "message": SLOW.error["message"]})


@pytest.mark.parametrize("at, gate_name, name", [(FIRST, "account_fit", "account_rules"), (COSTS_2, "stress", "costs"), (LATE, "stress", "late_fills"),
                                                 (LAST + 1, "holdout", "account_rules")])
def test_a_strategy_that_raises_the_words_of_a_stop_has_a_fault(at, gate_name, name):
    evaluation, _ = run(*troubled({at: WORDS}))
    assert str(WORDS) == str(SLOW) and evaluation.verdict == REJECTED and evaluation.failure == {"gate": gate_name, "checks": [name]}
    report = evaluation.as_dict()
    assert report["stopped"] is None and str(SLOW) in json.dumps(report)
    # read again from its record, where only the text of the error is left
    kept = json.loads(json.dumps({"verdict": evaluation.verdict, "failure_category": gate_name, "holdout_released": evaluation.holdout_released,
                                  "report": report}))
    assert read_verdict(kept) == (REJECTED, gate_name) and read(kept).faults == ((gate_name, name),)


@pytest.mark.parametrize("claim, part", [("return", "its edge shrank to 0.25"), ("lower_risk", "what it claims shrank to 0.65"),
                                         ("steady_growth", "what it claims shrank to 0.5"), ("falling_markets", "what it claims shrank to 0.4")])
def test_the_line_before_a_final_test_takes_the_kept_share_of_its_own_claim(claim, part):
    settings = {**default_settings(), "evidence": {**default_settings()["evidence"], "edge_share": 0.25}}
    settings["falling_markets"] = {**settings["falling_markets"], "carried_share": 0.4}
    gates = [{"name": "evidence", "checks": [{"name": "edge_shows" if claim == "return" else "claim_shows", "numbers": {"share": 0.3}}]}]
    wanted = f"If {part} of what development shows, the unseen years would show it with a chance of 30%."
    # before the test with every claim's settings, and in the report with its own alone
    assert chance_line(gates, settings, claim) == wanted
    assert chance_line(gates, {k: v for k, v in settings.items() if k not in CLAIMS or k == claim}, claim) == wanted


def test_without_a_release_the_evaluation_stops_before_the_holdout_and_says_so():
    inputs, subject = good()
    evaluation, _ = run(subject, inputs, release=None)
    assert evaluation.verdict == NOT_RELEASED
    last = evaluation.gates[-1]
    assert last["name"] == "holdout" and last["passed"] is None and "not run" in last["numbers"]["note"]


def test_a_holdout_cannot_be_released_twice_for_the_same_strategy():
    inputs, subject = good()
    release = release_once(lambda: inputs)
    first, _ = run(subject, inputs, release=release)
    assert first.holdout_released
    with pytest.raises(HoldoutAlreadyReleased):
        run(subject, inputs, release=release)


def test_released_inputs_must_continue_the_development_inputs():
    inputs, subject = good()
    other, _ = known_good(1512, seed=4, plant=Planted("SC", 0.5, 0.8))
    with pytest.raises(ValueError, match="released inputs"):
        run(subject, inputs, release=lambda: other)
    cap = len(inputs.market) - HOLDOUT
    with pytest.raises(ValueError, match="released inputs"):
        evaluate(subject, cut_inputs(inputs, cap), release_holdout=lambda: inputs, settings=FAST,
                 constraints=CONSTRAINTS, starting_cash=100_000, holdout_bars=HOLDOUT - 1)


def test_a_breach_of_the_account_rules_stops_at_account_fit():
    inputs, subject = good()
    evaluation, release = run(subject, inputs, constraints={**CONSTRAINTS, "max_orders_per_week": 0})
    assert evaluation.failure == {"gate": "account_fit", "checks": ["account_rules"]}
    assert check(evaluation, "account_fit", "account_rules")["numbers"]["breach"] == "max_orders_per_week"
    assert release.calls == 0


def test_the_screen_is_a_fixed_level_and_the_trial_count_decides_nothing():
    inputs, subject = good()
    many = Subject(subject.make_source, subject.declared, trials=10 ** 40)
    evaluation, release = run(many, inputs)
    assert evaluation.verdict == TESTED and release.calls == 1
    screen = gate(evaluation, "screen")
    assert screen["numbers"] == {"trials": 10 ** 40}                     # reported, for information
    numbers = check(evaluation, "screen", "edge_t")["numbers"]
    assert set(numbers) == {"t", "level"} and numbers["level"] == 2.0 and numbers["t"] > 2
    # below a higher level it has a weakness, and its test waits for the owner's order
    high = run(many, inputs, settings={**FAST, "screen": {"min_t": numbers["t"] + 0.01}})[0]
    assert high.failure is None and weak(high) == ["edge_t"] and not high.holdout_released


def test_a_family_with_its_tests_used_gets_no_more():
    inputs, subject = good()
    half = {**FAST, "evidence": {**FAST["evidence"], "edge_share": 0.5}}        # so that a second test's bar is within reach
    for prior, verdict in ((2, TESTED), (3, NOT_RELEASED), (7, NOT_RELEASED)):
        family = Subject(subject.make_source, subject.declared, prior_holdout_runs=prior)
        evaluation, release = run(family, inputs, settings=half, despite_weaknesses=True)      # not even on the owner's order
        assert evaluation.verdict == verdict, render(evaluation)
        if verdict == NOT_RELEASED:
            assert evaluation.failure is None and "tests_left" in weak(evaluation)
            assert release.calls == 0 and not evaluation.holdout_released
            numbers = check(evaluation, "holdout", "tests_left")["numbers"]
            assert numbers == {"used": prior, "limit": 3, "left": 0}
        else:
            assert release.calls == 1
    # the limit is a setting; with none given, a family gets 3
    family = Subject(subject.make_source, subject.declared, prior_holdout_runs=3)
    evaluation, release = run(family, inputs, settings={**half, "holdout": {"max_tests_per_family": 4}})
    assert evaluation.verdict == TESTED and release.calls == 1
    # without a release given, a family with no tests left has the weakness all the same
    evaluation, _ = run(Subject(subject.make_source, subject.declared, prior_holdout_runs=3), inputs, release=None,
                        settings=half)
    assert evaluation.verdict == NOT_RELEASED and weak(evaluation) == ["tests_left"]


def test_earlier_holdout_runs_raise_the_holdout_bar():
    inputs, subject = good()
    again = Subject(subject.make_source, subject.declared, prior_holdout_runs=2)
    evaluation, _ = run(again, inputs, release=None)
    shows = check(evaluation, "evidence", "edge_shows")["numbers"]
    assert shows["holdout_runs_including_this"] == 3
    assert shows["bar"] == pytest.approx(1.8339146358159142)          # z(1 - 0.10 / 3)


TEXT = """
PARAMS = {"fund": 0, "window": 20, "weight": 0.5}

def decide(data, state, params):
    name = data.symbols[params["fund"]]
    closes = data.series(name, bars=params["window"])
    if len(closes) < params["window"]:
        return None
    return {name: params["weight"]} if closes.iloc[-1] > closes.mean() else {}
"""
DECLARED = {"fund": 0, "window": 20, "weight": 0.5}


def small_market():
    return synthetic_market(600, seed=5, split=False).inputs()


def test_audit_reproduces_the_reported_results_of_strategy_text():
    inputs = small_market()
    make = in_process_factory(TEXT)
    dev = cut_inputs(inputs, len(inputs.market) - 50)
    run_ = simulate(dev, make(DECLARED, dev.market), starting_cash=100_000, max_orders_per_week=20)
    reported = {"final_equity": float(run_.equity.iloc[-1]), "total_return": stats(run_)["total_return"],
                "orders": len(run_.fills)}
    evaluation, _ = run(Subject(make, DECLARED, code=TEXT, reported=reported), inputs,
                        holdout=50)
    assert gate(evaluation, "audit")["passed"]
    assert check(evaluation, "audit", "reproduces_report")["passed"] is True
    assert check(evaluation, "audit", "declared_numbers")["passed"] is True

    wrong = {**reported, "final_equity": reported["final_equity"] * (1 + 1e-6)}
    evaluation, _ = run(Subject(make, DECLARED, code=TEXT, reported=wrong), inputs, holdout=50)
    assert evaluation.failure == {"gate": "audit", "checks": ["reproduces_report"]}


def test_audit_rejects_undeclared_numbers_and_strategies_that_do_not_repeat():
    inputs = small_market()
    text = TEXT.replace('bars=params["window"]', "bars=21").replace('< params["window"]', "< 21")
    evaluation, _ = run(Subject(in_process_factory(text), DECLARED, code=text), inputs, holdout=50)
    assert evaluation.failure == {"gate": "audit", "checks": ["declared_numbers"]}
    found = check(evaluation, "audit", "declared_numbers")["numbers"]["undeclared"]
    assert [item["value"] for item in found] == [21, 21]

    calls = iter(range(10 ** 6))

    class Drifting:
        def __init__(self):
            self.offset = next(calls)

        def decide(self, bar, holdings):
            return {"EQ": 0.5} if (bar + self.offset) % 7 == 0 else ({} if bar % 7 == 3 else None)

    evaluation, _ = run(Subject(lambda params, market: Drifting(), {}), inputs, holdout=50)
    assert evaluation.failure == {"gate": "audit", "checks": ["repeatable"]}


def test_a_strategy_error_is_a_rejection_not_a_crash():
    inputs = small_market()

    class Broken:
        def decide(self, bar, holdings):
            raise KeyError("no such series")

    evaluation, release = run(Subject(lambda params, market: Broken(), {}), inputs, holdout=50)
    assert evaluation.failure == {"gate": "account_fit", "checks": ["account_rules"]}
    assert "KeyError" in check(evaluation, "account_fit", "account_rules")["numbers"]["error"]


def test_report_is_plain_data_with_thresholds_and_renders_as_text():
    inputs, subject = good()
    evaluation, _ = run(subject, inputs)
    report = evaluation.as_dict()
    assert json.loads(json.dumps(report)) == report
    assert report["settings"]["evidence"]["threshold"] == 0.2
    assert report["settings"]["stress"]["missed_order_seeds"] == 5
    text = render(evaluation)
    for words in ("Verdict: tested", "edge_t: clears its bar", "Gate 3: stress: every check held", "late_fills", "nearby_parameters",
                  "Gate 6: holdout: tested", "Thresholds in force"):
        assert words in text
    stress = gate(evaluation, "stress")
    assert [c["name"] for c in stress["checks"]] == ["costs", "late_fills", "missed_orders", "resampling",
                                                     "nearby_parameters", "benchmarks"]
    assert {r["multiple"] for r in stress["checks"][0]["numbers"]["runs"]} == {1, 2, 3}
    resampled = stress["checks"][3]["numbers"]
    assert resampled["annual_edge"]["p5"] <= resampled["annual_edge"]["p50"] <= resampled["annual_edge"]["p95"]
    assert set(stress["checks"][5]["numbers"]["report"]) == {"strategy", "buy_and_hold", "fixed_mix",
                                                             "moving_average", "volatility_target"}


def test_settings_reject_unknown_keys_and_inconsistent_values():
    defaults = resolve_settings()
    assert defaults["evidence"]["threshold"] == 0.2 and defaults["screen"] == {"min_t": 2.0}
    assert defaults["holdout"] == {"max_tests_per_family": 3} and "trials" not in defaults
    assert resolve_settings({"screen": {"min_t": 2.5}})["screen"]["min_t"] == 2.5
    # the trial adjustment's setting, in an instance made before the screen, is ignored
    assert resolve_settings({"trials": {"alpha": 0.01}}) == defaults
    with pytest.raises(ValueError, match="unknown"):
        resolve_settings({"screen": {"alpha": 0.01}})
    with pytest.raises(ValueError, match="screen.min_t"):
        resolve_settings({"screen": {"min_t": "2"}})
    with pytest.raises(ValueError, match="max_tests_per_family"):
        resolve_settings({"holdout": {"max_tests_per_family": 0}})
    with pytest.raises(ValueError, match="cost_pass_multiple"):
        resolve_settings({"stress": {"cost_pass_multiple": 4}})
    with pytest.raises(ValueError, match="threshold"):
        resolve_settings({"evidence": {"threshold": 1.5}})


def test_neighbours_that_round_together_keep_the_stricter_rule():
    inputs, subject = good()
    six = Subject(subject.make_source, {"lookback": 6, "weight": 0.8})
    evaluation, _ = run(six, inputs, release=None)
    rows = check(evaluation, "stress", "nearby_parameters")["numbers"]["neighbours"]
    lookback = {row["value"]: row for row in rows if row["parameter"] == "lookback"}
    assert set(lookback) == {5, 7}                          # 4.8 and 5.4 give 5; 6.6 and 7.2 give 7
    assert lookback[5]["steps"] == [-0.2, -0.1] and lookback[5]["positive_required"]
    assert lookback[7]["steps"] == [0.1, 0.2] and lookback[7]["positive_required"]
    weight = [row for row in rows if row["parameter"] == "weight"]
    assert [row["positive_required"] for row in weight] == [False, True, True, False]


def test_a_failed_benchmark_report_still_renders_and_an_unknown_benchmark_fund_is_refused():
    inputs, subject = good()
    with pytest.raises(ValueError, match="benchmark fund"):
        evaluate(subject, cut_inputs(inputs, 1008), release_holdout=None, settings=FAST, constraints=CONSTRAINTS,
                 starting_cash=100_000, holdout_bars=HOLDOUT, benchmark_fund="REF")
    evaluation, _ = run(subject, inputs, release=None)
    report = evaluation.as_dict()
    benchmarks = next(c for c in report["gates"][2]["checks"] if c["name"] == "benchmarks")
    benchmarks["numbers"]["report"] = {"error": "ValueError: something went wrong"}
    assert "report.error" not in render(report)
    assert "error: ValueError: something went wrong" in render(report)
