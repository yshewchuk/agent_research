"""The owner's ranking of strategies by what is expected of them from here (engine/ranking/strategies.py)."""
import copy
import dataclasses
import json
import math
import re
import shutil
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from engine import cli, paper, runs, similar
from engine.config import ConfigError
from engine.gates import CLAIMS, FALLING, LOWER_RISK, RETURN, STEADY, evaluate
from engine.gates.calibration import known_good
from engine.gates.claims import Comparison
from engine.gates.claims import figures as claim_figures
from engine.gates.core import cut_inputs, release_once
from engine.gates.edge import standard_errors
from engine.ledger import Ledger
from engine.ranking import kept_runs, strategy_check, strategy_evidence
from engine.ranking import strategies as listing
from engine.ranking.strategies import ENOUGH, Listing, _points, expect, figures_count, listed, report, settings_of, strategy_list, trusted
from engine.ranking.strategy_check import Case, NotReadable, check, check_text
from engine.ranking.strategy_evidence import Side, Strategy, as_one, development_side, read
from engine.ranking.strategy_model import RANGE, Settings, expected, lucky_best, together, worth
from engine.sessions import next_session
from engine.storage import open_storage
from tests import study_rank_strategies as study
from tests.paperkit import HOLD, HOLDOUT, SEEN, START, World, bars, closes_of
from tests.stores import set_config
from tests.test_ranking import card

CONSTRAINTS = {"long_only": True, "allow_shorting": False, "allow_margin": False, "max_orders_per_week": 20}
YEARS = 10.0
SEALED = 9.99                    # in the years of a final test: any figure made of it would show


# ---------- made-up records ----------

def figures(edge=0.04, t=3.0, change=-0.2, fall=0.2):
    return {"strategy": {"yearly_return": 0.08 + edge, "downside_swings": 0.1, "worst_fall": fall, "worst_months": -0.05, "most_invested": 0.9},
            "fixed_mix": {"yearly_return": 0.08, "downside_swings": 0.1, "worst_fall": 0.3, "worst_months": -0.08, "most_invested": 0.6},
            "difference": {"yearly_return": edge, "yearly_return_range_90": [edge - 0.03, edge + 0.03], "annual_edge": edge, "edge_t": t,
                           "downside_swings": change, "downside_t": 4.0},
            "steady": {"over_mix": 0.5, "over_mix_t": 3.0, "over_plain": 0.3, "over_plain_t": 2.5},
            "declines": {"beyond_mix": 10 * edge, "beyond_mix_t": t, "days_in_declines": 0.2}}


def evaluation(spec, *, near=(), dear=None, late=None, tries=20, failed=None, sealed=None, **found):
    """As the evaluator records one without a final test. `failed`: {gate: {check: its numbers}}; `sealed`: what a final test
    would leave in it."""
    neighbours = [{"parameter": "a", "value": v, "permitted": True, **({"error": "KeyError: 'x'"} if e is None else {"annual_edge": e, "t": 1.0})}
                  for v, e in enumerate(near)]
    gates = [{"gate": i, "name": name, "passed": True, "checks": [], "numbers": {}}
             for i, name in enumerate(("account_fit", "audit", "stress", "screen", "evidence"), 1)]
    gates[1]["numbers"] = {"bars": int(YEARS * 252), "average_weights": {"BBB": 0.5}, "edge": {"annual_edge": 0.04, "t": 3.0, "returns": 2519}}
    gates[2]["checks"] = [{"name": "costs", "passed": True, "numbers": {"runs": [
        {"multiple": 1, "annual_edge": 0.04}, *([] if dear is None else [{"multiple": 2, "annual_edge": dear}])]}},
        {"name": "nearby_parameters", "passed": True, "numbers": {"neighbours": [*neighbours, {"parameter": "a", "value": 99, "permitted": False}]}}]
    if late is not None:
        gates[2]["checks"].append({"name": "late_fills", "passed": True, "numbers": {"annual_edge": late}})
    for gate in gates:
        for name, numbers in (failed or {}).get(gate["name"], {}).items():
            gate["passed"] = False
            gate["checks"] = [c for c in gate["checks"] if c["name"] != name] + [{"name": name, "passed": False, "numbers": numbers}]
    out = {"strategy_id": spec["strategy_id"], "checksum": spec["checksum"], "claim": spec.get("claim", "return"),
           "verdict": "holdout_not_released", "holdout_released": False, "failure_category": None,
           "holdout": {"last_day": str(HOLDOUT), "bars": 504}, "subject": {"trials": {"total": tries}},
           "figures": {"development": figures(**found)}, "maximum_risk": {"development": {"highest": 0.2}},
           "thresholds": {"bars_per_year": 252, "edge": {"fixed_mix_every_bars": 21}, "evidence": {"edge_share": 0.5},
                          "falling_markets": {"min_fall": 0.1, "rise_to_end": 0.2}},
           "report": {"gates": [*gates, {"gate": 6, "name": "holdout", "passed": None, "checks": [], "numbers": {}}],
                      "verdict": "holdout_not_released", "holdout_released": False}}
    if sealed is not None:
        out["figures"]["holdout"] = figures(edge=sealed, change=-0.9, fall=0.77)
        out["maximum_risk"]["holdout"] = {"highest": sealed}
        out["report"]["gates"][-1].update(passed=False, numbers={"bars": 504, "total_return": sealed, "max_drawdown": 0.77},
                                          checks=[{"name": "edge_t", "passed": False, "numbers": {"annual_edge": sealed, "t": sealed}}])
        out.update(verdict="rejected", failure={"gate": "holdout", "checks": ["edge_t"]})
    return out


@pytest.fixture
def world(tmp_path, monkeypatch):
    w = World(tmp_path / "ranked", monkeypatch)
    monkeypatch.setattr(similar, "sandbox_factory", paper.sandbox_factory)
    monkeypatch.setattr(runs, "Runner", lambda config: w.runner)
    real = runs.build_working_copy

    def capped(storage, cache, cap, *args, **kwargs):
        assert cap == SEEN                                       # never a day of a final test in a working copy
        return real(storage, cache, cap, *args, **kwargs)

    monkeypatch.setattr(runs, "build_working_copy", capped)
    run = runs.start_run(w.inst, open_storage(w.inst), "developer", "curated")
    runs.end_run(w.inst, run["id"])
    w.run = run["id"]
    return w


def add(world, code=HOLD, title="made up", claim="return", signals=(), **more):
    """A strategy that passed the checks on development data."""
    if signals:
        code = f"SIGNALS = {list(signals)!r}\n" + code
    sid = world.strategy(code, title=title, verdict=None, run=world.run, claim=claim, development={
        "full_period": {"annualised_return": 0.12, "annualised_volatility": 0.1, "sharpe": 1.0, "max_drawdown": 0.2, "orders": 400, "turnover": 50.0}})
    world.ledger.write_evaluation(evaluation(world.ledger.read_strategy(sid), **more))
    return sid


def release(world, sid):
    spec = world.ledger.read_strategy(sid)
    world.ledger.record_holdout_release({"checksum": spec["checksum"], "strategy_id": sid, "signals": spec["signals"]})


def text(world, **options):
    return "\n".join(report(strategy_list(world.inst, **options)))


def made(sid="str-0001", claim=RETURN, edge=0.04, noise=0.1, years=YEARS, tries=1, unseen=(0.0, 0.0), strength=0.0, signals=(), **more):
    return Strategy({"strategy_id": sid, "title": sid}, claim, {"return": Side(noise, (years, edge), paper=unseen)}, edge, {"as built": edge}, 0, tries,
                    strength={"return": strength}, signals=frozenset(signals), **more)


# ---------- the sealed years ----------

def test_a_final_test_counts_only_once_its_release_is_recorded(world):
    one, two = add(world, title="one"), add(world, HOLD.replace("AAA", "BBB"), title="two")
    before = text(world, cards_only=True)
    # the same strategies, whose evaluations now also hold what their sealed years would have given
    for sid in (one, two):
        world.ledger.write_evaluation(evaluation(world.ledger.read_strategy(sid), sealed=SEALED))
    assert text(world, cards_only=True) == before
    assert "The final tests of 2 of the listed strategies are not opened. Nothing of those years was read." in before
    release(world, one)
    after = text(world, cards_only=True)
    assert after != before and after.index("str-0001") < after.index("str-0002")
    first, second = after.split("   1.  ")[1].split("   2.  ")
    assert ", final test +" in first and "final test 2.0 years" in first and "Worst fall -77.0%" in first
    assert ", final test +" not in second and "final test not opened" in second
    assert "The final tests of 1 of the listed strategies are not opened." in after


def older(world, sid, edge=None, release_it=True, check="edge_t"):
    """The strategy evaluated again as before evaluations kept `figures`. `edge`: what its final test gave, in the one check it had."""
    done = evaluation(world.ledger.read_strategy(sid))
    del done["figures"], done["maximum_risk"], done["claim"]
    if edge is not None:
        done["report"]["gates"][-1].update(
            passed=False, numbers={"bars": 756, "first_bar": 2520, "max_drawdown": 0.33, "orders": 90, "total_return": 0.2},
            checks=[{"name": check, "passed": False, "rule": "holdout edge t-statistic at least z(1 - 0.1 / 1)", "numbers": {
                "annual_edge": edge, "annual_edge_volatility": 0.05, "edge_ratio": edge / 0.05, "t": edge * 20, "bar": 1.28,
                "block_bars": 10, "returns": 755, "fair_benchmark_weights": {"BBB": 0.5}}}])
    world.ledger.write_evaluation(done)
    if release_it:
        release(world, sid)


def test_a_final_test_in_the_older_form_counts_and_says_what_it_showed(world):
    good, untested, poor, broken = (add(world, HOLD + f"# {n}\n", title=str(n)) for n in range(4))
    older(world, good, 0.05)
    older(world, untested, release_it=False)
    older(world, poor, -0.06)
    older(world, broken, 0.05, check="account_rules")            # its test broke a rule, so no result was ever recorded
    found = strategy_list(world.inst, cards_only=True)
    rows = {r.strategy.strategy_id: r for r in found.jobs[RETURN]}
    assert list(rows) == [good, untested, poor]
    assert [rows[sid].strategy.sides["return"].test for sid in rows] == [(3.0, 0.05), (0.0, 0.0), (3.0, -0.06)]
    assert rows[good].strategy.fall == 0.33 and rows[poor].expected.parts["test"] < 0 < rows[good].expected.parts["test"]
    out = "\n".join(report(found))
    assert "Final test: +5.0 a year beyond the fixed mix, over 3.0 years." in out
    assert "Final test: -6.0 a year beyond the fixed mix, over 3.0 years." in out
    assert out.count("Its swings beside the mix's are worth +0.0 (counted as 0 where an older record does not hold them).") == 3
    assert broken not in out and "Not listed: 1 with a fault." in out          # the rule that it broke in its final test
    assert "The final tests of 1 of the listed strategies are not opened." in out


@pytest.mark.parametrize("claim", [c for c in CLAIMS if c != RETURN])
def test_an_older_record_without_the_figure_of_the_job_is_listed_apart(world, claim):
    sid = add(world, claim=claim)
    older(world, sid, 0.05)
    out = text(world, cards_only=True)
    assert f"not ranked:\n  {sid}: its final test was opened, but its older record does not hold the figure for this job" in out
    assert "   1.  " not in out


def test_the_older_form_is_not_read_before_the_release_either(world, monkeypatch):
    sid = add(world)
    older(world, sid, release_it=False)
    before = text(world, cards_only=True)
    older(world, sid, SEALED, release_it=False)
    assert text(world, cards_only=True) == before and "final test not opened" in before
    real = Ledger.evaluations

    def closed(self, strategy_id=None):
        out = copy.deepcopy(real(self, strategy_id))
        for e in out:
            if "figures" not in e:
                e["report"]["gates"][-1].update(checks=Sealed(), numbers=Sealed(), passed=Sealed())
        return out

    with monkeypatch.context() as patched:
        patched.setattr(Ledger, "evaluations", closed)
        assert text(world, cards_only=True) == before
    release(world, sid)
    assert "Final test: +999.0 a year" in text(world, cards_only=True)


def test_one_test_in_both_forms_gives_the_same_return(world):
    """From the evaluator itself. The return, its noise and the worst fall are the same figures, so they agree but for rounding.
    The list's figure is off by the price of the swings alone, which the older form does not hold."""
    inputs, good = known_good(seed=0)
    cap = len(inputs.market) - 756
    settings = {"stress": {"missed_order_seeds": 1, "resampling_samples": 20}, "evidence": {"samples": 20, "threshold": 0.0, "min_position_changes": 0},
                "screen": {"min_t": 0.0}, "steady_growth": {"plain_mix": {inputs.tradeable[0]: 0.6, inputs.tradeable[1]: 0.4}, "samples": 100}}
    done = evaluate(good, cut_inputs(inputs, cap), release_holdout=release_once(lambda: inputs), settings=settings,
                    constraints=CONSTRAINTS, starting_cash=100_000, holdout_bars=756)
    spec = world.ledger.read_strategy(add(world))
    release(world, spec["strategy_id"])
    now = json.loads(json.dumps({"checksum": spec["checksum"], "report": done.as_dict(), "figures": done.figures, "thresholds": done.settings}))
    then = {k: v for k, v in now.items() if k != "figures"}
    both, falls = [], []
    for form in (now, then):
        side, test = development_side(form), strategy_evidence.final_test(world.ledger, spec, form)
        s = read(spec, side, 2.0)
        strategy_evidence.add_test(s, side, test, 2.0)
        both.append(s), falls.append(test["figures"]["strategy"]["worst_fall"])
    new, old = both
    assert old.test == new.test == "opened" and old.sides["return"].test[0] == pytest.approx(3.0) and old.sides["return"].test[1] != 0
    a, b = (np.hstack(dataclasses.astuple(s.sides["return"])) for s in both)
    assert b == pytest.approx(a, rel=1e-9) and falls[1] == pytest.approx(falls[0], rel=1e-9) and falls[0] > 0
    risk = expect(dataclasses.replace(new, sides={"risk": new.sides["risk"]}), Settings()).expected
    assert expect(new, Settings()).expected - expect(old, Settings()).expected == pytest.approx(risk, abs=1e-9) and risk != 0
    # how large that is: a fifth less or more in swings, beside a mix that earns 8% a year (strategy_evidence, the docs)
    assert worth(-0.2, 0.08, 2.0) == pytest.approx(0.008, abs=5e-4) and worth(0.2, 0.08, 2.0) == pytest.approx(-0.008, abs=5e-4)


def test_a_newer_record_gives_the_figures_it_gave(world):
    """To the last digit, as the list was before it read the older form. The line on the test is the only new one."""
    sid = add(world, near=(0.02, 0.03), sealed=0.05, dear=0.01)
    release(world, sid)
    rest = [line.strip() for line in text(world, cards_only=True).splitlines() if not line.strip().startswith("Final test:")]
    place = next(i for i, line in enumerate(rest) if line.startswith("1.  "))
    assert rest[place:place + 4] == [
        "1.  +2.4 a year (range +0.7 to +4.1)  str-0001  | made up", "From development +0.8, picked -0.4, its signals +0.0, final test +2.0.",
        "Years: 10.0 on development, final test 2.0 years, paper none.", "Weaknesses: none."]
    assert rest[place + 4] == (
        "Development: +1.0 a year at the dearer costs, the weakest result; +4.0 as built, +2.5 the median of 2 nearby settings. Not known: filled "
        "one bar late. Its swings beside the mix's are worth +0.8.")
    row = strategy_list(world.inst, cards_only=True).jobs[RETURN][0]
    # as it was with the average of the three settings, +3.0, less what the 2 points between them count for
    was, years = 0.02999674855150288, Settings().development_year * YEARS
    assert row.expected.expected == pytest.approx(was - 0.02 * years / (years + 2 + Settings().caution), rel=1e-12)
    assert row.expected.error == pytest.approx(0.010466827019111597, rel=1e-14)
    assert "Final test: +5.0 a year beyond the fixed mix, over 2.0 years; its swings there were worth +5.5." in text(world, cards_only=True)


class Sealed(dict):
    """Breaks on any touch."""
    def _touched(self, *args):
        raise AssertionError("a sealed field was read")

    __getattribute__ = __getitem__ = __iter__ = __len__ = __bool__ = __contains__ = __eq__ = __str__ = __repr__ = _touched


def test_no_field_of_an_unopened_test_is_even_touched(world, monkeypatch):
    """Whatever is read of an evaluation before the release comes from its development side: the rest breaks on touch."""
    sid = add(world, sealed=SEALED)
    before = text(world, cards_only=True)
    real = Ledger.evaluations

    def closed(self, strategy_id=None):
        out = copy.deepcopy(real(self, strategy_id))
        for e in out:
            e["figures"]["holdout"] = e["maximum_risk"]["holdout"] = e["failure"] = Sealed()
            e["report"]["gates"][-1].update(checks=Sealed(), numbers=Sealed(), passed=Sealed())
        return out

    monkeypatch.setattr(Ledger, "evaluations", closed)
    assert text(world, cards_only=True) == before and "   1.  +" in before
    release(world, sid)
    with pytest.raises(AssertionError, match="sealed"):
        strategy_list(world.inst, cards_only=True)


def test_prices_after_the_cap_change_nothing(world):
    add(world, title="one")
    add(world, HOLD.replace("AAA", "BBB"), title="two", edge=0.03)
    before = text(world)
    assert re.search(r"worst day -\d\.\d%", before)
    prices = closes_of(HOLDOUT)
    kept = len(closes_of(SEEN)["AAA"])
    world.store(HOLDOUT, bars(HOLDOUT, {fund: np.concatenate([p[:kept], p[kept:] * np.linspace(0.5, 0.01, len(p) - kept)])
                                        for fund, p in prices.items()}))
    assert text(world) == before
    shutil.rmtree(world.inst.cache_dir / kept_runs.FOLDER)       # and not only because the runs were kept
    assert text(world) == before


def test_a_release_for_another_strategy_or_checksum_opens_nothing(world):
    sid = add(world, sealed=SEALED)
    before = text(world, cards_only=True)
    world.ledger.record_holdout_release({"checksum": "a" * 64, "strategy_id": sid, "signals": []})
    assert text(world, cards_only=True) == before
    spec = world.ledger.read_strategy(sid)
    world.ledger.record_holdout_release({"checksum": spec["checksum"], "strategy_id": "str-0099", "signals": []})
    assert text(world, cards_only=True) == before


def test_the_signals_new_days_count_only_where_no_final_test_can_reach_them(world, monkeypatch):
    world.ledger.write_signal({k: v for k, v in card(1).items() if k != "signal_id"}, "def signal(data): return 1")
    add(world, signals=["sig-0001"])
    asked = []
    monkeypatch.setattr(listing, "strengths_alone", lambda inst, store, cards_only, parallel, new_days, through, real=listing.strengths_alone: (
        asked.append(new_days), real(inst, store, cards_only, parallel, new_days, through))[1])
    first = next_session(HOLDOUT + timedelta(days=10))
    world.ledger.add_new_days([{"signal_id": "sig-0001", "first_day": str(first), "average_day": 0.9, "range_90": [0.8, 1.0], "days": 250}])
    without = text(world, cards_only=True)                       # no holdout_last_day: a test runs to the store's last day
    set_config(world.inst, "evaluation", holdout_last_day=str(first))
    assert text(world, cards_only=True) == without and "new days (research signals new-days) are left out" in without
    set_config(world.inst, "evaluation", holdout_last_day=str(HOLDOUT))
    counted = text(world, cards_only=True)
    assert asked == [False, False, True] and counted != without and "left out" not in counted


def test_a_signal_without_new_days_says_nothing_of_their_safety(world):
    """`new-days` keeps a row for a signal that it could not measure, which has no days: the list is still made."""
    world.ledger.write_signal({k: v for k, v in card(1).items() if k != "signal_id"}, "def signal(data): return 1")
    add(world, signals=["sig-0001"])
    without = {"signal_id": "sig-0001", "outcome": "forward_return", "days": 0}
    world.ledger.add_new_days([without])
    set_config(world.inst, "evaluation", holdout_last_day=str(HOLDOUT))
    assert "str-0001" in text(world, cards_only=True)
    safe = strategy_evidence.new_days_are_safe
    early, late = ({**without, "first_day": str(d), "days": 5} for d in (HOLDOUT, HOLDOUT + timedelta(days=1)))
    assert safe([without, late], HOLDOUT) and not safe([without, early], HOLDOUT) and not safe([early, without], HOLDOUT)
    # without holdout_last_day nothing that was measured is safe, and there is nothing to leave out where nothing was
    assert safe([without], None) and not safe([without, late], None)


def test_a_signal_measured_after_the_cap_says_nothing_of_a_strategy(world):
    """Once the owner moves the cap, a later signal is measured on days that an earlier strategy's test still seals."""
    def signal(number, **more):
        world.ledger.write_signal({k: v for k, v in card(number, 4.0, 2.0, run=f"run-{number}", **more).items() if k != "signal_id"},
                                  f"def signal(data): return {number}")
    signal(1)
    add(world, signals=["sig-0001"])
    before = text(world, cards_only=True)
    later = {"last_day": "2026-01-20", "measurements": card(1)["unseen"]["measurements"], "judged": {"rule": 2, "result_less_lean": 0.05, "range_90": [0.049, 0.051]}}
    signal(2, duplicate_of="sig-0001", unseen=later)
    signal(3, symbol="BBB", unseen=later)
    assert text(world, cards_only=True) == before
    assert max(e.strength.expected for e in listing.strengths_alone(world.inst, "curated", True)) > 1          # and they would have changed it


# ---------- the expected result ----------

def test_the_formula_and_its_parts():
    s = Settings(development_year=0.5, caution=10, picked=0.5, support=0.3)
    e = expected((10, 0.06), (2, 0.04), (1, -0.02), 0.1, 20, 0.5, s, s.caution)
    below = 0.5 * 10 + 2 + 1 + 10
    assert e.parts == pytest.approx({"development": 0.5 * 10 * 0.06 / below, "test": 2 * 0.04 / below, "paper": -0.02 / below,
                                     "picked": -0.5 * 0.5 * lucky_best(20) * math.sqrt(10) * 0.1 / below, "support": 10 * 0.3 * 0.5 * 0.1 / below})
    assert e.expected == pytest.approx(sum(e.parts.values()))
    assert e.high - e.expected == pytest.approx(RANGE * 0.1 / math.sqrt(below))
    assert lucky_best(1) == 0 and lucky_best(5) < lucky_best(50) and lucky_best(100) == pytest.approx(2.5, abs=0.03)
    assert together([0.3, 0.4, -5.0]) == pytest.approx(0.5) and together([]) == 0


def test_more_tries_lower_it_and_unseen_years_weigh_more_than_development():
    plain = expect(made(), Settings())
    assert expect(made(tries=100), Settings()).expected < expect(made(tries=10), Settings()).expected < plain.expected
    good, seen = expect(made(unseen=(5.0, 0.04)), Settings()), expect(made(years=YEARS + 5), Settings())
    assert good.expected > seen.expected > plain.expected and good.error < seen.error
    # a strategy that fades loses its place by itself, and age alone gives none
    assert expect(made(unseen=(5.0, -0.02)), Settings()).expected < plain.expected
    assert expect(made(edge=0.0, years=40), Settings()).expected == 0


def test_smaller_swings_are_worth_what_the_evaluator_would_give_up_for_them():
    from engine.gates.claims import may_be_given_up
    assert worth(-0.2, 0.08, 2.0) == pytest.approx(float(may_be_given_up(0.08, -0.2, 2.0))) == pytest.approx(0.08 * (1 - math.sqrt(0.8)))
    assert worth(0.2, 0.08, 2.0) < 0 == worth(-0.2, -0.05, 2.0)
    assert worth(-0.2, 0.08, 4.0) < worth(-0.2, 0.08, 2.0)       # the more return counts, the less calm is worth


@pytest.mark.parametrize("weak, words", [
    (dict(near=(0.03, 0.03), dear=0.03, late=0.05, edge=0.02), "as built"), (dict(near=(0.05, 0.03), dear=0.02, late=0.03), "at the dearer costs"),
    (dict(near=(0.05, 0.03), dear=0.03, late=0.02), "filled one bar late"), (dict(near=(0.09, 0.02, 0.01), dear=0.03, late=0.05), "the median of 3 nearby settings"),
    # of an even number the average of the two in the middle; a setting whose run broke off stands at the bottom
    (dict(near=(0.09, 0.03, 0.01, 0.0), dear=0.03, late=0.05), "the median of 4 nearby settings"),
    (dict(near=(0.09, 0.02, None), dear=0.03, late=0.05), "the median of 3 nearby settings")])
def test_the_weakest_of_the_four_development_results_counts(world, weak, words):
    add(world, title="even", near=(0.03, 0.03, 0.03), dear=0.03, late=0.03, edge=0.03)
    add(world, HOLD.replace("AAA", "BBB"), title="weaker", **weak)
    rows = strategy_list(world.inst, cards_only=True).jobs[RETURN]
    assert [r.strategy.spec["title"] for r in rows] == ["even", "weaker"]
    assert rows[1].strategy.sides["return"].development == pytest.approx((YEARS, 0.02))
    assert f"Development: +2.0 a year {words}, the weakest result; " in text(world, cards_only=True)


def test_the_weakest_result_is_that_of_the_whole_job():
    """For lower risk the return and the swings of one version stay together: the weakest is judged by their sum."""
    def side(name, rows):
        return {"gates": {"audit": {"numbers": {"bars": 2520}}, "stress": {"checks": [{"name": name, "numbers": rows}]}}, "figures": figures(),
                "bars_per_year": 252, "dear": 2}
    spec = {"strategy_id": "str-0001", "claim": LOWER_RISK}
    calm = {"multiple": 2, "return_difference": 0.03, "downside_change": -0.4}   # less return than as built, and far smaller swings
    wild = {"multiple": 2, "return_difference": 0.04, "downside_change": 0.1}    # as much return, and larger swings
    built = read(spec, side("costs", {"runs": []}), 2.0)
    assert read(spec, side("costs", {"runs": [calm]}), 2.0).sides == built.sides
    s = read(spec, side("costs", {"runs": [wild]}), 2.0)
    assert s.sides["risk"].development == pytest.approx((YEARS, worth(0.1, 0.08, 2.0))) and s.sides["risk"].development[1] < 0
    assert s.sides["return"].development[1] == pytest.approx(built.sides["return"].development[1]) and set(s.versions) == {"as built", "at the dearer costs"}
    # on five-minute bars the first of the delays is the run one bar late
    late = read(spec, side("late_fills", {"delays": [{"bars_late": 1, **wild}, {"bars_late": 2, **wild, "downside_change": 0.9}]}), 2.0)
    assert late.versions["filled one bar late"] == pytest.approx(s.versions["at the dearer costs"])


def test_what_is_not_on_record_is_named(world):
    add(world, title="alone")
    out = text(world, cards_only=True)
    assert "Development: +4.0 a year as built. Not known: at the dearer costs, filled one bar late, median of its nearby settings." in out
    assert "40 orders a year, 5.0 times the account traded" in out


WEAK = {"stress": {"costs": {"runs": [{"multiple": 1, "annual_edge": 0.04}, {"multiple": 2, "annual_edge": -0.01, "positive": False}]}},
        "evidence": {"edge_shows": {"share": 0.1}}}


def test_every_strategy_without_a_fault_is_ranked_and_its_weaknesses_are_named(world):
    add(world, title="spotless", dear=0.03)
    add(world, HOLD.replace("AAA", "BBB"), title="weak", failed=WEAK)
    add(world, HOLD.replace("AAA", "CCC"), title="short", dear=0.03, failed={"evidence": WEAK["evidence"]})
    add(world, HOLD + "# breaks a rule\n", title="broken", failed={"account_fit": {"account_rules": {"breach": "no_margin"}}})
    found = strategy_list(world.inst, cards_only=True)
    rows = {r.strategy.spec["title"]: r for r in found.jobs[RETURN]}
    # unseen years too short to show an edge take nothing off; dearer costs that eat it do, through the weakest result
    assert list(rows) == ["spotless", "short", "weak"] and rows["short"].expected == rows["spotless"].expected
    assert found.faults == 1 and found.waiting == 0
    out = "\n".join(report(found))
    assert "3 without a fault, 3 with near-copies counted once" in out and "Not listed: 1 with a fault." in out and "| broken" not in out
    assert out.count("Weaknesses: none.") == 1
    assert "Weaknesses: dearer costs, unseen years too short to show it." in out and "Weaknesses: unseen years too short to show it." in out


def rewritten(world, sid, **changes):
    done = world.ledger.evaluations(sid)[-1]
    done.pop("evaluation_id"), done.pop("recorded")
    world.ledger.write_evaluation({**done, **changes})


def test_an_older_evaluation_that_stopped_at_a_weakness_is_ranked_with_what_it_has(world):
    sid = add(world, failed=WEAK)
    done = world.ledger.evaluations(sid)[-1]
    gates = done["report"]["gates"][:3]                          # it stopped at the stress, and never came to the screen
    failure = {"gate": "stress", "checks": ["costs"]}
    rewritten(world, sid, verdict="rejected", failure_category="stress", failure=failure, report={"gates": gates, "verdict": "rejected", "failure": failure})
    out = text(world, cards_only=True)
    assert "Weaknesses: dearer costs." in out and "Development: -1.0 a year at the dearer costs, the weakest result; +4.0 as built." in out
    assert ("An older evaluation stopped before how clear its result is and what the unseen years can show, so more may count against it. A new one "
            f"adds that, and ends a paper account that follows it: research evaluate --strategy {sid} --no-holdout") in out
    # one that stopped at the audit holds nothing of the stress runs: the settings of the developer's backtest stand in
    fixed = {"name": "benchmarks", "passed": False, "numbers": {"annual_edge": -0.01}}
    rewritten(world, sid, verdict="rejected", failure_category="audit", report={"gates": [gates[0], {**gates[1], "passed": False, "checks": [fixed]}]})
    out = text(world, cards_only=True)
    assert "Weaknesses: no better than its fixed mix." in out and "stopped before dearer costs, late fills and nearby settings, how clear" in out


def test_a_run_that_the_machine_stopped_gives_no_place_and_no_result(world):
    slow = {"error": "StrategyError: TimeLimit: the strategy took more than 10 seconds to decide on one bar and was stopped"}
    stopped = add(world, title="stopped", failed={"account_fit": {"account_rules": slow}})
    sid = add(world, HOLD.replace("AAA", "BBB"), title="in its final test")
    rewritten(world, stopped, verdict="rejected", failure_category="account_fit")          # as an older engine wrote it
    release(world, sid)
    rewritten(world, sid, verdict="not_finished", holdout_released=True)
    # in a record of today those are words of the strategy's own, and a fault
    words = add(world, HOLD.replace("AAA", "CCC"), title="raises them itself", failed={"account_fit": {"account_rules": slow}})
    said = world.ledger.evaluations(words)[-1]["report"]
    rewritten(world, words, verdict="rejected", failure_category="account_fit", report={**said, "verdict": "rejected", "stopped": None})
    found = strategy_list(world.inst, cards_only=True)
    assert found.faults == 1 and list(found.unranked) == [stopped]
    out = text(world, cards_only=True)
    assert (f"Without a fault, but not ranked:\n  {stopped}: the machine stopped its evaluation, so evaluate it again: research evaluate "
            f"--strategy {stopped} --no-holdout") in out
    assert "   1.  +" in out and "final test opened, but the machine stopped it, paper none" in out


def test_a_family_without_a_test_left_is_a_weakness_that_the_list_names(world):
    last = {"gate": 6, "name": "holdout", "passed": False, "checks": [{"name": "tests_left", "passed": False, "numbers": {"used": 3}}], "numbers": {}}
    for old, code in ((True, HOLD), (False, HOLD.replace("AAA", "BBB"))):
        sid = add(world, code)
        report_ = world.ledger.evaluations(sid)[-1]["report"]
        kept = {"verdict": "insufficient_evidence", "failure_category": "no_tests_left"} if old else {"weaknesses": [{"check": "tests_left"}]}
        rewritten(world, sid, **kept, report={**report_, "gates": [*report_["gates"][:-1], last]})
    assert text(world, cards_only=True).count("Weaknesses: no final tests left in its family.") == 2


def test_strong_signals_raise_the_start_and_near_copies_among_them_count_once(world):
    for number, (t, more) in enumerate(((4.0, {}), (4.0, {"duplicate_of": "sig-0001"}), (4.0, {"symbol": "BBB"}), (0.5, {"symbol": "CCC"})), 1):
        world.ledger.write_signal({k: v for k, v in card(number, t, t / 2, run=f"run-{number}", **more).items() if k != "signal_id"},
                                  f"def signal(data): return {number}")
    names = {}
    for name, signals in (("none", []), ("weak", ["sig-0004"]), ("strong", ["sig-0001"]), ("copies", ["sig-0001", "sig-0002"]),
                          ("two", ["sig-0001", "sig-0003"])):
        names[name] = add(world, HOLD + f"# {name}\n", signals=signals)
    found = {row.strategy.strategy_id: row for row in strategy_list(world.inst, cards_only=True).jobs[RETURN]}
    part = {name: found[sid].expected.parts["support"] for name, sid in names.items()}
    assert part["none"] == 0 < part["weak"] < part["strong"] < part["two"]
    assert len(found[names["copies"]].strategy.signals) == 1 and part["copies"] == pytest.approx(part["strong"])


@pytest.mark.parametrize("claim", CLAIMS)
def test_every_job_is_read_from_a_real_evaluation(claim):
    """The figures come from the evaluator itself, a released test among them, so that the fields are the ones it writes."""
    inputs, good = known_good(seed=0)
    cap = len(inputs.market) - 756
    settings = {"stress": {"missed_order_seeds": 1, "resampling_samples": 20}, "evidence": {"samples": 20, "threshold": 0.0, "min_position_changes": 0},
                "screen": {"min_t": 0.0}, "steady_growth": {"plain_mix": {inputs.tradeable[0]: 0.6, inputs.tradeable[1]: 0.4}, "samples": 100}}
    done = evaluate(dataclasses.replace(good, claim=claim), cut_inputs(inputs, cap), release_holdout=release_once(lambda: inputs),
                    settings=settings, constraints=CONSTRAINTS, starting_cash=100_000, holdout_bars=756)
    side = development_side({"report": done.as_dict(), "figures": done.figures, "thresholds": done.settings})
    spec = {"strategy_id": "str-0001", "claim": claim, "checksum": "x", "development": {"full_period": {"annualised_volatility": 0.12}}}
    s = read(spec, side, 2.0)
    assert set(s.sides) == ({"return", "risk"} if claim in (RETURN, LOWER_RISK) else {"return"})
    assert s.settings > 3 and 0 < s.fall < 1
    built, dear, late, near = (s.versions[k] for k in ("as built", "at the dearer costs", "filled one bar late", "median of its nearby settings"))
    assert dear < built and len({built, dear, late, near}) == 4
    assert sum(side.development[1] for side in s.sides.values()) == pytest.approx(
        min(s.versions.values()) + (s.sides["risk"].development[1] if claim == RETURN else 0))
    assert s.sides["return"].development[0] == pytest.approx(cap / 252) and s.sides["return"].noise > 0
    assert "holdout" not in side["gates"] and "holdout" not in json.dumps(side["figures"])
    if "holdout" in done.figures:
        gate = next(g for g in done.as_dict()["gates"] if g["name"] == "holdout")
        strategy_evidence.add_test(s, side, {"figures": done.figures["holdout"], "bars": gate["numbers"]["bars"]}, 2.0)
        assert s.sides["return"].test[0] > 0 and s.test == "opened"
    else:
        assert claim != RETURN


# ---------- the paper account ----------

def test_every_recorded_day_on_paper_counts(world):
    # a strategy that its final test approved, followed for some days, and one that was never followed
    sid, other = add(world, sealed=0.01), add(world, HOLD.replace("AAA", "BBB"))
    release(world, sid)
    done = world.ledger.evaluations(sid)[-1]
    done.pop("evaluation_id"), done.pop("recorded")
    done["report"]["gates"][-1]["checks"][0]["numbers"]["fair_benchmark_weights"] = {"AAA": 0.2, "BBB": 0.2}
    world.ledger.write_evaluation(dict(done, verdict="passed", failure=None))
    without = {r.strategy.strategy_id: r for r in strategy_list(world.inst, cards_only=True).jobs[RETURN]}
    day = START
    for _ in range(6):
        world.evening(day)
        day = next_session(day)
    days = world.record(sid).days
    assert days
    rows = {r.strategy.strategy_id: r for r in strategy_list(world.inst, cards_only=True).jobs[RETURN]}
    own = np.array([d["equity"] for d in days]) / np.array([100_000, *(d["equity"] for d in days[:-1])]) - 1
    mix = [d["comparisons"]["fair_mix"]["equity"] for d in days]
    mix = np.array(mix) / np.array([100_000, *mix[:-1]]) - 1
    years, result = rows[sid].strategy.sides["return"].paper
    assert (years, result) == pytest.approx((len(days) / 252, (own - mix).sum() / (len(days) / 252)))
    assert rows[sid].expected.parts["paper"] != 0 and rows[other].expected == without[other].expected


def followed(own, mix, market=None, cash=0.0):
    """A paper account with these daily returns, its fixed mix's and the benchmark fund's."""
    def equity(returns):
        return 1000 * np.cumprod(1 + np.asarray(returns, dtype=float))

    sides = zip(equity(own), equity(mix), equity(mix if market is None else market))
    days = [{"equity": a, "adjustment": 0.0, "cash_return": cash, "comparisons": {
        "fair_mix": {"equity": b, "adjustment": 0.0}, "buy_and_hold": {"equity": c, "adjustment": 0.0}}} for a, b, c in sides]
    return SimpleNamespace(record=SimpleNamespace(days=days, account={"simulator": {"starting_cash": 1000}}),
                           evaluation={"thresholds": {"falling_markets": {"min_fall": 0.1, "rise_to_end": 0.2}}})


def on_paper(claim, *accounts):
    s = made(claim=claim, years=10)
    if claim in (RETURN, LOWER_RISK):
        s.sides["risk"] = Side(0.01, (10, 0.01))
    for account in accounts:
        strategy_evidence.add_paper(s, account, {"bars_per_year": 252, "figures": figures()}, 2.0)
    return s


def test_each_job_is_measured_on_paper_by_its_own_comparison():
    rng = np.random.default_rng(1)
    mix = rng.normal(0.0003, 0.01, 126)
    # half the swings of the mix and the same return on average
    calm = on_paper(LOWER_RISK, followed(mix.mean() + (mix - mix.mean()) / 2, mix))
    assert calm.sides["risk"].paper == pytest.approx((0.5, 0.08 * (1 - math.sqrt(0.5))), abs=2e-3)
    assert calm.sides["return"].paper == pytest.approx((0.5, 0.0), abs=0.02)
    # steadier: the mix is brought to the strategy's own swings, so half of the mix gains nothing and a steady lead does
    assert on_paper(STEADY, followed(mix / 2, mix)).sides["return"].paper == pytest.approx((0.5, 0.0), abs=1e-9)
    assert on_paper(STEADY, followed(mix / 2 + 0.0004, mix)).sides["return"].paper == pytest.approx((0.5, 0.0004 * 252))
    # a fall of a fifth in 20 of 120 days: only they count, as so many years as development had for them (a fifth of its days)
    market = np.r_[np.full(50, 0.001), np.full(20, -0.011), np.full(50, 0.02)]
    fell = on_paper(FALLING, followed(np.where(market < 0, 0.001, 0.005), np.zeros(120), market))
    assert fell.sides["return"].paper == pytest.approx((20 / 252 / 0.2, 20 * math.log(1.001) / (20 / 252 / 0.2)))
    assert on_paper(FALLING, followed(np.full(60, 0.001), np.zeros(60), np.full(60, 0.001))).unseen_years == 0
    # two accounts, one after the other, are one running total
    twice = on_paper(RETURN, followed(np.full(63, 0.001), np.zeros(63)), followed(np.full(63, 0.0), np.zeros(63)))
    assert twice.sides["return"].paper == pytest.approx((0.5, 0.0005 * 252))


def test_lower_risk_gives_the_same_days_the_same_figure_on_every_path():
    rng = np.random.default_rng(2)
    mix = rng.normal(0.0, 0.012, 504)
    mix += 0.0004 - mix.mean()                                   # a mix that lost has no return to price the swings at
    own = 0.7 * mix + rng.normal(0.0005, 0.002, 504)
    found = claim_figures(Comparison(own, mix, np.zeros(504), 21, 252), 21)
    side = {"gates": {"audit": {"numbers": {"bars": 504}}}, "figures": found, "bars_per_year": 252}
    s = read({"strategy_id": "str-0001", "claim": LOWER_RISK}, side, 2.0)
    strategy_evidence.add_test(s, side, {"figures": found, "bars": 504}, 2.0)
    strategy_evidence.add_paper(s, followed(own, mix), side, 2.0)
    for part in s.sides.values():
        assert part.test == pytest.approx(part.development) and part.paper == pytest.approx(part.development) and part.development[1] != 0
    # the error is that of the growth too: the one the evaluator worked its range out from
    assert s.sides["return"].noise == pytest.approx(standard_errors((np.log1p(own) - np.log1p(mix))[None], 21)[0] * 252 * math.sqrt(2), rel=1e-4)
    # what a stretch adds is the growth in it, also in the first days on paper, which a compounded year would blow up
    first = made(claim=LOWER_RISK)
    strategy_evidence.add_paper(first, followed([0.03], [0.01]), side, 2.0)
    years, result = first.sides["return"].paper
    assert years * result == pytest.approx(math.log(1.03 / 1.01))


@pytest.mark.parametrize("where", ("development", "test"))
@pytest.mark.parametrize("change, why", (({"strategy": {}}, "lacks the yearly return"), ({"fixed_mix": {"yearly_return": None}}, "lacks the yearly return"),
                                         ({"strategy": {"yearly_return": -1.0, "worst_fall": 1.0}}, "-100%")))
def test_lower_risk_without_a_growth_to_work_out_is_named_with_the_reason(world, where, change, why):
    """An older evaluation without one of the two yearly returns, or an account that lost everything: no figure is guessed."""
    sid = add(world, claim=LOWER_RISK, sealed=0.01)
    release(world, sid)
    assert "   1.  +" in text(world, cards_only=True)
    done = world.ledger.evaluations(sid)[-1]
    done.pop("evaluation_id"), done.pop("recorded")
    done["figures"]["development" if where == "development" else "holdout"].update(change)
    world.ledger.write_evaluation(done)
    out = text(world, cards_only=True)
    assert "Without a fault, but not ranked:\n  str-0001: " in out and why in out and "   1.  " not in out
    assert ("in its final test" in out) == (where == "test")


def test_lower_risk_on_paper_that_lost_everything_has_no_growth():
    with pytest.raises(ValueError, match="-100%"):
        on_paper(LOWER_RISK, followed([0.01, -1.0], [0.01, 0.01]))


# ---------- near-copies, limits, shares ----------

def test_near_copies_stand_together_and_count_once(world):
    add(world, title="first", edge=0.06)
    add(world, HOLD + "\n# a copy\n", title="copy", edge=0.02, tries=300)
    add(world, HOLD.replace("AAA", "BBB"), title="other", edge=0.05)
    found = strategy_list(world.inst)
    rows = found.jobs[RETURN]
    together_ = next(r for r in rows if r.strategy.copies)
    assert len(rows) == 2 and [c.strategy_id for c in together_.strategy.copies] == ["str-0002"]
    assert together_.strategy.sides["return"].development == pytest.approx((YEARS, 0.04)) and together_.strategy.tries == 300
    assert sum(r.share for r in rows) == pytest.approx(1)
    out = "\n".join(report(found))
    assert "3 without a fault, 2 with near-copies counted once" in out
    assert "Counted once with its near-copies, by their average: str-0002." in out
    assert re.search(r"Share of the money, were it split by expected result: \d+%", out) and "They are not advice" in out


@pytest.mark.parametrize("claim", [RETURN, LOWER_RISK])
def test_near_copies_show_the_result_they_are_ranked_by(world, claim):
    """Each copy is weakest in another version, so no average of one version is what the place comes from."""
    add(world, title="first", claim=claim, edge=0.06, dear=0.02)
    add(world, HOLD + "\n# a copy\n", title="copy", claim=claim, edge=0.03, dear=0.05)
    found = strategy_list(world.inst)
    row, = found.jobs[claim]
    s, line = row.strategy, next(x for x in report(found) if "Development: " in x)
    if claim == RETURN:
        assert s.sides["return"].development[1] == pytest.approx(0.025)
        assert s.versions == pytest.approx({strategy_evidence.BUILT: 0.045, strategy_evidence.DEAR: 0.035})
        assert "Development: +2.5 a year, the average of each copy's weakest result; averages of the copies: +4.5 as built, +3.5 at" in line
    else:
        used = sum(side.development[1] for side in s.sides.values())
        assert f"Development: {_points(used)} a year, the average of each copy's weakest result" in line and s.sides["risk"].development[1]


def test_near_copies_do_not_add_up_their_unseen_days():
    one, two = made("str-0001", unseen=(1.0, 0.06)), made("str-0002", unseen=(1.0, 0.02))
    assert as_one([one, two]).sides["return"].paper == pytest.approx((1.0, 0.04))
    assert as_one([one, made("str-0003")]).sides["return"].paper == (1.0, 0.06)
    assert as_one([one, two]).test == "not opened" and as_one([one, dataclasses.replace(two, test="opened")]).test == "opened for str-0002 only"


def test_a_strategy_beyond_a_limit_of_the_owner_is_listed_apart(world):
    add(world, title="wild", fall=0.4)
    add(world, HOLD.replace("AAA", "BBB"), title="tame", fall=0.1)
    assert "Beyond a limit" not in text(world, cards_only=True)                # the defaults hold no limit
    set_config(world.inst, "data", strategy_ranking={"worst_fall": 0.25})
    found = strategy_list(world.inst, cards_only=True)
    assert [s.strategy_id for s, _ in found.apart] == ["str-0001"] and [r.strategy.strategy_id for r in found.jobs[RETURN]] == ["str-0002"]
    assert "str-0001  worst fall -40.0%, limit -25.0%  | wild" in "\n".join(report(found))
    # what is not known does not keep to a limit
    set_config(world.inst, "data", strategy_ranking={"worst_day": 0.5})
    assert len(strategy_list(world.inst, cards_only=True).apart) == 2 and strategy_list(world.inst).apart == []
    set_config(world.inst, "data", strategy_ranking={"orders_a_year": 39})
    assert "40 orders a year, limit 39" in text(world, cards_only=True)


def test_settings_that_make_no_sense_are_refused(world):
    assert settings_of(world.inst) == Settings()                 # the template and the code hold the same defaults
    for wrong in ({"cautoin": 3}, {"caution": -1}, {"picked": "much"}, {"caution": None}, {"return_weight": 0}, [1]):
        set_config(world.inst, "data", strategy_ranking=wrong)
        with pytest.raises(ConfigError):
            settings_of(world.inst)


# ---------- how much may be believed ----------

def test_only_the_order_is_to_be_trusted_until_unseen_years_bear_the_figures_out():
    many = [made(f"str-{i:04d}", unseen=(4.0, 0.03), edge=0.06, signals=[i]) for i in range(40)]
    right = [dataclasses.replace(s, sides={"return": dataclasses.replace(s.sides["return"], paper=(
        4.0, expect(s, Settings(), unseen=False).expected))}) for s in many]
    size, slope, low, high = trusted(right, Settings())
    assert size > ENOUGH and slope == pytest.approx(1) and figures_count((size, slope, low, high))
    assert not figures_count(trusted(right[:3], Settings())) and trusted([made()], Settings()) is None and not figures_count(None)
    # all on one signal: one strategy's worth of evidence
    same = [dataclasses.replace(s, signals=frozenset([7])) for s in right]
    assert trusted(same, Settings())[0] == pytest.approx(size / 40) and not figures_count(trusted(same, Settings()))
    # enough of them, and they came to nothing
    empty = [dataclasses.replace(s, sides={"return": dataclasses.replace(s.sides["return"], paper=(4.0, 0.0))}) for s in many]
    assert trusted(empty, Settings())[0] > ENOUGH and not figures_count(trusted(empty, Settings()))

    def head(strategies):
        more = dict(unranked={}, faults=0, waiting=0, failed={}, replayed=True, paper_out={}, new_days=True)
        return "\n".join(report(listed("curated", strategies, Settings(), {}, **more)))
    assert "ONLY THE ORDER IS TO BE TRUSTED" in head([made()]) and "Nothing unseen has been counted yet" in head([made()])
    assert "hold" in head(right[:3]) and "ONLY THE ORDER" in head(right[:3])
    assert "ONLY THE ORDER" not in head(right) and "did 1.0 times what this list forecast" in head(right)
    assert "does not bear the figures out" in head(empty)


def test_what_is_not_listed_is_named(world):
    add(world, failed={"audit": {"repeatable": {}}})
    assert text(world) == "No strategy of the curated store can be ranked: 1 with a fault."
    add(world, HOLD.replace("AAA", "BBB"), t=None)
    world.strategy(HOLD.replace("AAA", "CCC"), verdict=None)     # never evaluated
    out = text(world, cards_only=True)
    assert "str-0002: its record lacks the figures its job is measured by" in out or "str-0002: a figure of the evaluation is missing" in out
    assert "Not listed: 1 with a fault, 1 without an evaluation." in out


def test_the_command_writes_nothing(world, capsys):
    add(world)
    before = world.ledger.commit_count()
    assert cli.main(["strategies", "rank", "--instance", str(world.inst.path)]) == 0
    out = capsys.readouterr().out
    assert "ONLY THE ORDER IS TO BE TRUSTED" in out and "nothing unseen yet" in out and "Return: more than the fixed mix" in out
    assert world.ledger.commit_count() == before and not list(world.inst.cache_dir.glob("workingcopy-*"))


def test_nothing_an_agent_can_reach_names_the_list():
    """No tool, role, assignment or session code knows of it, so no agent sees it or a strategy's place in it. The figure alone may be shown,
    through engine/ranking/for_developers.py, which leaves out whatever a session may not know (tests/test_how_strong.py)."""
    root = Path(listing.__file__).resolve().parents[2]
    words = re.compile(r"strategy_ranking|strategies rank|ranking\.strateg|strategy_(?:list|model|evidence|check)\b")
    seen = [f for folder in ("engine/tools", "engine/agents", "engine/sandbox", "templates") for f in (root / folder).rglob("*")
            if f.is_file() and f.suffix in (".py", ".md", ".yaml") and words.search(f.read_text())]
    assert [f.relative_to(root).as_posix() for f in seen] == ["templates/config/data.yaml"]


# ---------- the check on a benchmark ----------

def benchmark(folder, markets=6, sessions=3, **bench):
    """A finished developer benchmark as its files look: what came later follows the weaker of the two settings."""
    cells = {}
    for m in range(markets):
        rows = []
        for i in range(1, sessions + 1):
            place = folder / "trials" / "base" / f"m{m}" / "runs" / f"{i:02d}" / "ledger-copy"
            place.mkdir(parents=True)
            ledger, edge, near = Ledger(place), 0.02 + 0.01 * ((m + 2 * i) % 5), 0.004 * ((3 * m + i) % 7)
            ledger.write_signal({k: v for k, v in card(1).items() if k != "signal_id"}, "def signal(data): return 1")
            full = {"annualised_return": 0.1 + edge, "annualised_volatility": 0.1, "sharpe": 1.0, "max_drawdown": 0.2, "orders": 90, "turnover": 9.0}
            sid = ledger.write_strategy({
                "title": "made up", "status": "submitted", "store": "disguised", "seen_through": 2520, "params": {}, "signals": ["sig-0001"], "claim": "return",
                "checksum": f"{m:032d}{i:032d}", "trials": {"run": {"trials": 5}, "signals": {"sig-0001": {"trials": 2}}},
                "development": {"bars": 2520, "full_period": full, "outlook": {"figures": figures(edge), "evidence": {"share": 0.1 * i}},
                                "nearby_parameters": [{"parameter": "a", "value": 1, "stats": {**full, "annualised_return": 0.1 + near}},
                                                      {"parameter": "a", "value": 2, "breach": {}, "stats": {**full, "annualised_return": 9.0}}]}},
                "PARAMS = {}")[0]["strategy_id"]
            shutil.rmtree(place / ".git")
            rows.append({"label": f"{i:02d}", "instance": "/gone/run-1", "scored": True, "strategies": [
                {"strategy_id": sid, "gates_passed": i < 3, "unseen_measure": min(edge, near)}]})
        cells[f"m{m}"] = {"runs": rows}
    cells["m0"]["runs"] += [{"label": "07", "scored": True, "strategies": []}, {"label": "08", "scored": False},
                            {"label": "09", "scored": True, "strategies": [{"strategy_id": "str-0001", "unseen_measure": 1.0}]}]
    (folder / "scorecard.json").write_text(json.dumps({"bench": {"suite": "developer", "reserved": False, "finished": "now", **bench}, "cells": {"base": cells}}))
    return folder


def test_the_check_ranks_what_the_sessions_knew_and_leaves_the_folder_alone(tmp_path):
    folder = benchmark(tmp_path / "bench")
    before = {f: f.read_bytes() for f in folder.rglob("*") if f.is_file()}
    found = check(folder)
    assert len(found.cases) == 18 and found.left_out == {"the records of the session are gone": 1}
    one = next(c for c in found.cases if c.market == "m1" and c.passed and c.scores["the evidence check alone"] == 0.1)
    s = Strategy({"strategy_id": "x"}, RETURN, {"return": Side(0.05 / 3 * math.sqrt(10), (10, 0.016)), "risk": Side(
        0.08 * math.sqrt(0.8) / 2 * -math.log(0.8) / 4 * math.sqrt(10), (10, worth(-0.2, 0.08, 2)))}, 0.05, {}, 1, 7)
    s.strength = {"return": strategy_check.signal_strengths([card(1)])["sig-0001"][2]}
    # the setting that broke a rule is no setting, and the signals of the market give the start
    assert one.scores["this list"] == pytest.approx(expect(s, Settings()).expected) and one.scores["the development result alone"] == 0.05
    out = "\n".join(check_text(found))
    assert "18 strategies of 6 markets" in out and "All without a fault, as in the list: 18 strategies, 6 markets" in out
    assert "Those that held every check on development data: 12 strategies, 6 markets" in out
    assert "This list is better than the evidence check alone" in out and "Lower risk" not in out
    assert before == {f: f.read_bytes() for f in folder.rglob("*") if f.is_file()}


def test_the_check_leaves_out_a_strategy_with_a_fault_and_keeps_one_with_a_weakness(tmp_path):
    folder = benchmark(tmp_path / "bench")
    told = json.loads((folder / "scorecard.json").read_text())
    for market, name in (("m1", "account_rules"), ("m2", "costs")):
        told["cells"]["base"][market]["runs"][0]["strategies"][0].update(gates_passed=False, gates_failure={"gate": "any", "checks": [name]})
    (folder / "scorecard.json").write_text(json.dumps(told))
    found = check(folder)
    assert len(found.cases) == 17 and found.left_out["the checks found a fault, so the list would not hold them"] == 1
    assert sum(c.passed for c in found.cases) == 10
    # a scorecard of today names the faults of every gate, where the first gate that found something found a weakness
    told["cells"]["base"]["m2"]["runs"][0]["strategies"][0]["gates_faults"] = ["maximum_risk"]
    (folder / "scorecard.json").write_text(json.dumps(told))
    assert check(folder).left_out["the checks found a fault, so the list would not hold them"] == 2


def test_the_study_of_the_two_lists_says_when_there_is_nothing_to_compare():
    said = "\n".join(study.comparison([], RETURN))
    assert "no strategy without a fault on any market" in said and "order now" not in said
    # where no strategy held every check, the older list is empty in every draw of the markets
    rows = [[{"later": 0.01 * i, "now": 0.02 * i, "before": 0.02, "passed": False, "weaknesses": ["costs"]} for i in (1, 2, 3)]]
    lines = list(study.comparison(rows, RETURN))
    assert "3 strategies without a fault on 1 markets" in lines[0]
    said = {x[:38].strip(): x for x in lines}
    assert "(no range: not defined in any draw)" in said["first 10 before, later"] and "(+0.020 to +0.020)" in said["first 10 now, later"]


def test_a_folder_that_cannot_tell_the_truth_is_refused(tmp_path, world, capsys):
    for name, more, why in (("a", {"suite": "earlier-work"}, "suite earlier-work"), ("b", {"reserved": True}, "reserved"), ("c", {"finished": None}, "not finished")):
        with pytest.raises(NotReadable, match=why):
            check(benchmark(tmp_path / name, markets=1, sessions=1, **more))
        assert cli.main(["strategies", "rank", "--instance", str(world.inst.path), "--check", str(tmp_path / name)]) == 1
        assert why in capsys.readouterr().out
    with pytest.raises(NotReadable, match="no scorecard"):
        check(tmp_path)
    good = {"suite": "developer", "finished": "now"}
    for i, card_ in enumerate(({"bench": None}, [], {"bench": []}, {"bench": good, "cells": [1]}, {"bench": good, "cells": {"base": [1]}},
                               {"bench": good, "cells": {"base": {"m0": None}}}, {"bench": good, "cells": {"base": {"m0": {"runs": [1]}}}},
                               {"bench": good, "cells": {"base": {"m0": {"runs": [{"scored": True, "strategies": ["str-0001"]}]}}}},
                               {"bench": good, "cells": {"base": {"m0": {"runs": [{"scored": True, "strategies": [{"strategy_id": "str-0001", "unseen_measure": "much"}]}]}}}})):
        (tmp_path / f"torn{i}").mkdir()
        (tmp_path / f"torn{i}" / "scorecard.json").write_text(json.dumps(card_))
        assert cli.main(["strategies", "rank", "--instance", str(world.inst.path), "--check", str(tmp_path / f"torn{i}")]) == 1
        assert "no scorecard.json of a finished benchmark" in capsys.readouterr().out
    few = "\n".join(check_text(check(benchmark(tmp_path / "d", markets=2, sessions=1))))
    assert "Too few to say anything" in few and "This list" not in few


def test_an_order_is_called_better_only_when_its_range_says_so():
    rng = np.random.default_rng(0)

    def cases(noise, count=60):
        truth = rng.normal(size=count)
        return [Case(f"m{i // 3}", RETURN, True, {"this list": t + rng.normal() * noise, "the development result alone": t + rng.normal() * 3,
                                                  "the evidence check alone": t + rng.normal() * noise}, t) for i, t in enumerate(truth)]
    found = strategy_check.judged(cases(0.5))
    value, low, high = found["this list"]["order"]
    assert low < value < high and value > 0.7 and found["this list"]["thirds"][1] > 0
    assert found["the development result alone"]["over"][1] > 0                # clearly better than this one
    assert found["the evidence check alone"]["over"][1] < 0 < found["the evidence check alone"]["over"][2]
    assert strategy_check.order_agrees(np.ones(5), np.arange(5.0)) == 0 and strategy_check.order_agrees(np.arange(5.0), np.arange(5.0)) == pytest.approx(1)


# ---------- the study behind the defaults ----------

def test_the_study_gives_equal_truths_equal_ranks():
    truth = np.array([0.0, 0.0, 1.0])
    r = {"years": np.ones(3), "unseen": np.zeros(3), "came": np.zeros(3), "tries": np.ones(3), "strength": np.zeros(3), "true": truth}
    one, other = (study.judged([{**r, "weakest": np.array(x)}], Settings())["order"] for x in ([10, 20, 30], [20, 10, 30]))
    assert one == pytest.approx(other) and 0 < one < 1           # which of two worthless ones stands first is no matter
    # a record in which all came out the same has no order to find, and still says how far off the figures are
    some = {**r, "weakest": np.array([10, 20, 30])}
    both = study.judged([some, {**some, "true": np.zeros(3)}], Settings())
    assert both["order"] == pytest.approx(one) and both["too_high"] > study.judged([some], Settings())["too_high"] > 0


def test_a_market_of_the_study_is_taken_up_only_with_its_own_settings(tmp_path, monkeypatch):
    built = []

    def build(seed, situation):
        built.append(seed)
        return SimpleNamespace(signal_map={})

    monkeypatch.setattr(study, "build_env", build)
    monkeypatch.setattr(study, "_developer", lambda env, rng: None)
    job = (tmp_path, "m01", "nothing", 7, 2)
    rows = tmp_path / "trials" / "made-up" / "m01" / "rows.json"
    study._market(job)
    study._market(job)
    assert built == [7] and len(json.loads(rows.read_text())["runs"]) == 2 and not list(rows.parent.glob("*.part"))
    for other in ((tmp_path, "m01", "nothing", 7, 3), (tmp_path, "m01", "nothing", 8, 2), (tmp_path, "m01", "else", 7, 2)):
        with pytest.raises(SystemExit, match="another folder"):
            study._market(other)
    rows.write_text(rows.read_text()[:20])                       # a write that was cut short
    study._market(job)
    assert built == [7, 7] and len(json.loads(rows.read_text())["runs"]) == 2


def test_the_study_asks_the_evidence_check_as_it_is_now():
    """Of a real made-up market, for a job whose evidence check is asked through Judge."""
    env = study.build_env(*[(key, situation) for _, situation, key in study.market_plan(0, 1)][0])
    signal = next(k for k, v in env.signal_map.items() if v.kind == "forward_return")
    z = study._norm_dev(env.sig_arrays[signal])
    found = study._backtest(env, lambda: study._BandSource(z, env.target, 1.0, enter=0.1, exit_=-0.1, weight=0.8), STEADY, shows=True)
    assert 0 <= found["development"]["outlook"]["evidence"]["share"] <= 1


def test_the_study_puts_a_strategy_that_is_too_dear_lower_by_its_weakest_result(tmp_path):
    study._weakest_market((tmp_path, "m01", "too_costly", 6, 1, RETURN))
    row, = study.both_lists(tmp_path / f"m01-{RETURN}.json")
    assert "costs" in row["weaknesses"] and not row["passed"] and row["now"] < 0 < row["before"] and row["later"] < 0
