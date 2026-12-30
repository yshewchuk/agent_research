from functools import lru_cache, partial

import numpy as np
import pytest

from engine.gates import GATES, NOT_RELEASED, REJECTED, TESTED, cut_inputs, evaluate, read, render, stopping_at_the_first
from engine.gates.calibration import (FAMILIES, TargetSource, default_known_good, false_pass_report, planted_flaws,
                                      random_strategy, run_calibration, where_they_rank)
from engine.gates.market import FUNDS, REFERENCE, Planted, synthetic_market
from engine.ranking.strategies import figure_of
from engine.ranking.strategy_model import Settings
from engine.sim.decisions import Holdings

CONSTRAINTS = {"long_only": True, "allow_shorting": False, "allow_margin": False, "max_orders_per_week": 20}
FAST = {"stress": {"missed_order_seeds": 5, "resampling_samples": 200}, "evidence": {"samples": 500}}


@lru_cache(maxsize=None)
def market(seed=11, planted=None, bars=2520):
    return synthetic_market(bars, seed=seed, planted=planted)


def test_made_up_market_has_clustered_volatility_comovement_dividends_and_a_split():
    m = market()
    inputs = m.inputs()
    closes = np.column_stack([inputs.market.column(f, "close") for f in m.tradeable])
    returns = np.diff(np.log(closes), axis=0)
    size = np.abs(returns[:, 0])
    assert np.corrcoef(size[1:], size[:-1])[0, 1] > 0.03                  # volatility clusters
    correlation = np.corrcoef(returns.T)
    assert correlation[0, 1] > 0.5 and correlation[0, 3] < 0.2            # equity funds move together
    assert set(m.dividends.ticker) == set(FUNDS)
    assert m.splits.ticker.tolist() == ["EQ"]
    raw = inputs.market.column("EQ", "raw_close")
    split = int(np.flatnonzero(inputs.market.days.date == m.splits.known_date[0])[0])
    assert raw[split] / raw[split - 1] < 0.7                              # traded price halves
    assert REFERENCE not in inputs.tradeable and REFERENCE in inputs.market.symbols


@pytest.mark.parametrize("strength", [0.0, 0.3])
def test_planted_relationship_has_the_chosen_strength(strength):
    found = []
    for seed in (12, 13, 14):
        m = market(seed=seed, planted=Planted("SC", strength, 0.8))
        data = m.inputs().market
        intraday = np.log(data.column("SC", "close")[1:] / data.column("SC", "open")[1:])
        found.append(np.corrcoef(m.predictor[:-1], intraday)[0, 1])
    # Realised volatility differs from its target from one made-up market to the next.
    assert np.mean(found) == pytest.approx(strength, abs=0.04)


def test_target_source_sends_changes_and_repeats_a_target_the_holdings_do_not_match():
    targets = np.array([[np.nan], [0.5], [0.5], [0.5], [0.0]])
    source = TargetSource(targets, ["A"])
    empty, held = Holdings({"A": 0}, 1.0, 1.0, {"A": 0.0}), Holdings({"A": 3}, 1.0, 1.0, {"A": 0.5})
    assert source.decide(0, empty) is None
    assert source.decide(1, empty) == {"A": 0.5}
    assert source.decide(2, empty) == {"A": 0.5}           # the order was missed
    assert source.decide(3, held) is None
    assert source.decide(4, held) == {}


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_random_strategy_targets_use_nothing_after_their_bar(family):
    from engine.gates.calibration import Context, _draw_variant
    inputs = market().inputs()
    ctx = Context.of(inputs, REFERENCE)
    later = Context(ctx.funds, ctx.closes.copy(), ctx.opens.copy(), ctx.reference.copy())
    later.closes[1500:] *= np.linspace(1, 3, len(ctx.closes) - 1500)[:, None]
    later.reference[1500:] += np.linspace(0, 40, len(ctx.reference) - 1500)
    rng = np.random.default_rng(4)
    for _ in range(5):
        fixed, params = _draw_variant(rng, family, len(ctx.funds))
        before = FAMILIES[family](ctx, fixed, params)[:1500]
        after = FAMILIES[family](later, fixed, params)[:1500]
        np.testing.assert_array_equal(before, after)


def test_random_strategy_is_the_best_of_its_variants_and_records_the_trials():
    m = market()
    inputs = m.inputs()
    subject, info = random_strategy(inputs, 2016, seed=[3, 1], settings=_settings(),
                                    starting_cash=100_000, max_variants=12, reference=REFERENCE)
    assert info["family"] in FAMILIES
    assert 1 <= subject.trials == info["trials"] == len(info["variant_t"]) <= 12
    assert all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in subject.declared.values())
    assert subject.declared["weight"] <= 0.8
    source = subject.make_source(dict(subject.declared), cut_inputs(inputs, 2016).market)
    assert source.targets.shape == (2016, len(m.tradeable))


def _settings():
    from engine.gates import resolve_settings
    return resolve_settings(FAST)


@pytest.mark.parametrize("name,gate,check", [
    ("lookahead", "holdout", "edge_t"),
    ("exact_parameter", "stress", "nearby_parameters"),
    ("short_lived", "stress", "late_fills"),
])
def test_planted_flaws_are_caught_by_the_gate_meant_to_catch_them(name, gate, check):
    inputs = market().inputs()
    subject, expected = planted_flaws(inputs, 2016, seed=11)[name]
    assert expected == gate
    evaluation = evaluate(subject, cut_inputs(inputs, 2016), release_holdout=lambda: inputs, settings=FAST,
                          constraints=CONSTRAINTS, starting_cash=100_000, holdout_bars=504)
    if gate == "holdout":                 # it is no fault that the final test can name: its result falls short of the bar
        last = evaluation.gates[-1]
        assert evaluation.verdict == TESTED and last["name"] == gate and not last["numbers"]["clears_bar"], render(evaluation)
        assert [c["name"] for c in last["checks"] if c["numbers"].get("clears_bar") is False] == [check]
    else:
        # no fault, but a weakness of the first gate that has any, so its final test stays closed here
        assert evaluation.verdict == NOT_RELEASED and not evaluation.holdout_released, render(evaluation)
        verdict, failure = stopping_at_the_first({"report": evaluation.as_dict()})
        assert verdict == REJECTED and failure["gate"] == gate and check in failure["checks"], render(evaluation)
        assert check in [w["check"] for w in read({"report": evaluation.as_dict()}).weaknesses]
    # Each looks excellent in development.
    audit = next(g for g in evaluation.gates if g["name"] == "audit")
    assert audit["numbers"]["edge"]["t"] > 5


def test_known_good_strategy_passes_every_gate_on_its_planted_market():
    inputs, cap, subject = default_known_good(seed=0)
    evaluation = evaluate(subject, cut_inputs(inputs, cap), release_holdout=lambda: inputs, settings=FAST,
                          constraints=CONSTRAINTS, starting_cash=100_000, holdout_bars=len(inputs.market) - cap)
    assert evaluation.verdict == TESTED and evaluation.gates[-1]["numbers"]["clears_bar"], render(evaluation)


def _small_good(seed):
    from engine.gates.calibration import known_good
    inputs, subject = known_good(1512, seed=3, plant=Planted("SC", 0.5, 0.8))
    return inputs, 1008, subject


def test_run_calibration_reports_shares_by_gate_and_verdict():
    m = market(seed=13, bars=1512)
    result = run_calibration(m.inputs(), 1008, n=4, seed=2, settings=FAST, constraints=CONSTRAINTS,
                             benchmark_fund="EQ", reference=REFERENCE, max_variants=4, workers=2,
                             known_good_market=partial(_small_good, 0), ranked=partial(figure_of, Settings()))
    summary, rows = result["summary"], result["rows"]
    # how often one without an edge has no weakness, and how high such strategies would stand
    spotless = [r for r in rows if r["kind"] == "random" and not r["weaknesses"] and (not r["faults"] or r["holdout_released"])]
    assert summary["false_pass"]["reach_holdout"]["count"] == len(spotless) == summary["ranked"]["spotless"]["n"]
    assert summary["ranked"]["n"] == 4 and summary["ranked"]["known_good"] > summary["ranked"]["highest"]
    assert summary["ranked"]["above_known_good"] == 0 and set(summary["ranked"]["flaws"]) == set(summary["flaws"])
    assert all(r["weaknesses"] for r in rows if r["stopped_at"] in ("stress", "screen", "evidence"))
    assert summary["random"]["n"] == 4
    assert sum(summary["random"]["stopped_at"].values()) == pytest.approx(1)
    assert set(summary["random"]["stopped_at"]) == {*GATES, "none (passed)"}
    assert sum(summary["random"]["verdicts"].values()) == pytest.approx(1)
    assert set(summary["flaws"]) == {"lookahead", "exact_parameter", "short_lived"}
    assert all(f["caught_where_expected"] for f in summary["flaws"].values()), summary["flaws"]
    assert summary["known_good"]["verdict"] == TESTED and summary["known_good"]["stopped_at"] is None
    passed = summary["random"]["passed_gate"]
    assert set(passed) == {*GATES, "whole_chain", "n"} and passed["n"] == 4
    counts = [passed[g] for g in GATES]
    assert counts == sorted(counts, reverse=True) and passed["whole_chain"] == passed["holdout"]
    rates = false_pass_report(result)
    assert rates["reach_holdout"]["target_at_most"] is None
    assert rates["pass_overall"]["target_at_most"] == pytest.approx(0.10)
    assert rates["family_bound"] == {"tests": 3, "alpha_holdout": 0.10,
                                     "at_most": pytest.approx(0.1 + 0.05 + 0.1 / 3)}
    assert rates["diagnostics"]["variant_t"]["n"] == sum(r["trials"] for r in result["rows"] if r["kind"] == "random")
    assert rates["diagnostics"]["screen_on_all"]["n"] == 4 and rates["diagnostics"]["screen_on_all"]["level"] == 2.0
    assert rates["diagnostics"]["screen_given_reached"]["target_at_most"] is None
    assert len([r for r in result["rows"] if r["kind"] == "random"]) == 4


def test_where_strategies_without_an_edge_would_rank():
    def row(kind, ranked, spotless=False, name="x"):
        return {"kind": kind, "name": name, "ranked": ranked, "spotless": spotless}
    rows = [row("known_good", 0.03), row("flaw", 0.05, name="lookahead"), row("random", -0.01), row("random", 0.01, True), row("random", 0.04), row("random", None)]
    found = where_they_rank(rows)
    assert (found["n"], found["median"], found["highest"], found["above_zero"]) == (3, 0.01, 0.04, 2)
    assert found["spotless"] == {"n": 1, "figures": [0.01]} and found["above_known_good"] == 1 and found["flaws"] == {"lookahead": 0.05}
    assert where_they_rank([row("random", None)]) is None


def test_calibration_runs_the_same_in_one_process():
    inputs = market(seed=14, bars=756).inputs()
    one = run_calibration(inputs, 504, n=2, seed=1, settings=FAST, constraints=CONSTRAINTS, max_variants=2,
                          workers=1, known_good_market=partial(_small_good, 0))
    assert [r["kind"] for r in one["rows"]] == ["known_good", "flaw", "flaw", "flaw", "random", "random"]
    for row in one["rows"]:
        assert row["verdict"] in ("rejected", "tested", "holdout_not_released") and "ranked" not in row
    assert one["summary"]["ranked"] is None
