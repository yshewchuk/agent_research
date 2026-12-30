"""The lower-risk claim (engine/gates/claims.py): its figures, its rules, and the gates that judge it.
How often it is passed with and without skill is measured by tests/study_lower_risk.py; a small
part of that study runs here."""
import dataclasses
import json
import math

import numpy as np
import pytest
import yaml

from engine.evaluation import evaluation_config
from engine.gates import LOWER_RISK, RETURN, claim_of, evaluate, render, resolve_settings
from engine.gates.claims import (Comparison, _shrunk, figure_lines, figures, lower_risk_evidence, may_be_given_up, return_slack, rules,
                                 stands)
from engine.gates.edge import resample_rows
from engine.instance import TEMPLATES
from engine.upgrade import apply_upgrade, inspect_instance
from tests.study_lower_risk import (BARS, NO_SKILL, SKILL, TEST, WARM, YEAR, evaluated, judged, measured, periods,
                                    simulated)

SETTINGS = resolve_settings()
EXACT = resolve_settings({"lower_risk": {"return_slack_errors": 0}})          # no slack for the margin of error
FAST = {"stress": {"missed_order_seeds": 5, "resampling_samples": 200}, "evidence": {"samples": 500}}


def side_by_side(strategy, mix, cash=0.0, block=5, year=252, settings=SETTINGS) -> Comparison:
    strategy, mix = np.asarray(strategy, dtype=float), np.asarray(mix, dtype=float)
    risk = settings["lower_risk"]
    return Comparison(strategy, mix, np.full(len(strategy), cash), block, year, risk["return_weight"], risk["return_slack_errors"],
                      risk["max_return_slack"], fullest=0.9, mix_fullest=0.5)


def wild(seed=0, n=3000, calmer=0.8):
    """A strategy and its mix: volatility in spells, and a strategy that holds less in the wild ones."""
    rng = np.random.default_rng(seed)
    storm = (np.cumsum(rng.random(n) < 1 / 60) % 2).astype(bool)
    fund = rng.standard_t(6, size=n) * np.where(storm, 0.012, 0.005) + 0.0003
    return np.where(storm, calmer * 0.5, 0.6) * fund, 0.5 * fund


# ---------- the figures ----------

def test_the_figures_match_a_calculation_by_hand():
    n = side_by_side([0.01, -0.02, 0.03, -0.01], [0.02, -0.03, 0.01, -0.02], cash=0.001, year=4).numbers
    assert n["downside_swings"] == pytest.approx(math.sqrt(0.02 ** 2 + 0.01 ** 2))
    assert n["mix_downside_swings"] == pytest.approx(math.sqrt(0.03 ** 2 + 0.02 ** 2))
    assert n["downside_change"] == pytest.approx(math.sqrt(5 / 13) - 1)
    assert n["yearly_return"] == pytest.approx(1.01 * 0.98 * 1.03 * 0.99 - 1)
    assert n["return_difference"] == pytest.approx(n["yearly_return"] - (1.02 * 0.97 * 1.01 * 0.98 - 1))
    assert n["worst_fall"] == pytest.approx(0.02) and n["mix_worst_fall"] == pytest.approx(1 - 0.97 * 1.01 * 0.98)
    share = np.std([0.01, -0.02, 0.03, -0.01]) / np.std([0.02, -0.03, 0.01, -0.02])
    less = np.prod([1 + share * r + (1 - share) * 0.001 for r in (0.02, -0.03, 0.01, -0.02)]) - 1
    assert n["holding_less_share"] == pytest.approx(share)
    assert n["over_holding_less"] == pytest.approx(n["yearly_return"] - less)
    assert n["downside_t"] is None                       # shorter than two blocks


def test_the_t_statistic_has_the_spread_a_paired_block_bootstrap_finds():
    s, b = wild()
    c = side_by_side(s, b, block=63)
    rows = resample_rows(np.random.default_rng(1), len(s), len(s), 63, 2000)
    squares = [np.sqrt(np.mean(np.minimum(x[rows], 0) ** 2, axis=1)) for x in (s, b)]
    spread = np.std(np.log(squares[0] / squares[1]))
    n = c.numbers
    assert -math.log(1 + n["downside_change"]) / n["downside_t"] == pytest.approx(spread, rel=0.15)
    # losses that are smaller by a fixed share on every falling day add to the effect and leave its spread alone
    more = side_by_side(np.where(s < 0, 0.9 * s, s), b, block=63).numbers
    added = (more["downside_t"] / n["downside_t"] - 1) * -math.log(1 + n["downside_change"])
    assert added == pytest.approx(-math.log(0.9))


def test_a_strategy_equal_to_its_mix_claims_nothing():
    _, b = wild()
    found = rules(side_by_side(b, b, block=63), 2.0, SETTINGS)
    assert {k for k, v in found.items() if not v["passed"]} == {"downside_size", "downside_t"}
    assert not stands(side_by_side(b, b), SETTINGS)
    idle = np.zeros(300)                                  # never invested: no swings to compare
    assert not rules(side_by_side(idle, idle), 2.0, SETTINGS)["downside_size"]["passed"]
    assert figures(side_by_side(idle, idle), 10)["difference"]["downside_swings"] is None
    falling = side_by_side(np.tile([0.01, -0.01], 150), idle)        # against a mix that never falls
    assert not rules(falling, 2.0, SETTINGS)["downside_size"]["passed"] and not stands(falling, SETTINGS)
    json.dumps(figures(falling, 10), allow_nan=False)                # what the ledger asks of a record


@pytest.mark.parametrize("change, failed", [
    (lambda s, b: s - 0.02 / YEAR, "yearly_return"),                               # gives up more than the swings are worth
    (lambda s, b: np.where(np.arange(len(s)) == 1500, -0.6, s), "worst_fall"),     # one deep fall
])
def test_each_rule_can_fail_on_its_own_figures(change, failed):
    s, b = wild()
    s = s + (b.mean() - s.mean())                         # the same mean return as the mix
    assert all(rule["passed"] for rule in rules(side_by_side(s, b, block=63), 2.0, SETTINGS).values())
    assert not rules(side_by_side(change(s, b), b, block=63), 2.0, SETTINGS)[failed]["passed"]


def test_the_return_that_may_be_given_up_follows_the_ratio():
    # with return weighing twice as much, R^2 / S >= 1: at S = 0.8 of a 10% return, 1 - sqrt(0.8) of it
    assert may_be_given_up(0.10, -0.2, 2) == pytest.approx(0.10 * (1 - math.sqrt(0.8)))
    assert may_be_given_up(0.10, -0.3, 2) == pytest.approx(0.0163, abs=1e-4)
    assert may_be_given_up(0.10, -0.2, 1) == pytest.approx(0.02)            # weighing the same
    given = may_be_given_up(0.10, -0.2, 2)
    assert ((0.10 - given) / 0.10) ** 2 / 0.8 == pytest.approx(1)
    # nothing when the swings are no smaller, or the mix earned nothing or lost
    assert may_be_given_up(0.10, 0.1, 2) == may_be_given_up(0.0, -0.5, 2) == may_be_given_up(-0.05, -0.5, 2) == 0

    s, b = wild()
    falling = side_by_side(s - s.mean() - 0.031 / YEAR, b - b.mean() - 0.03 / YEAR, block=63, settings=EXACT)
    found = rules(falling, 2.0, EXACT)["yearly_return"]
    assert found["mix_yearly_return"] < 0 and found["return_may_be_given_up"] == 0 and "at most 0.00% below" in found["rule"]


def test_the_range_of_the_return_difference_is_that_of_a_paired_block_bootstrap():
    s, b = wild()
    n = side_by_side(s, b, block=63).numbers
    rows = resample_rows(np.random.default_rng(2), len(s), len(s), 63, 2000)
    yearly = [np.exp(np.log1p(x[rows]).mean(axis=1) * YEAR) for x in (s, b)]
    low, high = np.percentile(yearly[0] / yearly[1], [5, 95]) * (1 + n["mix_yearly_return"]) - (1 + n["mix_yearly_return"])
    assert n["return_difference_range_90"] == pytest.approx([low, high], abs=0.15 * (high - low))
    assert n["return_difference_range_90"][0] < n["return_difference"] < n["return_difference_range_90"][1]


def test_giving_up_more_than_holding_less_would_is_refused_within_the_allowance():
    # the mix earns 1% a year over cash. 85% of it, the rest in cash, gives up 0.15% a year; a
    # strategy as calm as that which gives up 0.3% is worse than simply holding less, though its
    # smaller swings are worth about 0.4%
    cash = 0.04 / YEAR
    b = np.random.default_rng(3).normal(size=3000) * 0.006
    b += 0.05 / YEAR - b.mean()
    s = 0.85 * (b - b.mean()) + b.mean() - 0.003 / YEAR
    found = rules(side_by_side(s, b, cash=cash, block=63, settings=EXACT), 2.0, EXACT)
    assert found["yearly_return"]["passed"] and not found["holding_less"]["passed"]
    assert found["holding_less"]["holding_less_share"] == pytest.approx(0.85)
    assert -0.003 < found["holding_less"]["over_holding_less"] < -0.0005
    loose = resolve_settings({"lower_risk": {"max_behind_holding_less": 0.01, "return_slack_errors": 0}})
    assert rules(side_by_side(s, b, cash=cash, block=63, settings=loose), 2.0, loose)["holding_less"]["passed"]


def test_the_slack_is_part_of_the_margin_of_error_and_has_a_most():
    assert return_slack(0.012, 0.5, 0.01) == pytest.approx(0.006) and return_slack(0.047, 0.5, 0.01) == 0.01
    assert return_slack(math.nan, 0.5, 0.01) == return_slack(0.012, 0, 0.01) == 0
    s, b = wild()
    n = side_by_side(s, b, block=63).numbers
    low, high = n["return_difference_range_90"]
    assert n["return_error"] == pytest.approx((high - low) / 2 / 1.6449, rel=0.01)           # the error the range is made of
    assert n["return_slack"] == pytest.approx(n["return_error"] / 2) and 0 < n["return_slack"] < 0.01
    assert side_by_side([0.01, -0.02, 0.03, -0.01], [0.02, -0.03, 0.01, -0.02]).numbers["return_slack"] == 0      # no error to measure


@pytest.mark.parametrize("noise, most", [(0.0, False), (0.006, True)])
def test_a_return_may_be_short_of_both_limits_by_the_slack_and_no_more(noise, most):
    s, b = wild()
    # a rise and a fall on alternate stretches of a block: a noisier difference from the mix, on days when both rise
    s = s + noise * np.where(b > 0.004, np.where(np.arange(len(s)) // 63 % 2, 1, -1), 0)

    def short_by(share):
        """The strategy with a yearly return this share of the slack below the tighter of the two limits."""
        moved = s
        for _ in range(20):
            n = side_by_side(moved, b, block=63).numbers
            gap = min(n["return_difference"] + n["return_may_be_given_up"], n["over_holding_less"]) + share * n["return_slack"]
            moved = moved - gap / (1 + n["yearly_return"]) / YEAR
        return side_by_side(moved, b, block=63), side_by_side(moved, b, block=63, settings=EXACT)

    within, exact = short_by(0.95)
    assert (within.numbers["return_slack"] == 0.01) is most and exact.numbers["return_slack"] == 0
    names = ("yearly_return", "holding_less")
    assert all(rules(within, 2.0, SETTINGS)[k]["passed"] for k in names) and stands(within, SETTINGS)
    assert not all(rules(exact, 2.0, EXACT)[k]["passed"] for k in names)
    beyond, _ = short_by(1.05)
    assert not all(rules(beyond, 2.0, SETTINGS)[k]["passed"] for k in names)
    slack = f"{within.numbers['return_slack']:.2%} of this is for the margin of error"
    assert all(slack in rules(within, 2.0, SETTINGS)[k]["rule"] and "margin" not in rules(exact, 2.0, EXACT)[k]["rule"] for k in names)


def test_under_stress_the_return_gets_the_same_slack():
    s, b = wild()
    n = side_by_side(s, b, block=63).numbers
    for share, holds in ((0.9, True), (1.1, False)):
        moved = s
        for _ in range(20):
            n = side_by_side(moved, b, block=63).numbers
            moved = moved - (n["return_difference"] + n["return_may_be_given_up"] + share * n["return_slack"]) / (1 + n["yearly_return"]) / YEAR
        assert stands(side_by_side(moved, b, block=63), SETTINGS) is holds
        assert not stands(side_by_side(moved, b, block=63, settings=EXACT), EXACT)


def test_the_evidence_check_keeps_exactly_the_stated_parts():
    s, b = wild()
    s = s + 0.02 / YEAR
    c = side_by_side(s, b, block=63)
    cut = dataclasses.replace(c, strategy=_shrunk(c, SETTINGS))
    assert cut.numbers["downside_change"] == pytest.approx(
        c.numbers["downside_change"] * SETTINGS["lower_risk"]["reduction_share"])
    edge = (s - b).mean()
    assert edge > 0 and (cut.strategy - b).mean() == pytest.approx(edge * SETTINGS["evidence"]["edge_share"])
    assert np.array_equal(np.sign(cut.strategy), np.sign(s))
    # a return below the mix's is kept whole, not halved into a smaller loss
    behind = side_by_side(s - 0.05 / YEAR, b, block=63)
    assert (_shrunk(behind, SETTINGS) - b).mean() == pytest.approx((behind.strategy - b).mean())
    found = lower_risk_evidence(c, 1764, 1.28, SETTINGS)
    assert 0 < found["share"] <= 1 and found["passed"] == (found["share"] >= 0.2) and found["block_bars"] == 63
    assert lower_risk_evidence(c, 60, 1.28, SETTINGS)["share"] == 0          # shorter than two blocks


def test_the_side_by_side_figures_cover_both_claims():
    s, b = wild(n=21 * 40)
    found = figures(side_by_side(s, b, block=63), 10)
    months = np.prod(1 + s.reshape(40, 21), axis=1) - 1
    assert found["strategy"]["worst_months"] == pytest.approx(np.sort(months)[:2].mean())      # 5% of 40
    assert found["difference"]["annual_edge"] == pytest.approx((s - b).mean() * 252)
    assert set(found["strategy"]) == set(found["fixed_mix"]) == {
        "yearly_return", "downside_swings", "worst_fall", "worst_months", "most_invested"}
    text = "\n".join(figure_lines(found))
    for phrase in ("yearly return", "downside swings", "worst fall", "worst 5% of months", "most invested",
                   "yearly return given up", "worth giving up", "90% range"):
        assert phrase in text


# ---------- the gates ----------

def checks(gate) -> dict:
    return {c["name"]: c["passed"] for c in gate["checks"]}


@pytest.fixture(scope="module")
def sized():
    """An account that holds less in wild spells, on a market where both periods show it."""
    return simulated("sized", 1)


def test_sizing_by_risk_passes_the_claim_it_makes_and_not_the_other(sized):
    subject, inputs, cap = sized
    done = evaluated(subject, inputs, cap, FAST)
    assert done.verdict == "tested" and done.claim == LOWER_RISK and done.settings["lower_risk"]
    gates = {g["name"]: g for g in done.gates}
    five = {"downside_size", "downside_t", "yearly_return", "worst_fall", "holding_less"}
    assert set(checks(gates["screen"])) == five and set(checks(gates["holdout"])) == five | {"costs"}
    assert gates["holdout"]["numbers"]["clears_bar"] and set(checks(gates["holdout"]).values()) == {None}
    assert set(checks(gates["evidence"])) == {"claim_shows", "position_changes"}
    assert set(done.figures) == {"development", "holdout"}
    # the test's bar follows alpha_holdout and the family's earlier tests, as for the return claim
    (t,) = [c for c in gates["holdout"]["checks"] if c["name"] == "downside_t"]
    assert t["numbers"]["bar"] == pytest.approx(1.2816, abs=1e-4)
    json.dumps(done.as_dict(), allow_nan=False)
    text = render(done)
    assert "change in downside swings" in text and "annual edge None" not in text

    other = evaluated(dataclasses.replace(subject, claim=RETURN), inputs, cap, FAST)
    assert other.verdict == "holdout_not_released" and other.claim == RETURN
    assert "edge_t" in [w["check"] for w in other.weaknesses]
    assert other.figures["development"] == done.figures["development"]      # both claims' figures, whichever is made


@pytest.mark.parametrize("kind", ["moved", "random"])
def test_the_same_amounts_without_the_forecast_are_weak(kind):
    done = evaluated(*simulated(kind, 1), FAST)
    assert done.verdict == "holdout_not_released" and not done.holdout_released
    assert "downside_t" in [w["check"] for w in done.weaknesses if w["gate"] == "screen"]


def test_merely_holding_less_in_the_test_is_not_lower_risk(sized):
    # sized by risk up to the cap, then a steady small holding: far calmer than the mix at the
    # development weights, and no calmer than the mix at its own
    done = evaluated(*simulated("less", 1), FAST)
    last = done.gates[-1]
    assert done.verdict == "tested" and done.failure is None and last["numbers"]["clears_bar"] is False
    assert next(c for c in last["checks"] if c["name"] == "downside_size")["numbers"]["clears_bar"] is False
    found = done.figures["holdout"]
    assert last["numbers"]["yearly_result"] == found["difference"]["yearly_return"]
    assert last["numbers"]["yearly_result_range_90"] == found["difference"]["yearly_return_range_90"]
    assert abs(found["difference"]["downside_swings"]) < 0.05
    assert found["strategy"]["downside_swings"] < 0.6 * done.figures["development"]["fixed_mix"]["downside_swings"]


def test_the_familys_limit_covers_both_claims(sized):
    subject, inputs, cap = sized
    done = evaluated(dataclasses.replace(subject, prior_holdout_runs=3), inputs, cap,
                     {**FAST, "evidence": {"samples": 500, "threshold": 0.05}})
    assert done.verdict == "holdout_not_released" and done.failure is None and not done.holdout_released
    assert [w["check"] for w in done.weaknesses] == ["tests_left"]


def test_the_return_claim_is_untouched_by_the_new_settings(sized):
    # tests/test_evaluator_outlook.py pins whole reports; here, that no lower-risk setting reaches one
    subject, inputs, cap = sized
    subject = dataclasses.replace(subject, claim=RETURN)
    plain = evaluated(subject, inputs, cap, FAST)
    strict = evaluated(subject, inputs, cap, {**FAST, "lower_risk": {"min_reduction": 0.9, "min_block_bars": 500}})
    assert plain.as_dict() == strict.as_dict() and "lower_risk" not in plain.settings
    assert "lower_risk" not in json.dumps(plain.as_dict()) and "downside" not in json.dumps(plain.as_dict())


def test_an_unknown_claim_and_bad_settings_are_refused(sized):
    subject, inputs, cap = sized
    with pytest.raises(ValueError, match="the claim must be one of return, lower_risk"):
        evaluate(dataclasses.replace(subject, claim="both"), inputs, release_holdout=None, starting_cash=1e5,
                 holdout_bars=TEST, constraints={"max_orders_per_week": 20})
    for name, value in (("min_reduction", 1.0), ("return_weight", 0), ("min_block_bars", 0),
                        ("reduction_share", "most"), ("min_t", None), ("return_slack_errors", -0.5), ("max_return_slack", 2)):
        with pytest.raises(ValueError, match=f"lower_risk.{name}"):
            resolve_settings({"lower_risk": {name: value}})
    assert claim_of({}) == claim_of({"claim": None}) == RETURN and claim_of({"claim": LOWER_RISK}) == LOWER_RISK


def test_an_older_instance_works_with_the_defaults_and_the_upgrade_adds_them(research_instance):
    f = research_instance.config_dir / "evaluation.yaml"
    old = yaml.safe_load(f.read_text())
    given = old.pop("lower_risk")
    old["evidence"]["threshold"] = 0.33                              # an owner's own choice stays
    f.write_text(yaml.safe_dump(old))
    assert evaluation_config(research_instance)[0]["lower_risk"] == given
    (report,) = [r for r in inspect_instance(research_instance).configs if r.name == "evaluation.yaml"]
    assert {s.path for s in report.missing_settings} == {f"lower_risk.{k}" for k in given}
    apply_upgrade(research_instance)
    new = yaml.safe_load(f.read_text())
    assert new["lower_risk"] == given == yaml.safe_load((TEMPLATES / "config" / "evaluation.yaml").read_text())["lower_risk"]
    assert new["evidence"]["threshold"] == 0.33 and new["agent_may_release_holdout"] is False


# ---------- a small part of the study ----------

@pytest.mark.parametrize("name, skill", [("same holdings, moved in time", False), ("holding less at random", False),
                                         ("gain undone by random moves", False),
                                         ("sizing by risk, usual spells", True)])
def test_passing_takes_skill(name, skill):
    markets = 300
    w, r = {**NO_SKILL, **SKILL}[name](np.random.default_rng(4), (markets, WARM + 10 * YEAR + TEST))
    for (period, bar), days in zip(BARS.items(), periods(10 * YEAR)):
        passed = judged(measured(w, r, days, 63)[0], bar)[0].mean()
        implied = {"development": 0.023, "test": 0.10}[period]
        if skill:
            assert passed > 0.4, period
        else:
            assert passed < implied + 3 * math.sqrt(implied * (1 - implied) / markets), period
