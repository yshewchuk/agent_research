"""The claims `steady_growth` and `falling_markets` (engine/gates/steady.py, declines.py): their figures, their
rules, and the gates that judge them. How often they are passed with and without skill is measured by
tests/study_strategy_jobs.py; a small part of that study runs here."""
import argparse
import dataclasses
import json
import math

import numpy as np
import pandas as pd
import pytest
import yaml

from engine.evaluation import evaluation_config
from engine.gates import FALLING, RETURN, STEADY, CannotJudge, Subject, in_store, render, resolve_settings
from engine.gates import declines, steady
from engine.gates.calibration import TargetSource
from engine.gates.claims import figure_lines
from engine.gates.jobs import Judge
from engine.instance import TEMPLATES
from engine.runner import StrategyError
from engine.sim.accounting import build_inputs
from engine.upgrade import apply_upgrade, inspect_instance
from tests.study_strategy_jobs import CASH, NO_SKILL, SKILL, WARM, YEAR, evaluated, periods, simulated, verdicts

SETTINGS = resolve_settings()
FAST = {"stress": {"missed_order_seeds": 3, "resampling_samples": 100}, "evidence": {"samples": 300}}


def checks(gate) -> dict:
    return {c["name"]: c["passed"] for c in gate["checks"]}


def failed(found) -> set:
    return {name for name, rule in found.items() if not rule["passed"]}


# ---------- steady growth: the figures ----------

def steady_of(strategy, mix, plain, cash=0.0, settings=SETTINGS):
    strategy, mix, plain = (np.asarray(x, dtype=float) for x in (strategy, mix, plain))
    return steady.compare(strategy, mix, plain, np.full(len(strategy), cash), 10, settings)


def even(seed=0, years=10, gain=0.08, spread=0.05):
    """Daily returns with exactly this yearly mean and volatility."""
    x = np.random.default_rng(seed).normal(size=years * YEAR)
    return (x - x.mean()) / x.std() * spread / math.sqrt(YEAR) + gain / YEAR


def test_the_steady_figures_match_a_calculation_by_hand():
    cash = 0.0001
    returns = np.random.default_rng(1).normal(0.0005, 0.01, size=21 * 30 + 5)
    n = steady_of(returns, returns, returns, cash).numbers
    log = np.log1p(returns[5:]) - math.log1p(cash)                       # whole months, counted from the end
    each = np.array([log[k * 21:k * 21 + 21].sum() for k in range(30)])
    twelve = np.array([each[k:k + 12].sum() for k in range(19)])
    assert n["months"] == 30 and n["share_beating_cash"] == pytest.approx(np.mean(twelve > 0))
    assert n["worst_stretch"] == pytest.approx(math.expm1(twelve.min()))
    assert n["steadiness"] == pytest.approx(math.sqrt(12) * each.mean() / each.std())
    assert n["over_mix"] == n["over_plain"] == 0 and n["over_mix_t"] is None              # nothing to compare
    short = steady_of(returns[:400], returns[:400], returns[:400]).numbers                # fewer than 24 months
    assert short["share_beating_cash"] is None
    assert failed(steady_of(returns[:400], returns[:400], returns[:400]).rules(2.0)) == {
        "beats_cash", "steadier", "steadier_t", "worst_stretch"}


def test_holding_little_changes_neither_the_share_nor_the_steadiness():
    plain, strategy, cash = even(1, gain=0.05, spread=0.10), even(2), 0.02 / YEAR
    full, small = (steady_of(size * strategy + (1 - size) * cash, plain, plain, cash).numbers for size in (1.0, 0.1))
    assert small["steadiness"] == pytest.approx(full["steadiness"], rel=0.05)
    assert small["share_beating_cash"] == pytest.approx(full["share_beating_cash"], abs=0.02)
    assert abs(small["worst_stretch"]) < 0.2 * abs(full["worst_stretch"])
    # so the worst stretch is set beside the plain mix brought to the same volatility
    assert abs(small["plain_worst_stretch"]) == pytest.approx(0.1 * abs(full["plain_worst_stretch"]), rel=0.1)


def test_the_plain_mix_is_matched_to_the_volatility_above_a_cash_rate_that_moves():
    rng = np.random.default_rng(0)
    cash = 0.0001 + 0.0002 * np.sin(np.arange(2520) / 400)
    plain, strategy = rng.normal(0.0004, 0.006, 2520), cash + rng.normal(0.0002, 0.0002, 2520)
    there = steady.matched(plain, strategy, cash)
    assert (there - cash).std() == pytest.approx((strategy - cash).std())


def test_steady_growth_has_to_be_steadier_than_both_mixes_and_clearly_so():
    good, rough = even(3, gain=0.10), even(4, gain=0.05, spread=0.12)
    assert not failed(steady_of(good, rough, rough).rules(2.0))
    assert {"steadier", "steadier_t"} <= failed(steady_of(good, good, rough).rules(2.0))     # its own mix is as steady
    assert {"steadier", "steadier_t"} <= failed(steady_of(good, rough, good).rules(2.0))     # the plain mix is
    # one bad year among good ones
    bad = good.copy()
    bad[1000:1252] -= 0.35 / YEAR
    assert "worst_stretch" in failed(steady_of(bad, rough, rough).rules(2.0))
    # rarely above cash, though steadier than two mixes that lose
    losing = even(5, gain=-0.10)
    assert "beats_cash" in failed(steady_of(even(6, gain=0.0), losing, losing).rules(2.0))


def test_the_part_kept_for_the_steady_evidence_check_lowers_the_share():
    good, rough = even(3, gain=0.10), even(4, gain=0.05, spread=0.12)
    whole = resolve_settings({"steady_growth": {"carried_share": 1.0}})
    half, all_ = (steady_of(good, rough, rough, settings=s).evidence(1764, 1.28) for s in (SETTINGS, whole))
    assert 0 < half["share"] < all_["share"] <= 1 and half["block_bars"] == 63
    assert steady_of(good, rough, rough).evidence(300, 1.28)["share"] == 0                    # under two years


# ---------- falling markets: the declines ----------

def path(*prices) -> np.ndarray:
    """One row of daily returns through these prices, ten days between each two."""
    steps = [np.full(10, (b / a) ** 0.1 - 1) for a, b in zip(prices, prices[1:])]
    return np.concatenate(steps)[None]


def spans(days: np.ndarray) -> list[tuple[int, int]]:
    return [(int(np.flatnonzero(days[0] == k)[0]), int(np.flatnonzero(days[0] == k)[-1]) + 1) for k in range(1, days.max() + 1)]


@pytest.mark.parametrize("prices, found", [
    ((100, 120, 109, 130), []),                                    # a fall of 9.2%
    ((100, 120, 100, 130), [(10, 20)]),                            # from the high to the low, not to the recovery
    ((100, 120, 105, 112, 95, 125), [(10, 40)]),                   # a rise of 7% on the way does not end it
    ((100, 120, 100, 119, 105, 130), [(10, 20)]),                  # 19% up, then no lower: the first low stands
    ((100, 120, 90, 110, 80, 125), [(10, 20), (30, 40)]),          # 22% up ends it, and the next fall is another
    ((100, 120, 100), [(10, 20)]),                                 # still falling at the end
])
def test_declines_follow_one_rule(prices, found):
    assert spans(declines.decline_days(path(*prices), 0.10, 0.20)) == found


def test_declines_are_found_row_by_row_as_alone():
    rng = np.random.default_rng(0)
    market = rng.normal(0.0002, 0.012, size=(20, 1500))
    together = declines.decline_days(market, 0.10, 0.20)
    assert together.max() > 2
    for row in range(20):
        assert np.array_equal(together[row], declines.decline_days(market[row:row + 1], 0.10, 0.20)[0])
    for (a, b), row in [((a, b), k) for k in range(20) for a, b in spans(together[k:k + 1])]:
        assert np.prod(1 + market[row, a:b]) <= 0.9 + 1e-12                       # from the high to the low
        assert np.cumprod(1 + market[row, a:b]).argmin() == b - a - 1


@pytest.mark.parametrize("prices, start, found", [
    ((100, 80, 70, 100), 10, [(0, 10)]),                           # 12.5% of the fall from 100 is left: it counts from there
    ((100, 80, 75, 100, 85, 110), 10, [(20, 30)]),                 # 6% is left: no decline of this period, and the next is the first
    ((100, 80, 100, 85, 110), 10, [(10, 20)]),                     # the low was the last close before the start
    ((100, 80, 90, 78, 110), 20, [(0, 10)]),                       # a rise of 12.5% on the way: still the fall from 100
    ((100, 95, 88, 110), 10, []),                                  # 12% from the high at 100, and only 7% of it here
    ((100, 80, 110, 90, 120), 0, [(0, 10), (20, 30)]),
])
def test_declines_do_not_depend_on_where_a_measurement_starts(prices, start, found):
    assert spans(declines.declines_from(path(*prices), start, 0.10, 0.20)) == found


def falling_of(strategy, mix, market, cash=0.0, settings=SETTINGS):
    strategy, mix = np.asarray(strategy, dtype=float), np.asarray(mix, dtype=float)
    return declines.compare(strategy, mix, np.full(len(strategy), cash), market, 10, settings)


def bumpy(seed=0, falls=6, noise=0.004):
    """A market with this many clear declines."""
    rng = np.random.default_rng(seed)
    market = np.concatenate([np.concatenate([np.full(300, 0.0012), np.full(80, -0.003)]) for _ in range(falls)])
    return market + noise * rng.normal(size=len(market))


def test_the_decline_figures_match_a_calculation_by_hand():
    market, cash = path(100, 120, 100, 130, 110, 140)[0], 0.0001
    strategy = np.where(market < 0, 0.002, -0.0005)
    strategy[10:20] = 0.0                                             # less than cash in the first decline
    mix = np.full(50, 0.0003)
    n = falling_of(strategy, mix, market, cash).numbers
    above, beyond = np.log1p(strategy) - math.log1p(cash), np.log1p(strategy) - np.log1p(mix)
    inside = np.r_[10:20, 30:40]
    assert n["declines"] == 2 and n["declines_beating_cash"] == 0.5 and n["days_in_declines"] == pytest.approx(0.4)
    assert n["above_cash"] == pytest.approx(above[inside].sum()) and n["beyond_mix"] == pytest.approx(beyond[inside].sum())
    assert n["outside"] == pytest.approx(np.delete(above, inside).sum())


def test_only_earning_in_the_declines_by_choice_and_keeping_it_passes():
    market = bumpy()
    down = declines.decline_days(market[None], 0.10, 0.20)[0] > 0
    assert falling_of(market, market, market).numbers["declines"] == 6
    timed, average = np.where(down, -0.8 * market, 0.0), -0.8 * down.mean() * market
    assert not failed(falling_of(timed, average, market).rules(2.0))
    # a safe fund that rises whenever the market falls, held always: that is its own fixed mix
    safe = -0.3 * market + 0.0006
    held = failed(falling_of(safe, safe * 0.999, market).rules(2.0))
    assert "own_choice" in held and "above_cash_t" not in held
    # the same gains, all of them and more lost again outside the declines
    paid = np.where(down, timed, -2 * timed.sum() / (~down).sum())
    assert failed(falling_of(paid, average, market).rules(2.0)) == {"given_back"}
    # all of the gain in one decline out of six
    once = np.where(np.arange(len(market)) < 400, timed, 0.0)
    assert {"beats_cash", "beyond_mix_t"} <= failed(falling_of(once, average, market).rules(2.0))
    # falling less than the market is another claim: this one has to beat cash
    assert "beats_cash" in failed(falling_of(np.where(down, 0.2, 1.0) * market, 0.8 * market, market).rules(2.0))


def test_too_few_declines_are_counted_apart_in_development_and_in_the_test():
    market = bumpy(falls=3)
    found = falling_of(-market, -0.2 * market, market)
    assert "enough_declines" in failed(found.rules(2.0)) and "enough_declines" not in failed(found.rules(1.28, holdout=True))
    calm = falling_of(np.zeros(500), np.zeros(500), np.full(500, 0.0003))                    # never fell
    assert calm.numbers["declines"] == 0 and not calm.stands() and calm.evidence(1764, 1.28)["share"] == 0
    json.dumps(calm.numbers, allow_nan=False)


def test_the_decline_evidence_resamples_whole_declines_and_needs_enough_of_them():
    market = bumpy()
    down = declines.decline_days(market[None], 0.10, 0.20)[0] > 0
    found = falling_of(np.where(down, -0.8 * market, 0.0), -0.17 * market, market)
    rows = found._resampled(1000, 50, np.random.default_rng(0))
    assert rows.shape == (50, 1000) and rows.min() >= 0 and rows.max() < len(market)
    joins = np.flatnonzero((np.diff(rows, axis=1) % len(market) != 1).any(axis=0))
    assert len(joins)
    for row in rows:                                                # joined only where a decline has just ended
        for k in np.flatnonzero(np.diff(row) % len(market) != 1):
            assert found.days[row[k]] > 0 and (row[k] + 1 == len(market) or found.days[row[k] + 1] != found.days[row[k]])
    long, short = found.evidence(1764, 1.28), found.evidence(700, 1.28)
    assert long["share"] > 0.9 > short["share"]                     # about two declines in 700 bars
    assert short["holdout_bars_needed"] is None or short["holdout_bars_needed"] > 700


def test_each_claim_has_its_own_carried_share_and_the_edge_share_does_not_touch_it():
    market = bumpy(noise=0.012)
    down = declines.decline_days(market[None], 0.10, 0.20)[0] > 0
    noise = np.random.default_rng(1).normal(0, 0.012, size=len(market))
    good, rough = even(3, gain=0.10), even(4, gain=0.05, spread=0.12)
    accounts = {STEADY: lambda s: steady_of(good, rough, rough, settings=s),
                FALLING: lambda s: falling_of(np.where(down, 0.0012 + noise, 0.0), np.zeros(len(market)), market, settings=s)}
    for claim, account in accounts.items():
        def share(changed):
            return account(resolve_settings(changed)).evidence(1764, 1.28)["share"]
        usual = share({})
        assert share({"evidence": {"edge_share": 0.05}}) == share({claim: {"carried_share": 0.5}}) == usual
        assert share({claim: {"carried_share": 0.1}}) < usual < share({claim: {"carried_share": 1.0}})
        other = FALLING if claim == STEADY else STEADY
        assert share({other: {"carried_share": 0.1}}) == usual
        judge = Judge(claim, resolve_settings({claim: {"carried_share": 0.35}, "evidence": {"edge_share": 0.25}}), "A", 1.0)
        assert judge.kept()[0] == 0.35


def test_a_small_carried_share_does_not_fail_the_own_choice_rule_by_arithmetic():
    market = bumpy()
    down = declines.decline_days(market[None], 0.10, 0.20)[0] > 0
    # 30% of what it earns in declines is its own choice; with half of that kept it would be 18%, under the rule's 25%
    strategy, mix = np.where(down, 0.0020, 0.0), np.where(down, 0.0014, 0.0)
    found = falling_of(strategy, mix, market)
    assert found.rules(2.0)["own_choice"]["passed"] and found.evidence(1764, 1.28)["share"] > 0.9
    # an account whose own part is too small still fails it
    poor = falling_of(strategy, np.where(down, 0.0017, 0.0), market)
    assert not poor.rules(2.0)["own_choice"]["passed"] and poor.evidence(1764, 1.28)["share"] == 0


# ---------- the settings ----------

def test_bad_settings_are_refused_and_name_maps_are_replaced_whole():
    for section, name, value in (("steady_growth", "min_share", 2), ("steady_growth", "plain_mix", {"A": 0.7, "B": 0.6}),
                                 ("steady_growth", "samples", 5), ("steady_growth", "carried_share", 1.5),
                                 ("falling_markets", "carried_share", -0.1), ("falling_markets", "min_fall", 0),
                                 ("falling_markets", "min_declines", 1), ("maximum_risk", "otherwise", -1),
                                 ("maximum_risk", "terrible_day", {"us_stocks": 3})):
        with pytest.raises(ValueError, match=f"{section}.{name}"):
            resolve_settings({section: {name: value}})
    with pytest.raises(ValueError, match="kind_of_fund.ABC"):
        resolve_settings({"maximum_risk": {"kind_of_fund": {"ABC": "unheard_of"}}})
    mine = resolve_settings({"steady_growth": {"plain_mix": {"ABC": 1.0}}})
    assert mine["steady_growth"]["plain_mix"] == {"ABC": 1.0} and mine["steady_growth"]["min_share"] == 0.70


def test_funds_in_the_settings_take_the_stores_names():
    there = in_store(SETTINGS, {"SPY": "QRS", "TLT": "TUV"})
    assert there["steady_growth"]["plain_mix"] == {"QRS": 0.6, "TUV": 0.4}
    assert there["maximum_risk"]["kind_of_fund"] == {"QRS": "us_stocks", "TUV": "long_treasuries"}
    assert in_store(SETTINGS, {"SPY": "QRS"})["steady_growth"]["plain_mix"] == {}      # never part of a mix
    assert SETTINGS["steady_growth"]["plain_mix"] == {"SPY": 0.6, "TLT": 0.4}
    # a fund that is given no weight need not be there
    alone = resolve_settings({"steady_growth": {"plain_mix": {"SPY": 1.0, "TLT": 0.0}}})
    assert in_store(alone, {"SPY": "QRS"})["steady_growth"]["plain_mix"] == {"QRS": 1.0}


def test_an_older_instance_works_with_the_defaults_and_the_upgrade_adds_them(research_instance):
    f = research_instance.config_dir / "evaluation.yaml"
    old, sections = yaml.safe_load(f.read_text()), ("steady_growth", "falling_markets", "maximum_risk")
    given = {name: old.pop(name) for name in sections}
    f.write_text(yaml.safe_dump(old))
    assert {name: evaluation_config(research_instance)[0][name] for name in sections} == given
    (report,) = [r for r in inspect_instance(research_instance).configs if r.name == "evaluation.yaml"]
    missing = {s.path for s in report.missing_settings}
    assert {"steady_growth.plain_mix", "falling_markets.min_fall", "maximum_risk.kind_of_fund"} <= missing
    apply_upgrade(research_instance)
    new = yaml.safe_load(f.read_text())
    template = yaml.safe_load((TEMPLATES / "config" / "evaluation.yaml").read_text())
    assert {name: new[name] for name in sections} == given == {name: template[name] for name in sections}


# ---------- the gates ----------

@pytest.fixture(scope="module")
def leaning():
    """Leans between stocks and bonds on a forecast that is right in both periods."""
    return simulated("leans", 2)


def test_steady_skill_passes_the_claim_it_makes(leaning):
    done = evaluated(*leaning, FAST)
    assert done.verdict == "tested" and done.gates[-1]["numbers"]["clears_bar"] and done.claim == STEADY, done.failure
    gates = {g["name"]: g for g in done.gates}
    four = {"beats_cash", "steadier", "steadier_t", "worst_stretch"}
    assert set(checks(gates["screen"])) == four and set(checks(gates["holdout"])) == four | {"costs"}
    assert set(checks(gates["evidence"])) == {"claim_shows", "position_changes"}
    # the report lists this claim's thresholds and no other's, and not which funds the plain mix holds
    assert {k for k in done.settings if k in ("lower_risk", STEADY, FALLING, "maximum_risk")} == {STEADY}
    assert "plain_mix" not in json.dumps(done.as_dict())
    text = render(done)
    assert "steadiness" in text and "annual edge None" not in text
    assert set(done.figures["development"]) == {"strategy", "fixed_mix", "difference", "steady", "declines"}
    lines = "\n".join(figure_lines(done.figures["development"]))
    assert "12-month stretches that beat cash" in lines and "declines of the benchmark fund" in lines
    json.dumps([done.as_dict(), done.figures, done.maximum_risk], allow_nan=False)


@pytest.mark.parametrize("kind", ["leans moved", "mix always", "shelter moved", "bonds always"])
def test_accounts_with_no_skill_are_weak(kind):
    done = evaluated(*simulated(kind, 1), FAST)
    assert done.verdict == "holdout_not_released" and not done.holdout_released
    assert "screen" in [w["gate"] for w in done.weaknesses]


def test_a_plain_mix_that_cannot_be_formed_stops_the_evaluation_before_anything_is_released(leaning):
    subject, inputs, cap = leaning
    with pytest.raises(CannotJudge, match="plain mix"):
        evaluated(subject, inputs, cap, {**FAST, "steady_growth": {"plain_mix": {"STOCKS": 0.6, "ELSEWHERE": 0.4}}})
    # another claim is judged all the same, without these figures
    done = evaluated(dataclasses.replace(subject, claim=RETURN), inputs, cap, {**FAST, "steady_growth": {"plain_mix": {}}})
    assert done.figures["development"]["steady"] is None and "12-month" not in "\n".join(figure_lines(done.figures["development"]))


def timed_account(seed=0, falls=(6, 4), noise=0.004, claim=FALLING, **subject):
    """An account in the inverse fund through every decline of a market with this many in development and in the test."""
    market = np.concatenate([np.full(WARM, 0.0008), bumpy(seed, falls[0], noise), bumpy(seed + 50, falls[1], noise)] + (
        [np.full(1200, 0.0004)] if falls[1] < 3 else []))
    n, cap = len(market), WARM + 380 * falls[0]
    r = np.stack([market, 2 * CASH - market])
    days = pd.bdate_range("2000-01-03", periods=n)
    close = 50 * np.cumprod(1 + r, axis=1)
    opens = np.concatenate((close[:, :1], close[:, :-1]), axis=1)
    bars = pd.concat([pd.DataFrame({"ticker": name, "date": days.date, "known_date": days.date, "open": opens[k], "close": close[k],
                                    "high": np.maximum(opens[k], close[k]), "low": np.minimum(opens[k], close[k]), "volume": 1e6,
                                    "vwap": close[k]}) for k, name in enumerate(("STOCKS", "INVERSE"))], ignore_index=True)
    inputs = build_inputs(bars, tradeable=("STOCKS", "INVERSE"), costs={"spread_bps": 1.0}, cash_returns=np.full(n, CASH))
    down = declines.decline_days(market[None], 0.10, 0.20)[0] > 0
    # sized a little differently every fortnight, so that there are enough orders
    size = np.where(down, 0.8 - 0.1 * (np.arange(n) // 10 % 2), 0.0)

    def make(params, seen):
        w = np.stack([np.zeros(n), np.roll(size, -1) * params["size"]], axis=1)
        return TargetSource(w[:len(seen)], ("STOCKS", "INVERSE"))

    return Subject(make, {"size": 1.0}, claim=claim, **subject), inputs, cap


def test_earning_in_every_decline_passes_the_falling_markets_claim():
    done = evaluated(*timed_account(), FAST)
    assert done.verdict == "tested" and done.gates[-1]["numbers"]["clears_bar"] and done.claim == FALLING, done.failure
    gates = {g["name"]: g for g in done.gates}
    six = {"enough_declines", "beats_cash", "above_cash_t", "own_choice", "beyond_mix_t", "given_back"}
    assert set(checks(gates["screen"])) == six and set(checks(gates["holdout"])) == six | {"costs"}
    assert done.figures["development"]["declines"]["declines"] == 6 and done.figures["holdout"]["declines"]["declines"] == 4
    text = render(done)
    assert "beyond_mix=" in text and "growth during the declines" in text


def test_too_few_declines_are_a_weakness_in_development_and_leave_the_claim_open_in_the_test():
    done = evaluated(*timed_account(falls=(3, 4)), FAST)
    assert done.verdict == "holdout_not_released" and done.failure is None and not done.holdout_released
    assert "enough_declines" in [w["check"] for w in done.weaknesses]
    assert [g["name"] for g in done.gates][:5] == ["account_fit", "audit", "stress", "screen", "evidence"]
    # in the test the holdout is spent, and that is still no fault
    low = {**FAST, "evidence": {"samples": 300, "threshold": 0.0, "min_position_changes": 1}}
    done = evaluated(*timed_account(falls=(6, 1)), low)
    assert done.verdict == "tested" and done.failure is None and done.holdout_released
    few = next(c for c in done.gates[-1]["checks"] if c["name"] == "enough_declines")
    assert few["numbers"]["clears_bar"] is False and not done.gates[-1]["numbers"]["clears_bar"]


def test_a_final_test_that_the_machine_stopped_at_its_second_run_keeps_nothing_of_the_first():
    subject, inputs, cap = timed_account()
    tests = []

    def make(params, seen):
        if len(seen) == len(inputs.market):
            tests.append(params)
            if len(tests) == 2:                      # the run at twice the costs, after every figure of the first
                raise StrategyError({"type": "TimeLimit", "line": None, "message": "10 s"})
        return subject.make_source(params, seen)

    done = evaluated(dataclasses.replace(subject, make_source=make), inputs, cap, FAST)
    assert len(tests) == 2 and done.verdict == "not_finished" and done.holdout_released
    assert set(done.figures) == set(done.maximum_risk) == {"development"} and done.gates[-1]["checks"] == []


# ---------- a small part of the study ----------

@pytest.mark.parametrize("name, claim, least", [
    ("a shelter, moved in time", FALLING, None), ("between stocks and inverse at random", FALLING, None),
    ("always bonds", FALLING, None), ("always bonds", STEADY, None), ("steady skill, moved in time", STEADY, None),
    ("falls: inverse on a warning, strong", FALLING, 0.2), ("steady: leans stocks or bonds, strong", STEADY, 0.7)])
def test_passing_takes_skill(name, claim, least):
    args = argparse.Namespace(years=10, test_years=7)
    markets, shape = 200, (200, WARM + 17 * YEAR)
    w, r = {**NO_SKILL, **SKILL}[name](np.random.default_rng(4), shape, args)
    for test, days in enumerate(periods(args)):
        passed = verdicts(w, r, days, bool(test), (claim,))[0][claim].mean()
        implied = 0.10 if test else 0.023
        if least is None:
            assert passed < implied + 3 * math.sqrt(implied * (1 - implied) / markets), test
        else:
            assert passed > least, test
