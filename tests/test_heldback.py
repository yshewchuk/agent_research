"""The rule that confirms a signal on the held-back bars (engine/heldback.py), on made-up numbers.
How often it confirms by chance and with an effect: tests/study_confirmation.py, of which a small
part runs here."""
import math
from functools import partial

import numpy as np
import pytest

from engine.confirmation import (ADDED, CHANCE_SHARE, CHANCE_SHARE_BEFORE, CONFIRMED, OPPOSITE_SIGN, RANGE_INCLUDES_ZERO,
                                 UNAVAILABLE, UNCONFIRMED, at_registration, chance_summary, confirmation, history_text,
                                 judged_beyond)
from engine.heldback import ADDED_RULE, RULE, Stretch, judge, recent_past, rule_of, stretch
from engine.measure import partial_spearman, spearman
from engine.outcomes import DEFINITION, OUTCOME_KINDS, OutcomeSpec, baseline_values
from engine.sandbox.market import MarketData
from tests import study_confirmation as study

RETURN = OutcomeSpec("forward_return", "A", 1)
PAYOFF = OutcomeSpec("forward_return", "A", 1, claim="payoff")
VOLATILITY = OutcomeSpec("forward_volatility", "A", 5)


def part(x, y, h=1) -> Stretch:
    return Stretch(np.asarray(x, float), np.asarray(y, float), np.arange(len(x)), h)


def draw(seed, n, size=0.0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    return x, size * x + rng.normal(size=n)


# ---------- the numbers ----------

def test_the_order_result_places_held_back_values_among_the_finders():
    finder, held = part(*draw(1, 200)), part(*draw(2, 60, 0.5))
    got = judge(RETURN, finder, held, spearman(held.values, held.outcomes))
    place = lambda among, v: np.array([np.mean(among < x) + np.mean(among == x) / 2 for x in v]) - 0.5  # noqa: E731
    a, b = place(finder.values, held.values), place(finder.outcomes, held.outcomes)
    left = np.mean(a * b) / math.sqrt(np.mean(a * a) * np.mean(b * b))
    assert got["result_less_lean"] == pytest.approx(left, rel=1e-12)
    assert got["result"] == spearman(held.values, held.outcomes) and got["lean"] == pytest.approx(got["result"] - left)
    # the variance, by hand: every ten bars in a row, about zero, and the finder's own mean outcome
    def of_sum(p):
        return np.mean([p[i:i + 10].sum() ** 2 for i in range(len(p) - 9)]) * len(p) / 10
    variance = of_sum(a * b) / 60 ** 2 + a.mean() ** 2 * of_sum(place(finder.outcomes, finder.outcomes)) / 200 ** 2
    margin = 1.6449 * math.sqrt(variance / (np.mean(a * a) * np.mean(b * b)))
    assert got["range_90"] == pytest.approx([left - margin, left + margin], rel=1e-9)
    assert (got["rule"], got["statistic"], got["block_length"]) == (RULE, "rank_correlation", 10)


def test_the_payoff_result_uses_the_finders_sides_and_equals_the_difference_when_they_are_as_frequent():
    finder = part(np.tile(np.arange(5.0), 40), draw(1, 200)[1])
    y = draw(3, 100)[1]
    held = part(np.tile(np.arange(5.0), 20), y)
    got = judge(PAYOFF, finder, held, study.ordinary(held, "payoff"))
    x = held.values
    assert got["statistic"] == "high_low.mean_difference"
    assert got["result"] == pytest.approx(y[x == 4].mean() - y[x == 0].mean())
    assert got["result_less_lean"] == pytest.approx(got["result"]) and abs(got["lean"]) < 1e-12
    # held-back values all on the finder's high side: only their outcomes against the finder's mean are left
    high = part(np.where(np.arange(100) % 2, 9.0, 8.0), y)
    again = judge(PAYOFF, finder, high, study.ordinary(high, "payoff"))
    assert again["result_less_lean"] == pytest.approx(2 * (y.mean() - finder.outcomes.mean()))


KINDS = ("forward_volatility", "forward_downside_volatility", "forward_volume")


def activity(seed=1, n=1500, planted=0.0):
    market, nothing, size, known = study.activity(np.random.default_rng(seed), 0, n, 0.3, planted)
    return market, {**nothing, "known": known}, size


def sides(market, values, spec, cut=1100):
    """The finder's stretch, whose outcomes end at its cap, and the held-back one."""
    whole = stretch(market, values, spec, 300)
    return whole.only(whole.units < cut - 300 - spec.horizon), stretch(market, values, spec, cut)


def test_what_is_added_to_volatility_by_hand():
    market, signals, size = activity(planted=0.2)
    finder, held = sides(market, signals["known"], VOLATILITY)
    got = judge(VOLATILITY, finder, held, None)

    def rows(s):
        base = [np.mean(finder.baseline < v) + np.mean(finder.baseline == v) / 2 - 0.5 for v in s.baseline]
        logs = np.log(s.past / s.baseline[:, None])
        ends = np.quantile(np.log(finder.past / finder.baseline[:, None]), [0.01, 0.99], axis=0)
        return np.column_stack([np.ones(len(base)), base, np.square(base), np.power(base, 3), np.clip(logs, *ends)])

    place = lambda among, v: np.array([np.mean(among < x) + np.mean(among == x) / 2 for x in v]) - 0.5  # noqa: E731
    known, later, ratio = rows(finder), rows(held), finder.outcomes / finder.baseline
    own = place(ratio, ratio)
    fit_x, fit_y = (np.linalg.lstsq(known, v, rcond=None)[0] for v in (place(finder.values, finder.values), own))
    x = place(finder.values, held.values) - later @ fit_x
    y = place(ratio, held.outcomes / held.baseline) - later @ fit_y
    size_ = math.sqrt(np.sum(x * x) * np.sum(y * y))
    assert got["result_less_lean"] == pytest.approx(np.sum(x * y) / size_, rel=1e-6)

    def of_sum(p, block):
        found = np.mean([p[i:i + block].sum() ** 2 for i in range(len(p) - block + 1)]) * len(p) / block
        return found / (1 - (5 ** 2 - 1) / (3 * 5 * block))
    block = got["block_length"]
    assert block == len(held.values) // 8 and (got["rule"], got["statistic"]) == (ADDED_RULE, ADDED)
    weights = (later.T @ x) @ np.linalg.pinv(known)
    margin = 1.6449 * math.sqrt(of_sum(x * y, block) + of_sum(weights * (own - known @ fit_y), block)) / size_
    left = got["result_less_lean"]
    assert got["range_90"] == pytest.approx([left - margin, left + margin], rel=1e-6)
    assert got["finder_result"] == partial_spearman(finder.values, finder.outcomes, [finder.baseline])
    assert got["result"] == partial_spearman(held.values, held.outcomes, [held.baseline])
    assert got["lean"] == pytest.approx(got["result"] - left)


@pytest.mark.parametrize("kind", KINDS)
def test_only_what_is_added_is_confirmed(kind):
    """A value that moves the next bar's volatility and volume is confirmed, on the side the finder saw. The recent past
    is not, though its plain result is far larger."""
    spec, (market, signals, size) = OutcomeSpec(kind, "A", 1), activity(planted=0.5, n=3000)
    got = [judge(spec, *sides(market, sign * signals["known"], spec, 2100), None) for sign in (1, -1)]
    assert [confirmation({"unseen": {"judged": g}})["status"] for g in got] == [CONFIRMED] * 2
    assert got[0]["finder_result"] > 0 > got[1]["finder_result"]
    assert got[1]["result_less_lean"] == pytest.approx(-got[0]["result_less_lean"])
    assert got[1]["range_90"] == pytest.approx([-v for v in reversed(got[0]["range_90"])])
    # the baseline itself, on another scale: nothing is left of it, and it says so
    base = np.sqrt(sides(market, np.ones(len(market)), spec)[0].baseline)
    values = np.sqrt(baseline_values(market, spec))
    assert len(base) and "taken out" in judge(spec, *sides(market, values, spec, 2100), None)["unavailable"]


@pytest.mark.parametrize("bars", ["daily", "five-minute"])
def test_the_recent_past_holds_nothing_later(bars):
    if bars == "daily":
        market, cut, clock = activity(n=600)[0], 400, None
    else:
        market = study.session_activity(np.random.default_rng(1), 30, 0.3, 0.0)[0]
        cut = 25 * study.SESSION + 30
        clock = {k: v[:cut] for k, v in market.clock.items()}
    known = MarketData(market.keys[:cut], False, market.symbols, {k: v[:cut] for k, v in market.arrays.items()}, "disguised",
                       clock=clock)
    for kind in KINDS:
        spec = OutcomeSpec(kind, "A", 5, window=None if clock is None else "bars")
        whole, part_ = recent_past(market, spec), recent_past(known, spec)
        assert np.isfinite(whole[-1]).all() and np.allclose(whole[:cut], part_, rtol=1e-9, atol=0, equal_nan=True)


def test_on_five_minute_bars_the_time_of_day_adds_nothing():
    market, _, _, known = study.session_activity(np.random.default_rng(3), 125, 0.3, 0.5)
    spec, day = OutcomeSpec("forward_volume", "A", 5, window="bars"), study.SESSION
    clock = market.clock["since_open"].astype(float)

    def of(values):
        whole = stretch(market, values, spec, 25 * day)
        return whole.only(whole.units < 40), stretch(market, values, spec, 65 * day)
    assert judge(spec, *of(np.cos(clock)), None)["unavailable"].endswith("the time of day taken out")
    finder, held = of(known)
    assert judge(spec, finder, held, None)["range_90"][0] > 0
    # a time of day the finder had no bar at has nothing to be set against, and is left out
    early = finder.only(finder.slots < 60)
    got = judge(spec, early, held, None)
    assert got["result_less_lean"] == judge(spec, early, held.only(held.slots < 60), None)["result_less_lean"]


def test_old_cards_are_judged_against_todays_baseline():
    """The baseline of the first definition was easy to add to. The outcome is the same under each."""
    market, signals, _ = activity()
    first, now = (sides(market, signals["known"], OutcomeSpec("forward_volume", "A", 5, definition=d)) for d in (1, DEFINITION))
    for a, b in zip(first, now):
        assert np.array_equal(a.baseline, b.baseline) and np.array_equal(a.outcomes, b.outcomes)
    assert judge(OutcomeSpec("forward_volume", "A", 5, definition=1), *first, 0.5) == judge(VOLATILITY, *now, None)


def test_the_result_does_not_depend_on_scale_or_direction():
    finder, held = part(*draw(1, 300)), part(*draw(2, 90, 0.3))
    for spec in (RETURN, PAYOFF):
        got = judge(spec, finder, held, study.ordinary(held, spec.claim))
        flip = [part(-7 * s.values + 3, s.outcomes) for s in (finder, held)]
        other = judge(spec, *flip, study.ordinary(flip[1], spec.claim))
        assert other["result_less_lean"] == pytest.approx(-got["result_less_lean"])
        assert other["range_90"] == pytest.approx([-v for v in reversed(got["range_90"])])
    whole = judge(RETURN, part(np.arange(300), np.arange(300)), part(np.arange(100, 200), np.arange(100, 200)), 1.0)
    assert whole["result_less_lean"] == pytest.approx(1.0) and 0 < whole["range_90"][0] < whole["range_90"][1] == 1.0


@pytest.mark.parametrize("finder, held, result", [
    (part(*draw(1, 200)), part(*draw(2, 19)), 0.1),                      # fewer than two blocks held back
    (part(*draw(1, 19)), part(*draw(2, 200)), 0.1),                      # or on the finder's bars
    (part(*draw(1, 200)), part([], []), None),
    (part(*draw(1, 200)), part(np.ones(60), draw(2, 60)[1]), None),      # the ordinary statistic is not defined
    (part(np.ones(200), draw(1, 200)[1]), part(*draw(2, 60)), 0.1),
])
def test_what_cannot_be_judged_says_so_and_is_unconfirmed(finder, held, result):
    for spec in (RETURN, PAYOFF):
        got = judge(spec, finder, held, result)
        if "unavailable" not in got:                                     # one value on the finder's bars, order claim
            assert spec is RETURN and got["range_90"][0] < 0 < got["range_90"][1]
            continue
        assert "range_90" not in got and got["unavailable"]
        assert confirmation({"measurements": {"rank_correlation": 0.2}, "unseen": {"judged": got}})["reason"] == UNAVAILABLE


def test_bars_without_a_value_keep_their_place_in_time():
    market, _ = study.nothing_there(np.random.default_rng(3), 300)
    values = np.where(np.arange(300) % 3 == 0, np.random.default_rng(4).normal(size=300), np.nan)
    s = stretch(market, values, RETURN, 100)
    assert s.units[0] == 0 and set(np.diff(s.units)) == {3} and s.window == 1 and len(s.values) == len(s.outcomes) == 66


# ---------- the status ----------

def card(span=None, judged=None, found=0.1, rechecks=None, **more) -> dict:
    unseen = {"measurements": {"rank_correlation_range_90": span}}
    if judged is not None:
        unseen["judged"] = {"rule": RULE, "range_90": judged}
    return {"measurements": {"rank_correlation": found}, "unseen": unseen, **more,
            **({"rechecks": [{"rule": RULE, "date": "2030-01-02T00:00:00Z", "judged": {"rule": RULE, "range_90": rechecks}}]}
               if rechecks else {})}


def test_the_block_decides_where_a_card_has_one_and_the_latest_recheck_after_that():
    yes, zero, opposite = [0.01, 0.2], [-0.1, 0.2], [-0.2, -0.01]
    assert confirmation(card(yes))["status"] == CONFIRMED                                     # a card from before the rule
    assert confirmation(card(yes, zero)) == {"status": UNCONFIRMED, "reason": RANGE_INCLUDES_ZERO}
    assert confirmation(card(zero, yes)) == {"status": CONFIRMED, "reason": None}
    assert confirmation(card(yes, opposite))["reason"] == OPPOSITE_SIGN
    later = card(yes, rechecks=zero)
    assert confirmation(later)["reason"] == RANGE_INCLUDES_ZERO and at_registration(later)["status"] == CONFIRMED
    assert history_text(later) == ("unconfirmed (range includes zero) since the re-check of 2030-01-02; "
                                   "confirmed at registration")
    assert history_text(card(yes, rechecks=yes)) == history_text(card(yes)) == "confirmed"


def test_what_chance_gives_is_counted_by_the_rule_each_card_was_judged_by():
    group = {"kind": "forward_group_return", "symbols": ["A", "B", "C", "D", "E"], "horizon": 1}
    cards = [card([0.01, 0.2]), card([-0.1, 0.2], [0.01, 0.2]), card([0.1, 0.2], rechecks=[-0.1, 0.2]),
             card([0.1, 0.2], outcome=group)]                         # a group's own range is the present rule for it
    got = chance_summary(cards)
    assert (got["measured"], got["confirmed"]) == (4, 3)
    assert got["expected_by_chance"] == pytest.approx(CHANCE_SHARE_BEFORE["order"] + 3 * CHANCE_SHARE)


def test_a_status_by_what_is_added_goes_by_the_finders_own_result_beyond_the_baseline():
    """The plain result may point the other way. The latest block decides, and with it the statistic it names."""
    added = {"rule": ADDED_RULE, "statistic": ADDED, "finder_result": 0.05, "range_90": [0.01, 0.1]}
    one = card([0.2, 0.4], found=-0.3)
    one["unseen"]["judged"] = added
    assert confirmation(one)["status"] == CONFIRMED and judged_beyond(one)
    one["unseen"]["judged"] = {**added, "finder_result": -0.05}
    assert confirmation(one)["reason"] == OPPOSITE_SIGN
    one["unseen"]["judged"] = {"rule": ADDED_RULE, "statistic": ADDED, "unavailable": "nothing is left"}
    assert confirmation(one)["reason"] == UNAVAILABLE
    old = card([0.2, 0.4], [0.2, 0.4], found=0.3)                        # judged by rule 2 on its plain result
    assert confirmation(old)["status"] == CONFIRMED and not judged_beyond(old)
    old["rechecks"] = [{"rule": ADDED_RULE, "date": "2030-01-02T00:00:00Z", "judged": {**added, "range_90": [-0.1, 0.1]}}]
    assert confirmation(old)["reason"] == RANGE_INCLUDES_ZERO and judged_beyond(old)
    assert at_registration(old)["status"] == CONFIRMED
    assert {k: rule_of(k) for k in OUTCOME_KINDS if k in KINDS} == dict.fromkeys(KINDS, ADDED_RULE)
    assert rule_of("forward_return") == rule_of("forward_relative_return") == RULE


# ---------- chance and power, in small ----------

def test_the_study_measures_the_earlier_rule_and_each_five_minute_outcome_as_the_engine_does(monkeypatch):
    """The figures in docs/measurements.md compare the two rules, so the study's own shorter code for
    the earlier one must give what registration gave, and no two outcomes may be the same one."""
    from types import SimpleNamespace

    from engine.outcomes import outcome_values
    from engine.tools.signals import measure_on
    from tests import study_confirmation as study

    seen = []
    monkeypatch.setattr(study, "decisions", lambda market, values, spec, start, finder, before=0:
                        seen.append((market, values, spec, start + finder)))
    study.one(study.nothing_there, "order", (1, 20), 300, 200, 0, 3, 0)
    for entry in ("by_hand", "next_open"):
        study.sessions(60, 40, 0, "order", entry, 3, 0)
        study.sessions(60, 40, 0, "payoff", entry, 3, 0)
    ctx = SimpleNamespace(cache={}, costs=None, settings={"bootstrap_seed": 1, "bootstrap_samples": 40})
    for market, values, spec, cut in seen:
        m, held = measure_on(ctx, market, values, spec, start=cut), stretch(market, values, spec, cut)
        payoff = spec.claim == "payoff"
        wanted = m["high_low"]["mean_difference_range_90"] if payoff else m["rank_correlation_range_90"]
        assert study.earlier_range(held, spec.claim, 40) == pytest.approx(wanted), spec
    market = seen[-1][0]
    spreads = {float(np.nanstd(outcome_values(market, spec))) for spec in study.SESSION_OUTCOMES.values()}
    assert len(spreads) == len(study.SESSION_OUTCOMES) == 7


@pytest.mark.heavy
def test_a_signal_from_its_own_past_is_confirmed_as_rarely_as_any_other():
    """A small part of the study, on its own markets. Over 150 markets the earlier rule confirms the
    distance from the 200-day average about 30 times, nearly always as a return to the average."""
    rows = [study.one(study.nothing_there, "order", (20,), 1500, 504, 100, 77, i) for i in range(150)]
    name = "distance from own 200-day average", 20
    now, before = (np.array([r[name][k] for r in rows]) for k in (0, 1))
    assert (before < 0).sum() >= 20 and (now != 0).sum() <= 16
    assert np.mean([r[k][0] != 0 for r in rows for k in r]) < 0.08


@pytest.mark.heavy
def test_volatility_and_volume_that_go_on_as_they_were_are_rarely_confirmed():
    """A small part of the study, on its own markets: the plain result confirms most of the signals that restate the past."""
    rows = [study.activity_day(1500, 504, 0.5, 0.0, 77, i) for i in range(30)]
    now, before = (np.array([r[k][j] != 0 for r in rows for k in r if "restated" in k[0]]) for j in (0, 1))
    assert now.mean() < 0.08 and before.mean() > 0.5
    assert np.mean([r[k][0] != 0 for r in rows for k in r if "restated" not in k[0]]) < 0.08


@pytest.mark.heavy
def test_a_planted_trend_and_a_planted_reversal_are_both_seen():
    found = {}
    for size in (0.10, -0.10):
        rows = [study.one(partial(study.own_effect, size=size), "order", (1,), 2400, 754, 0, 78, i) for i in range(60)]
        found[size] = [next(iter(r.values()))[0] for r in rows]
    assert min(sum(v == 1 for v in found[0.10]), sum(v == -1 for v in found[-0.10])) >= 30
    assert -1 not in found[0.10] and 1 not in found[-0.10]
