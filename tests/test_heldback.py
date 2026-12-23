"""The rule that confirms a signal on the held-back bars (engine/heldback.py), on made-up numbers.
How often it confirms by chance and with an effect: tests/study_confirmation.py, of which a small
part runs here."""
import math
from functools import partial

import numpy as np
import pytest

from engine.confirmation import (CHANCE_SHARE, CHANCE_SHARE_BEFORE, CONFIRMED, OPPOSITE_SIGN, RANGE_INCLUDES_ZERO,
                                 UNAVAILABLE, UNCONFIRMED, at_registration, chance_summary, confirmation, history_text)
from engine.heldback import RULE, Stretch, judge, stretch
from engine.measure import spearman
from engine.outcomes import OutcomeSpec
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


def test_volatility_keeps_the_ordinary_result_with_longer_blocks():
    finder, held = part(*draw(1, 900), h=5), part(*draw(2, 400), h=5)
    got = judge(VOLATILITY, finder, held, spearman(held.values, held.outcomes))
    assert got["lean"] == 0.0 and got["result_less_lean"] == pytest.approx(got["result"]) and got["block_length"] == 50
    moved = part(finder.values, finder.outcomes + 100, h=5)               # the level on the finder's bars plays no part
    assert judge(VOLATILITY, moved, held, got["result"]) == got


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
def test_a_planted_trend_and_a_planted_reversal_are_both_seen():
    found = {}
    for size in (0.10, -0.10):
        rows = [study.one(partial(study.own_effect, size=size), "order", (1,), 2400, 754, 0, 78, i) for i in range(60)]
        found[size] = [next(iter(r.values()))[0] for r in rows]
    assert min(sum(v == 1 for v in found[0.10]), sum(v == -1 for v in found[-0.10])) >= 30
    assert -1 not in found[0.10] and 1 not in found[-0.10]
