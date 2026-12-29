"""The owner's ranking of signals by the chance that they are real (engine/ranking)."""
import math
import re

import numpy as np
import pytest

from engine import cli, runs
from engine.ranking import evidence, listing, proof
from engine.confirmation import confirmation
from engine.heldback import judge, stretch
from engine.measure import measure_signal
from engine.outcomes import OutcomeSpec, baseline_values, outcome_values
from engine.ranking.evidence import Values, near_copies, not_beyond, results
from engine.ranking.model import Fit, Pair
from engine.ranking.strength import Forecast
from engine.sandbox import lockdown
from engine.storage import open_storage
from tests.paperkit import FUNDS, SEEN, World
from tests.study_confirmation import market_of, moves, slow

RETURN, VOLATILITY, VOLUME = "forward_return", "forward_volatility", "forward_volume"


def span(result, t):
    """A 90% range that gives this result this t."""
    half = 1.6449 * abs(result / t)
    return [result - half, result + half]


def beyond(result, t):
    return {"partial_rank_correlation": result, "partial_rank_correlation_range_90": span(result, t)}


def card(number, finder_t=3.0, later_t=1.0, kind=RETURN, symbol="AAA", horizon=5, run=None, way=1, **more):
    """A signal card with results of these sizes. way -1: lower values come before higher outcomes."""
    own, after = way * 0.05, way * math.copysign(0.03, later_t or 1)
    unseen = {"unavailable": "made up"} if later_t is None else {
        "last_day": str(SEEN), "measurements": {"usable_bars": 756, "rank_correlation": 0.5, "rank_correlation_range_90": [0.4, 0.6]},
        "judged": {"rule": 2, "result_less_lean": after, "range_90": span(after, later_t)}}
    return {"signal_id": f"sig-{number:04d}", "title": f"signal {number}", "store": "curated", "seen_through": str(SEEN),
            "run": run or f"run-{number // 3}", "outcome": {"kind": kind, "symbol": symbol, "horizon": horizon},
            "measurements": {"usable_bars": 2520, "rank_correlation": own, "rank_correlation_range_90": span(own, finder_t)},
            "unseen": unseen, **more}


# ---------- what is read from a card ----------

def test_results_are_signed_by_the_claim_and_weighed_by_the_range():
    for way in (1, -1):
        finder, after = results(card(1, 3.0, 2.0, way=way))
        assert (finder.t, finder.years, after.t, after.years) == pytest.approx((3.0, 10.0, 2.0, 3.0))
        assert results(card(1, 3.0, -1.5, way=way))[1].t == pytest.approx(-1.5)      # it went against the claim
        assert evidence.direction(card(1, way=way)) == way
    assert results(card(1, later_t=None))[1] is None
    without = card(1)
    without["measurements"]["rank_correlation_range_90"] = None
    assert results(without) is None


def test_the_latest_recheck_and_a_payoff_claim_decide_which_numbers_are_read():
    rechecked = card(1, rechecks=[{"rule": 2, "judged": {"result_less_lean": 0.04, "range_90": span(0.04, 0.5)}}])
    assert results(rechecked)[1].t == pytest.approx(0.5)
    payoff = card(1)
    payoff["outcome"]["claim"] = "payoff"
    payoff["measurements"]["high_low"] = {"mean_difference": -0.01, "mean_difference_range_90": span(-0.01, 4.0)}
    payoff["unseen"]["judged"].update(result_less_lean=-0.02, range_90=span(-0.02, 1.2))
    finder, after = results(payoff)
    assert (finder.t, after.t) == pytest.approx((4.0, 1.2))


def activity_card(number, finder_t, later_t, kind=VOLUME, **more):
    """A card with a very high plain correlation on both stretches, and these results beyond the baseline."""
    out = card(number, 100.0, 4.0, kind=kind, **more)
    out["measurements"].update(rank_correlation=0.9, rank_correlation_range_90=[0.88, 0.92])
    for measured, result, t in ((out["measurements"], 0.05, finder_t), (out["unseen"]["measurements"], math.copysign(0.03, later_t or 1), later_t)):
        if t is not None:
            measured["baseline"] = beyond(result, t)
    return out


def test_volatility_and_volume_are_read_beyond_the_baseline_on_both_sides():
    found = activity_card(1, 2.4, -0.7)
    assert confirmation(found)["status"] == "confirmed"                              # by its plain correlation
    finder, after = results(found)
    assert (finder.t, after.t) == pytest.approx((2.4, -0.7))
    found["measurements"]["baseline"] = beyond(-0.05, 2.4)                           # beyond the baseline it leans the other way
    assert evidence.direction(found) == -1 and found["measurements"]["rank_correlation"] > 0
    assert results(found)[1].t == pytest.approx(0.7)
    # the others keep what their confirmation reads, whatever the baseline's figure is
    for kind, outcome in ((RETURN, {}), ("forward_group_return", {"symbols": ["AAA", "BBB"]})):
        other = card(1, 3.0, 2.0, kind=kind)
        other["outcome"].update(outcome)
        other["measurements"]["baseline"] = beyond(-0.5, 50.0)
        assert [r.t for r in results(other)] == pytest.approx([3.0, 2.0]) and not not_beyond(other)


def engine_card(number, market, values, spec, finder, held):
    """A card as the engine would write it: both stretches measured and judged by its own functions."""
    x = np.asarray(values, dtype=float)
    seen = market_of({s: np.log(market.column(s, "close")[:finder]) for s in market.symbols})
    y, base, days = outcome_values(market, spec), baseline_values(market, spec), list(range(finder + held))
    own = measure_signal(x[:finder], outcome_values(seen, spec), baseline_values(seen, spec), days[:finder], False, spec.horizon)
    later = measure_signal(x[finder:], y[finder:], base[finder:], days[finder:], False, spec.horizon)
    judged = judge(spec, stretch(seen, x[:finder], spec), stretch(market, x, spec, finder), later["rank_correlation"])
    return {"signal_id": f"sig-{number:04d}", "title": f"signal {number}", "store": "noise", "seen_through": finder - 1, "run": f"run-{number}",
            "outcome": spec.as_dict(), "measurements": own, "unseen": {"last_day": finder + held - 1, "measurements": later, "judged": judged}}


@pytest.fixture(scope="module")
def copying():
    """One market, and two signals on its volatility: a copy of the baseline, and one that knows something more."""
    rng, finder, held = np.random.default_rng(11), 1500, 600
    n = finder + held
    known = slow(rng, 0.9, n)
    moved = moves(rng, n) * np.exp(0.6 * np.concatenate(([0.0], known[:-1])))
    market = market_of({"A": np.cumsum(moved)})
    spec = OutcomeSpec(VOLATILITY, "A", 5)
    base = baseline_values(market, spec)
    copy = base * np.exp(0.05 * rng.normal(size=n))
    more = np.log(base) + 0.3 * known
    return market, spec, copy, more, [engine_card(1, market, copy, spec, finder, held), engine_card(2, market, more, spec, finder, held)]


def before_rule_3(found):
    """The card as one from before the judgment beyond the baseline, whose plain result decides."""
    return {**found, "unseen": {k: v for k, v in found["unseen"].items() if k != "judged"}}


def judged_card(number, finder_t=3.0, left_t=2.0, finder_result=0.05, recheck=False, **more):
    """A card of volume judged by rule 3: its finder's result, and what was left on the unseen years. The kinder figures
    beside them are far higher."""
    found = activity_card(number, finder_t, 9.0, **more)
    left = math.copysign(0.03, left_t)
    block = {"rule": 3, "statistic": "baseline.partial_rank_correlation", "finder_result": finder_result, "result": 0.2,
             "lean": 0.2 - left, "result_less_lean": left, "range_90": span(left, left_t)}
    if recheck:
        found["rechecks"] = [{"date": "2026-01-01", "rule": 2, "judged": {"rule": 2, "result_less_lean": 0.5, "range_90": [0.4, 0.6]}},
                             {"date": "2026-02-01", "rule": 3, "judged": block}]
    else:
        found["unseen"]["judged"] = block
    return found


def test_a_copy_of_the_baseline_ranks_below_a_signal_that_holds_more_whichever_rule_judged_it(copying):
    for cards, status in ((copying[-1], "unconfirmed"), ([before_rule_3(c) for c in copying[-1]], "confirmed")):
        plain = [evidence._t(c["measurements"]["rank_correlation"], c["measurements"]["rank_correlation_range_90"]) for c in cards]
        assert min(plain) > 10 and [confirmation(c)["status"] for c in cards] == [status, "confirmed"]
        (copy, copy_after), (more, more_after) = map(results, cards)
        assert copy.t < 2.5 and copy_after.t < 1.6449 and more.t > 5 and more_after.t > 1.6449
        found = listing.ranked("noise", cards, {}, {})
        assert [e.signal_id for e in found.entries] == ["sig-0002", "sig-0001"]


def test_the_judgment_in_force_is_read_on_both_sides():
    for recheck in (False, True):
        found = judged_card(1, 3.0, 1.2, recheck=recheck)
        (finder, after), status = results(found), confirmation(found)["status"]
        assert (finder.t, after.t, after.years) == (pytest.approx(3.0), pytest.approx(1.2), 3.0) and status == "unconfirmed"     # not the 9 beside it
        assert not evidence.kinder(found) and not not_beyond(found)
    # its finder's result decides the size and the side, not the older measurement, which gives the error
    other = judged_card(1, 3.0, -2.0, finder_result=-0.025)
    assert evidence.direction(other) == -1 and [r.t for r in results(other)] == pytest.approx([1.5, 2.0]) and confirmation(other)["status"] == "confirmed"
    # the unseen measurement beyond the baseline is not needed then, the finder's still is
    found["unseen"]["measurements"]["baseline"] = None
    assert not not_beyond(found)
    found["measurements"]["baseline"] = None
    assert not_beyond(found)


def test_without_a_judgment_that_can_be_read_the_measurements_are_read_as_before():
    plain = activity_card(1, 2.4, 0.7)
    for block in ({"rule": 2, "result_less_lean": 0.5, "range_90": [0.4, 0.6]}, {"rule": 3, "statistic": "baseline.partial_rank_correlation", "unavailable": "no"}):
        found = {**plain, "unseen": {**plain["unseen"], "judged": block}}
        assert evidence.kinder(found) and results(found) == results(plain) and [r.t for r in results(found)] == pytest.approx([2.4, 0.7])


def test_only_signals_read_by_the_kinder_figure_are_marked():
    def page(cards, new=None):
        found = listing.ranked("curated", cards, {}, {}, new=new)
        text = "\n".join(listing.report(found))
        return text, {line.split("sig-")[1][:4] for line in text.splitlines() if "(may read too high)" in line}

    judged, unjudged = [judged_card(1), judged_card(2, 2.5, 1.0, recheck=True)], activity_card(3, 3.0, 2.0)
    text, marked = page([*judged, card(4)])
    assert not marked and "TOO HIGH" not in text
    text, marked = page([*judged, unjudged, card(4)])
    assert marked == {"0003"} and "MAY READ TOO HIGH: 1, marked below. 1 have no judgment by the rule in force" in text
    text, marked = page([*judged, card(4)], {"sig-0002": evidence.Result(1.0, 0.5), "sig-0004": evidence.Result(1.0, 0.5)})
    assert marked == {"0002"} and "1 count new days, which are measured against an easier baseline" in text and "no judgment" not in text


def test_returns_payoffs_and_groups_are_read_as_their_judgment_or_measurement_says():
    block = {"rule": 2, "statistic": "rank_correlation", "result_less_lean": 0.03, "range_90": span(0.03, 1.1), "finder_result": 0.5}
    order, payoff, group = card(1, 3.0, 1.1), card(2, 3.0, 1.1), card(3, 3.0, 1.1, kind="forward_group_return")
    order["unseen"]["judged"] = payoff["unseen"]["judged"] = block
    payoff["outcome"]["claim"], payoff["measurements"]["high_low"] = "payoff", {"mean_difference": -0.02, "mean_difference_range_90": span(-0.02, 2.2)}
    del group["unseen"]["judged"]
    assert [r.t for r in results(order)] == pytest.approx([3.0, 1.1]) and [r.t for r in results(payoff)] == pytest.approx([2.2, -1.1])
    assert results(group)[1].t == pytest.approx(evidence._t(0.5, [0.4, 0.6]))
    assert not any(map(evidence.kinder, (order, payoff, group))) and evidence.direction(payoff) == -1


def test_a_card_without_the_figure_is_set_apart_and_never_read_by_its_plain_one():
    whole, no_unseen, no_own = activity_card(1, 3.0, 2.0), activity_card(2, 3.0, None), activity_card(3, None, 2.0, kind=VOLATILITY)
    no_range, none_held = activity_card(4, 3.0, 2.0), activity_card(5, 3.0, None)
    no_range["unseen"]["measurements"]["baseline"]["partial_rank_correlation_range_90"] = None
    del none_held["unseen"]                                                          # nothing was held back: nothing is missing
    cards = [whole, no_unseen, no_own, no_range, none_held, card(6)]
    assert [not_beyond(c) for c in cards] == [False, True, True, True, False, False]
    found = listing.ranked("curated", cards, {}, {})
    assert {e.signal_id for e in found.entries} == {"sig-0001", "sig-0005", "sig-0006"}
    text = "\n".join(listing.report(found))
    apart = text.split("Not measured beyond the baseline, so not ranked (without --cards-only it is worked out):")[1]
    assert all(f"sig-{n:04d}" in apart for n in (2, 3, 4)) and apart.count("Its card: confirmed") == 3


def test_the_missing_figure_is_worked_out_on_the_cards_own_days(copying):
    market, spec, copy, more, cards = copying
    y, base = outcome_values(market, spec), baseline_values(market, spec)
    for values, right in zip((copy, more), map(before_rule_3, cards)):
        lacking = {**right, "measurements": {**right["measurements"], "baseline": {"rank_correlation": 0.5}},
                   "unseen": {**right["unseen"], "measurements": {**right["unseen"]["measurements"], "baseline": None}}}
        assert not_beyond(lacking)
        args = market, np.asarray(values, dtype=float), y, base, np.arange(len(market)) + spec.horizon, spec.horizon
        filled = evidence._filled(lacking, *args)
        assert not not_beyond(filled) and not_beyond(lacking)                        # the card on record is left as it is
        for ours, theirs in zip(results(filled), results(right)):
            assert (ours.t, ours.years) == pytest.approx((theirs.t, theirs.years))
        # where the plain result does not come out as on the card, these are not the card's days
        lacking["unseen"]["measurements"]["rank_correlation"] += 0.05
        assert not_beyond(evidence._filled(lacking, *args))
    # a judged card lacks only what gives the error of its finder's result
    lacking = {**cards[1], "measurements": {**cards[1]["measurements"], "baseline": None}}
    filled = evidence._filled(lacking, *args)
    assert not_beyond(lacking) and [r.t for r in results(filled)] == pytest.approx([r.t for r in results(cards[1])])


def test_nothing_about_costs_profit_or_strategies_is_read():
    cards = [card(n, 2 + n % 3, n % 4 - 1.5) for n in range(1, 13)]
    plain = listing.ranked("curated", cards, {}, {})
    for c in cards:
        c["measurements"].update(turnover={"turnover": 1.9}, trading_cost=0.5, break_even=0.0, high_low={"mean_difference": -9})
        c.update(needs_fast_action=True, strategies_failed=["str-0001"])
    dressed = listing.ranked("curated", cards, {}, {})
    assert [(e.signal_id, e.chance) for e in plain.entries] == [(e.signal_id, e.chance) for e in dressed.entries]


# ---------- the model ----------

def made(rng, kind, count, sessions, telling):
    """Pairs half of which are real; `telling`: the finder's t is then higher."""
    out = []
    for n in range(count):
        real = rng.random() < 0.5
        out.append(Pair(kind, f"{kind}-{n % sessions}", 2 + abs(rng.normal(1.5 * (real and telling), 0.7 if telling else 1.5)),
                        rng.normal(2.5 * real), 3.0))
    return out


def test_it_finds_that_the_finders_t_is_worth_nothing_for_one_kind_and_something_for_another():
    fits = [Fit(made(rng, RETURN, 240, 60, False) + made(rng, VOLATILITY, 120, 40, True))
            for rng in map(np.random.default_rng, range(8))]
    nothing, something = ([f.slope(kind) for f in fits] for kind in (RETURN, VOLATILITY))
    assert abs(np.mean([s for s, _ in nothing])) < 0.2 and np.mean([sure for _, sure in nothing]) > 0.5
    assert min(s for s, _ in something) > 0.8 and max(sure for _, sure in something) < 0.02


def test_the_unseen_result_moves_the_chance_and_more_years_move_it_more():
    base = made(np.random.default_rng(3), RETURN, 60, 20, True)
    tried = [Pair(RETURN, "x", 3.0, t, years) for t, years in ((-1.0, 3.0), (0.5, 3.0), (2.5, 3.0), (None, 0.0), (0.0, 1.0), (0.0, 9.0))]
    fit = Fit(base + tried)
    low, middle, high, none, short, long = (fit.chance(60 + i) for i in range(6))
    assert low < middle < high
    assert none == pytest.approx(fit.chance(63, later=False))
    assert long < short < none                      # nothing seen in nine years says more than nothing in one


def test_leaving_a_session_out_is_a_fit_without_it():
    pairs = made(np.random.default_rng(4), RETURN, 30, 6, True) + made(np.random.default_rng(5), VOLATILITY, 20, 5, True)
    whole = Fit(pairs)
    for session in ("forward_return-2", "forward_volatility-0"):
        rest = Fit([p for p in pairs if p.session != session])
        for kind in (RETURN, VOLATILITY):
            assert np.allclose(whole.weights(kind, frozenset({session})), rest.weights(kind))
        i = next(i for i, p in enumerate(pairs) if p.session == session)
        alone = Fit([p for p in pairs if p.session != session] + [pairs[i]])
        assert whole.chance(i, left_out=True) == pytest.approx(alone.chance(len(alone.pairs) - 1))


def test_a_session_left_out_leaves_nothing_behind_in_the_averages_of_near_copies():
    """Signals 1 and 4 are near-copies from two sessions. What signal 4 showed may not reach the judging of the others of
    its session, nor of the pair the two make."""
    cards = [card(n, 2.5 + n / 10, (-1) ** n * n / 5) for n in range(1, 25)]
    copies = [dict(c, duplicate_of="sig-0001") if c["signal_id"] == "sig-0004" else c for c in cards]
    other = [dict(c, unseen=card(4, later_t=9.0)["unseen"]) if c["signal_id"] == "sig-0004" else c for c in copies]
    one, two = ([evidence.entry(group).pair for group in near_copies(some, {})] for some in (copies, other))
    i, both = next(i for i, p in enumerate(one) if p.session == "run-1"), next(i for i, p in enumerate(one) if p.later_t != two[i].later_t)
    assert len(one) == 23 and one[both].session == "run-0" and one[both].others == ("run-1",)
    for of in (Fit(one).chance, Fit(one).held_up):
        assert of(i, left_out=True) == pytest.approx(getattr(Fit(two), of.__name__)(i, left_out=True), rel=1e-9)
    strengths = [Forecast(pairs).strength(n, left_out=True, later=n == i) for pairs in (one, two) for n in (i, both)]
    assert strengths[0].expected == pytest.approx(strengths[2].expected, rel=1e-5)
    assert strengths[1].expected == pytest.approx(strengths[3].expected, rel=1e-5)
    rest = [p for p in one if not {"run-0", "run-1"} & {p.session, *p.others}]                # the pair of two sessions: without either
    assert Fit(one).chance(both, left_out=True) == pytest.approx(Fit([*rest, one[both]]).chance(len(rest)))
    assert proof.made_up(np.random.default_rng(0), one)[0][both].others == ("run-1",)


@pytest.mark.parametrize("finder_t", [30.0, 80.0, 300.0])
def test_a_very_strong_result_on_the_finders_years_still_has_a_chance(finder_t):
    pairs = made(np.random.default_rng(4), RETURN, 30, 6, True) + [Pair(RETURN, "a", finder_t, -4.0, 3.0), Pair(RETURN, "a", finder_t, 4.0, 3.0)]
    for some in (pairs, pairs[-2:-1]):
        fit = Fit(some)
        for i in range(max(0, len(some) - 2), len(some)):
            assert 0 <= fit.chance(i) <= 1 and 0 <= fit.chance(i, left_out=True) <= 1
    assert Fit(pairs).chance(30) < Fit(pairs).chance(31)


def test_a_band_in_which_all_of_one_session_come_true_has_a_range():
    band = proof._band(np.full(5, 0.5), np.ones(5), np.array([0, 0, 0, 0, 1]))
    assert band.came == 1.0 and 0 < band.low < band.high == 1.0


def test_the_forecast_of_the_unseen_result_matches_draws():
    fit = Fit([Pair(RETURN, "a", 3.0, 1.0, 3.0)])
    said = fit.held_up(0, left_out=False)
    rng, weights = np.random.default_rng(0), fit.weights(RETURN)[0]
    from engine.ranking.model import MIDDLE_T, PARTS, SIZES, SLOPES, STARTS
    a, b, s = np.unravel_index(rng.choice(weights.size, 200_000, p=weights.ravel()), weights.shape)
    real = rng.random(200_000) < 1 / (1 + np.exp(-(STARTS[a] + SLOPES[b] * (3.0 - MIDDLE_T))))
    t = real * rng.choice(PARTS, 200_000) * SIZES[s] * math.sqrt(3.0) + rng.normal(size=200_000)
    assert said == pytest.approx((t >= 1.6449).mean(), abs=0.006)


# ---------- the proof ----------

def layout(sessions, per):
    return [Pair(VOLATILITY if (s + n) % 3 == 0 else RETURN, str(s), 3.0, 1.0, 3.0) for s in range(sessions) for n in range(per)]


def test_the_chances_hold_on_made_up_signals_whose_truth_is_known():
    found = proof.on_made_up(layout(40, 3), seed=7, records=60)
    judged = [b for b in found["bands"] if b.count >= proof.LEAST_IN_BAND]
    assert len(judged) == 5
    for b in judged:
        assert abs(b.said - b.came) < proof.MOST_OFF, b


def test_a_dishonest_chance_is_caught_and_not_shown(monkeypatch):
    right = Fit.chance
    monkeypatch.setattr(Fit, "chance", lambda self, i, **k: right(self, i, **k) ** 0.4)     # too sure of everything
    fit = Fit(made(np.random.default_rng(6), RETURN, 60, 20, True))
    assert any("made-up records" in why for why in proof.why_not(fit, [], proof.on_made_up(fit.pairs, records=30)))


def test_a_forecast_this_store_contradicts_is_caught():
    rng = np.random.default_rng(8)
    pairs = [Pair(RETURN, str(n % 30), 3.0, rng.normal(), 3.0) for n in range(90)]
    fit = Fit(pairs)
    fine = proof.on_the_store(fit, listing.THREE_LOOKS)
    assert len(fine) == 3 and sum(b.count for b in fine) == 90
    assert not any("this store's own" in why for why in proof.why_not(fit, fine, {"bands": []}))
    fit.held_up = lambda i, left_out=True: 0.9
    assert any("this store's own" in why for why in proof.why_not(fit, proof.on_the_store(fit, listing.THREE_LOOKS), {"bands": []}))


def test_too_few_pairs_give_an_order_and_no_chances():
    cards = [card(1, 4.0, 2.5), card(2, 2.2, -1.0), card(3, 3.0, None)]
    found = listing.ranked("curated", cards, {}, {})
    text = "\n".join(listing.report(found))
    assert [e.signal_id for e in found.entries] == ["sig-0001", "sig-0003", "sig-0002"]
    assert "THE CHANCES ARE NOT SHOWN" in text and "only 2 signals from 1 sessions" in text
    rows = [line for line in text.splitlines() if "| signal" in line]
    assert len(rows) == 3 and not any("%" in row for row in rows) and all(" a year (" in row for row in rows)
    assert "makes it" not in text


def test_made_up_records_follow_signals_registered_below_the_finders_bar():
    pairs, _, _ = proof.made_up(np.random.default_rng(0), [Pair(VOLUME, str(n), 0.5 if n % 2 else 4.0, 1.0, 3.0) for n in range(400)])
    low, high = ([p.finder_t for p in pairs[k::2]] for k in (1, 0))
    assert 0.5 <= min(low) < 1.0 and min(high) >= proof.FINDER_BAR


def test_one_kind_can_be_listed_and_the_head_counts_each_kind():
    cards = [activity_card(n, 4.0 + n / 10, 3.0, run=f"run-{n}") for n in (1, 2)] + [card(n, 2.5, -1.0) for n in (3, 4, 5)]
    found = listing.ranked("curated", cards, {}, {})
    text = "\n".join(listing.report(found))
    assert "volume: 2 signals, 2 in the top half" in text and "  return: 3 signals, 1 in the top half" in text
    assert "\"held up\" means beyond what" in text and "2 held up beyond the baseline (2 confirmed on their cards)" in text
    assert text.count("Its card: confirmed") == 2 and text.count("Its card: ") == 5
    returns = "\n".join(listing.report(found, kind=RETURN))
    assert "sig-0001" not in returns and "top half" not in returns and "beyond" not in returns.split("What the strengths")[0]
    assert "MAY READ TOO HIGH" in text and "MAY READ TOO HIGH" in "\n".join(listing.report(found, kind=VOLUME)) and "MAY READ" not in returns
    assert re.search(r"   3\.  [+-]\d\.\d\d a year .*sig-0003", returns) and "5 signals" in returns                   # its place among all, and the fit of all
    assert "and 1 more" in "\n".join(listing.report(found, top=1, kind=VOLUME))


# ---------- near-copies, and what a signal adds ----------

def series(rng, days=800, memory=0.9):
    out = np.zeros(days)
    for t, e in enumerate(rng.normal(size=days)):
        out[t] = memory * out[t - 1] + e
    return out


def test_near_copies_share_their_luck_and_count_once():
    rng = np.random.default_rng(1)
    x, moves, other = series(rng), rng.normal(size=800), rng.normal(size=800)
    twin = moves + 0.2 * rng.normal(size=800)

    def held(r, h):
        return np.array([r[t + 1:t + 1 + h].sum() if t + h < 800 else np.nan for t in range(800)])

    days = list(range(800))
    values = {"sig-0001": Values(days, x, held(moves, 5)), "sig-0002": Values(days, -x, held(moves, 6)),
              "sig-0003": Values(days, x, held(twin, 5)), "sig-0004": Values(days, x, held(other, 5)),
              "sig-0005": Values(days, series(rng), held(moves, 5))}
    cards = [card(1, 3.0, 2.0), card(2, 5.0, 1.0, horizon=6, way=-1), card(3, 4.0, 0.0001, symbol="BBB"), card(4, symbol="CCC"),
             card(5), card(6, duplicate_of="sig-0005")]
    found = near_copies(cards, values)
    assert [[c["signal_id"] for c in group] for group in found] == [["sig-0001", "sig-0002", "sig-0003"], ["sig-0004"],
                                                                    ["sig-0005", "sig-0006"]]
    together = evidence.entry(found[0])
    assert together.finder.t == pytest.approx(4.0) and together.later.t == pytest.approx(1.0, abs=1e-3)


def test_signals_are_compared_by_the_days_they_share_and_not_by_where_these_lie_in_each():
    """Two signals of 600 days with 60 in common, on which each stands at its highest: nothing else is alike."""
    rng, high = np.random.default_rng(3), np.arange(540.0, 600.0)
    first, second = np.full((2, 1140), np.nan)
    first[:600], second[540:] = np.r_[rng.permutation(540), high], np.r_[np.roll(high, 13), rng.permutation(540)]
    days, moves = list(range(1140)), rng.normal(size=1140)
    values = {"sig-0001": Values(days, first, moves), "sig-0002": Values(days, second, moves), "sig-0003": Values(days, -second, moves),
              "sig-0004": Values(days, np.where(np.isfinite(second), np.nan_to_num(second, nan=0.0) // 540, np.nan), moves)}
    apart = evidence._together(evidence._places([(days, first), (days, second)]))[0, 1]
    assert apart == pytest.approx(np.corrcoef(high, np.roll(high, 13))[0, 1], abs=1e-6) and abs(apart) < 0.05
    assert [[c["signal_id"] for c in group] for group in near_copies([card(1), card(2), card(3)], values)] == [["sig-0001"], ["sig-0002", "sig-0003"]]
    assert len(near_copies([card(1), card(4)], values)) == 2                     # one that stands still on the shared days is no copy


def test_runs_with_other_look_ahead_bands_are_recomputed_apart(world):
    for number, bands in enumerate((4, 8, 4)):
        world.ledger.write_run({"id": f"run-{number}", "role": "finder", "store": "curated", "store_kind": "real", "cap": SEEN.isoformat(),
                                "status": "ended", "measured_with": {"settings": {"lookahead_bands": bands}}})
    groups, missing = evidence.same_data(world.ledger, [card(n + 1, run=f"run-{n}") for n in range(3)])
    assert not missing and [(r["measured_with"]["settings"]["lookahead_bands"], [c["signal_id"] for c in some]) for r, some in groups] == [
        (4, ["sig-0001", "sig-0003"]), (8, ["sig-0002"])]


def test_the_first_signal_on_a_group_has_nothing_above_it_to_take_out():
    rng, on = np.random.default_rng(5), {"kind": "forward_group_return", "symbols": ["AAA", "BBB", "CCC", "DDD"], "horizon": 5}
    y = rng.normal(size=(900, 4))
    values = {f"sig-000{n}": Values(list(range(900)), 0.2 * y + rng.normal(size=y.shape), y) for n in (1, 2)}
    ranked = [evidence.entry([card(n, 3.0, 1.1, outcome=on)]) for n in (1, 2)]
    evidence.add_to_those_above(ranked, values)
    first, second = (e.adds for e in ranked)
    assert first["above"] == 0 and first["alone"] == first["beside"] > 0.1
    assert second["above"] == 1 and 0 < second["beside"] < second["alone"]


def test_a_signal_adds_what_those_above_it_do_not_hold():
    rng = np.random.default_rng(5)
    a, b = rng.normal(size=1500), rng.normal(size=1500)
    y, days = 0.5 * a + 0.3 * b + rng.normal(size=1500), list(range(1500))
    values = {"sig-0001": Values(days, a, y), "sig-0002": Values(days, a + 0.3 * rng.normal(size=1500), y),
              "sig-0003": Values(days, -b, y), "sig-0004": Values(days, b, y)}
    ranked = [evidence.entry([c]) for c in (card(1), card(2), card(3, way=-1), card(4, symbol="BBB"))]
    evidence.add_to_those_above(ranked, values)
    first, copy, new, elsewhere = (e.adds for e in ranked)
    assert first["above"] == elsewhere["above"] == 0 and copy["above"] == 1 and new["above"] == 2
    assert first["beside"] == pytest.approx(first["alone"]) and first["new"] == pytest.approx(1.0)
    assert copy["alone"] > 0.35 and abs(copy["beside"]) < 0.06 and copy["new"] < 0.15
    assert new["alone"] > 0.2 and new["beside"] > 0.2 and new["new"] > 0.95


def test_for_volume_the_baseline_is_no_shared_luck_and_nothing_a_signal_adds():
    rng, days = np.random.default_rng(6), list(range(1500))
    base, one, two = series(rng, 1500, 0.99), rng.normal(size=1500), rng.normal(size=1500)
    y = 3 * base + one + two + rng.normal(size=1500)
    signals = {"sig-0001": 3 * base + one, "sig-0002": 3 * base + two, "sig-0003": 3 * base + one + 0.1 * rng.normal(size=1500),
               "sig-0004": base + 0.05 * rng.normal(size=1500)}
    values = {sid: Values(days, x, y, base) for sid, x in signals.items()}
    cards = [activity_card(n, 3.0, 2.0) for n in range(1, 5)]
    assert [[c["signal_id"] for c in group] for group in near_copies(cards, values)] == [["sig-0001", "sig-0003"], ["sig-0002"], ["sig-0004"]]
    ranked = [evidence.entry([c]) for c in cards]
    evidence.add_to_those_above(ranked, values)
    first, other, twin, copy = (e.adds for e in ranked)
    assert 0.3 < first["alone"] < 0.8 and first["beside"] == pytest.approx(first["alone"]) and first["new"] == pytest.approx(1.0)
    assert other["beside"] > 0.3 and other["new"] > 0.8 and abs(twin["beside"]) < 0.1 and twin["new"] < 0.2
    assert abs(copy["alone"]) < 0.08 and abs(copy["beside"]) < 0.08


# ---------- the command ----------

@pytest.fixture
def world(tmp_path, monkeypatch):
    return World(tmp_path / "ranking", monkeypatch)


@pytest.mark.skipif(not lockdown.support()["ok"], reason="runner isolation needs x86_64 Linux with Landlock and seccomp")
def test_the_command_recomputes_on_development_days_and_writes_nothing(world, capsys, monkeypatch):
    copies = []
    real = runs.build_working_copy

    def capped(storage, cache, cap, *args, **kwargs):
        copies.append(cap)
        return real(storage, cache, cap, *args, **kwargs)

    monkeypatch.setattr(runs, "build_working_copy", capped)
    codes = [f'def signal(data):\n    return data.series("{f}").pct_change({n})\n' for f in FUNDS[:2] for n in (3, 4, 20)]
    for number, code in enumerate(codes + ["def signal(data):\n    return 1 / 0\n"]):
        if number % 3 == 0:
            run = runs.start_run(world.inst, open_storage(world.inst), "finder", "curated")["id"]
            runs.end_run(world.inst, run)
        fields = card(number + 1, 3 + number / 10, 1.0, symbol=FUNDS[0], horizon=1, run=run)
        world.ledger.write_signal({k: v for k, v in fields.items() if k != "signal_id"}, code)
    copies.clear()
    before = world.ledger.commit_count()
    assert cli.main(["signals", "rank", "--instance", str(world.inst.path), "--store", "curated", "--parallel", "2"]) == 0
    out = capsys.readouterr().out
    assert copies == [SEEN] and world.ledger.commit_count() == before
    assert not list(world.inst.cache_dir.glob("workingcopy-*"))
    assert "7 signals" in out and "Counted once with its near-copies" in out and "sig-0002" in out
    assert "beside the" in out and "of its movement is its own" in out
    assert "sig-0007: its stored code does not run to the end" in out
    assert cli.main(["signals", "rank", "--instance", str(world.inst.path), "--store", "curated", "--cards-only", "--top", "2"]) == 0
    out = capsys.readouterr().out
    assert "Nothing was recomputed" in out and "and 5 more" in out
    assert cli.main(["signals", "rank", "--instance", str(world.inst.path), "--store", "noise"]) == 0
    assert "no registered signals" in capsys.readouterr().out


@pytest.mark.skipif(not lockdown.support()["ok"], reason="runner isolation needs x86_64 Linux with Landlock and seccomp")
def test_the_command_works_out_what_an_older_card_lacks_and_shows_one_kind(world, capsys, monkeypatch):
    run = runs.start_run(world.inst, open_storage(world.inst), "finder", "curated")["id"]
    runs.end_run(world.inst, run)
    code = f'def signal(data):\n    return data.series("{FUNDS[0]}").pct_change().rolling(4).std()\n'
    old = activity_card(1, None, None, kind=VOLATILITY, symbol=FUNDS[0], horizon=1, run=run, seen_through="2025-09-30")
    for number, fields in enumerate((old, card(2, symbol=FUNDS[1], horizon=1, run=run))):
        world.ledger.write_signal({k: v for k, v in fields.items() if k != "signal_id"}, code.replace("4", str(4 + number)))

    def said(*more):
        assert cli.main(["signals", "rank", "--instance", str(world.inst.path), "--store", "curated", *more]) == 0
        return capsys.readouterr().out

    before = world.ledger.read_signal("sig-0001")
    assert "Not measured beyond the baseline" in said("--cards-only")
    assert "Not measured beyond the baseline" in said()                              # its plain result is not the card's
    monkeypatch.setattr(evidence, "SAME_RESULT", 2.0)
    out = said("--kind", "volatility")
    assert "Not measured beyond" not in out and "sig-0002" not in out
    row = next(line for line in out.splitlines() if line.startswith("         Searched"))
    assert "beyond the baseline" in row and "; unseen " in row and "Its card: confirmed" in row
    assert world.ledger.read_signal("sig-0001") == before


@pytest.mark.skipif(not lockdown.support()["ok"], reason="runner isolation needs x86_64 Linux with Landlock and seccomp")
def test_values_a_session_on_the_same_data_has_kept_are_not_worked_out_again(world, monkeypatch):
    from engine.runner import Runner
    from engine.tools.kept_values import FOLDER, KeptValues
    past = runs.start_run(world.inst, open_storage(world.inst), "finder", "curated")["id"]
    runs.end_run(world.inst, past)
    for number in (1, 2):
        fields = card(number, symbol=FUNDS[number], horizon=1, run=past)
        world.ledger.write_signal({k: v for k, v in fields.items() if k != "signal_id"},
                                  f'def signal(data):\n    return data.series("{FUNDS[number]}").pct_change({number + 2})\n')
    jobs, right = [], Runner.run
    monkeypatch.setattr(Runner, "run", lambda self, entry, *a, **k: jobs.append(entry) or right(self, entry, *a, **k))
    cards = world.ledger.signals()
    first, _, _ = evidence.development_values(world.inst, world.ledger, cards, SEEN)
    assert len(jobs) == 2 and not (world.inst.cache_dir / FOLDER).exists()           # the owner's report keeps nothing itself
    session = runs.start_run(world.inst, open_storage(world.inst), "developer", "curated")["id"]
    ctx = runs.open_run(world.inst, session)
    for one in cards:
        assert KeptValues(ctx).values(one, None, world.ledger.read_code(one["code_sha256"]), (len(ctx.market),)) is not None
    kept = sorted((world.inst.cache_dir / FOLDER).rglob("*"))
    jobs.clear()
    again, _, _ = evidence.development_values(world.inst, world.ledger, cards, SEEN)
    assert not jobs and sorted((world.inst.cache_dir / FOLDER).rglob("*")) == kept
    for sid, values in first.items():
        assert np.array_equal(values.x, again[sid].x, equal_nan=True)
    runs.end_run(world.inst, session)


def test_the_strengths_for_a_list_of_ids(world):
    cards = [card(1, 4.0, 2.5), card(2, 2.5, -1.0), card(3, 3.0, 1.0, horizon=6, duplicate_of="sig-0002"), card(4)]
    cards[3]["measurements"]["rank_correlation_range_90"] = None
    for fields in cards:
        world.ledger.write_signal({k: v for k, v in fields.items() if k != "signal_id"}, "def signal(data):\n    return 1\n")
    found = listing.expected_strengths(world.inst, ["sig-0002", "sig-0001", "sig-0003", "sig-0004", "sig-0099"], cards_only=True)
    assert list(found) == ["sig-0002", "sig-0001", "sig-0003", "sig-0004", "sig-0099"] and found["sig-0004"] is found["sig-0099"] is None
    one, two = found["sig-0001"], found["sig-0002"]
    assert one.expected > two.expected and one.low < one.expected < one.high and one.chance is None       # three signals are too few for a chance
    assert two == found["sig-0003"]                                                                       # near-copies share one figure
