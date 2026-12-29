"""The strength of a signal whose idea came from the web: the years its source can have seen count as searched (engine/ranking/evidence.py)."""
import math
from dataclasses import replace

import numpy as np
import pytest

from engine.confirmation import confirmation
from engine.ranking import for_sessions, listing, proof
from engine.ranking.evidence import YEAR, Result, Values, entry, results, running_total
from engine.ranking.model import Fit
from engine.ranking.strength import Forecast
from engine.sessions import sessions_between
from tests.study_web_strength import FIRST, HARDER, LAST, compared, dated, record
from tests.test_ranking import card, judged_card, world  # noqa: F401 - the fixture


def web(found: dict, day: str | None) -> dict:
    """The card with three held-back years of real dates, and with an idea of this day."""
    found = {**found, "seen_through": "2020-12-31", "unseen": {**found["unseen"], "first_day": FIRST.isoformat(), "last_day": LAST.isoformat()}}
    return {**found, "idea": {"date": day, "dated": True, "source_years": None}} if day else found


def others(count=24) -> list[dict]:
    rng = np.random.default_rng(2)
    return [web(card(n, 2 + abs(rng.normal()), rng.normal(1.0), symbol=f"F{n}"), None) for n in range(10, 10 + count)]


def strengths(cards: list[dict], new=None) -> dict[str, tuple]:
    entries = [entry([c], None, new) for c in cards]
    forecast, fit = Forecast([e.pair for e in entries]), Fit([e.pair for e in entries])
    return {e.signal_id: (forecast.strength(i), fit.chance(i)) for i, e in enumerate(entries)}


def close(one, other) -> bool:
    return (one.expected, one.low, one.high) == pytest.approx((other.expected, other.low, other.high), rel=1e-9)


BEFORE, MIDDLE, AFTER = "2020-12-31", dated(0.5), LAST.isoformat()


def test_a_card_without_a_label_or_with_an_older_source_is_read_as_ever():
    for made in (card(1, 3.0, 2.0), judged_card(1, 3.0, 2.0), card(1, 3.0, None)):
        plain, own = entry([web(made, None)]), results(made)
        assert plain.finder == own[0] and plain.later == own[1] and plain.pair.teaches and plain.seen_by_source == 0
        assert entry([web(made, BEFORE)]).pair == plain.pair
    assert strengths([*others(), web(card(1), None)]) == strengths([*others(), web(card(1), BEFORE)])


@pytest.mark.parametrize("make", [card, judged_card])
@pytest.mark.parametrize("later_t", [2.0, -1.0])
def test_a_source_that_saw_it_all_makes_it_a_signal_without_held_back_years(make, later_t):
    made = make(1, 3.0, later_t)
    total = running_total(*results(made))
    searched = make(1, total.t, later_t)
    searched["measurements"]["usable_bars"] = round(total.years * YEAR)
    if "finder_result" in (searched["unseen"].get("judged") or {}):             # its result is the judgment's, its error that of the measurement
        searched["unseen"]["judged"]["finder_result"] = 0.05
    without = replace(entry([searched]).pair, later_t=None, later_years=0.0)
    for day in (AFTER, "2026-12-29"):
        pair = entry([web(made, day)]).pair
        assert (pair.finder_t, pair.finder_years) == pytest.approx((without.finder_t, without.finder_years)) and pair.later_t is None and pair.teaches
        rest = [entry([c]).pair for c in others()]
        one, other = (Forecast([*rest, p]) for p in (pair, without))
        assert close(one.strength(len(rest)), other.strength(len(rest))) and all(close(one.strength(i), other.strength(i)) for i in range(5))
    seen = {day: strengths([*others(), web(made, day)])["sig-0001"][0].expected for day in (BEFORE, MIDDLE, AFTER)}
    assert min(seen[BEFORE], seen[AFTER]) < seen[MIDDLE] < max(seen[BEFORE], seen[AFTER])
    assert (seen[AFTER] < seen[BEFORE]) == (later_t > 0)                        # it gets less for what went well, and pays less for what did not


def test_a_part_moves_with_its_share_of_the_trading_days():
    made = web(card(1, 3.0, 2.0), MIDDLE)
    e, days = entry([made]), sessions_between(FIRST, LAST)
    share = sum(d.isoformat() <= MIDDLE for d in days) / len(days)
    assert share == pytest.approx(0.5, abs=0.001) and e.seen_by_source == pytest.approx(3 * share)
    assert (e.finder.years, e.later.years) == pytest.approx((10 + 3 * share, 3 - 3 * share))
    assert e.finder.t * math.sqrt(e.finder.years) == pytest.approx(3 * math.sqrt(10) + share * 2 * math.sqrt(3))
    assert e.later.t * math.sqrt(e.later.years) == pytest.approx((1 - share) * 2 * math.sqrt(3))
    # where the days of the stretch are not known, all of it counts as seen
    for day in ("first_day", "last_day"):
        assert entry([{**made, "unseen": {**made["unseen"], day: None}}]).later is None


def test_the_shuffle_and_the_new_days_follow_the_same_date():
    values = {"sig-0001": Values([], np.zeros(0), np.zeros(0), shuffle=2.5)}
    pair = entry([web(card(1, 3.0, 2.0), AFTER)], values).pair
    assert pair.shuffle * math.sqrt(13) == pytest.approx(2.5 * math.sqrt(10) + 2 * math.sqrt(3))
    new = {"sig-0001": Result(1.0, 0.5, "2024-06-03", "2024-11-29")}
    for day, by_source, unseen in ((AFTER, 3.0, 0.5), ("2024-11-29", 3.5, None), (BEFORE, 0.0, 3.5)):
        e = entry([web(card(1, 3.0, 2.0), day)], None, new)
        assert e.seen_by_source == pytest.approx(by_source) and (e.later and e.later.years) == (unseen and pytest.approx(unseen))
        assert e.new_years == (0.5 if unseen else 0.0) and e.pair.teaches
    # an idea without a date has that of its registration, which can be the first of the new days
    first = entry([web(card(1, 3.0, 2.0), "2024-06-03")], None, new)
    assert first.new_years == pytest.approx(0.5 * (1 - 1 / 125), abs=0.001) and first.pair.teaches


def test_the_store_learns_nothing_from_years_a_source_had_seen():
    """What such a signal showed there changes neither the strength nor the chance of any other, nor the check of both."""
    def pairs(day, later_t):
        found = [web(card(n, 3.0, later_t, symbol=f"W{n}", run=f"web-{n}"), day) for n in range(40, 50)]
        return [entry([c]).pair for c in (*others(36), *found)]

    for day in (MIDDLE, AFTER):
        low, high = (pairs(day, t) for t in (-3.0, 5.0))
        (f, fit), (g, git) = ((Forecast(p), Fit(p)) for p in (low, high))
        assert all(f.strength(i) == g.strength(i) and fit.chance(i) == git.chance(i) for i in range(36))
        assert proof.strengths_on_the_store(f) == proof.strengths_on_the_store(g) and proof.on_the_store(fit) == proof.on_the_store(git)
        assert g.strength(40).expected > f.strength(40).expected and git.chance(40) > fit.chance(40)      # its own it does move
    undated = [Forecast(pairs(None, t)).strength(0).expected for t in (-3.0, 5.0)]
    assert undated[1] > undated[0] + 0.02                                       # without the date it did teach


def test_the_deduction_of_the_confirmation_is_in_no_strength():
    for make in (card, judged_card):
        for day in (None, BEFORE, MIDDLE, AFTER):
            plain = web(make(1, 3.0, 2.0), day)
            taken = {**plain, "unseen": {**plain["unseen"], "discount": {"d": 1.9, "seen_years": 3.0, "years": 3.0}}}
            assert confirmation(plain)["status"] == "confirmed" and confirmation(taken)["status"] == "unconfirmed"
            assert strengths([*others(), taken]) == strengths([*others(), plain])
            assert for_sessions.strengths([*others(), taken]) == for_sessions.strengths([*others(), plain])


def test_the_list_and_a_session_read_the_same_and_only_the_owner_is_told_why(world):  # noqa: F811
    for n, day in enumerate((None, BEFORE, MIDDLE, AFTER), 1):
        world.ledger.write_signal({k: v for k, v in web(card(n, 3.0, 2.0, symbol=f"F{n}"), day).items() if k != "signal_id"}, "def signal(data):\n    return 1\n")
    ids = [c["signal_id"] for c in world.ledger.signals()]
    found = listing.expected_strengths(world.inst, ids, cards_only=True)
    shown = for_sessions.strengths(world.ledger.signals())
    assert {sid: round(found[sid].expected, 3) for sid in ids} == {sid: shown[sid]["strength"] for sid in ids}
    assert {tuple(s) for s in shown.values()} == {("strength", "range_90")}
    assert shown[ids[0]] == shown[ids[1]] and shown[ids[1]]["strength"] > shown[ids[2]]["strength"] > shown[ids[3]]["strength"]
    text = "\n".join(listing.report(listing.ranking(world.inst, "curated", cards_only=True)))
    said = "The web source of its idea can have seen {} years of the test, and these count as searched."
    assert text.count("The web source of its idea") == 2 and said.format("1.5") in text and said.format("3.0") in text


def test_picks_of_a_source_that_saw_the_test_do_later_as_their_strength_says():
    """Made-up signals, three in ten real, as the ranking's own check makes them. What a source picked harder than we do stays a
    little too high (docs/ranking.md)."""
    ours = record(np.random.default_rng(0), 1.0)
    assert ours[2].sum() == 30 and ours[1][ours[2]].mean() < 0.3
    for bar, near in ((2.0, 0.06), (HARDER, 0.12)):
        found = compared(40, 1.0, bar=bar, seed=1)
        assert abs(found["with"]["off"][0]) < near, found
        assert found["without"]["off"][2] < -0.07 and found["without"]["off"][0] < 2 * found["with"]["off"][0], found
        assert found["without"]["beside ours"][0] < found["with"]["beside ours"][0], found


@pytest.mark.parametrize("ideas", [10, 93])
def test_the_best_of_a_sources_many_ideas_is_not_read_too_high(ideas):
    """The other way of making a record: a source that tries more ideas also finds more real ones. These may be read too low, and
    even undated they did no worse than ours at the same strength (docs/ranking.md)."""
    found = compared(40, 1.0, ideas, seed=1)
    assert found["with"]["off"][0] > -0.06 and found["with"]["expected"] < found["without"]["expected"], found
