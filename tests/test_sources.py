"""Where an idea came from: what counts as a date, and what it takes off a signal's result and a strategy's test."""
import copy
import dataclasses
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from engine.config import ConfigError
from engine.confirmation import ADDED, DISCOUNTED, RANGE_INCLUDES_ZERO, confirmation, refusal
from engine.gates import INSUFFICIENT, NOT_RELEASED, TESTED, claims, declines, edge, evidence, render, steady
from engine.gates.jobs import Judge
from engine.gates.outlook import holdout_bar
from engine.gates.settings import resolve_settings
from engine.heldback import STANDARD_ERRORS
from engine.recheck import report
from engine.sources import checked, discount, discount_factor, idea_behind, label, pages_in_question, read_web, take_origin
from engine.tools.common import Inputs, Rejected
from tests.stores import set_config
from tests.study_source_discount import shares
from tests.test_evaluator_verdicts import FAST, check, good, run

TODAY = "2026-12-28"
PAGE = "https://www.example.org/momentum/"
TEXT = "**By A. Writer** — March 3, 2011\n\nWe use data from 1990–2009 and find ..."
SOURCE = {"url": "http://example.org/momentum", "title": "Momentum", "published": "2011-03-03", "date_quote": "march 3, 2011"}


def web(text=TEXT, url=PAGE, opened=True, prompt="When was it published?"):
    return {"searches": [], "pages": [{"url": url, "time": "t", "opened": opened, "asked": prompt, "text": text}]}


def one(change=None, **seen) -> dict:
    source, = checked([{**SOURCE, **(change or {})}], web(**seen), TODAY)
    return source


# ---------- what counts as a date ----------

@pytest.mark.parametrize("change, date", [
    ({}, "2011-03-03"), ({"published": "2011-03"}, "2011-03-31"), ({"published": "2011"}, "2011-12-31"),
    ({"published": "2011-04-03"}, "2011-12-31"),                # the words show the year and not this month
    ({"date_quote": "A. Writer - March 3, 2011"}, "2011-03-03")])
def test_a_date_that_the_page_shows_counts_to_its_end(change, date):
    found = one(change)
    assert (found["date"], found["dated"], found["opened"]) == (date, True, True) and "undated_because" not in found


@pytest.mark.parametrize("change, seen, why", [
    ({}, dict(url="https://example.org/other"), "not opened"), ({}, dict(opened=False), "not opened"),
    ({"published": None}, {}, "no date was given"), ({"date_quote": None}, {}, "not in what the page tool returned"),
    ({"date_quote": "March 4, 2011"}, {}, "not in what the page tool returned"),
    ({"published": "2010-03-03"}, {}, "do not hold its year"),
    ({"date_quote": "By A. Writer"}, {}, "do not hold its year"),
    ({"published": "2031", "date_quote": "2031"}, dict(text="see you in 2031"), "in the future"),
    # words that the session put into its own question prove nothing when the tool repeats them
    ({}, dict(prompt="Is it from March 3, 2011?"), "not in what the page tool returned")])
def test_any_other_source_counts_as_seen_up_to_today(change, seen, why):
    found = one(change, **seen)
    assert found["date"] == TODAY and not found["dated"] and why in found["undated_because"]


def test_the_years_of_data_count_only_when_the_page_shows_them():
    years = {"data_from": 1990, "data_to": 2009, "data_quote": "data from 1990-2009"}
    assert one(years)["source_years"] == 20
    for change in ({"data_quote": None}, {"data_from": 1980}, {"data_from": None}, {"data_quote": "data from 1980-2009", "data_from": 1980}):
        assert one({**years, **change})["source_years"] is None


def test_the_transcript_is_read_as_it_is_written(tmp_path):
    def call(i, name, asked):
        return {"type": "assistant", "received": f"a{i}", "message": {"content": [{"type": "tool_use", "id": str(i), "name": name, "input": asked}]}}

    def back(i, content, result=None, **more):
        return {"type": "user", "received": f"b{i}", "message": {"content": [{"type": "tool_result", "tool_use_id": str(i), "content": content, **more}]},
                "tool_use_result": result}

    events = [call(1, "WebSearch", {"query": "q"}), back(1, "Links", {"results": [{"content": [{"title": "t", "url": PAGE}]}, "said"]}),
              call(2, "WebFetch", {"url": PAGE, "prompt": "p"}), back(2, [{"type": "text", "text": TEXT}], {"code": 200}),
              call(3, "WebFetch", {"url": "https://a.org/moved", "prompt": "p"}), back(3, "REDIRECT DETECTED", {"code": 301}),
              call(4, "WebFetch", {"url": "https://a.org/closed", "prompt": "p"}), back(4, "denied", "Error: denied", is_error=True),
              call(5, "mcp__research__test_signal", {"code": "WebFetch"}), back(5, "x", {"code": 200}),
              call(6, "WebFetch", {"url": "https://a.org/late", "prompt": "p"})]
    file = tmp_path / "transcript.jsonl"
    file.write_text("\n".join(json.dumps(e) for e in events) + '\n{"type": "user", "mess')
    found = read_web(file)
    assert found["searches"] == [{"query": "q", "time": "b1", "links": [PAGE]}]
    assert [(p["url"], p["opened"], p["time"]) for p in found["pages"]] == [
        (PAGE, True, "b2"), ("https://a.org/moved", False, "b3"), ("https://a.org/closed", False, "b4"), ("https://a.org/late", False, "a6")]
    assert found["pages"][0]["text"] == TEXT and read_web(tmp_path / "none") == {"searches": [], "pages": []}


@pytest.mark.parametrize("args, said", [
    ({}, "origin is required"), ({"origin": "mine"}, "origin is required"), ({"origin": "known_work"}, "known_work"),
    ({"origin": "web_source"}, "web_sources is required"), ({"origin": "web_source", "web_sources": [{"url": PAGE}]}, "title is required"),
    ({"origin": "own_idea", "web_sources": [{**SOURCE, "published": "March 2011"}]}, "YYYY-MM-DD"),
    ({"origin": "own_idea", "web_sources": [{**SOURCE, "published": "2011-13"}]}, "YYYY-MM-DD"),
    # a zero is no month and no day, and not the same as leaving them out
    *(({"origin": "own_idea", "web_sources": [{**SOURCE, "published": zero}]}, "YYYY-MM-DD") for zero in ("2011-00", "2011-03-00", "2011-00-03")),
    ({"origin": "own_idea", "web_sources": [{**SOURCE, "data_from": "1990"}]}, "must be a year"),
    ({"origin": "own_idea", "web_sources": [{**SOURCE, "author": "x"}]}, "unknown field"), ({"origin": "own_idea", "web_sources": "x"}, "must be a list")])
def test_a_wrong_answer_is_explained(args, said):
    inp = Inputs(args, "origin", "known_work", "web_sources")
    take_origin(inp, args)
    with pytest.raises(Rejected, match=said):
        inp.check()


def test_only_a_known_work_without_a_page_is_asked_about():
    def asked(pages=(("https://example.org/a", True), ("http://www.example.org/a/", True), ("https://example.org/b", False)), **args):
        inp = Inputs(args, "origin", "known_work", "web_sources", "no_page_about_it")
        origin = take_origin(inp, args)
        inp.check()
        return pages_in_question(origin, {"pages": [{"url": url, "opened": opened} for url, opened in pages]})

    known = {"origin": "known_work", "known_work": "A paper"}
    question = asked(**known)                                  # one page opened twice, and one that could not be opened
    assert question.startswith("This session opened 1 page(s) before this call: http://www.example.org/a/.")
    assert asked(**known, no_page_about_it=False) == question
    for args in ({**known, "no_page_about_it": True}, {**known, "web_sources": [SOURCE]}, {"origin": "own_idea"}, {**known, "pages": ()}):
        assert asked(**args) is None
    with pytest.raises(Rejected, match="no_page_about_it must be true or false"):
        asked(**known, no_page_about_it="yes")


def test_a_known_work_or_an_own_idea_has_no_date():
    for args in ({"origin": "own_idea"}, {"origin": "known_work", "known_work": "A paper"}):
        inp = Inputs(args, "origin", "known_work", "web_sources")
        origin = take_origin(inp, args)
        inp.check()
        assert label(checked(origin["sources"], web(), TODAY)) is None


# ---------- the date of an idea ----------

def test_the_latest_source_dates_an_idea_and_a_strategy_takes_the_latest_of_all():
    old, late = one(), one({"published": "2011", "data_from": 1990, "data_to": 2009, "data_quote": "1990-2009"})
    assert label([]) is None and label([old])["date"] == "2011-03-03"
    assert label([old, late]) == {"date": "2011-12-31", "dated": True, "source_years": 20, "from": SOURCE["url"]}
    # as late, and with fewer years behind it: the one that takes more off
    assert label([late, {**late, "source_years": None}])["source_years"] is None
    assert idea_behind({}, [{}, {}]) is None
    assert idea_behind({"idea": label([old])}, [{}, {"idea": label([late])}])["date"] == "2011-12-31"
    assert idea_behind({"idea": label([late])}, [{"idea": label([old])}, {}])["date"] == "2011-12-31"


def test_the_deduction():
    idea = {"date": "2011-12-31", "dated": True, "source_years": None}
    assert discount(idea, 0, 504, 2)["d"] == 0
    assert discount(idea, 504, 504, 2)["d"] == pytest.approx(2 * 2 / math.sqrt(10 * 2))
    assert discount({**idea, "source_years": 20.0}, 252, 504, 2)["d"] == pytest.approx(2 * 1 / math.sqrt(20 * 2))
    assert discount(idea, 504, 504, 1)["d"] == pytest.approx(2 / math.sqrt(10 * 2))
    # a source that says it had less data than the years it saw had at least those
    short = discount({**idea, "source_years": 1.0}, 756, 1512, 2)
    assert short["source_years"] == 3 and short["d"] == pytest.approx(2 * 3 / math.sqrt(3 * 6))


def test_the_factor_is_one_setting(calibration_instance):
    assert discount_factor(calibration_instance) == 2
    set_config(calibration_instance, "agents", source_discount=0)
    assert discount_factor(calibration_instance) == 0
    for bad in (-1, "2", True, float("inf"), float("nan")):
        set_config(calibration_instance, "agents", source_discount=bad)
        with pytest.raises(ConfigError, match="source_discount"):
            discount_factor(calibration_instance)


# ---------- signals ----------

def card(centre: float, error: float, sign=1, d=None, claim="order", group=False, recheck=False, clip=False, beyond=False) -> dict:
    span = sorted((sign * (centre - STANDARD_ERRORS * error), sign * (centre + STANDARD_ERRORS * error)))
    if clip:
        span = [max(-1.0, span[0]), min(1.0, span[1])]
    judged = {"range_90": span, "result_less_lean": sign * centre}
    if beyond:                                   # volatility and volume: judged on what is left beyond the baseline
        judged.update(statistic=ADDED, finder_result=sign * 0.1)
    outcome = {"kind": "forward_return", **({"claim": "payoff"} if claim == "payoff" else {}), **({"group": ["A", "B", "C"], "symbol": "group"} if group else {})}
    own = {"high_low": {"mean_difference": sign * 0.1}, "rank_correlation": sign * 0.1}
    unseen = {"judged": judged}
    if group:                                    # judged on its own measurement: it has no `judged` block
        unseen = {"measurements": {"rank_correlation": sign * centre, "rank_correlation_range_90": span}}
    if recheck:
        unseen = {"measurements": {"rank_correlation": sign * 0.1, "rank_correlation_range_90": [-1, 1]}}
    if d is not None:
        unseen["discount"] = {"d": d}
    return {"outcome": outcome, "measurements": own, "unseen": unseen, **({"rechecks": [{"rule": 2, "judged": judged}]} if recheck else {})}


@pytest.mark.parametrize("more", [{}, dict(claim="payoff"), dict(group=True), dict(recheck=True), dict(sign=-1), dict(clip=True), dict(beyond=True, sign=-1),
                                  dict(group=True, clip=True), dict(group=True, clip=True, sign=-1)])
def test_a_signal_is_confirmed_when_its_range_stays_clear_after_the_deduction(more):
    """The rule in one place: t less d still beyond the end of the 90% range, for every claim and kind of signal."""
    for t in (1.0, 1.7, 2.0, 2.5, 4.0):
        c = 0.2 * t if not more.get("clip") else 0.9
        error = c / t
        plain = confirmation(card(c, error, **more))
        assert (plain["status"] == "confirmed") == (t > STANDARD_ERRORS)
        assert confirmation(card(c, error, d=0.0, **more)) == plain
        for d in (0.2, 0.6, 1.0, 5.0):
            found = confirmation(card(c, error, d=d, **more))
            assert (found["status"] == "confirmed") == (t - d > STANDARD_ERRORS), (t, d)
            assert found["reason"] == (None if t - d > STANDARD_ERRORS else DISCOUNTED if t > STANDARD_ERRORS else RANGE_INCLUDES_ZERO)


def test_what_a_developer_is_told_of_it():
    said = refusal("sig-0001", confirmation(card(0.2, 0.1, d=1.0)))
    assert DISCOUNTED in said and "did not hold" not in said


def test_the_recheck_says_what_was_taken_off():
    judged = {"statistic": "rank_correlation", "result": 0.2, "result_less_lean": 0.2, "range_90": [0.05, 0.35], "rule": 2}
    row = {"signal_id": "sig-0001", "title": "t", "duplicate_of": None, "before": "confirmed", "after": f"unconfirmed ({DISCOUNTED})", "judged": judged}
    with_, without = (" ".join(report(iter([{**row, "discount": d}]), "curated", False)) for d in ({"d": 0.8}, None))
    assert "0.05 to 0.35, less 0.80 standard errors for its web source" in with_ and "0.05 to 0.35." in without


# ---------- the final test ----------

@pytest.fixture(scope="module")
def tested():
    inputs, subject = good()
    return inputs, subject, run(subject, inputs)[0]


def test_the_strategy_test_is_judged_after_the_deduction(tested):
    inputs, subject, plain = tested
    numbers = check(plain, "holdout", "edge_t")["numbers"]
    margin = numbers["t"] - numbers["bar"]
    for d, seen, clears in ((margin - 0.01, 252, True), (margin + 0.01, 252, False), (0.1, 504, True)):
        # so low a floor lets the strategy reach the test
        settings = {**FAST, "evidence": {**FAST["evidence"], "threshold": 0.0}}
        found, _ = run(dataclasses.replace(subject, discount=d, seen_bars=seen), inputs, settings=settings)
        after = check(found, "holdout", "edge_t")
        assert found.verdict == TESTED and after["numbers"]["clears_bar"] is clears, render(found)
        assert after["numbers"]["t"] == numbers["t"] and after["numbers"]["bar"] == pytest.approx(numbers["bar"] + d)
        assert "its web source can have seen" in after["rule"]
        assert set(found.figures) == {"development", "holdout", "holdout_seen"} | ({"holdout_after"} if seen < 504 else set())
        whole, part = found.figures["holdout"]["difference"], found.figures["holdout_seen"]["difference"]
        if seen == 504:
            assert part["edge_t"] == pytest.approx(whole["edge_t"]) and part["yearly_return"] == pytest.approx(whole["yearly_return"])
        else:
            rest = found.figures["holdout_after"]["difference"]
            # every year stays in the test, and the two parts make up the whole
            assert (251 * part["annual_edge"] + 252 * rest["annual_edge"]) / 503 == pytest.approx(whole["annual_edge"])


def test_the_evidence_check_asks_for_the_same_bar(tested):
    inputs, subject, plain = tested
    share = check(plain, "evidence", "edge_shows")["numbers"]["share"]
    found, _ = run(dataclasses.replace(subject, discount=1.0, seen_bars=504), inputs, release=None)
    numbers = check(found, "evidence", "edge_shows")["numbers"]
    assert numbers["share"] < share and found.verdict in (NOT_RELEASED, INSUFFICIENT)
    assert numbers["bar"] == pytest.approx(check(plain, "evidence", "edge_shows")["numbers"]["bar"] + 1)


@pytest.mark.parametrize("claim", ["return", "return, quick search", "lower_risk", "steady_growth", "falling_markets"])
def test_the_length_that_would_be_enough_is_searched_with_the_deduction_of_each_length(monkeypatch, claim):
    """A longer test holds the same seen bars, so less is taken off it (engine/sources.py)."""
    settings, bars, seen, idea = resolve_settings({}), 504, 504, {"date": "2020-12-31", "dated": True, "source_years": 9.0}
    looked = {}

    def passing(length, bar):                    # a result that grows with the root of the length, without noise
        looked[length] = bar
        return 1.0 if 0.05 * math.sqrt(length) >= bar else 0.0

    monkeypatch.setattr(edge, "evidence_share", lambda _edge, length, bar, **_: passing(length + 1, bar))
    monkeypatch.setitem(evidence.__globals__, "evidence_share", edge.evidence_share)
    monkeypatch.setattr(claims, "_shrunk", lambda *_: None)
    monkeypatch.setattr(claims, "_share_passing", lambda _c, _shrunk, length, bar, *_: passing(length + 1, bar))
    monkeypatch.setattr(declines.Declines, "_share_passing", lambda _self, length, bar, _samples: passing(length + 1, bar))
    monkeypatch.setattr(steady.Steady, "_share_passing", lambda _self, months, bar, _samples: passing(months * steady.MONTH, bar))
    kind = {"lower_risk": claims.Comparison, "steady_growth": steady.Steady, "falling_markets": declines.Declines}.get(claim)

    def look(d):
        looked.clear()
        if kind is None:
            some = edge.Edge(np.array([0.01, 0.0, 0.02]), 10, 252)
            flat = SimpleNamespace(interval="1d", fills=[], equity=[1.0])
            return evidence(some, flat, bars, 0, settings, quick_search="quick" in claim, discount=d)["edge_shows"]
        found = object.__new__(kind)
        for name, value in {"settings": settings, "block": 10, "months": SimpleNamespace(block=3)}.items():
            object.__setattr__(found, name, value)
        return Judge(claim, settings, "SPY", 1.0).evidence(found, bars, holdout_bar(0, settings, d)[0], d)

    bar = holdout_bar(0, settings)[0]
    plain, d = look(0.0), discount(idea, seen, bars, 2)["d"]
    assert not plain["passed"] and set(looked.values()) == {bar} == {plain["bar"]}      # one bar for every length
    found = look(d)
    assert found["bar"] == pytest.approx(bar + d) and not found["passed"] and len(looked) > 5
    needed = next(n for n in range(bars, 9999) if 0.05 * math.sqrt(n) >= bar + discount(idea, seen, n, 2)["d"])
    fixed = math.ceil(((bar + d) / 0.05) ** 2)
    assert needed <= found["holdout_bars_needed"] <= needed * 1.06 + steady.MONTH < 0.8 * fixed
    if claim != "steady_growth":                 # whose lengths are whole months
        assert all(asked_for == pytest.approx(bar + discount(idea, seen, n, 2)["d"]) for n, asked_for in looked.items())


def test_without_a_deduction_the_report_is_the_same_to_the_letter(tested):
    inputs, subject, plain = tested
    again, _ = run(dataclasses.replace(subject, discount=0.0, seen_bars=0), inputs)
    assert render(again) == render(plain) and copy.deepcopy(again.figures) == plain.figures
    assert "web source" not in render(plain)


# ---------- on made-up markets with nothing to find (more in tests/study_source_discount.py) ----------

@pytest.mark.parametrize("part, years, test, often", [("signals", 2, "confirmed", 0.15), ("strategies", 3, "bar 1", 0.30)])
def test_what_a_source_picked_from_noise_passes_no_more_often_than_on_unseen_years(part, years, test, often):
    found = shares(part, rules=(93,), behind=(9,), years=years, markets=200, workers=1)
    without, with_ = found[93, 9, "all", True, test]
    unseen, same = found[93, 9, "none", True, test]
    assert without > often and unseen == same < 0.16 and with_ < unseen + 0.04
    assert found[93, 9, "half", True, test][1] < unseen + 0.04
