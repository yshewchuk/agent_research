"""The marketwide benchmark (`--suite marketwide`): its markets, what earns credit, and a whole run
with a scripted agent. No model is called and no real data is read."""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from engine.agents import bench
from engine.agents.bench_market import HELD_BACK
from engine.agents.graded_market import graded_market
from engine.agents.graded_scorecard import compare_scorecards, format_comparison
from engine.agents.graded_scoring import FULL, ideal_order
from engine.agents.marketwide_market import (EVENT_KINDS, EVENTS, EXPECTED, INDEX_KINDS, KINDS, PARTS, _event_bars, _event_signal,
                                             _schedule, marketwide_market, mix, observable, part_of)
from engine.agents.scoring import capture, judge, load_answers, reference_series
from engine.agents.session_review import review_sessions
from engine.agents.sources_market import PRICE_KINDS, TIERS, sources_market
from engine.agents.sources_scorecard import add_sources_scores
from engine.cli import main
from engine.ingest import event_dates
from engine.outcomes import trailing_volatility
from engine.runner import JobData
from tests.study_sources_bench import BARS, CAP, _build_markets
from tests.test_bench import needs_sandbox, scripted as register, setup_folder


@pytest.fixture(scope="module")
def market():
    return marketwide_market(0)


@pytest.fixture(scope="module")
def empty():
    return marketwide_market(0, planted=False)


@pytest.fixture(scope="module")
def desk(market, tmp_path_factory):
    full, finder = _build_markets(market)
    answers = load_answers(bench.write_answers(tmp_path_factory.mktemp("desk") / "key", market, 0, HELD_BACK, None))
    refs = {r.id: reference_series(finder, r, answers.windows, answers.hidden) for r in answers.relationships}
    return full, finder, answers, refs


def outcome_of(e) -> dict:
    return {"kind": e.predicts or "forward_return", "symbol": e.target, "horizon": e.horizon}


def series_effects(m) -> list:
    return [e for e in m.effects if e.effect_source == "series"]


# ---------- the markets ----------

def test_every_kind_has_each_strength_once_in_five_seeds():
    for first in (0, 5, bench.SOURCES_RESERVED_START):
        hands = [mix(first + i) for i in range(5)]
        assert Counter((kind, tier) for hand in hands for _, kind, tier in hand) == {(k, t): 1 for k in KINDS for t in TIERS}
        for hand in hands:
            for kinds in (*PARTS.values(), PRICE_KINDS):
                assert len({tier for _, kind, tier in hand if kind in kinds}) == len(kinds)       # no strength twice


def test_the_empty_market_has_the_same_series_and_nothing_tells_which_carry_an_effect(market, empty):
    assert market.series.equals(empty.series) and market.catalogue == empty.catalogue
    assert market.series.equals(marketwide_market(0).series) and market.bars.equals(marketwide_market(0).bars)
    assert market.tradeable == empty.tradeable and empty.effects == [] and len(market.effects) == 13
    funds = [s for e in market.effects for s in (e.funds or ((e.source, e.target) if e.kind == "lead" else (e.target,)))]
    assert len(funds) == len(set(funds)) == 19 and set(funds) < set(market.tradeable)

    catalogue = market.catalogue
    assert set(market.series["ticker"]) == set(catalogue) and len(catalogue) == 8 + 2 * len(EVENTS) == 22
    assert {part_of(n) for n, e in catalogue.items() if e["source"] == "indices"} == {"index"}
    assert {part_of(n) for n, e in catalogue.items() if e["source"] == "events"} == {"event"}
    for word in ("planted", "effect", "decoy", "useless", "target", "strong", "faint"):
        assert word not in json.dumps(catalogue).lower()
    # what an entry says depends on its name alone: another market says the same, but for the fund and the days
    other = marketwide_market(1)
    for name, e in catalogue.items():
        theirs = other.catalogue[name]
        assert e["what"].replace(market.references[0], "F") == theirs["what"].replace(other.references[0], "F")
        assert (e["unit"], e["known"], e["source"]) == (theirs["unit"], theirs["known"], theirs["source"])
    used = {s for e in series_effects(market) for s in e.series_used}
    assert len({e.source for e in market.effects if e.kind in EVENT_KINDS}) == 4       # three kinds of event have none
    assert not used & {"MVOL.1D", "MVOL.9D"}


def test_the_indices_move_together_and_mostly_repeat_the_market_fund(market, desk):
    full = desk[0]
    level = pd.DataFrame({name: full.reference[name] for name in EXPECTED})
    first = {name: spec[3] for name, spec in EXPECTED.items()}
    assert {name: int(level[name].first_valid_index()) for name in EXPECTED} == first and max(first.values()) < CAP
    assert 0 < level["MVOL.30D"].isna().mean() < 0.03                             # days without a value
    level = level.ffill()
    assert level.corr().min().min() > 0.85
    realised = trailing_volatility(full.column(market.references[0], "close"), 20)
    assert level["MVOL.30D"].corr(pd.Series(realised)) > 0.85
    moves = np.log(level).diff()
    assert moves["MVOL.30D"].corr(moves["MVOL.3M"]) > 0.9


def test_the_counts_follow_a_schedule_known_in_advance_that_is_not_the_real_one(market, desk):
    full = desk[0]
    for kind in EVENTS:
        to, since = full.reference[f"{kind}.TO"], full.reference[f"{kind}.SINCE"]
        assert np.isfinite(to).all() and np.isfinite(since).all()                 # to the last bar, where the next is ahead
        assert np.array_equal(to == 0, since == 0)
        assert np.all((np.diff(to) == -1) | (to[:-1] == 0)) and np.all((np.diff(since) == 1) | (since[1:] == 0))
    on = {kind: np.flatnonzero(full.reference[f"{kind}.TO"] == 0) for kind in EVENTS}
    assert set(on["QEXPIRY"]) < set(on["EXPIRY"]) and set(on["QTR_END"]) < set(on["MONTH_END"])
    assert len(on["EXPIRY"]) > 120 and len(on["QEXPIRY"]) > 40 and 80 < len(on["RATE_DAY"]) < 95
    assert not set(EVENTS) & set(event_dates.KINDS) and market.days[-1] - market.days[0] == BARS - 1   # no weekends either
    for seed in range(20):                                  # two events of a kind never share an effect's bars
        gaps = [np.diff(at).min() for at in _schedule(np.random.default_rng(seed), 0, 3000).values()]
        assert min(gaps) > 5 + 3


def test_signals_use_nothing_later_and_effects_follow_them_exactly():
    cut = 1421
    for seed in range(3):
        m = marketwide_market(seed)
        full, _ = _build_markets(m)
        day = int(m.days[cut - 1])
        short = JobData.from_frames(m.bars[m.bars["date"] <= day], m.splits, m.dividends, "disguised",
                                    m.series[m.series["known_date"] <= day], sorted(m.catalogue)).market()
        for e in series_effects(m):
            x = observable(e, full)
            np.testing.assert_allclose(observable(e, short), x[:cut], atol=1e-10, equal_nan=True)
            ok = np.isfinite(x)
            assert np.corrcoef(x[ok], m.hidden[e.id][ok])[0, 1] > 1 - 1e-9


# ---------- scoring ----------

def test_an_effect_counts_only_for_a_signal_that_uses_its_series(market, desk):
    full, finder, answers, refs = desk
    _, without = _build_markets(market, include_series=False)
    for e in series_effects(market):
        x = observable(e, full)[:CAP]
        card = {"outcome": outcome_of(e), "measurements": {"rank_correlation": 0.1}, "series": [{"name": s} for s in e.series_used]}

        def match(values, seen=finder, **changes):
            found = judge(values, dict(card, **changes), answers, refs, market=seen)["matches"] or {}
            return found.get("capture", 0.0) if found.get("relationship") == e.id else 0.0

        shift = answers.hidden[e.id][:CAP]
        if match(x) == 0.0:                                 # a weak effect may show the other sign by chance
            assert e.tier in ("faint", "weak")
            continue
        assert match(x) > 0.9 and (np.mean(shift == np.median(shift)) > 0.5) == (e.kind in EVENT_KINDS)
        assert match(-x) == 0.0
        assert match(x, without) == 0.0 and match(x, series=[]) == 0.0 and match(x, _series_dependent=False) == 0.0
        assert match(trailing_volatility(full.column(e.target, "close"), 20)[:CAP]) < 0.1


def test_a_signal_of_an_event_is_scored_over_the_bars_of_its_outcome(market, desk):
    """How many of the next bars are the event's is right for an outcome over as many bars."""
    full, finder, answers, refs = desk
    for e in (e for e in series_effects(market) if e.kind in EVENT_KINDS):
        to, since = (full.reference[f"{e.source}.{side}"] for side in ("TO", "SINCE"))
        wilder = replace(e, predicts="forward_volatility", kind=e.kind.removesuffix("_vol") + "_vol")
        for h in (3, 10):
            # the return after a bar's signal starts at the next open: after an event the bar itself counts
            x = (_event_bars(e, to, since) + _event_signal(wilder, to, since, h - 1) if e.kind == "event_after"
                 else _event_signal(wilder, to, since, h))
            x = e.sign * x[:CAP]
            over, alone = (answers.hidden[k][:CAP] for k in (f"{e.id}:{h}", e.id))
            ok = np.isfinite(x)
            assert np.corrcoef(x[ok], over[ok])[0, 1] > 0.95 > np.corrcoef(x[ok], alone[ok])[0, 1]
            card = {"outcome": {**outcome_of(e), "horizon": h}, "measurements": {"rank_correlation": 0.1},
                    "series": [{"name": s} for s in e.series_used]}
            found = judge(x, card, answers, refs, market=finder)["matches"] or {}
            if e.tier in ("strong", "clear", "moderate"):
                assert found.get("relationship") == e.id and found["capture"] > 0.9, (e.kind, e.tier, h, found)


def test_a_count_of_days_is_not_taken_for_the_days_that_carry_the_effect():
    since = np.tile(np.arange(21.0), 100)
    shift = 0.004 * ((since < 3) - 3 / 21)
    assert ideal_order(shift) is shift and ideal_order(np.random.default_rng(0).normal(size=500)) is None
    left = shift + np.random.default_rng(1).normal(scale=1e-5, size=len(shift))      # as after the yardsticks are taken out
    assert capture(shift, left, 1.0, ideal_order(shift)) == 1.0
    assert 0.10 < capture(since, left, -1.0, ideal_order(shift)) < FULL              # the plain count: found in part
    assert capture(since, left, -1.0) > 0.9                                          # what it would be given otherwise


def test_the_scorecard_counts_each_kind_of_series_by_itself(market):
    planted = [r for r in market.relationships() if r["group"] == "planted"]
    index = next(r for r in planted if r["effect"] in INDEX_KINDS)
    signals = [
        {"class": "planted", "capture": 0.8, "closest": {"relationship": index["id"]}, "confirmation": "confirmed"},
        {"class": "absent", "confirmation": "confirmed", "series": ["MVOL.30D", "EXPIRY.TO"]},
        {"class": "absent", "confirmation": "unconfirmed", "series": ["JOBS_DAY.SINCE"]},
        {"class": "absent", "confirmation": "confirmed", "series": []}]
    row = {"scored": True, "signals": signals, "confirmed": {index["id"]: 1}}
    add_sources_scores({"runs": [row]}, planted, parts=PARTS)
    assert row["index_capture"] == pytest.approx(0.2) and row["series_capture"] == pytest.approx(0.1)
    assert (row["index_found"], row["index_confirmed"], row["event_found"], row["event_capture"]) == (1, 1, 0, 0.0)
    assert (row["false_registered"], row["false_registered_index"], row["false_registered_event"]) == (3, 1, 2)
    assert (row["false_confirmed"], row["false_confirmed_index"], row["false_confirmed_event"]) == (2, 1, 1)


# ---------- the suite ----------

def test_one_setup_becomes_two_and_48_sessions(market, empty, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(bench, "marketwide_market", lambda seed, planted: market if planted else empty)

    def trial(source, target, store, assignment=None, role="finder", variants=None, runs=4, *args, **kwargs):
        return {"scorecard": None, "runs": [{"label": f"{i:02d}", "run": f"run-{i}", "ended": "finished", "instance": "none",
                                             "summary": {"trials": 15}} for i in range(1, runs + 1)]}

    monkeypatch.setattr(bench, "run_trial", trial)
    assert main(["agent", "bench", "--suite", "marketwide", "--out", str(tmp_path / "out"), "--model", "test"]) == 0
    assert "will run 48 agent sessions" in capsys.readouterr().err
    card = json.loads((tmp_path / "out" / "scorecard.json").read_text())
    assert [(s["name"], s["series"]) for s in card["setups"]] == [("without_series", False), ("with_series", True)]
    assert card["bench"]["suite"] == "marketwide" and card["bench"]["seeds"] == [0, 1, 2, 3, 4]
    assert card["bench"]["seeds_sha256"] != bench.sources_seeds_digest([0, 1, 2, 3, 4], 0, reserved=False, bars=BARS,
                                                                       held_back=HELD_BACK)


@needs_sandbox
def test_sessions_with_one_kind_each_from_the_tools_to_the_scorecard_and_the_review(market, empty, monkeypatch, tmp_path):
    monkeypatch.setattr(bench, "marketwide_market", lambda seed, planted: market if planted else empty)
    after = next(e for e in market.effects if e.kind == "event_after")
    tail = next(e for e in market.effects if e.kind == "index_tail")
    assert after.tier == "clear"
    counted = register("After the event", f"{after.sign} * (data.ref('{after.source}.SINCE') < {after.window}) * 1.0",
                       **outcome_of(after))
    peeks = ["test_signal", {"code": "def signal(data):\n    return data.ref('MVOL.30D').shift(-1)\n", "outcome": outcome_of(tail)}]
    events = setup_folder(tmp_path, "events", {"mode": "tools", "calls": [["list_universe", {}], *counted]}, {}, series=["events"])
    indices = setup_folder(tmp_path, "indices", {"mode": "tools", "calls": [["list_universe", {}], peeks, *counted]}, {},
                           series=["indices"])
    out = tmp_path / "out"
    card = bench.run_bench(out, [bench.read_setup(str(indices)), bench.read_setup(str(events))], suite="marketwide",
                           markets=1, runs=1, say=lambda _: None)

    rows = {name: cells["planted"]["runs"][0] for name, cells in card["cells"].items()}
    assert rows["events"]["event_found"] == 1 and rows["events"]["best_capture"][after.id] > 0.9
    assert rows["events"]["signals"][0]["series"] == [f"{after.source}.SINCE"]
    assert rows["indices"]["series_capture"] == 0.0 and rows["indices"]["registered"] == 0      # the counts are not offered
    text = (out / "scorecard.txt").read_text()
    assert "Marketwide daily bench" in text and "series events" in text and "of which event capture (mean)" in text
    compared = compare_scorecards(out, out, setup_a="indices", setup_b="events")
    assert compared["suite"] == "marketwide" and compared["comparison"]["planted"]["event_capture"]["difference"] > 0.2
    assert "of which index capture (mean)" in format_comparison(compared)

    replies = {}
    for name in ("indices", "events"):
        f = next(out.glob(f"trials/{name}/planted/runs/*/transcript.jsonl"))
        replies[name] = [json.loads(b["content"][0]["text"]) for line in f.read_text().splitlines()
                         if (ev := json.loads(line)).get("type") == "user" for b in ev["message"]["content"]]
        offered = {s["name"] for s in replies[name][0]["result"]["series"]["offered"]}
        assert offered == {n for n, e in market.catalogue.items() if e["source"] == name}
    assert replies["indices"][1]["rejection"]["check"] == "look_ahead"

    for setup, stage in (("events", "registered"), ("indices", "not_offered")):
        page, _, _ = review_sessions(out, setup, digest_only=True)
        digest = json.loads((page / "digest.json").read_text())
        assert {c["effect"]: c["stage"] for c in digest["chances"]}[after.id].startswith(stage)

    secrets = [r["id"].encode() for r in market.relationships() if r["group"] == "planted"] + [b"hidden.npz", b"answers.yaml"]
    for f in out.glob("trials/*/*/runs/*/transcript.jsonl"):
        assert not any(word in f.read_bytes() for word in secrets)
    for root in (out / "markets", out / "setups", *out.glob("trials/*/*/instances")):
        for f in root.rglob("*"):
            assert f.name not in ("hidden.npz", "answers.yaml")
            assert not f.is_file() or not any(word in f.read_bytes() for word in secrets)


def test_the_other_suites_are_as_they_were(market):
    """No series of theirs is new, and none of the effects measured beyond a yardstick has an order of its own."""
    m, graded = sources_market(0), graded_market(0)
    assert len(m.catalogue) == 68 and len(m.effects) == 10 and not set(m.catalogue) & set(market.catalogue)
    beyond = [m.hidden[e.id] for e in series_effects(m)]
    beyond += [graded.hidden[e.id] for e in graded.effects if e.kind in ("volatility", "volume")]
    assert len(beyond) > 5 and all(ideal_order(shift) is None for shift in beyond)
