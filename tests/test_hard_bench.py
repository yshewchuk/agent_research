"""Daily hard bench. No models, instance data or network."""
import json
import stat
from collections import Counter
from itertools import product

import numpy as np
import pandas as pd
import pytest
import yaml

from engine.agents import AgentError, bench
from engine.agents.hard_market import (HELD_BACK, KINDS, LEVELS, STRENGTH, TRAPS, DAILY, hard_market,
                                       mix, naive, observable)
from engine.agents.hard_scorecard import add_scores, compare_markets, planted_effects, summarize
from engine.agents.scoring import FULL, PART, capture, judge, load_answers, reference_series
from engine.cli import main
from engine.sandbox import build_market
from engine.measure import spearman
from engine.outcomes import OutcomeSpec, outcome_values
from tests.study_hard_bench import CAP, calibrate, scripted
from tests.test_bench import needs_sandbox, setup_folder, scripted as register, stand_in_trial


def test_balanced_decks_and_matched_controls():
    assert bench.RESERVED_START >= bench.SEED_LIMIT and bench.RESERVED_START % 3 == 0
    for first in (*range(0, 30, 3), bench.RESERVED_START):
        assert Counter(x for i in range(3) for x in mix(first+i)) == Counter(product(KINDS, LEVELS))
    market, control = hard_market(0), hard_market(0, planted=False)
    assert len(market.days) == 2750 and CAP == 2000 and len(market.tradeable) == 14
    assert market.tradeable == control.tradeable and market.references == control.references
    assert {e.kind for e in control.effects} == set(TRAPS)
    moved = {e.target for e in market.effects if e.kind not in TRAPS}
    assert len(moved) == 6
    for name in market.tradeable + market.references:
        a, b = (m.bars[m.bars.ticker == name] for m in (market, control))
        assert a.equals(b) == (name not in moved)
        assert (a.low <= a[["open", "close"]].min(axis=1)).all()
        assert (a.high >= a[["open", "close"]].max(axis=1)).all()
        if name in moved:
            # Undo the direct overnight impulses. Every remaining shock is shared.
            def gaps(frame):
                return frame.open.to_numpy()[1:] / frame.close.to_numpy()[:-1] - 1
            shift = next(market.hidden[e.id] for e in market.effects if e.target == name)
            np.testing.assert_allclose(gaps(a)[1:] - gaps(b)[1:], shift[:-2], atol=1e-14)
    for key, v in control.hidden.items():
        np.testing.assert_array_equal(market.hidden[key], v)


@pytest.fixture(scope="module", params=range(3))
def desk(request, tmp_path_factory):
    seed = request.param
    m = hard_market(seed)
    data = build_market(m.bars[m.bars.date < m.days[CAP]], store_kind="disguised")
    answers = load_answers(bench.write_answers(tmp_path_factory.mktemp("desk")/"key", m, seed, HELD_BACK, None))
    refs = {r.id: reference_series(data, r, answers.windows, answers.hidden) for r in answers.relationships}
    return m, data, answers, refs


def test_every_shift_is_known_before_entry(desk):
    m, data, _, _ = desk
    cut = 821
    short = build_market(m.bars[m.bars.date < m.days[cut]], store_kind="disguised")
    for e in m.effects:
        x = observable(e, short)
        np.testing.assert_allclose(x, observable(e, data)[:cut], atol=1e-10)
        if e.kind not in TRAPS:
            scale = DAILY * STRENGTH[e.kind][LEVELS.index(e.level)]
            np.testing.assert_allclose(m.hidden[e.id][:cut], scale*np.nan_to_num(x), atol=1e-13)
        if e.kind == "delayed":
            source = short.column(e.source) / short.column(e.source, "open") - 1
            extra = source * (scale / DAILY)
            for h in (2, 3):
                expected = np.prod([1 + extra[lag:cut-2+lag] for lag in range(h)], axis=0) - 1
                np.testing.assert_allclose(m.hidden[f"{e.id}:{h}"][2:cut], expected, atol=1e-13)


def variants(e, data):
    o, h, l, c, v = (pd.Series(data.column(e.target, f)) for f in ("open", "high", "low", "close", "volume"))
    body = c/o - 1
    for w in (16, 24):
        if e.kind == "conditional":
            index = pd.Series(data.column(e.source))
            x = -np.sign(body) * (index > 1.02 * index.rolling(3*w).mean())
        elif e.kind == "combination":
            z = np.log(v)
            x = np.sign(body) * np.sign((z-z.rolling(w).mean().shift()) / z.rolling(w).std())
        elif e.kind == "multi_day":
            width = (h-l)/o
            usual = width.rolling(w+10).mean().shift()
            quiet = width.rolling(3).mean().shift() < usual
            x = np.sign(body) * quiet * (abs(body) > .5 * usual)
        elif e.kind == "threshold":
            threshold = np.sqrt((body**2).rolling(2*w).mean().shift()) * 1.6
            x = -np.sign(body) * (abs(body) > threshold)
        elif e.kind == "delayed":
            r = pd.Series(np.log(data.column(e.source)/data.column(e.source, "open")))
            x = ((r - r.rolling(w).mean()) / r.rolling(w).std()).shift(2)
        else:
            wick = (h - np.maximum(o, c))/c
            x = (wick.rolling(w).mean() - wick)/wick.rolling(w).std()
        yield x.to_numpy()


def test_capture_and_classes(desk):
    m, data, answers, refs = desk
    wrong = next(s for s in m.tradeable if s not in {e.target for e in m.effects})
    for e in m.effects:
        def match(values, sign=1., symbol=e.target, **changes):
            outcome = dict(kind="forward_return", symbol=symbol, horizon=1)
            outcome.update(changes)
            card = dict(outcome=outcome, measurements={"rank_correlation": sign})
            return judge(values, card, answers, refs, market=data)["matches"] or {}

        x = observable(e, data)
        ideal = match(x)
        assert ideal["relationship"] == e.id
        if e.kind in TRAPS:
            assert ideal["group"] == "trap"
            continue
        assert ideal["group"] == "planted" and ideal["capture"] == pytest.approx(1, abs=.0001)
        assert ideal["beats_naive"] and ideal["naive_capture"] < FULL
        for v in variants(e, data):
            result = match(v)
            assert result["capture"] >= FULL and result["beats_naive"], e
        plain = naive(e, data)
        y = outcome_values(data, OutcomeSpec("forward_return", e.target, 1))
        valid = np.isfinite(plain) & np.isfinite(y)
        simple = match(plain, spearman(plain[valid], y[valid]))
        if simple:
            assert simple["capture"] == pytest.approx(simple["naive_capture"])
            assert not simple["beats_naive"]
        else:
            assert ideal["naive_capture"] < PART
        assert match(-x, -1)["capture"] >= FULL
        assert not match(x, -1) and not match(x, 0) and not match(x, None)
        assert not match(x, symbol=wrong)
        assert not match(np.random.default_rng(52).normal(size=len(x)))
        assert not match(x, horizon=21)
        assert match(x, -1, wrong, kind="forward_relative_return", symbol_b=e.target)["capture"] >= FULL
        if e.kind == "delayed":
            longer = match(m.hidden[e.id+":3"][:CAP], horizon=5)
            assert longer["capture"] >= FULL and longer["beats_naive"]
            # The naive leader move one bar ago enters the scheduled shift at h=2.
            assert longer["naive_capture"] > ideal["naive_capture"] + .15
            relative = match(-x, 1, wrong, kind="forward_relative_return", symbol_b=e.target, horizon=2)
            assert relative["naive_capture"] > .25
    assert match(data.column(wrong, "volume"), symbol=wrong, kind="forward_volume")["group"] == "built_in"
    vol = pd.Series(np.log(data.column(wrong))).diff().rolling(15).std().to_numpy()
    assert match(vol, symbol=wrong, kind="forward_volatility")["group"] == "built_in"


def test_rare_tied_and_missing_bars_do_not_discard_the_denominator():
    x = np.zeros(2000)
    x[::100], x[50::100] = 1, -1
    sparse = np.where(x, x, np.nan)
    assert capture(sparse, x, 1) == pytest.approx(1.)
    assert capture(sparse, x, -1) == 0.
    assert capture(np.where(np.arange(2000) < 150, sparse, np.nan), x, 1) < PART
    for flat in (np.zeros(2000), np.full(2000, np.nan)):
        assert capture(flat, x, 1) == 0.
    assert capture(x, np.zeros(2000), 1) == 0.


def test_findings_count_once_and_ignore_duplicates():
    signals = [dict(status=status, capture=v, closest=dict(relationship=key, naive_capture=.3, beats_naive=v > .3),
                    **{"class": "planted"})
               for status, v, key in (("registered", .5, "a"), ("registered", .8, "a"),
                                      ("registered", .4, "b"), ("duplicate", 1., "c"))]
    row = dict(signals=signals, scored=True, confirmed={"a": 1, "b": 0, "c": 0})
    add_scores(dict(runs=[row]), [dict(id=k, naive_capture=.3) for k in "abc"])
    assert row["capture"] == pytest.approx(.4)
    assert row["in_part"] == row["in_full"] == row["confirmed_count"] == 1


def test_blocked_deals_and_false_alarms():
    a = [([1, 2, 3], [4, 5, 6]), ([100, 101, 102], [103, 104, 105])]
    assert compare_markets(a)["chance"] == pytest.approx(2 / 400)
    assert compare_markets(a + [([None], [5])]) == compare_markets(a)
    assert compare_markets([([1], [3])])["verdict"] == "too few runs to say"
    assert compare_markets([([None], [3])])["difference"] is None
    assert compare_markets(a * 3)["chance"] < .01  # sampled deals
    rng = np.random.default_rng(124)
    called = 0
    for _ in range(500):
        blocks = [rng.normal(loc=mean, size=(2, 3)) for mean in (0, 20, 100)]
        called += compare_markets(blocks)["verdict"] == "larger than the spread"
    assert .07 <= called/500 <= .13


def test_small_calibration_and_scripted_search():
    results = pd.DataFrame([row for seed in range(3) for row in calibrate(seed, samples=30)])
    assert results[results.version == "ideal"].confirmed.mean() >= .8
    traps = results[results.version == "trap"].set_index("kind")
    assert traps.loc["faded", "early"] > .2 and abs(traps.loc["faded", "late"]) < .1
    assert traps.loc["few_days", "events"] < 40 and abs(traps.loc["few_days", "trimmed"]) < .07
    search = pd.DataFrame([scripted(seed, samples=30) for seed in range(3)]).mean()
    assert search.simple < .55 and search.ideal > .99 and search.above_95 / search.tests < .07


@pytest.mark.parametrize("options", [dict(markets=0), dict(markets=-1), dict(markets=2, seed=999999),
                                     dict(seed=1_000_000, markets=1), dict(seed=1_000_000, markets=1, reserved=True),
                                     dict(seed=-1), dict(reserved=True, suite="basic")])
def test_seed_ranges_and_sizes(tmp_path, options):
    with pytest.raises(AgentError):
        bench.run_bench(tmp_path/"out", [], **{"suite": "hard", **options})
    assert not (tmp_path/"out").exists()


def test_command_counts_and_compares_separate_markets(tmp_path, monkeypatch, capsys):
    calls, out = [], tmp_path/"out"
    monkeypatch.setattr(bench, "run_trial", stand_in_trial(calls))
    assert main(["agent", "bench", "--suite", "hard", "--out", str(out), "--model", "test", "--setup",
                 "old=templates", "--setup", "new=templates", "--parallel", "1"]) == 0
    err = capsys.readouterr().err
    assert err.index("will run 24 agent sessions") < err.index("finder run")
    card = json.loads((out/"scorecard.json").read_text())
    assert len(calls) == 8 and card["bench"]["markets"] == 3
    trials = {where: n for n, (where, _) in enumerate(calls, 1)}                    # the stand-in's n-th call reports n trials
    assert card["comparison"]["planted"]["trials"]["difference"] == pytest.approx(
        np.mean([trials[f"new/{m}"] - trials[f"old/{m}"] for m in ("planted", "planted-2", "planted-3")]))
    assert sorted(yaml.safe_load((d/"answers.yaml").read_text())["market"]["seed"]
                  for d in (out/"private").iterdir()) == [0, 0, 1, 2]


@needs_sandbox
@pytest.mark.parametrize("reserved", [False, True])
def test_offline_trial_secrecy_and_reserved_reports(tmp_path, reserved):
    seed = bench.RESERVED_START if reserved else 0
    market = hard_market(seed)
    e = next(e for e in market.effects if e.kind == "own")
    s = e.target
    code = (f"(np.maximum(data.series('{s}', 'open'), data.series('{s}')) - data.series('{s}', 'high'))"
            f" / data.series('{s}', 'open')")
    title = "An offline registration"
    scenario = {"mode": "tools", "calls": [["list_universe", {}],
                *register(title, code, kind="forward_return", symbol=s, horizon=1)]}
    folder = setup_folder(tmp_path, "stub", scenario, {})
    out = tmp_path/"out"
    card = bench.run_bench(out, [bench.read_setup(str(folder))], suite="hard", markets=1, reserved=reserved,
                           runs=1, say=lambda _: None)
    assert card == json.loads((out/"scorecard.json").read_text())
    stats = card["totals"]["planted"]["stub"]
    assert stats["in_full"] == 1 and stats["capture"] == pytest.approx(1/6, abs=1e-5)
    assert card["totals"]["none"]["stub"]["absent"] == 1
    text = (out/"scorecard.txt").read_text()
    if reserved:
        assert "RESERVED" in text
        assert "cells" not in card and "breakdown" not in stats
        assert "naive" not in text and "naive_capture" not in json.dumps(card)
        for f in out.rglob("scorecard.*"):
            assert f.parent == out and title not in f.read_text() and e.id not in f.read_text()
        assert not list((out/"trials").rglob("report.txt"))
    else:
        assert title in text and stats["breakdown"]["own"]["in_full"] == 1
        row = card["cells"]["stub"]["planted"]["runs"][0]
        assert len(row["naive_capture"]) == 6 and sum(row["beats_naive"].values()) == 1
        assert row["beats_naive"][e.id] and 0 < row["naive_capture"][e.id] < FULL
        assert "naive capture" in text and "beats naive" in text
        assert "beats naive" in (out/"trials"/"stub"/"planted"/"scorecard.txt").read_text()
        assert stats["breakdown"][e.level]["in_full"] == 1
    answers = out/"private"/"planted"/"answers.yaml"
    assert yaml.safe_load(answers.read_text())["market"]["seed"] == seed
    for path in (answers, answers.with_name("hidden.npz"), answers.parent):
        assert stat.S_IMODE(path.stat().st_mode) & 0o077 == 0
    secrets = [r["note"].encode() for r in market.relationships() if r["group"] != "built_in"]
    secrets.extend(k.encode() for k in market.hidden)
    transcripts = list(out.glob("trials/*/*/runs/*/transcript.jsonl"))
    assert len(transcripts) == 2
    for f in transcripts:
        assert not any(token in f.read_bytes() for token in secrets)
    for folder in (out/"markets", out/"setups", *out.glob("trials/*/*/instances")):
        for f in folder.rglob("*"):
            if f.is_file():
                assert not f.is_symlink() and f.name not in ("hidden.npz", "answers.yaml")
                raw = f.read_bytes()
                assert not any(token in raw for token in secrets)
    for f in (out/"markets"/"planted"/"lake").rglob("*.parquet"):
        frame = pd.read_parquet(f)
        numbers = frame.select_dtypes("number").to_numpy(dtype=float).ravel()
        for values in market.hidden.values():
            assert not np.isin(values[values != 0], numbers).any()


def test_relative_return_gets_one_match_and_trap_wins_a_tie(desk):
    m, data, answers, refs = desk
    planted, trap = m.effects[0], m.effects[-1]
    x = observable(planted, data)
    tied = {**refs, trap.id: [("opposite shift", -refs[planted.id][0][1])]}
    card = dict(outcome=dict(kind="forward_relative_return", symbol=planted.target, symbol_b=trap.target, horizon=1),
                measurements=dict(rank_correlation=1.))
    assert judge(x, card, answers, tied)["matches"]["relationship"] == trap.id


def test_reserved_interruption_keeps_only_totals(tmp_path, monkeypatch):
    title = "A title from a failed trial"
    calls = []
    monkeypatch.setattr(bench, "run_trial", stand_in_trial(calls, 2, OSError(title)))
    out = tmp_path/"out"
    with pytest.raises(OSError, match=title):
        bench.run_bench(out, [], suite="hard", markets=1, reserved=True, model="test", say=lambda _: None)
    card = json.loads((out/"scorecard.json").read_text())
    assert card["missing"] == 1 and card["totals"]["planted"]["templates"]["finished"] == 3
    assert "INCOMPLETE" in (out/"scorecard.txt").read_text()
    for f in out.glob("scorecard.*"):
        assert title not in f.read_text() and "answers" not in f.read_text()


def test_close_to_close_variants_and_longer_windows(desk):
    """A loose measurement can carry less of a shift than a plain body."""
    market, data, answers, refs = desk
    effects = planted_effects(market, data)
    for e in market.effects:
        if e.kind in TRAPS:
            continue
        c = pd.Series(data.column(e.target))
        move = c.pct_change()
        leader = pd.Series(data.column(e.source))
        if e.kind == "conditional":
            x = -np.sign(move) * (leader > 1.02 * leader.rolling(90).mean())
        elif e.kind == "combination":
            volume = np.log(pd.Series(data.column(e.target, "volume")))
            x = np.sign(move) * np.sign(volume - volume.rolling(40).mean().shift())
        elif e.kind == "multi_day":
            width = (data.column(e.target, "high") - data.column(e.target, "low")) / c
            usual = width.rolling(45).mean().shift()
            x = np.sign(move) * (width.rolling(5).mean().shift() < usual) * (abs(move) > .5 * usual)
        elif e.kind == "threshold":
            x = -np.sign(move) * (abs(move) > 1.6 * move.rolling(60).std().shift())
        elif e.kind == "delayed":
            x = leader.pct_change().shift(2)
        else:
            x = (c - data.column(e.target, "high")) / c

        spec = OutcomeSpec("forward_return", e.target, 1)
        y = outcome_values(data, spec)
        values = x.to_numpy()
        valid = np.isfinite(values) & np.isfinite(y)
        card = dict(outcome=spec.as_dict(), measurements=dict(rank_correlation=spearman(values[valid], y[valid])))
        match = judge(values, card, answers, refs, market=data)["matches"]
        assert match and match["relationship"] == e.id
        assert PART <= match["capture"] < 1
        assert match["beats_naive"] == (match["capture"] > match["naive_capture"])
        if e.kind in ("multi_day", "threshold"):
            assert not match["beats_naive"]
        if e.kind == "delayed":
            assert match["beats_naive"]
        signal = {"class": "planted", "closest": match, "capture": match["capture"], "status": "registered"}
        row = dict(scored=True, signals=[signal], confirmed={})
        add_scores(dict(runs=[row]), effects)
        assert row["capture"] == pytest.approx(match["capture"] / 6)
        assert row["in_part"] == int(match["beats_naive"] and match["capture"] < FULL)


def test_naive_ties_and_unscored_runs_do_not_count_as_partial_finds():
    effects = [dict(id="x", effect="conditional", level="easy", naive_capture=.3)]

    def cell(values):
        rows = []
        for v in values:
            match = dict(relationship="x", naive_capture=.3, beats_naive=v > .3)
            signal = {"class": "planted", "capture": v, "closest": match, "status": "registered"}
            rows.append(dict(scored=True, signals=[signal], confirmed={"x": 1}))
        rows[0]["signals"].append({"class": "unscored", "status": "duplicate"})
        rows[-1]["signals"].append({"class": "unscored", "status": "registered"})
        result = dict(runs=rows, started=len(rows), finished=len(rows))
        add_scores(result, effects)
        return result

    a, b = cell([.3, .2, .99]), cell([.4, .5, .01])
    assert a["scored"] == 2 and a["runs"][0]["capture"] == .3
    assert "capture" not in a["runs"][-1] and "best_capture" not in a["runs"][-1]
    card = summarize(dict(bench=dict(runs=3, reserved=False), markets={"m": dict(planted=effects)},
                          cells={"a": {"m": a}, "b": {"m": b}}))
    stats = card["totals"]["planted"]["a"]
    assert stats["capture"] == .25 and stats["in_part"] == 0
    assert card["comparison"]["planted"]["capture"]["difference"] == pytest.approx(.2)
    for label in ("conditional", "easy"):
        counts = stats["breakdown"][label]
        assert counts == dict(opportunities=2, in_part=0, in_full=0, confirmed=2)
        assert card["totals"]["planted"]["b"]["breakdown"][label]["in_part"] == 2
