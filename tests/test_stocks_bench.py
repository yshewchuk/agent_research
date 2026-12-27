"""Tests for the stocks benchmark (`--suite stocks`): made-up markets with a made-up stock table.

No agent runs and no real data. The parts that need the sandbox skip where it is unavailable.
"""
from __future__ import annotations

import io
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from engine import stock_groups, stock_table, tools
from engine.agents import AgentError, bench, scoring, sources_scoring
from engine.agents.bench_market import HELD_BACK
from engine.agents.graded_scorecard import compare_scorecards, format_comparison
from engine.agents.scoring import judge, load_answers, reference_series, score_run
from engine.agents.session_review import review_sessions
from engine.agents.sources_market import PRICE_KINDS, TIERS
from engine.agents.sources_scorecard import add_sources_scores
from engine.agents.stocks_market import (BARS, HABITS, OUTCOMES, STOCK_KINDS, STOCK_TIERS, WINDOW, MemoryLake, daily_number,
                                         held_against_past, market_days, mix, number_code, stocks_market)
from engine.cli import main
from engine.config import Instance
from engine.measure import spearman
from engine.outcomes import OutcomeSpec, outcome_values
from engine.runner import JobData
from engine.runs import open_run, start_run
from engine.sessions import sessions_between
from engine.storage import open_storage
from tests.test_bench import needs_sandbox, scripted as register, setup_folder

CAP = BARS - HELD_BACK


@pytest.fixture(scope="module")
def market():
    return stocks_market(0)


@pytest.fixture(scope="module")
def instance(market, tmp_path_factory):
    inst = bench.write_market(tmp_path_factory.mktemp("stocks") / "market", market, HELD_BACK)
    bench._update(inst, "research", stock_groups=True)
    return inst


@pytest.fixture(scope="module")
def empty():
    return stocks_market(0, planted=False)


def group_effects(market):
    return [e for e in market.effects if e.effect_source == "stocks"]


def outcome_of(e) -> dict:
    return dict({"kind": e.predicts, "symbol": e.target, "horizon": e.horizon}, **({"symbol_b": e.funds[1]} if e.funds else {}))


def rows_of(market) -> pd.DataFrame:
    return pd.concat([pq.read_table(io.BytesIO(data)).to_pandas() for data in market.table.files.values()])


# ---------- the generator ----------

def test_each_number_is_used_once_in_five_markets():
    for first in (0, 5, 40, bench.STOCKS_RESERVED_START):
        block = [mix(first + i) for i in range(5)]
        stocks = [e for hand in block for e in hand if e[0] == "stocks"]
        assert Counter((kind, version) for _, kind, version, _, _ in stocks) == dict.fromkeys(HABITS, 1)
        assert Counter((kind, tier) for _, kind, _, tier, _ in stocks) == {(k, t): 1 for k in STOCK_KINDS for t in STOCK_TIERS}
        for tier in STOCK_TIERS:
            assert Counter(o for *_, t, o in stocks if t == tier) == Counter(OUTCOMES)
        prices = Counter((kind, tier) for hand in block for source, kind, _, tier, _ in hand if source == "price")
        assert prices == {(k, t): 1 for k in PRICE_KINDS for t in TIERS}


def test_a_market_and_its_empty_twin_differ_only_in_the_effects(market, empty):
    assert empty.table.files == market.table.files and empty.table.index == market.table.index
    assert empty.tradeable == market.tradeable and np.array_equal(empty.days, market.days)
    assert empty.effects == [] and Counter(e.effect_source for e in market.effects) == {"stocks": 3, "price": 5}
    used = [s for e in market.effects for s in (e.funds or {e.source, e.target} & set(market.tradeable))]
    assert len(used) == len(set(used)) <= 15
    same = [s for s, bars in market.bars.groupby("ticker")
            if bars["close"].equals(empty.bars.loc[bars.index, "close"]) and bars["volume"].equals(empty.bars.loc[bars.index, "volume"])]
    assert set(same) == set(market.tradeable + market.references) - set(used) | {
        e.source for e in market.effects if e.kind == "lead"}


def test_the_table_is_in_the_engines_schema_and_moves_with_the_funds(market):
    days = market_days()
    assert len(days) == BARS and str(days[CAP - 1].astype("datetime64[D]")) == "2017-02-07"
    assert [str(d) for d in days.astype("datetime64[D]")] == [
        str(d) for d in sessions_between(days[0].astype("datetime64[D]").item(), days[-1].astype("datetime64[D]").item())]
    rows = rows_of(market)
    assert list(rows.columns) == list(stock_table.SCHEMA.names)
    members = rows[rows["is_member"]]
    assert members.groupby("date").size().between(460, 500).all()
    assert set(members["sample_part"]) == {"most_traded", "smaller"}
    # stocks join, leave, fail and miss days, and a few rows carry each flag the builder can give
    last = rows.groupby("stock_id").agg(first=("date", "min"), last=("date", "max"), low=("close", "last"), high=("close", "max"))
    assert (last["last"] < rows["date"].max()).sum() > 100 and (last["first"] > rows["date"].min()).sum() > 100
    assert (last["low"] < 0.3 * last["high"]).sum() > 30
    flags = rows["flag_reason"].value_counts()
    assert {"gap", "zero_volume", "price_scale", "bad_price", "suspected_split"} <= set(flags.index)
    assert 0.001 < rows["return_flagged"].mean() < 0.02
    # and their average follows the funds' the same day and says nothing about the next
    close = market.bars.pivot(index="date", columns="ticker", values="close")
    fund = close[market.tradeable].pct_change(fill_method=None).mean(axis=1).to_numpy()
    average = daily_number(market.table, market.days, {"code": "def select(s): return s.is_member\n"
                                                              "def value(s): return s.close_return", "combine": "mean"})
    assert np.corrcoef(average[1:], fund[1:])[0, 1] > 0.75
    assert abs(np.corrcoef(average[1:-2], fund[3:])[0, 1]) < 0.06


def test_each_effect_shows_in_its_outcome_and_not_in_the_empty_market(market, empty):
    full = {planted: JobData.from_frames(m.bars, m.splits, m.dividends, "real").market()
            for planted, m in ((True, market), (False, empty))}
    for e in group_effects(market):
        x = held_against_past(market.numbers[e.id], e.sign)
        spec = OutcomeSpec(**outcome_of(e))
        found = {}
        for planted, data in full.items():
            y = outcome_values(data, spec)
            ok = np.isfinite(x) & np.isfinite(y)
            found[planted] = spearman(x[ok], y[ok])
        assert found[True] > 0.05 and found[True] - found[False] > 0.05, (e.id, found)


@needs_sandbox
def test_the_tool_gives_each_number_as_the_generator_worked_it_out(market, instance):
    record = start_run(instance, open_storage(instance), "finder", "curated")
    assert record["stock_groups"] and record["cap"] == "2017-02-07"
    for kind, version in HABITS:
        number = number_code(kind, version)
        reply = tools.call_tool(instance, record["id"], "stock_group", number)
        assert reply["status"] == "ok", reply
        want, got = daily_number(market.table, market.days, number)[:CAP], reply["result"]["summary"]
        have = want[np.isfinite(want)]
        assert got["days"] == len(have) > 0.95 * CAP
        assert (got["mean"], got["std"]) == pytest.approx((have.mean(), have.std()), rel=1e-9)
    # and day for day, for the last of them
    ref = reply["result"]["ref"]
    seen = open_run(instance, record["id"]).signal_data({"stock_groups": {ref: dict(number, minimum=20)}}).market()
    np.testing.assert_allclose(seen.reference[ref], want, rtol=1e-9)


# ---------- scoring ----------

@pytest.fixture(scope="module")
def key(market, tmp_path_factory):
    """The answers, the bars a finder sees and the reference series of each relationship."""
    answers = load_answers(bench.write_answers(tmp_path_factory.mktemp("answers") / "key", market, 0, HELD_BACK, None))
    bars = market.bars[market.bars["date"] <= market.days[CAP - 1].astype("datetime64[D]").item()]
    seen = JobData.from_frames(bars, market.splits, market.dividends, "real").market()
    return answers, seen, {r.id: reference_series(seen, r, answers.windows, answers.hidden) for r in answers.relationships}


def test_a_group_effect_counts_only_for_a_signal_that_follows_a_number_over_stocks(market, key):
    answers, seen, refs = key
    assert answers.stocks and answers.sources and answers.store == "curated" and answers.as_dict()["suite"] == "stocks"
    for e in group_effects(market):
        x, frozen = held_against_past(market.numbers[e.id], e.sign)[:CAP], {"SG.X": number_code(e.kind, e.version)}
        card = {"outcome": outcome_of(e), "measurements": {"rank_correlation": 0.1}, "series": [{"name": "SG.X"}],
                "stock_groups": frozen}

        def match(values, **changes):
            return judge(values, dict(card, **changes), answers, refs, market=seen)["matches"] or {}

        found = match(x)
        assert found["relationship"] == e.id and found["effect_source"] == "stocks" and found["capture"] > 0.85
        assert match(-x).get("relationship") != e.id                                # the other way round
        assert match(x, series=[], stock_groups=None).get("relationship") != e.id   # not made with the tool
        assert match(x, _series_dependent=False).get("relationship") != e.id        # named, and not used
        other = next(f for f in group_effects(market) if f is not e)
        assert match(held_against_past(market.numbers[other.id], other.sign)[:CAP]).get("relationship") != e.id


def test_an_effect_on_one_fund_against_another_is_held_against_the_prices_of_both(market, key, monkeypatch):
    answers, seen, refs = key
    e = next(e for e in group_effects(market) if e.funds)
    a, b = e.funds
    x, asked = held_against_past(market.numbers[e.id], e.sign)[:CAP], []
    controls = sources_scoring.price_controls
    monkeypatch.setattr(sources_scoring, "price_controls", lambda data, s: asked.append(s) or controls(data, s))

    def match(values, one, other):
        outcome = {"kind": "forward_relative_return", "symbol": one, "symbol_b": other, "horizon": 1}
        y = outcome_values(seen, OutcomeSpec(**outcome))
        ok = np.isfinite(values) & np.isfinite(y)
        card = {"outcome": outcome, "measurements": {"rank_correlation": spearman(values[ok], y[ok])},
                "series": [{"name": "SG.X"}], "stock_groups": {"SG.X": {}}}
        return judge(values, card, answers, refs, market=seen)["matches"] or {}

    found = [match(x, a, b), match(x, b, a), match(-x, a, b), match(-x, b, a)]
    assert all(m["relationship"] == e.id for m in found) and set(asked) == {a, b}
    assert [m["capture"] for m in found] == pytest.approx([found[0]["capture"]] * 4) and found[0]["capture"] > 0.85
    # what the two funds' own bars say earns nothing, even from a signal said to use a number over stocks
    ratio = pd.Series(np.log(seen.column(a, "close") / seen.column(b, "close")))
    trading = np.log(np.maximum(seen.column(a, "volume"), 1.0) / np.maximum(seen.column(b, "volume"), 1.0))
    for own in (-((ratio - ratio.rolling(20).mean()) / ratio.rolling(20).std()).to_numpy(), ratio.diff().to_numpy(), trading):
        assert match(own, a, b).get("relationship") != e.id


def test_an_effect_on_an_outcome_without_a_rule_is_an_error_and_not_a_guess(market, key):
    answers, seen, refs = key
    e = next(e for e in group_effects(market) if e.funds)
    card = {"outcome": outcome_of(e), "measurements": {"rank_correlation": 0.1}, "series": [{"name": "SG.X"}], "stock_groups": {"SG.X": {}}}
    unknown = replace(answers, relationships=tuple(replace(r, predicts="forward_relative_return") for r in answers.relationships if r.id == e.id))
    with pytest.raises(AgentError, match="no rule scores an effect on 'forward_relative_return'"):
        judge(np.arange(CAP, dtype=float), card, unknown, refs, market=seen)
    with pytest.raises(ValueError, match="no relationship is written for an effect on 'forward_downside_volatility'"):
        replace(market, effects=[replace(e, funds=(), predicts="forward_downside_volatility")]).relationships()


# ---------- the suite ----------

def test_one_setup_becomes_two_and_48_sessions(market, empty, monkeypatch, tmp_path, capsys):
    light = {True: replace(market, table=MemoryLake()), False: replace(empty, table=MemoryLake())}
    monkeypatch.setattr(bench, "stocks_market", lambda seed, planted: light[planted])
    stores = []

    def trial(source, target, store, assignment=None, role="finder", variants=None, runs=4, *args, **kwargs):
        stores.append((store, source.load_config("research")["stock_groups"]))
        return {"scorecard": None, "runs": [{"label": f"{i:02d}", "run": f"run-{i}", "ended": "finished", "instance": "none",
                                             "summary": {"trials": 15}} for i in range(1, runs + 1)]}

    monkeypatch.setattr(bench, "run_trial", trial)
    assert main(["agent", "bench", "--suite", "stocks", "--out", str(tmp_path / "out"), "--model", "test",
                 "--parallel", "1"]) == 0
    assert "will run 48 agent sessions" in capsys.readouterr().err
    assert sorted(stores) == [("curated", False)] * 6 + [("curated", True)] * 6
    card = json.loads((tmp_path / "out" / "scorecard.json").read_text())
    assert [(s["name"], s["stock_groups"]) for s in card["setups"]] == [("without_stock_group", False), ("with_stock_group", True)]
    assert card["differ_in"] == ["config/research.yaml", "stock_group offered"]
    assert card["bench"]["suite"] == "stocks" and card["bench"]["seeds"] == [0, 1, 2, 3, 4]


@needs_sandbox
def test_sessions_from_the_tool_to_the_scorecard_and_the_review(market, empty, monkeypatch, tmp_path):
    monkeypatch.setattr(bench, "stocks_market", lambda seed, planted: market if planted else empty)      # built already
    effect = max(group_effects(market), key=lambda e: e.tier == "strong")
    own = next(e for e in market.effects if e.kind == "own_price")
    number = number_code(effect.kind, effect.version)
    ref = stock_groups.name_of(dict(number, minimum=20))
    s = own.target
    own_price = {
        0: f"data.series('{s}') / data.series('{s}', 'open') - 1.0",
        1: (f"(np.minimum(data.series('{s}', 'open'), data.series('{s}')) - data.series('{s}', 'low') - data.series('{s}', 'high') "
            f"+ np.maximum(data.series('{s}', 'open'), data.series('{s}'))) / (data.series('{s}', 'high') - data.series('{s}', 'low'))"),
        2: f"data.series('{s}', 'open') / data.series('{s}').shift(1) - 1.0"}[own.version]
    calls = [
        ["list_universe", {}],
        ["stock_group", number],
        *register("The number", f"{effect.sign} * ta.zscore(data.ref('{ref}').ffill(), {WINDOW})", **outcome_of(effect)),
        *register("Own price", f"{own.sign} * ({own_price})", kind="forward_return", symbol=s, horizon=1),
    ]
    folder = setup_folder(tmp_path, "own", {"mode": "tools", "calls": calls}, {})
    out = tmp_path / "out"
    card = bench.run_bench(out, [bench.read_setup(str(folder))], suite="stocks", markets=1, runs=1, say=lambda _: None)

    rows = {name: cells["planted"]["runs"][0] for name, cells in card["cells"].items()}
    assert list(rows) == ["own-without", "own-with"]
    assert rows["own-without"]["stocks_capture"] == 0.0 and rows["own-without"]["registered"] == 1
    assert rows["own-with"]["stocks_found"] == 1 and rows["own-with"]["best_capture"][effect.id] > 0.85
    assert rows["own-with"]["confirmed"][effect.id] == 1
    assert all(row["price_found"] == 1 for row in rows.values())
    text = (out / "scorecard.txt").read_text()
    assert "Stock group effects by strength" in text and "stock_group on" in text and "stock_group off" in text
    compared = compare_scorecards(out, out, setup_a="own-without", setup_b="own-with")
    assert compared["suite"] == "stocks" and compared["stocks"]["difference"] > 0.25
    assert "Stock group capture:" in format_comparison(compared)

    # the review follows the effects, with the tool and without it
    for setup, stage in (("own-with", "registered_confirmed"), ("own-without", "not_offered")):
        page, _, _ = review_sessions(out, setup, digest_only=True)
        digest = json.loads((page / "digest.json").read_text())
        assert {c["effect"]: c["stage"] for c in digest["chances"]}[effect.id] == stage
        assert not any("differently" in n or "again" in n for n in digest["cannot_be_worked_out"])

    # a number over stocks that cannot be worked out again leaves its signal and session out, and says why
    run = rows["own-with"]
    inst = Instance(next((out / "trials" / "own-with" / "planted" / "instances").iterdir()))
    answers = load_answers(out / "private" / "planted" / "answers.yaml")

    def gone(*args):
        try:
            raise FileNotFoundError(f"{out}/{effect.id}")
        except FileNotFoundError:
            raise stock_groups.GroupError() from None

    with monkeypatch.context() as broken:
        broken.setattr(scoring, "with_groups", gone)
        scored = score_run(inst, run["run"], answers, run["label"])
        page, _, _ = review_sessions(out, "own-with", digest_only=True)
    reason = f"the stock number {ref} could not be worked out again: it stopped with FileNotFoundError"
    assert [s["class"] for s in scored["signals"]] == ["unscored", "planted"]
    assert scored["problem"] == f"{scored['signals'][0]['signal_id']}: {reason}"
    assert f"problem: {scored['problem']}" in scoring.format_scorecard(scoring.combine([scored], answers))
    planted = card["markets"]["planted"]["planted"]
    cell = bench.finder_cell({"scorecard": {"runs": [scored]}, "runs": [run]}, [r["id"] for r in planted])
    add_sources_scores(cell, planted, source_family="stocks")
    assert cell["runs"][0]["scored"] is False and cell["runs"][0]["scoring_problem"] == scored["problem"]
    digest = json.loads((page / "digest.json").read_text())
    assert any("could not be computed again" in n and reason in n for n in digest["cannot_be_worked_out"])

    # nothing a session can read holds an answer, or says that the market is made up
    secrets = [r["id"].encode() for r in market.relationships() if r["group"] == "planted"] + [b"hidden.npz", b"answers.yaml"]
    for f in out.glob("trials/*/*/runs/*/transcript.jsonl"):
        assert not any(word in f.read_bytes() for word in secrets)
    for root in (out / "markets", out / "setups", *out.glob("trials/*/*/instances")):
        for f in root.rglob("*"):
            assert f.name not in ("hidden.npz", "answers.yaml")
            assert not f.is_file() or not any(word in f.read_bytes() for word in secrets)
