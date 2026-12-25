"""Tests for the stocks benchmark (`--suite stocks`): made-up markets with a made-up stock table.

No agent runs and no real data. The parts that need the sandbox skip where it is unavailable.
"""
from __future__ import annotations

import io
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from engine import stock_table, tools
from engine.agents import bench
from engine.agents.bench_market import HELD_BACK
from engine.agents.sources_market import PRICE_KINDS, TIERS
from engine.agents.stocks_market import (BARS, HABITS, OUTCOMES, STOCK_KINDS, STOCK_TIERS, daily_number, held_against_past,
                                         market_days, mix, number_code, stocks_market)
from engine.measure import spearman
from engine.outcomes import OutcomeSpec, baseline_values, outcome_values
from engine.runner import JobData
from engine.runs import open_run, start_run
from engine.sessions import sessions_between
from engine.storage import open_storage
from tests.test_bench import needs_sandbox

CAP = BARS - HELD_BACK


@pytest.fixture(scope="module")
def market():
    return stocks_market(0)


@pytest.fixture(scope="module")
def instance(market, tmp_path_factory):
    inst = bench.write_market(tmp_path_factory.mktemp("stocks") / "market", market, HELD_BACK)
    bench._update(inst, "research", stock_groups=True)
    return inst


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


def test_a_market_and_its_empty_twin_differ_only_in_the_effects(market):
    empty = stocks_market(0, planted=False)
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


def test_each_effect_shows_in_its_outcome_and_not_in_the_empty_market(market):
    full = {planted: JobData.from_frames(m.bars, m.splits, m.dividends, "real").market()
            for planted, m in ((True, market), (False, stocks_market(0, planted=False)))}
    for e in market.effects:
        if e.effect_source != "stocks":
            continue
        x = held_against_past(market.numbers[e.id], e.sign)
        spec = OutcomeSpec(e.predicts, e.target, e.horizon, e.funds[1] if e.funds else None)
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
    refs = {}
    for kind, version in HABITS:
        reply = tools.call_tool(instance, record["id"], "stock_group", number_code(kind, version))
        assert reply["status"] == "ok", reply
        assert reply["result"]["summary"]["days"] > 0.95 * CAP
        refs[reply["result"]["ref"]] = dict(number_code(kind, version), minimum=20)
    assert len(refs) == 15
    seen = open_run(instance, record["id"]).signal_data({"stock_groups": refs}).market()
    for ref, number in refs.items():
        np.testing.assert_allclose(seen.reference[ref], daily_number(market.table, market.days, number)[:CAP], rtol=1e-9)
