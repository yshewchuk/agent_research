"""How findable a market's effects are (engine/agents/findable.py), and drawing markets by it."""
import json

import numpy as np
import pytest

from engine.agents import AgentError, bench, findable
from engine.agents.bench import Setup, run_bench
from engine.agents.bench_market import HELD_BACK
from engine.agents.findable import draw, of_market, offered, total
from engine.agents.marketwide_market import PRICE_KINDS, marketwide_market
from tests.agentkit import MODEL


@pytest.fixture(scope="module")
def market():
    return marketwide_market(0)


@pytest.fixture(scope="module")
def rows(market):
    return of_market(market, HELD_BACK)


def test_every_effect_is_tried_with_simple_values_and_the_same_market_gives_the_same_measure(market, rows):
    assert [r["id"] for r in rows] == [e.id for e in market.effects]
    for r in rows:
        assert r["tries"] >= 6 and r["findable"] == len(r["found"]) / r["tries"]
        assert all(x["times_error"] >= findable.STANDS_OUT and x["capture"] >= 0.1 for x in r["found"])
    assert of_market(market, HELD_BACK) == rows
    # an effect that hardly any signal could show is found less often than one that stands far out
    near, far = ([r["findable"] for r in rows if keep(r["closeness"])] for keep in (lambda c: c < 0.6, lambda c: c > 1.2))
    assert near and far and np.mean(near) > np.mean(far) + 0.1


def test_a_higher_bar_finds_no_more(market, rows):
    strict = of_market(market, HELD_BACK, stands_out=4.0)
    assert all({x["try"] for x in b["found"]} <= {x["try"] for x in a["found"]} and b["closeness"] > a["closeness"] for a, b in zip(rows, strict))


def test_it_does_not_look_at_the_bars_held_back(market, rows):
    """Those decide what is confirmed, which a finder cannot see."""
    from dataclasses import replace
    bars = market.bars.copy()
    late = bars["date"] > market.days[-HELD_BACK - 1]
    bars.loc[late, ["open", "high", "low", "close", "vwap"]] *= 1.5
    assert of_market(replace(market, bars=bars), HELD_BACK) == rows


def test_only_effects_with_data_on_offer_count(rows):
    kept = lambda series: {r["kind"] for r in rows if offered(r, series)}
    prices = set(PRICE_KINDS)
    assert kept(False) == prices and len(kept(True)) == 13
    assert {k.split("_")[0] for k in kept(("events",)) - prices} == {"event"}
    index = next(r for r in rows if r["kind"] == "index_premium")
    assert offered(index, ("MVOL.30D",)) and not offered(index, ("MVOL.3M",)) and offered(index, ("indices",))
    some = total(rows, [r["id"] for r in rows if offered(r, False)])
    assert some["effects"] == 5 and some["findable"] == pytest.approx(sum(r["findable"] for r in rows if r["kind"] in prices))


@pytest.mark.parametrize("horizon", [1, 5])
def test_noise_stands_out_as_often_as_its_error_says(horizon):
    rng, beyond, draws = np.random.default_rng(7), 0, 1500
    for _ in range(draws):
        x, total = rng.normal(size=1500), np.cumsum(rng.normal(size=1520))
        y = total[horizon:1500 + horizon] - total[:1500]              # what the next bars add
        beyond += findable._strength(np.convolve(x, np.ones(4), "same"), y, None, horizon)[1] > 2
    assert 0.03 < beyond / draws < 0.08


# ---------- drawing markets ----------

def fake(values: dict):
    row = lambda name, source, x: {"id": name, "source": source, "series_used": ["EXPIRY.TO"] if source == "series" else [], "findable": x,
                                   "found": [1], "closeness": 0.5}
    return lambda seed, held_back: [row("a", "price", values[seed][0]), row("b", "series", values[seed][1])]


def test_markets_are_drawn_in_order_and_by_the_floor_alone(monkeypatch):
    values = {5: (1.0, 0.2), 6: (0.2, 0.3), 7: (0.9, 0.9), 8: (3.0, 0.0), 9: (0.1, 2.0)}
    monkeypatch.setattr(findable, "of_seed", fake(values))
    said = []
    assert draw(5, 3, 1.0, HELD_BACK, [False, True], said.append) == ({5: 1.2, 7: 1.8, 8: 3.0}, {6: 0.5})
    assert len(said) == 4 and "passed over" in said[1]
    assert draw(5, 1, 1.0, HELD_BACK, [("indices",)], said.append) == ({5: 1.0}, {})
    assert draw(6, 1, 1.0, HELD_BACK, [False], said.append) == ({8: 3.0}, {6: 0.2, 7: 0.9})
    monkeypatch.setattr(findable, "of_seed", fake(dict.fromkeys(range(100), (0.1, 0.1))))
    with pytest.raises(AgentError, match="only 0 of the 20 markets from seed 5 on"):
        draw(5, 2, 1.0, HELD_BACK, [True], said.append)
    said.clear()
    with pytest.raises(AgentError, match="only 0 of the 3 markets from seed 5 on"):         # no seed from the limit on is looked at
        draw(5, 1, 1.0, HELD_BACK, [True], said.append, limit=8)
    assert [text.split(":")[0] for text in said] == ["seed 5", "seed 6", "seed 7"]


def test_a_benchmark_with_a_floor_runs_on_the_markets_drawn_and_says_so(monkeypatch, tmp_path, market):
    made = []
    monkeypatch.setattr(findable, "of_seed", fake({3: (0.1, 0.1), 4: (2.0, 0.0), 5: (0.0, 0.5), 6: (1.0, 1.0)}))
    monkeypatch.setattr(bench, "marketwide_market", lambda seed, planted: made.append((seed, planted)) or market)
    monkeypatch.setattr(bench, "run_trial", lambda *a, **k: {"scorecard": None, "runs": []})
    options = dict(suite="marketwide", markets=2, runs=1, model=MODEL, say=lambda _: None)
    card = run_bench(tmp_path / "out", [Setup("one", None, series=True)], seed=3, findable_floor=1.0, **options)
    assert made == [(4, True), (6, True), (4, False)]
    assert card["bench"]["seeds"] == [4, 6] and card["bench"]["empty_seed"] == card["bench"]["seed"] == 4
    assert json.loads((tmp_path / "out" / "scorecard.json").read_text())["bench"]["drawn"] == {
        "floor": 1.0, "findable": {"4": 2.0, "6": 2.0}, "passed_over": {"3": 0.2, "5": 0.5}}
    assert "at least 1 findable effects" in (tmp_path / "out" / "scorecard.txt").read_text()
    card = run_bench(tmp_path / "plain", [Setup("one", None, series=True)], seed=3, **options)
    assert card["bench"]["seeds"] == [3, 4] and "drawn" not in card["bench"]                      # off unless asked for
    for bad in ({"findable_floor": 0}, {"findable_floor": 1.0, "suite": "graded"}, {"findable_floor": 1.0, "reserved": True}):
        with pytest.raises(AgentError, match="--findable-floor"):
            run_bench(tmp_path / "bad", [], **{**options, **bad})
