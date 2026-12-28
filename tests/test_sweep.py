"""A grid's settings taken together: `sweep` in the backtest's reply. One made-up instance; its code runs in the sandbox."""
from __future__ import annotations

import json

import numpy as np
import pytest

from engine import tools
from engine.evaluation import evaluation_config
from engine.gates.edge import average_weights, fair_benchmark
from engine.gates.outlook import development_edge
from engine.ledger import Ledger
from engine.runs import end_run, open_run
from engine.sim.accounting import simulate
from engine.sim.decisions import trusted_factory
from engine.sim.walkforward import walk_forward
from engine.tools import sweep as module
from engine.tools.beside_mix import Measures
from engine.tools.records import _full
from engine.tools.strategies import account
from tests.test_tools_developer import TREND, inst, new_run, pytestmark  # noqa: F401 - the instance is a fixture

GRID = {"window": [60, 10, 40, 20], "weight": [0.8]}                      # not in order


def ran(inst, rid, code, **more):                                          # noqa: F811
    doc = tools.run_research_backtest(inst, rid, {"code": code, **more})
    assert doc["status"] == "ok", doc.get("error") or doc.get("rejection")
    return doc["result"], next(t for t in Ledger(inst.ledger_dir).trials(rid) if t["id"] == doc["trial_id"])


@pytest.fixture(scope="module")
def gridded(inst):                                                         # noqa: F811
    rid = new_run(inst)
    result, entry = ran(inst, rid, TREND, grid=GRID)
    yield inst, rid, result, entry
    end_run(inst, rid)


def yearly(equity, mix):
    a, b = (np.diff(v) / v[:-1] for v in (np.asarray(equity, float), np.asarray(mix, float)))
    return {"yearly_return": (equity[-1] / equity[0]) ** (252 / (len(equity) - 1)) - 1, "yearly_edge": (a - b).mean() * 252}


def test_the_figures_are_those_of_the_settings_run_one_by_one(gridded):
    inst, rid, result, entry = gridded                                     # noqa: F811
    found = result["sweep"]
    ctx = open_run(inst, rid)
    inputs, local = account(ctx)
    make, declared = trusted_factory(inputs.market, TREND, {})
    start = result["measured_from"]["bar"]
    options = dict(starting_cash=50_000, max_orders_per_week=local["max_orders_per_week"])
    settings, windows = evaluation_config(inst)[0], sorted(GRID["window"])
    equities, mixes, edges, rows = [], [], [], []
    for window in windows:
        run = simulate(inputs, make({"window": window, "weight": 0.8}), start=start, **options)
        mix = fair_benchmark(inputs, average_weights(run), starting_cash=50_000, start=start)
        equities.append(run.equity.to_numpy()), mixes.append(mix.equity.to_numpy())
        edges.append(yearly(equities[-1], mixes[-1])["yearly_edge"])
        fall = 1 - (equities[-1] / np.maximum.accumulate(equities[-1])).min()
        t = development_edge(run, inputs, starting_cash=50_000, settings=settings).edge.t
        rows.append([window, 0.8, pytest.approx(edges[-1], abs=6e-5), pytest.approx(t, abs=6e-3), pytest.approx(fall, abs=6e-5)])
    assert found["settings"] == 4 and found["failed"] == 0
    # one row a setting, by the parameters' values
    assert found["each_setting"] == {"columns": ["window", "weight", "yearly_edge", "edge_t", "worst_fall"], "rows": rows,
                                     "settings_without_a_row": 0}
    declared_row = next(r for r in found["each_setting"]["rows"] if r[0] == declared["window"])
    shown_edge = result["outlook"]["edge"]
    assert declared_row[2:4] == [pytest.approx(shown_edge["annual_edge"], abs=6e-5), pytest.approx(shown_edge["t"], abs=6e-3)]
    assert found["beat_fixed_mix"] == sum(e > 0 for e in edges) and found["share_beating_fixed_mix"] == found["beat_fixed_mix"] / 4

    def shown(section, place):
        return dict(zip(found["columns"], found[section][place]))

    account_of = [np.mean([v / v[0] for v in some], axis=0) for some in (equities, mixes)]
    for name, value in yearly(*account_of).items():
        assert shown("full_period", 0)[name] == pytest.approx(value, abs=6e-5), name
    order = np.argsort(edges, kind="stable")
    assert found["middle_setting"] == rows[order[1]] and found["best_setting"] == rows[order[-1]]
    assert shown("full_period", 1)["yearly_edge"] == pytest.approx(edges[order[1]], abs=6e-5)

    # the test days alone: each part starts equal on the close before the first of them
    first = start + 200 - start - 1
    tested = [np.mean([v[first:] / v[first] for v in some], axis=0) for some in (equities, mixes)]
    for name, value in yearly(*tested).items():
        assert shown("walk_forward", 0)[name] == pytest.approx(value, abs=6e-5), name
    chained = result["walk_forward"]["chained"]
    assert shown("walk_forward", 1)["sharpe"] == round(chained["sharpe"], 2)
    # the declared setting was run already
    assert entry["sweep_simulations"] == 3 and entry["sweep_seconds"] > 0


def test_it_comes_before_any_single_setting_and_adds_no_trial(gridded):
    _inst, _rid, result, entry = gridded
    keys = list(result)
    assert keys.index("sweep") < min(keys.index(k) for k in ("full_period", "walk_forward", "nearby_parameters"))
    assert entry["trials"] == 4 == result["trials_counted"]
    assert list(result["sweep"])[-1] == "best_setting" and result["sweep"]["full_period"][0][0].startswith("all settings")
    assert len(json.dumps(result["sweep"])) < 3_000


def test_without_several_settings_there_is_no_sweep(inst):                 # noqa: F811
    rid = new_run(inst)
    assert "sweep" not in ran(inst, rid, TREND)[0] and "sweep" not in ran(inst, rid, TREND, grid={"window": [20]})[0]
    end_run(inst, rid)


def in_process(inst, code, grid, **more):                                  # noqa: F811
    rid = new_run(inst)
    inputs, local = account(open_run(inst, rid))
    make, declared = trusted_factory(inputs.market, code, {})
    options = dict(starting_cash=50_000, max_orders_per_week=None)
    full = simulate(inputs, make(declared), start=60, **options)
    walk = walk_forward(inputs, make, declared, train_bars=200, test_bars=100, gap=2, start=60, **options)
    end_run(inst, rid)
    return module.whole_sweep(inputs, make, declared, grid, full, walk, {}, Measures(evaluation_config(inst)[0], None, None),
                              options=options, parallel=1, apart=None, **more)


def test_a_setting_that_fails_is_left_out_and_counted(inst, monkeypatch):  # noqa: F811
    from engine.sim.accounting import RuleBreach
    right = module._run

    def run(inputs, make, options, params, *rest):
        if params["weight"] == 0.5:
            raise RuleBreach(300, "whole account", "made up")
        return right(inputs, make, options, params, *rest)

    monkeypatch.setattr(module, "_run", run)
    found, count = in_process(inst, TREND, {"window": [10, 20], "weight": [0.8, 0.5]})
    assert found["settings"] == 4 and found["failed"] == 2 and count == 3
    assert [row[:2] for row in found["each_setting"]["rows"]] == [[10, 0.5], [10, 0.8], [20, 0.5], [20, 0.8]]
    assert found["each_setting"]["rows"][0][2:] == [None] * 3 and None not in found["each_setting"]["rows"][1]
    assert found["share_beating_fixed_mix"] == found["beat_fixed_mix"] / 2
    assert found["walk_forward"][1][-1] is None                            # no view beside the mix to take it from


def test_a_setting_that_never_trades_has_a_row(inst):                      # noqa: F811
    found, _ = in_process(inst, TREND, {"window": [10, 20], "weight": [0.0, 0.8]})
    # it holds cash, as its mix does: no edge, and no t. (Cash falls here, since this store's bills are a random walk.)
    assert found["failed"] == 0 and found["each_setting"]["rows"][0][:4] == [10, 0.0, 0.0, None]


def test_a_larger_grid_is_cut_evenly_and_says_so():
    found = [({"b": b, "a": a}, None if a == 7 else dict.fromkeys(module.FIGURES, 0.1)) for b in (2, 1) for a in range(12)]
    cut = module._each(["b", "a"], found)
    assert [row[:2] for row in cut["rows"]] == [[b, a] for b in (1, 2) for a in range(0, 12, 2)]
    assert cut["settings_without_a_row"] == 12 and len(module._each(["b", "a"], found[:20])["rows"]) == 20


def test_nothing_in_it_can_make_a_backtest_fail(inst, monkeypatch):        # noqa: F811
    monkeypatch.setattr(module, "_figures", lambda *a: 1 / 0)
    assert in_process(inst, TREND, {"window": [10, 20]}) == ({"unavailable": "the sweep could not be worked out (ZeroDivisionError)"}, 0)
    assert "unavailable" in module.whole_sweep(None, None, {}, {}, None, None, {}, None, options={}, parallel=1, apart=None)[0]


def test_a_strategys_card_leaves_it_out(gridded):
    inst, rid, _result, _entry = gridded                                   # noqa: F811
    doc = tools.submit_strategy(inst, rid, {"code": TREND, "title": "t", "description": "d", "rationale": "r"})
    assert doc["status"] == "ok", doc
    spec = Ledger(inst.ledger_dir).read_strategy(doc["result"]["strategy_id"])
    assert spec["development"]["sweep"]["settings"] == 4                   # kept for the owner
    card = _full(open_run(inst, rid), "strategy", spec["strategy_id"], spec)
    assert "sweep" not in card["development"] and card["development"]["full_period"]
