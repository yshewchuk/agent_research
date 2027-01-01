"""How closely a candidate's daily results follow recorded strategies: `overlap` in the backtest's reply.

One made-up instance with a few recorded strategies, whose code runs in the sandbox."""
from __future__ import annotations

import json
import os
import shutil
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from engine import tools
from engine.gates.edge import Edge, daily_returns, t_statistic
from engine.gates.outlook import development_edge
from engine.ledger import Ledger
from engine.runner import RunnerError, StrategyError
from engine.runs import end_run, open_run
from engine.similar import replay
from engine.tools import overlap as module
from engine.tools.records import _full
from engine.tools.strategies import account
from tests.test_tools_developer import STRATEGY, TREND, inst, new_run, pytestmark  # noqa: F401 - the instance is a fixture

PLANTED = 0.9182736                  # stands for any figure of an evaluation, a holdout or a paper account
WORDS = {"title": "t", "description": "d", "rationale": "r"}
IN_B = TREND.replace('{"AAA": params["weight"]}', '{"BBB": params["weight"]}')          # the same days in another fund
CASH = "PARAMS = {}\n\n\ndef decide(data, state, params):\n    return {}\n"


def rows(section) -> dict:
    return {row[0]: dict(zip(section["columns"], row)) for row in section["rows"]}


def backtest(inst, code, rid=None, **more):                         # noqa: F811
    own = rid or new_run(inst)
    doc = tools.run_research_backtest(inst, own, {"code": code, **more})
    assert doc["status"] == "ok", doc
    if rid is None:
        end_run(inst, own)
    return doc


@pytest.fixture(scope="module")
def recorded(inst):                                                  # noqa: F811
    """str-0001 follows a trend in AAA, str-0002 trades the signal, str-0003 stays in cash."""
    rid = new_run(inst)
    for i, code in enumerate((TREND, STRATEGY, CASH), 1):
        doc = backtest(inst, code, rid)
        assert doc["result"]["overlap"]["compared"] == i - 1
        spec = tools.submit_strategy(inst, rid, {"code": code, **WORDS, "title": f"number {i}"})
        assert spec["status"] == "ok", spec
    end_run(inst, rid)
    return inst


def logged(inst, doc) -> dict:                                       # noqa: F811
    return next(t for t in Ledger(inst.ledger_dir).trials(doc["run"]) if t["id"] == doc["trial_id"])


def test_a_copy_and_a_different_strategy_are_told_apart(recorded):
    doc = backtest(recorded, TREND.replace('"weight": 0.8', '"weight": 0.4'))
    section = doc["result"]["overlap"]
    found = rows(section)
    assert section["compared"] == 3 and list(found)[0] == "str-0001" and found["str-0001"]["title"] == "number 1"
    # half the size on the same days: the same edge. The returns are less alike only because this made-up store's cash
    # fund, which idle cash follows, swings as much as the others
    assert found["str-0001"]["edge_correlation"] > 0.99 and 0.8 < found["str-0001"]["return_correlation"] < 1
    assert abs(found["str-0002"]["edge_correlation"]) < 0.6 and found["str-0002"]["signals"] == ["sig-0001"]
    assert found["str-0003"]["edge_correlation"] is None and list(found)[-1] == "str-0003"      # cash moves with nothing
    assert "left_out" not in section and "counts no trial" in section["note"]
    # what they hold: the same fund on the same days at half the weight, now and then the same fund, nothing at all
    assert found["str-0001"]["holdings_overlap"] == pytest.approx(0.5, abs=0.03) and found["str-0003"]["holdings_overlap"] == 0
    # nothing is left of a strategy whose edge is half that of another; cash, which has no edge, is not taken out
    left = section["left"]
    assert left["taken_out"] == [sid for sid in found if sid != "str-0003"] and left["annual_edge"] != 0
    assert abs(left["annual_edge_left"]) < abs(left["annual_edge"]) / 10


def test_the_figures_are_those_of_the_two_accounts_on_their_shared_days(recorded):
    doc = backtest(recorded, IN_B)
    found = rows(doc["result"]["overlap"])["str-0002"]
    rid = new_run(recorded)
    ctx = open_run(recorded, rid)
    inputs, local = account(ctx)
    settings = module_settings(recorded)
    theirs = replay(ctx, "str-0002")                                 # measured from the signal's first value
    tools.run_research_backtest(recorded, rid, {"code": IN_B})
    tools.submit_strategy(recorded, rid, {"code": IN_B, **WORDS})
    sid = Ledger(recorded.ledger_dir).strategies()[-1]["strategy_id"]
    mine = replay(open_run(recorded, rid), sid)
    end_run(recorded, rid)
    a, b = (r.weights.iloc[-found["shared_days"]:] for r in (mine, theirs))
    common, larger = (float(sum(pick(a[f], b[f]).sum() for f in a.columns)) for pick in (np.minimum, np.maximum))
    assert found["holdings_overlap"] == round(common / larger, 2)
    returns, edges = zip(*((daily_returns(r), development_edge(r, inputs, starting_cash=local["starting_cash"],
                                                              settings=settings).edge.returns) for r in (mine, theirs)))
    shared = min(map(len, returns))
    assert found["shared_days"] == shared == len(theirs.equity) - 1 < len(returns[0])
    assert found["return_correlation"] == round(np.corrcoef(*(r[-shared:] for r in returns))[0, 1], 2)
    assert found["edge_correlation"] == round(np.corrcoef(*(e[-shared:] for e in edges))[0, 1], 2)


def test_what_is_left_is_the_edge_the_closest_do_not_explain():
    """Worked out from the normal equations: a strategy that is half of one recorded edge, with some of its own."""
    rng = np.random.default_rng(8)
    a, b, own = rng.normal(size=(3, 900)) * 0.01
    mine = 0.5 * a + own + 0.0004                                    # about 10% a year that neither has
    got = module._left(mine, {"str-0001": a + 0.001, "str-0002": (b + 0.0002)[-600:]}, 10, 252)
    y, design = mine[-600:], np.column_stack([np.ones(600), (a + 0.001)[-600:], (b + 0.0002)[-600:]])
    constant, first, second = np.linalg.solve(design.T @ design, design.T @ y)
    left = y - first * design[:, 1] - second * design[:, 2]
    assert got == {"taken_out": ["str-0001", "str-0002"], "shared_days": 600, "annual_edge": round(y.mean() * 252, 4),
                   "t": round(t_statistic(y, 10), 2), "annual_edge_left": round(constant * 252, 4), "t_left": round(t_statistic(left, 10), 2)}
    copy = module._left(mine, {"str-0001": 2 * mine}, 10, 252)
    assert (copy["annual_edge_left"], copy["t_left"]) == (0.0, None)


def test_a_strategy_that_covers_few_of_the_days_is_not_taken_out(monkeypatch):
    rng = np.random.default_rng(4)
    mine, weights = rng.normal(size=1000), pd.DataFrame({"AAA": np.ones(1000)})
    specs = [{"strategy_id": sid, "store": "disguised", "seen_through": 1} for sid in ("str-0001", "str-0002")]
    monkeypatch.setattr(module, "daily_returns", lambda run: mine)
    monkeypatch.setattr("engine.similar.held", lambda ctx, run: weights)
    ctx = SimpleNamespace(ledger=SimpleNamespace(strategies=lambda: specs), store="disguised", cap=1)
    measures = SimpleNamespace(dev=SimpleNamespace(edge=Edge(mine, 10, 252)), settings={})
    for many, taken in ((500, ["str-0001", "str-0002"]), (499, ["str-0001"])):
        days = {sid: module.Days(*(mine[-n:] + rng.normal(size=n) for _ in range(2)), weights.iloc[-n:])
                for sid, n in (("str-0001", 1000), ("str-0002", many))}
        monkeypatch.setattr(module, "_days_of", lambda *args, days=days: days)
        section, _ = module.overlap(ctx, None, None, {}, measures)
        assert len(section["rows"]) == 2 and sorted(section["left"]["taken_out"]) == taken
        assert section["left"]["shared_days"] == (500 if many == 500 else 1000)


def test_the_kept_days_come_back_as_they_were(tmp_path):
    held = pd.DataFrame({"BBB": [0.0, 0.5], "AAA": [1.0, 0.25]})
    module._write(tmp_path / "a.npz", module.Days(np.array([0.1, 0.2]), np.array([0.3, 0.4]), held))
    days = module._read(tmp_path / "a.npz")
    assert days.returns.tolist() == [0.1, 0.2] and days.edge.tolist() == [0.3, 0.4]
    pd.testing.assert_frame_equal(days.held, held)
    module._write(tmp_path / "b.npz", module.NOTHING)                 # one that could not be run
    assert module._read(tmp_path / "b.npz").returns.tolist() == [] and module._read(tmp_path / "b.npz").held.empty
    np.savez(tmp_path / "c.npz", returns=np.ones(2), edge=np.ones(2))
    assert module._read(tmp_path / "c.npz") is None                   # kept before the holdings were: run again


def module_settings(inst):                                           # noqa: F811
    from engine.evaluation import evaluation_config
    return evaluation_config(inst)[0]


def test_recorded_strategies_run_once_and_no_trial_is_counted(recorded):
    first = backtest(recorded, TREND)
    again = backtest(recorded, STRATEGY)                             # another run: the days are the instance's
    assert first["trials"] == again["trials"] == 1
    entry = logged(recorded, again)
    assert entry["overlap_simulations"] == 0 and entry["overlap_seconds"] >= 0 and entry["trials"] == 1
    assert rows(again["result"]["overlap"])["str-0002"]["edge_correlation"] == 1.0
    left = again["result"]["overlap"]["left"]                        # nothing is left of a recorded strategy sent again
    assert left["annual_edge_left"] == 0 and left["t_left"] is None and left["t"] is not None
    before = Ledger(recorded.ledger_dir).commit_count()
    shutil.rmtree(recorded.cache_dir / module.FOLDER)
    filled = backtest(recorded, STRATEGY)
    entry = logged(recorded, filled)
    assert entry["overlap_simulations"] == len(Ledger(recorded.ledger_dir).strategies()) and entry["trials"] == 1
    assert filled["result"]["overlap"] == again["result"]["overlap"]
    assert Ledger(recorded.ledger_dir).commit_count() == before + 3       # the run's start and end, and its one trial


def test_what_the_days_rest_on_names_their_folder(recorded):
    rid = new_run(recorded)
    ctx, settings = open_run(recorded, rid), module_settings(recorded)

    def folder(settings=settings, **changes):
        """The folder for the same run with something changed: `cap`, a `measured_with` key, or a price."""
        record = json.loads(json.dumps(ctx.record))
        bars = {k: v.copy() for k, v in ctx.data.bars.items()}
        if changes.pop("price", None):
            bars["close"][-1] += 0.01
        cap = changes.pop("cap", ctx.cap)
        record["measured_with"].update(changes)
        data = SimpleNamespace(bars=bars, **{k: getattr(ctx.data, k) for k in ("splits", "dividends", "series", "symbols", "series_names")})
        return module._folder(SimpleNamespace(whole_data=data, record=record, store=ctx.store, cap=cap, settings=ctx.settings,
                                              inst=recorded, ledger=ctx.ledger, simulator=record["measured_with"]["simulator"]), settings).name

    same = module._folder(ctx, settings).name
    assert folder() == same
    simulator = json.loads(json.dumps(ctx.simulator))
    simulator["starting_cash"] = 1
    others = [folder(cap=ctx.cap - 1), folder(price=True), folder(engine_commit="0" * 40), folder(simulator=simulator),
              folder(settings={**settings, "edge": {**settings["edge"], "fixed_mix_every_bars": 99}})]
    assert len({same, *others}) == 6
    end_run(recorded, rid)
    kept = list((recorded.cache_dir / module.FOLDER).iterdir())
    assert len(kept) == module.KEPT + 1                               # older data's folders are cleared away


def test_a_strategy_that_cannot_be_run_is_left_out_and_tried_again_another_day(recorded, monkeypatch):
    shutil.rmtree(recorded.cache_dir / module.FOLDER)
    calls = []

    def fails(ctx, sid):
        calls.append(sid)
        if sid == "str-0002":
            raise StrategyError({"type": "TimeLimit", "line": None, "message": "too slow"})
        return replay(ctx, sid)

    monkeypatch.setattr("engine.similar.replay", fails)
    section = backtest(recorded, TREND)["result"]["overlap"]
    assert "str-0002" not in rows(section) and section["left_out"] == {"could not be run on this data": 1}
    tried = len(calls)
    assert backtest(recorded, TREND)["result"]["overlap"] == section and len(calls) == tried
    yesterday = time.time() - module.RETRY_SECONDS - 1
    for file in (recorded.cache_dir / module.FOLDER).glob("*/*.npz"):
        os.utime(file, (yesterday, yesterday))
    backtest(recorded, TREND)
    assert calls[tried:] == ["str-0002"]
    shutil.rmtree(recorded.cache_dir / module.FOLDER)


def test_the_backtest_stands_whatever_happens_to_the_comparison(recorded, monkeypatch):
    def broken(ctx, sid):
        raise RunnerError("no sandbox")

    shutil.rmtree(recorded.cache_dir / module.FOLDER, ignore_errors=True)
    monkeypatch.setattr("engine.similar.replay", broken)
    assert backtest(recorded, TREND)["result"]["overlap"] == {
        "unavailable": "the comparison could not be worked out (RunnerError)"}
    monkeypatch.setattr(module, "FILL_SECONDS", 0.0)
    section = backtest(recorded, TREND)["result"]["overlap"]
    assert section["compared"] == 0 and section["rows"] == []
    assert list(section["left_out"]) == ["not run yet, and added by a later backtest"]


def test_the_runs_made_before_one_fails_are_counted(recorded, monkeypatch):
    calls = []

    def second_fails(ctx, sid):
        calls.append(sid)
        if len(calls) == 2:
            raise RunnerError("no sandbox")
        return replay(ctx, sid)

    shutil.rmtree(recorded.cache_dir / module.FOLDER, ignore_errors=True)
    monkeypatch.setattr("engine.similar.replay", second_fails)
    doc = backtest(recorded, TREND)
    assert "unavailable" in doc["result"]["overlap"] and logged(recorded, doc)["overlap_simulations"] == 1


def test_the_closest_are_chosen_before_rounding(monkeypatch):
    """Two strategies that round to the same figure: the closer one comes first, and is the one kept at the last row."""
    rng = np.random.default_rng(3)
    mine, noise = rng.normal(size=(2, 400))
    weights = pd.DataFrame({"AAA": np.ones(400)})
    near = {"str-0001": module.Days(mine + .13 * noise, mine, weights), "str-0002": module.Days(mine + .12 * noise, mine, weights)}
    exact = {sid: np.corrcoef(mine, days.returns)[0, 1] for sid, days in near.items()}
    assert exact["str-0002"] > exact["str-0001"] and len({round(v, 2) for v in exact.values()}) == 1
    specs = [{"strategy_id": sid, "store": "disguised", "seen_through": 1} for sid in ("str-0002", "str-0001")]
    ctx = SimpleNamespace(ledger=SimpleNamespace(strategies=lambda: specs), store="disguised", cap=1)
    measures = SimpleNamespace(dev=SimpleNamespace(edge=Edge(mine, 10, 252)), settings={})
    monkeypatch.setattr("engine.similar.held", lambda ctx, run: weights)
    monkeypatch.setattr(module, "daily_returns", lambda run: mine)
    monkeypatch.setattr(module, "CLOSEST", 1)
    for order in (near, dict(reversed(near.items()))):
        monkeypatch.setattr(module, "_days_of", lambda *args, order=order: order)
        specs.sort(key=lambda s: list(order).index(s["strategy_id"]))
        section, _ = module.overlap(ctx, None, None, {}, measures)
        assert section["compared"] == 2 and list(rows(section)) == ["str-0002"]
        assert rows(section)["str-0002"]["return_correlation"] == round(exact["str-0002"], 2)


def test_no_figure_of_an_evaluation_a_holdout_or_a_paper_account(recorded):
    """The section is the same, to the last character, whether or not the ledger holds them."""
    ledger = Ledger(recorded.ledger_dir)
    before = json.dumps(backtest(recorded, TREND)["result"]["overlap"])
    for spec in ledger.strategies():
        sid, checksum = spec["strategy_id"], spec["checksum"]
        ledger.record_holdout_release({"strategy_id": sid, "checksum": checksum, "signals": spec["signals"]})
        ledger.write_evaluation({"strategy_id": sid, "checksum": checksum, "verdict": "rejected",
                                 "failure_category": "holdout_edge", "holdout": {"t": PLANTED},
                                 "report": {"gates": [{"name": "holdout", "numbers": {"annual_edge": PLANTED}}]}})
        paper = ledger.path / "paper" / sid
        paper.mkdir(parents=True)
        (paper / "account.json").write_text(json.dumps({"equity": PLANTED, "correlation": PLANTED}))
    shutil.rmtree(recorded.cache_dir / module.FOLDER)
    after = json.dumps(backtest(recorded, TREND)["result"]["overlap"])
    assert after == before and str(PLANTED)[:4] not in after and "verdict" not in after and "holdout" not in after


def test_work_of_another_store_or_on_later_data_stays_out(recorded):
    rid = new_run(recorded)
    ctx = open_run(recorded, rid)
    end_run(recorded, rid)
    specs = [dict(s) for s in ctx.ledger.strategies()][:3]
    specs[0]["seen_through"], specs[1]["store"] = ctx.cap + 1, "curated"
    seen = SimpleNamespace(ledger=SimpleNamespace(strategies=lambda: specs), store=ctx.store, cap=ctx.cap)
    looked = []
    run = SimpleNamespace(interval="1d", equity=SimpleNamespace(to_numpy=lambda kind: np.ones(400)))
    measures = SimpleNamespace(dev=SimpleNamespace(edge=SimpleNamespace(returns=np.zeros(399))), settings={})
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("engine.similar.held", lambda ctx, run: pd.DataFrame())
        patch.setattr(module, "_days_of", lambda ctx, specs, *rest: (looked.extend(s["strategy_id"] for s in specs), {})[1])
        assert module.overlap(seen, run, None, {}, measures)[0]["compared"] == 0
    assert looked == ["str-0003"]


def test_a_real_backtest_in_the_record_of_what_was_tried(recorded):
    """The rest of `versions_of` is tested on made-up records in tests/test_tried.py."""
    code = STRATEGY.replace('"entry": 1.0', '"entry": 0.9').replace('return {"BBB"', 'return {} if data.price("BBB") < 0 else {"BBB"')
    rid = new_run(recorded)
    result = backtest(recorded, code, rid, grid={"entry": [0.7, 0.9]}, claim="lower_risk", tries="Lower bar, both funds")["result"]
    tried = tools.search_ledger(recorded, rid, {"versions_of": "sig-0001"})["result"]["tried"]
    end_run(recorded, rid)
    found = [dict(zip(tried["columns"], row)) for row in tried["rows"]]
    (row,) = [r for r in found if r["tries"]]
    assert row == {"id": row["id"], "tries": "Lower bar, both funds", "claim": "lower_risk", "funds": ["AAA", "BBB"],
                   "params": {"entry": [0.9, 0.7], "weight": 0.9}, "other_signals": [], "position_details": [],
                   "annual_edge": round(result["outlook"]["edge"]["annual_edge"], 4), "t": round(result["outlook"]["screen"]["t"], 2),
                   "walk_forward_sharpe": round(result["walk_forward"]["chained"]["sharpe"], 2), "submitted_as": None}
    assert "str-0002" in [r["submitted_as"] for r in found]


def test_the_card_leaves_it_out(recorded):
    ledger = Ledger(recorded.ledger_dir)
    spec = next(s for s in ledger.strategies() if s["strategy_id"] == "str-0002")
    assert spec["development"]["overlap"]["compared"] == 1                    # kept for the owner
    rid = new_run(recorded)
    card = _full(open_run(recorded, rid), "strategy", "str-0002", spec)
    end_run(recorded, rid)
    assert "overlap" not in card["development"] and card["development"]["full_period"]


def test_its_reply_is_short(recorded):
    assert len(json.dumps(backtest(recorded, TREND)["result"]["overlap"])) < 2_500
