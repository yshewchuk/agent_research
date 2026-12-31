"""One real check after registration: a strategy without any weakness, whose final test the evaluator would open if it were
asked to, goes through the step (engine/registered.py) and no final test is opened.

The market is that of tests/test_evaluation_wiring.py on real dates, as the owner's own store has them. The code runs in the
sandbox, so this needs Landlock and seccomp; elsewhere it is skipped with the reason shown."""
from datetime import date, datetime, timezone

import pytest
import yaml

import engine.evaluation as wiring
from engine import registered, tools
from engine.config import Instance
from engine.evaluation import evaluate_strategy
from engine.gates.market import Planted, synthetic_market
from engine.ingest.market_days import MANIFEST_KEY
from engine.instance import init_instance
from engine.ledger import Ledger
from engine.registered import settings_of
from engine.runs import end_run, start_run
from engine.sandbox import lockdown
from engine.sessions import sessions_between
from engine.storage import open_storage
from engine.util import pretty_json
from tests.stores import set_config, write_store
from tests.test_evaluation_wiring import BARS, DEV, FORM, GOOD, OUTCOME, SIGNAL

SUPPORT = lockdown.support()
pytestmark = [pytest.mark.heavy, pytest.mark.skipif(
    not SUPPORT["ok"], reason="runner isolation needs x86_64 Linux with Landlock and seccomp: " + "; ".join(SUPPORT["missing"]))]


def planted(folder, **research) -> tuple[Instance, date, date]:
    """(an instance with the market on real dates, its cap, its last day)."""
    days = sessions_between(date(2017, 1, 3), date(2024, 12, 31))[:BARS]
    cap, last = days[DEV - 1], days[-1]
    inst = Instance(init_instance(folder, "research"))
    market = synthetic_market(BARS, seed=0, planted=Planted("SC", 0.6, 0.6))
    day = dict(zip(sorted(set(market.bars["date"])), days))
    write_store(inst, "curated", market.bars.assign(date=market.bars["date"].map(day), known_date=market.bars["known_date"].map(day)),
                market.splits.assign(known_date=market.splits["known_date"].map(day)),
                market.dividends.assign(known_date=market.dividends["known_date"].map(day)), cap=cap)
    open_storage(inst).put(MANIFEST_KEY, pretty_json({"days": {str(d): {"status": "ok"} for d in days}}))
    set_config(inst, "universe", tradeable=["EQ", "SC", "IN", "BD"], non_traded=["REF"], benchmark_fund="EQ", inverse_of={}, series=[])
    set_config(inst, "costs", cash_rate_source=None, cash_rate_flat_annual=0.02)
    set_config(inst, "research", bootstrap_samples=100, walk_forward_train_bars=500, walk_forward_test_bars=250, walk_forward_gap=2, **research)
    set_config(inst, "data", strength_at_registration={"since": str(datetime.now(timezone.utc).date()), "least_free_gb": 0, "most_load": 1000})
    settings = yaml.safe_load((inst.config_dir / "evaluation.yaml").read_text())
    settings["stress"].update(missed_order_seeds=5, resampling_samples=200)
    settings["evidence"].update(samples=500)
    set_config(inst, "evaluation", **settings)
    runner = yaml.safe_load((inst.config_dir / "runner.yaml").read_text())
    runner["limits"].update(decision_seconds=5, simulation_seconds=120)
    set_config(inst, "runner", limits=runner["limits"], jobs_dir=str(inst.path / "jobs"))
    return inst, cap, last


def test_a_strategy_without_any_weakness_goes_through_and_its_final_test_stays_closed(tmp_path, monkeypatch):
    inst, cap, last = planted(tmp_path / "an instance")
    finder = start_run(inst, open_storage(inst), "finder", "curated")["id"]
    tested = tools.test_signal(inst, finder, {"code": SIGNAL, "outcome": OUTCOME})
    card = tools.register_signal(inst, finder, {"trial_id": tested["trial_id"], "title": "t", "predicts": "SC's next day", "reason": "planted"})
    assert card["status"] == "ok", (tested, card)
    end_run(inst, finder)
    developer = start_run(inst, open_storage(inst), "developer", "curated")["id"]
    assert tools.run_research_backtest(inst, developer, {"code": GOOD})["status"] == "ok"
    sid = tools.submit_strategy(inst, developer, dict(FORM, code=GOOD))["result"]["strategy_id"]
    end_run(inst, developer)

    loads, real = [], wiring._load
    monkeypatch.setattr(wiring, "_load", lambda inst, storage, store, cap, symbols=None: loads.append(cap) or real(inst, storage, store, cap, symbols))
    said, ledger = [], Ledger(inst.ledger_dir)
    assert registered.run(inst, settings_of(inst), said.append), said
    (found,) = ledger.evaluations()
    assert found["verdict"] == "holdout_not_released" and found["weaknesses"] == [] and found["holdout_requested"] is False
    assert ledger.holdout_releases() == [] and set(map(str, loads)) == {str(cap)}              # and nothing after the cap was loaded
    rows = {row["id"]: row for row in ledger.strengths()}
    assert set(rows) == {"sig-0001", sid} and rows[sid]["strength"] > 0 and rows[sid]["parts"]["test"] == rows[sid]["parts"]["paper"] == 0
    assert rows[sid]["paper"] == "started" and not registered._tries(inst)
    # nothing but the step's own choice kept it closed: asked to, the evaluator opens it at once
    assert evaluate_strategy(inst, sid)["holdout_released"] is True and len(ledger.holdout_releases()) == 1 and str(loads[-1]) == str(last)
