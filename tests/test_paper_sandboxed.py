"""Paper trading against the evaluator itself, on a strategy it really tested: the same numbers over the
same days, and nothing of it in any agent tool's reply. The strategies run in the sandbox here."""
from __future__ import annotations

import dataclasses
import json
import re
import shutil
from datetime import date, timedelta, timezone

import pytest

from engine import cli, paper, paper_page, runs
from engine.agents import controls
from engine.config import Instance
from engine.gates import core
from engine.ledger import Ledger
from engine.sandbox import lockdown
from engine.sessions import closes, sessions_between
from engine.storage import open_storage
from engine.tools import ROLE_TOOLS, TOOL_NAMES, call_tool
from tests import test_full_run
from tests.paperkit import World
from tests.test_full_run import chain, market_instance

SUPPORT = lockdown.support()
pytestmark = [pytest.mark.heavy,
              pytest.mark.skipif(not SUPPORT["ok"], reason="sandbox unavailable: " + ", ".join(SUPPORT["missing"]))]


def on_sessions(*args, **kwargs):
    """The made-up market, on days the exchange was open."""
    market = market_of(*args, **kwargs)
    days = sorted(set(market.bars.date))
    real = dict(zip(days, sessions_between(days[0], days[-1] + timedelta(days=200)), strict=False))

    def moved(frame):
        return frame.assign(**{c: frame[c].map(real) for c in ("date", "known_date") if c in frame})

    return dataclasses.replace(market, bars=moved(market.bars), splits=moved(market.splits),
                               dividends=moved(market.dividends))


market_of = test_full_run.synthetic_market


@pytest.fixture(scope="module")
def passed(tmp_path_factory):
    """(instance, evaluation, the evaluator's own holdout run, its fair benchmark's), after a real pass."""
    seen = {"simulate": [], "fair_benchmark": []}

    def watched(name):
        original = getattr(core, name)

        def run(*args, **kwargs):
            seen[name].append(original(*args, **kwargs))
            return seen[name][-1]
        return run

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(test_full_run, "synthetic_market", on_sessions)
        patch.setattr(test_full_run, "HELD", 400)         # with holidays the four years have fewer days
        inst, _, _ = market_instance(tmp_path_factory.mktemp("paper") / "instance", "curated")
        for name in seen:
            patch.setattr(core, name, watched(name))
        _, evaluation = chain(inst, "curated")
    return inst, evaluation, seen["simulate"][-1], seen["fair_benchmark"][-1]


@pytest.fixture
def traded(passed, tmp_path, monkeypatch):
    """A copy of that instance in which paper trading began on the holdout's first day and ran to its last."""
    inst, evaluation, *_ = passed
    copy = Instance(shutil.copytree(inst.path, tmp_path / "traded" / "instance"))
    # the approved accounts hold strategies with the older verdict: this one, as it was recorded then
    ledger = Ledger(copy.ledger_dir)
    file = ledger.path / "evaluations" / f"{evaluation['evaluation_id']}.json"
    with ledger._writing("made up: the older verdict"):
        file.write_text(file.read_text().replace('"verdict": "tested"', '"verdict": "passed"'))
    start = date.fromisoformat(evaluation["holdout"]["measured_from"]["day"])
    monkeypatch.setattr(paper, "first_session", lambda spec, ev: start)
    end = closes(date.fromisoformat(evaluation["holdout"]["last_day"])).astimezone(timezone.utc) + timedelta(hours=2)
    outcome, = paper.update(copy, clock=lambda: end)
    assert not outcome.failed, outcome
    return copy, end


def test_the_same_as_the_evaluator(passed, traded):
    _, evaluation, run, fair = passed
    inst, end = traded
    record = paper.read_record(Ledger(inst.ledger_dir), evaluation["strategy_id"])
    holdout = evaluation["report"]["gates"][-1]
    assert len(record.days) == len(run.equity) == evaluation["holdout"]["bars"] == holdout["numbers"]["bars"]
    assert [d["equity"] for d in record.days] == run.equity.tolist()
    assert [d["cash"] for d in record.days] == run.cash.tolist()
    assert [d["dividends"] for d in record.days] == run.dividends.tolist() and any(run.dividends)
    assert [d["interest"] for d in record.days] == run.interest.tolist()
    funds = list(run.shares)
    assert [[d["shares"].get(f, 0) for f in funds] for d in record.days] == run.shares.to_numpy().tolist()
    fills = [(run.start + i, f["fund"], f["shares"], f["price"], f["cost"])
             for i, d in enumerate(record.days) for f in d["fills"]]
    assert fills == [(f.bar, f.fund, f.shares, f.price, f.cost) for f in run.fills] and len(fills) > 50
    assert [d["comparisons"]["fair_mix"]["equity"] for d in record.days] == fair.equity.tolist()
    assert record.days[-1]["equity"] / record.days[0]["equity"] - 1 == pytest.approx(holdout["numbers"]["total_return"])
    assert sum(len(d["fills"]) for d in record.days) == holdout["numbers"]["orders"]
    # the page can read a real evaluation: a day of records written years late is no evidence, and it says so
    text = "\n".join(map(str, paper_page.build(inst, clock=lambda: end).lines))
    assert "Nothing to compare yet" in text and f"| Trades | {len(fills)} | 0 |" in text
    expected = paper_page.expectation(evaluation, 60)
    assert expected["works"][0] < expected["works"][1] and expected["empty"][0] < 0 < expected["empty"][1]
    assert expected["needed"] >= 1 and "return" in expected


# ---------- agents ----------

def replies(inst) -> dict[str, list]:
    """Every tool of every role, called on this instance: {tool: its replies}, without run ids and times."""
    lake, ledger, out, ids = open_storage(inst), Ledger(inst.ledger_dir), {}, []

    def start(role, **kwargs):
        name = {"finder": "finder_open.md", "developer": "developer_open.md", "evaluator": "evaluator_open.md"}[role]
        ids.append(runs.start_run(inst, lake, role, "curated", inst.path / "assignments" / name, **kwargs)["id"])

    def call(tool, status="ok", **args):
        reply = call_tool(inst, ids[-1], tool, args)
        assert reply["status"] == status, reply
        out.setdefault(tool, []).append(reply)
        return reply

    def look_up():
        call("list_universe")
        call("search_ledger")
        for text in ("paper", "2005", "days"):
            call("search_ledger", query=text)
        call("search_ledger", id="sig-0001")

    volume = 'def signal(data):\n    return ta.zscore(data.series("SC", "volume"), 40)\n'
    start("finder")
    look_up()
    call("explore", code='def explore(data):\n    return data.frame().tail(3)\n')
    call("chart", series=[{"symbol": "SC"}])
    tested = call("test_signal", code=volume, outcome={"kind": "forward_volume", "symbol": "SC", "horizon": 1})
    card = call("register_signal", trial_id=tested["trial_id"], title="Volume persists", predicts="Busy follows busy.",
                reason="Attention lasts.")
    call("correct_signal", signal_id=card["result"]["signal_id"], correction="It fades within days.")
    call("request_tool", need="Something the tools lack.", why="To ask a further question.")
    start("finder")
    call("report_nothing_found", summary="nothing", reasons="none held", tried="little")
    runs.end_run(inst, ids[-1])
    start("developer")
    look_up()
    call("explore", code='def explore(data):\n    return data.signal("sig-0001").tail(3)\n')
    call("chart", code='def chart(data):\n    return {"signal": data.signal("sig-0001")}\n')
    fields = next(f for f, answer in controls._cases(["sig-0001", *(f"sig-{i:04d}" for i in range(2, 9))], 0)
                  if answer["kind"] == "known_good")
    fields = {**fields, "title": "Another", "code": fields["code"].replace("0.7", "0.6")}
    call("check_constraints", code=fields["code"])
    call("run_research_backtest", code=fields["code"])
    submitted = call("submit_strategy", **fields)["result"]["strategy_id"]
    start("developer")
    call("decline", signal_ids=["sig-0001"], reasons="none", tried="little")
    start("evaluator")
    call("list_universe")
    call("list_submissions")
    call("read_submission", strategy_id=submitted)
    call("review_code", strategy_id=submitted, finding="clean", evidence=[
        {"source": "strategy", "quote": fields["code"].splitlines()[-1], "why": "Trades the stated sign."}])
    call("evaluate", strategy_id=submitted)
    start("evaluator")
    call("nothing_to_evaluate")
    text = json.dumps(out, sort_keys=True).replace(str(inst.path), "INSTANCE")
    for i, rid in enumerate(ids):
        text = text.replace(rid, f"run {i}")
    text = re.sub(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", "TIME", text)
    text = re.sub(r'"(seconds|elapsed_seconds)": [\d.e-]+', r'"\1": 0', text)
    assert ledger.strategies()
    return json.loads(text)


def test_no_agent_tool_shows_any_of_it(passed, traded, tmp_path):
    inst, *_ = passed
    # one folder name for both: an evaluator's replies have the instance's own name taken out
    without = Instance(shutil.copytree(inst.path, tmp_path / "without" / "instance"))
    with_paper, end = traded
    # Both ledgers get the same extra submission. Only one owner follows it.
    with pytest.MonkeyPatch.context() as patch:
        for copy in (without, with_paper):
            sid = World(copy.path, patch).untested()
    paper.follow(with_paper, sid, "owner observation only")
    paper_page.build(with_paper, clock=lambda: end).publish(with_paper, "paper", "latest")
    assert list((with_paper.ledger_dir / "paper").rglob("*.json"))
    decision = with_paper.ledger_dir / "paper" / "forward" / sid / "0001" / "follow.json"
    original = decision.read_bytes()
    before, after = replies(without), replies(with_paper)
    assert decision.read_bytes() == original
    assert set(before) == set(TOOL_NAMES) == {t for tools in ROLE_TOOLS.values() for t in tools}
    for tool in TOOL_NAMES:
        assert before[tool] == after[tool], tool
    # and the paper records are as they were
    assert not paper.altered(Ledger(with_paper.ledger_dir), "str-0001")


def test_it_is_not_a_tool():
    assert not [t for t in TOOL_NAMES if "paper" in t or "follow" in t]
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["tool", "paper", "--run", "x"])
