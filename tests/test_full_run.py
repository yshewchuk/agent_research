"""Rehearse the three handoffs on one made-up, calendar-dated market."""
from __future__ import annotations

import json
import re
import shutil
from datetime import date

import pytest

from engine import cli, evaluation, runs, storage, workingcopy
from engine.agents import controls
from engine.agents.launcher import fill_signal
from engine.config import Instance
from engine.gates.market import Planted, synthetic_market
from engine.ingest.market_days import MANIFEST_KEY
from engine.instance import init_instance
from engine.ledger import Ledger
from engine.sandbox import lockdown
from engine.storage import LocalStorage, open_storage
from engine.tools import call_tool
from engine.util import pretty_json
from tests.stores import set_config, write_store
from tests.test_unseen import numbers_in

SUPPORT = lockdown.support()
pytestmark = pytest.mark.skipif(not SUPPORT["ok"], reason="sandbox unavailable: " + ", ".join(SUPPORT["missing"]))
HELD = 504
SIGNAL = '''def signal(data):
    return (data.series("REF") - 100) / 10
'''


def market_instance(folder, store):
    numbered = store == "disguised"
    inst = Instance(init_instance(folder, "calibration" if numbered else "research"))
    market = synthetic_market(1560, seed=0, planted=Planted("SC", 0.85, 0.6))
    dates = sorted(set(market.bars.date))
    # Place the cap between files in both stores. The dated store partitions by
    # year and the numbered one by blocks of 250 days.
    last_dev = max(i for i, d in enumerate(dates) if d.year == 2003)
    bars, splits, dividends = market.bars, market.splits, market.dividends
    mapping = None
    names = [*market.tradeable, market.reference]
    if numbered:
        days = {d: 4999 + i - last_dev for i, d in enumerate(dates)}
        bars = bars.assign(date=bars.date.map(days), known_date=bars.known_date.map(days))
        splits = splits.assign(known_date=splits.known_date.map(days))
        dividends = dividends.assign(known_date=dividends.known_date.map(days))
        dates = list(days.values())
        mapping = {f"Fund{i}": name for i, name in enumerate(names)}
        names = list(mapping)
    cap = dates[last_dev]
    lake = write_store(inst, store, bars, splits, dividends, cap, mapping=mapping, finder_unseen_bars=HELD)
    if not numbered:
        lake.put(MANIFEST_KEY, pretty_json({"days": {d.isoformat(): {"status": "ok"} for d in dates}}))
    set_config(inst, "universe", tradeable=names[:-1], non_traded=names[-1:], benchmark_fund=names[0])
    set_config(inst, "costs", cash_rate_source=None, cash_rate_flat_annual=0.02)
    set_config(inst, "evaluation", agent_may_release_holdout=True)
    return inst, dates, last_dev


def call(inst, run, tool, **args):
    reply = call_tool(inst, run["id"], tool, args)
    assert reply["status"] == "ok", reply
    return reply


def chain(inst, store):
    lake, ledger = open_storage(inst), Ledger(inst.ledger_dir)
    assignments = inst.path / "assignments"
    finder = runs.start_run(inst, lake, "finder", store, assignments / "finder_open.md")
    tested = call(inst, finder, "test_signal", code=SIGNAL, outcome=dict(kind="forward_return", symbol="SC", horizon=1))
    registered = call(inst, finder, "register_signal", trial_id=tested["trial_id"], title="Reference pressure",
                      predicts="Higher values predict a rise.", reason="Demand may persist into the next session.")
    sid = registered["result"]["signal_id"]
    found = call(inst, finder, "search_ledger", id=sid)
    runs.end_run(inst, finder["id"])
    unseen = ledger.read_signal(sid)["unseen"]
    assert unseen["bars"] == HELD and unseen["measurements"]
    # the planted relationship holds on the held-back bars, so a developer may build on it
    assert ledger.read_signal(sid)["confirmation"] == {"status": "confirmed", "reason": None}
    # The fact and length of the stretch are public. Its measurements and
    # dates must stay out of every reply the finder can act on.
    secret = set(numbers_in(unseen))
    assert unseen["measurements"]["rank_correlation"] in secret
    for reply in (tested, registered, found):
        assert all(repr(value) not in json.dumps(reply) for value in secret)
        assert str(unseen["first_day"]) not in json.dumps(reply)
        assert str(unseen["last_day"]) not in json.dumps(reply)

    prompt = inst.path / "developer_one.md"
    prompt.write_text(fill_signal(inst, "developer", store, (assignments / prompt.name).read_text(), sid))
    developer = runs.start_run(inst, lake, "developer", store, prompt)
    assert developer["assignment"]["text"].count(sid) == 2
    cases = controls._cases([sid, *(f"sig-{i:04d}" for i in range(2, 9))], 0)
    fields = next(fields for fields, answer in cases if answer["kind"] == "known_good")
    call(inst, developer, "run_research_backtest", code=fields["code"])
    submitted = call(inst, developer, "submit_strategy", **fields)["result"]
    strategy = submitted["strategy_id"]
    runs.end_run(inst, developer["id"])

    prompt = inst.path / "evaluator_one.md"
    prompt.write_text((assignments / prompt.name).read_text().replace("{strategy_id}", strategy))
    evaluator = runs.start_run(inst, lake, "evaluator", store, prompt, strategy_id=strategy)
    submission = call(inst, evaluator, "read_submission", strategy_id=strategy)["result"]
    assert submission["code"] == fields["code"]
    call(inst, evaluator, "review_code", strategy_id=strategy, finding="clean", evidence=[
        dict(source="strategy", quote=fields["code"].splitlines()[-1], why="Trades the stated sign.")])
    result = call(inst, evaluator, "evaluate", strategy_id=strategy)["result"]
    runs.end_run(inst, evaluator["id"])
    ev = ledger.read_evaluation(result["evaluation_id"])
    assert ev["verdict"] == result["verdict"] == "tested" and ev["holdout_released"]
    assert ev["report"]["gates"][-1]["numbers"]["clears_bar"] is True             # the planted edge is as strong as ever
    return (finder, developer, evaluator), ev


@pytest.fixture(scope="module")
def rehearsal(tmp_path_factory):
    inst, dates, last_dev = market_instance(tmp_path_factory.mktemp("rehearsal") / "instance", "curated")
    ledger = Ledger(inst.ledger_dir)
    index = json.loads(open_storage(inst).get("curated/index.json"))
    after = {e["key"] for e in index["files"] if e["dataset"] == "bars_daily"
             and e["date_max"] > dates[last_dev].isoformat()}
    get, loaded = LocalStorage._get, []

    def check_before_read(self, key):
        if key in after:
            release, = ledger.holdout_releases()
            path = f"holdouts/{release['checksum']}.json"
            assert json.loads(ledger.first_committed(path)) == release
            loaded.append(key)
        return get(self, key)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(LocalStorage, "_get", check_before_read)
        records, ev = chain(inst, "curated")
    assert loaded and set(loaded) == after
    caps = [date.fromisoformat(run["cap"]) for run in records]
    assert caps == [dates[last_dev - HELD], dates[last_dev], dates[last_dev]]
    assert records[0]["unseen_through"] == dates[last_dev].isoformat()
    return inst, records, ev


def test_same_gate_numbers_with_day_numbers(rehearsal, tmp_path):
    inst, _, dated = rehearsal
    other, _, _ = market_instance(tmp_path / "numbered", "disguised")
    _, numbered = chain(other, "disguised")
    assert dated["checksum"] == numbered["checksum"]

    def compare(left, right):
        if isinstance(left, dict):
            assert left.keys() == right.keys()
            for key in left:
                compare(left[key], right[key])
        elif isinstance(left, list):
            for a, b in zip(left, right, strict=True):
                compare(a, b)
        elif isinstance(left, float):
            assert left == pytest.approx(right, rel=1e-9, abs=1e-12)
        else:
            assert left == right

    compare(dated["report"]["gates"], numbered["report"]["gates"])


def test_owner_pages_need_no_storage_or_working_copy(rehearsal, monkeypatch, capsys):
    inst, records, ev = rehearsal

    def forbidden(*args, **kwargs):
        pytest.fail("an owner page reached the data")

    for module in (cli, storage, runs, evaluation):
        monkeypatch.setattr(module, "open_storage", forbidden)
    for module in (workingcopy, runs, evaluation):
        monkeypatch.setattr(module, "build_working_copy", forbidden)
    monkeypatch.setattr(LocalStorage, "_get", forbidden)
    monkeypatch.setattr(Instance, "load_config", forbidden)
    for run, commands in zip(records, [
        ["--role developer --assignment developer_one.md --signal sig-0001", "developer_open.md"],
        ["--role evaluator --assignment evaluator_one.md --strategy str-0001", "agent_may_release_holdout**  true"],
        ["research trace", "--evaluation ev-0001"],
    ], strict=True):
        assert cli.main(["handoff", "--instance", str(inst.path), "--run", run["id"]]) == 0
        text = capsys.readouterr().out
        assert all(command in text for command in commands)
        assert f"--instance {inst.path}" in text
        if run["role"] != "evaluator":
            assert "--store curated" in text

    path = "report.gates.screen.checks.edge_t.numbers.t"
    value = ev["report"]["gates"][3]["checks"][0]["numbers"]["t"]
    assert cli.main(["trace", "--instance", str(inst.path), "--evaluation", ev["evaluation_id"], "--number", path]) == 0
    text = capsys.readouterr().out
    assert f"`{path}` = {value}" in text and "BROKEN" not in text
    assert re.search(r"(\d+) links checked, \1 hold\.$", text)


@pytest.mark.parametrize("change,broken", [("code", "Strategy checksum"), ("trial", "Trial count"),
                                           ("order", "precedes evaluation commit")])
def test_trace_detects_tampering(rehearsal, tmp_path, monkeypatch, capsys, change, broken):
    inst, records, ev = rehearsal
    copy = Instance(init_instance(tmp_path / "copy"))
    shutil.copytree(inst.ledger_dir, copy.ledger_dir, dirs_exist_ok=True)
    if change == "code":
        code = copy.ledger_dir / "strategies" / ev["strategy_id"] / "code.py"
        code.write_text(code.read_text().replace("0.7", "0.6", 1))
    elif change == "trial":
        log = copy.ledger_dir / "trials" / f"{records[1]['id']}.jsonl"
        log.write_text("".join(log.read_text().splitlines(keepends=True)[1:]))
    else:
        # Swap only the order check's arguments. The copy keeps its entire history.
        precedes = Ledger.precedes
        monkeypatch.setattr(Ledger, "precedes", lambda ledger, a, b: precedes(ledger, b, a))
    assert cli.main(["trace", "--instance", str(copy.path), "--evaluation", ev["evaluation_id"]]) == 1
    assert any(broken in line and "BROKEN" in line for line in capsys.readouterr().out.splitlines())
