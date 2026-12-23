"""Five-minute finder commands with the offline stand-in and a real tool server."""
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from engine.agents import ROLE_TOOLS, AgentError
from engine.agents.scoring import _intraday_tickers, load_answers
from engine.agents.toolserver import tool_definitions
from engine.cli import main
from engine.config import Instance
from engine.instance import TEMPLATES
from engine.intraday_market import build_intraday_market
from engine.ledger import Ledger
from engine.runs import measured_with
from engine.sandbox import lockdown
from engine.sandbox.child import _result_table
from tests import agent_stub
from tests.agentkit import set_budget, use_stub
from tests.stores import set_config

OPEN = "finder_intraday_open.md"


def test_daily_tools_are_unchanged_and_the_long_search_is_shared():
    daily = tool_definitions("finder")
    tools = {t.name: t for t in tool_definitions("finder", "intraday")}
    assert list(tools) == list(ROLE_TOOLS["finder"])
    for store in ("noise", "disguised", "curated"):
        assert tool_definitions("finder", store) == daily
    test = tools["test_signal"]
    fields = test.input_schema["properties"]["outcome"]["properties"]
    assert fields["horizon"]["maximum"] == 78 and "overnight" in fields["window"]["description"]
    assert "whole sessions" in test.description and "divided by the horizon" not in test.description
    assert "block dates" in tools["register_signal"].description
    assert "bar ends" in tools["list_universe"].description
    assert "series beyond bars" in tools["list_universe"].description
    assert all('data.ref("NAME")' in tools[name].description for name in ("explore", "test_signal"))
    assert '{"ref": "NAME"}' in tools["chart"].description
    assert all("trial" in t.description for t in tools.values())

    def long_search(file):
        return (TEMPLATES / "roles" / file).read_text().split("## The long search")[1].split("## ")[0]

    assert long_search("finder_intraday.md") == long_search("finder.md")


@pytest.mark.parametrize("role", ["developer", "evaluator"])
@pytest.mark.parametrize("command", ["run", "trial"])
def test_finder_only_before_model_or_copy(research_instance, tmp_path, capsys, command, role):
    out = tmp_path / "out"
    options = ["--assignment", "unused.md"] if command == "run" else ["--out", str(out)]
    assert main(["agent", command, "--instance", str(research_instance.path), "--store", "intraday",
                 "--role", role, *options]) == 2
    assert "finder runs only" in capsys.readouterr().err
    assert not out.exists() and not Ledger(research_instance.ledger_dir).runs()


def test_upgrade_supplies_the_track_texts(research_instance, capsys):
    path = research_instance.path
    files = [path / "roles" / "finder_intraday.md", *sorted((path / "assignments").glob("finder_intraday*"))]
    assert len(files) == 5
    for f in files:
        f.unlink()
    command = ["upgrade-instance", "--instance", str(path)]
    assert main(command) == 0
    report = capsys.readouterr().out
    assert all(f.name in report and not f.exists() for f in files)
    assert main([*command, "--apply"]) == 0
    for f in files:
        assert f.read_bytes() == (TEMPLATES / f.relative_to(path)).read_bytes()


def test_single_session_rejects_bar_tables_but_accepts_as_many_funds_as_bars():
    data = SimpleNamespace(days=pd.date_range("2020-01-02 09:35", periods=78, freq="5min"))
    job = {"interval": "5m", "max_text": 40, "max_cells": 400}
    bars = pd.Series(range(78), index=data.days)
    for table in (bars, bars[::-1], bars.to_frame().T, bars.reset_index()):
        with pytest.raises(ValueError, match="summarise"):
            _result_table(table, data, job)

    summary = pd.Series(range(78), index=[f"FABLE-{i:02d}" for i in range(78)])
    assert _result_table(summary, data, job)["table"]["index"] == summary.index.tolist()
    assert _result_table(summary.to_frame().T, data, job)["table"]["columns"] == summary.index.tolist()
    assert len(_result_table(bars.iloc[:-1], data, job)["table"]["rows"]) == 77


def test_older_intraday_run_requires_the_original_universe(research_instance):
    inst = research_instance
    set_config(inst, "universe", tradeable=["FABLE-01"], non_traded=["FABLE-02"])
    record = {"measured_with": measured_with(inst)}
    assert _intraday_tickers(inst, record) == ["FABLE-01", "FABLE-02"]
    set_config(inst, "universe", non_traded=[])
    with pytest.raises(AgentError, match="original config/universe.yaml"):
        _intraday_tickers(inst, record)


def _replies(inst, run_id):
    path = inst.reports_dir / "runs" / run_id / "transcript.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    return [json.loads(e["tool_use_result"]["content"][0]["text"]) for e in events if e["type"] == "user"]


PAIR = """def signal(data):
    spread = np.log(data.series('FABLE-01') / data.series('FABLE-02'))
    return (spread - spread.rolling(60).mean()) / spread.rolling(60).std()
"""
OUTCOME = {"kind": "forward_relative_return", "symbol": "FABLE-01", "symbol_b": "FABLE-02",
           "window": "bars", "horizon": 10}


@pytest.mark.heavy
@pytest.mark.skipif(not lockdown.support()["ok"], reason="needs Landlock and seccomp")
def test_agent_registers_and_scores_on_the_discovery_block_only(tmp_path, capsys):
    inst, answers = build_intraday_market(tmp_path / "market", seed=0, planted=True)
    assert {r.kind for r in load_answers(answers).relationships} == {"pair", "volatility_persistence"}
    set_config(inst, "research", bootstrap_samples=100, lookahead_bands=1, lookahead_bands_at_registration=2)
    set_budget(inst, max_trials=3, max_tool_calls=10)
    scenario = {"mode": "tools", "calls": [
        ["list_universe", {}],
        ["explore", {"code": "def explore(data):\n    return {'sessions': data.clock().session.nunique()}"}],
        ["explore", {"code": "def explore(data):\n    return data.frame()"}],
        ["test_signal", {"code": PAIR, "outcome": OUTCOME}],
        ["chart", {"series": [{"symbol": "FABLE-01"}]}],
        ["register_signal", {"trial_id": "$last_test", "title": "Comparison", "predicts": "Relative return",
                             "reason": "Synthetic test"}],
        ["search_ledger", {}], ["search_ledger", {"id": "sig-0001"}],
    ]}
    stub = use_stub(inst, tmp_path / "stub", scenario, tmp_path / "work")
    args = ["--instance", str(inst.path)]
    assert main(["agent", "run", *args, "--role", "finder", "--store", "intraday", "--assignment", OPEN]) == 0
    ledger = Ledger(inst.ledger_dir)
    run, = ledger.runs()
    assert run["status"] == "closed" and run["store"] == "intraday" and run["totals"]["trials"] == 3
    observed, = agent_stub.observed(stub)
    assert observed["system_prompt"] == (TEMPLATES / "roles" / "finder_intraday.md").read_text()
    assert observed["argv"][1] == run["assignment"]["text"] == (TEMPLATES / "assignments" / OPEN).read_text()
    replies = _replies(inst, run["id"])
    universe, explored, huge, tested, blocked, registered, listed, detail = replies
    assert universe["result"]["bars"]["interval"] == "5m"
    assert explored["result"]["table"]["rows"][0][0] == universe["result"]["bars"]["sessions"]
    assert huge["status"] == "error" and "400" in huge["error"]["message"] and "result" not in huge
    assert tested["budget"]["trials_left"] == 0 and tested["budget"]["calls_left"] == 6
    assert blocked["rejection"]["check"] == "budget"
    assert registered["result"]["status"] == "registered" and registered["trials"] == 0
    assert set(registered["result"]["unseen"]) == {"from", "through", "note"}
    assert listed["result"]["signals"] and set(detail["result"]["item"]["unseen"]) == {"note"}
    card, = ledger.signals()
    assert card["store"] == "intraday" and card["confirmation"]["status"] == "confirmed"
    held = card["unseen"]["measurements"]["rank_correlation"]
    seen = json.dumps([replies, observed["system_prompt"], observed["argv"][1]])
    assert "confirm" not in seen and str(held) not in seen and "intraday_answers" not in seen

    capsys.readouterr()
    assert main(["handoff", *args, "--run", run["id"]]) == 0
    page = capsys.readouterr().out
    for text in ("intraday", "2017-01-01 to 2020-12-31", "2021-01-01 to 2022-12-31", "2023-01-01", "confirmed"):
        assert text in page
    assert "--role developer" not in page

    # The owner's re-check judges the same card, made to look like one from before the present rule.
    path = inst.ledger_dir / "signals" / "sig-0001" / "card.json"
    judged = card["unseen"].pop("judged")
    path.write_text(json.dumps(card))
    assert main(["recheck-signals", *args, "--store", "intraday", "--record"]) == 0
    assert "sig-0001 (Comparison): confirmed, as before." in capsys.readouterr().out
    again, = ledger.signals()
    assert again["rechecks"][0]["judged"] == judged and json.loads(path.read_text()) == card
    assert len(ledger.runs()) == 1 and ledger.runs()[0]["totals"]["trials"] == 3

    # Removing a fund used in the signal after launch must not change its replay.
    assert run["tickers"] == inst.all_tickers
    set_config(inst, "universe", tradeable=inst.all_tickers[1:])
    assert "FABLE-01" not in inst.all_tickers
    out = tmp_path / "score"
    assert main(["agent", "score", *args, run["id"], "--answers", str(answers), "--out", str(out)]) == 0
    result = json.loads((out / "scorecard.json").read_text())["runs"][0]["signals"][0]
    assert result["recomputed"] and result["matches"]["relationship"] == "spread"
    assert result["matches"]["bars"] == universe["result"]["days"]["count"] - 59


@pytest.mark.heavy
def test_synthetic_trial_has_private_answers_and_separate_ledgers(tmp_path):
    source, out = tmp_path / "source", tmp_path / "trial"
    assert main(["agent", "intraday-market", "--market", "noise", "--out", str(source), "--seed", "8"]) == 0
    inst = Instance(source)
    answers = inst.secrets_dir / "intraday_answers.yaml"
    assert load_answers(answers).expect_nothing and answers.stat().st_mode & 0o077 == 0
    scenario = {"mode": "tools", "calls": [
        ["search_ledger", {}],
        ["report_nothing_found", {"summary": "No result", "reasons": "No tests", "tried": "Nothing"}],
    ]}
    stub = use_stub(inst, tmp_path / "stub", scenario, tmp_path / "work")
    assert main(["agent", "trial", "--instance", str(source), "--store", "intraday", "--variants", "a,b,c",
                 "--answers", str(answers), "--out", str(out)]) == 0
    manifest = json.loads((out / "trial.json").read_text())
    assert manifest["assignment"] == OPEN and not Ledger(inst.ledger_dir).runs()
    assert len(set(r["instance"] for r in manifest["runs"])) == 3
    for variant, r in zip("abc", manifest["runs"]):
        copy = Instance(r["instance"])
        assert not (copy.secrets_dir / answers.name).exists()
        run, = Ledger(copy.ledger_dir).runs()
        assert run["id"] == r["run"] and run["store"] == "intraday"
        method = f"finder_intraday_method_{variant}.md"
        assert r["summary"]["assignment"]["method_file"] == method
        assert (TEMPLATES / "assignments" / method).read_text() in run["assignment"]["text"]
        replies = _replies(copy, run["id"])
        assert replies[0]["result"]["nothing_found"] == []
        assert answers.name not in json.dumps(replies)
    assert answers.name not in json.dumps(agent_stub.observed(stub))
    assert (out / "scorecard.txt").is_file()
    score = json.loads((out / "scorecard.json").read_text())
    assert score["summary"]["runs_passed"] == 3 and score["summary"]["passed"]
