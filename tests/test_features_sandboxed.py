"""Sessions with drawn developer features, from the command to what becomes of their strategies. First that a session with a
draw reads word for word what one with the line in research.yaml reads. Then a strategy on an unconfirmed signal, from a session
that drew the choice by strength while research.yaml says confirmed, through everything that comes after a session.

Submitted code runs in the sandbox, so these tests need Landlock and seccomp. They share one instance and run in order."""
import json
import re

import pytest

from engine import confirmation, registered, tools
from engine.agents import launcher, toolserver
from engine.cli import main
from engine.ledger import Ledger
from engine.registered import settings_of
from engine.runs import end_run, start_run
from engine.storage import open_storage
from engine.tools import time_shift
from tests import agent_stub
from tests.agentkit import MODEL, ledger_rows, use_stub
from tests.stores import set_config
from tests.test_evaluation_wiring import FORM, GOOD, OUTCOME, SIGNAL
from tests.test_registered_check import planted, pytestmark  # noqa: F401 - the marks: heavy, and only with a sandbox

FEATURES = ("backtest_details", "backtest_time_shift", "strategy_signals", "strength_shown")
SID, STRATEGY = "sig-0001", "str-0001"
OTHER = SIGNAL.replace("rolling(250)", "rolling(200)")          # measured from earlier on: enough days for the time shift


def lines(inst, on: bool) -> None:
    set_config(inst, "research", backtest_details=on, backtest_time_shift=on, strength_shown=on, strategy_signals="strength" if on else "confirmed", least_strength=0.1)


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """The planted market, with a signal that is strong and that its unseen bars did not confirm, and one that they did."""
    folder = tmp_path_factory.mktemp("features")
    inst, *_ = planted(folder / "inst", finder_unseen_bars=300, min_independent_windows=0)
    ledger, finder = Ledger(inst.ledger_dir), start_run(inst, open_storage(inst), "finder", "curated")["id"]
    for code in (SIGNAL, OTHER):
        tested = tools.test_signal(inst, finder, {"code": code, "outcome": OUTCOME})
        card = tools.register_signal(inst, finder, {"trial_id": tested["trial_id"], "title": "t", "predicts": "SC's next day", "reason": "planted"})
        assert card["status"] == "ok", (tested, card)
    end_run(inst, finder)
    file = ledger.path / f"signals/{SID}/card.json"
    with ledger._writing("made up"):
        card = json.loads(file.read_text())
        judged = card["unseen"]["judged"]
        middle = abs(judged["result_less_lean"])
        judged.update(result_less_lean=middle, range_90=[-0.05 * middle, 2.05 * middle])
        file.write_text(json.dumps(card))
    assert confirmation.confirmation(ledger.read_signal(SID))["status"] == "unconfirmed"
    assert confirmation.confirmation(ledger.read_signal("sig-0002"))["status"] == "confirmed"
    return inst, ledger, folder


def session(inst, folder, calls) -> tuple[dict, dict, list[dict]]:
    """One developer session by the command: (its summary, what it was started with, its replies)."""
    stub = use_stub(inst, folder / "stub", {"mode": "tools", "calls": calls}, folder / "work")
    before = len(agent_stub.observed(stub))
    assert main(["agent", "run", "--instance", str(inst.path), "--role", "developer", "--store", "curated", "--assignment",
                 "developer_open.md", "--model", MODEL]) == 0
    run = Ledger(inst.ledger_dir).runs()[-1]["id"]
    out = inst.reports_dir / "runs" / run
    events = [json.loads(line) for line in (out / launcher.TRANSCRIPT_FILE).read_text().splitlines()]
    replies = [json.loads(block["content"][0]["text"]) for e in events if e.get("type") == "user" for block in e["message"]["content"]]
    seen = agent_stub.observed(stub)
    assert len(seen) == before + 1
    return json.loads((out / launcher.SUMMARY_FILE).read_text()), seen[-1], replies


def told(inst, summary, seen, replies) -> dict:
    """All that a session reads, without what differs between any two of them."""
    record = Ledger(inst.ledger_dir).read_run(summary["run"])
    text = json.dumps({"role": seen["system_prompt"], "prompt": seen["argv"][seen["argv"].index("-p") + 1], "replies": replies,
                       "tools": [t.model_dump() for t in toolserver.tool_definitions("developer", "curated", record)]})
    return json.loads(re.sub(r'"(seconds|\w+_seconds)": [\d.]+', r'"\1": 0', text.replace(summary["run"], "RUN")))


def test_a_session_reads_the_same_by_the_draw_as_by_the_line_in_the_file(made):
    inst, ledger, folder = made
    calls = [["list_universe", {}], ["search_ledger", {}], ["search_ledger", {"id": SID}], ["search_ledger", {"order": "strength"}],
             ["check_constraints", {"code": GOOD.replace(SID, "sig-0002")}], ["run_research_backtest", {"code": GOOD.replace(SID, "sig-0002")}],
             ["run_research_backtest", {"code": GOOD}], ["run_research_backtest", {"code": GOOD.replace(SID, "sig-0002"), "time_shift": True}]]
    read, runs = {}, {}
    for by_draw in (False, True):
        for on in (False, True):
            lines(inst, on is not by_draw)                                         # with a draw the file says the opposite
            set_config(inst, "agents", developer_features=dict.fromkeys(FEATURES, int(on)) if by_draw else None)
            found = session(inst, folder, calls)
            read[by_draw, on], runs[by_draw, on] = told(inst, *found), found
    for on in (False, True):
        for part in read[False, on]:
            assert read[True, on][part] == read[False, on][part], part
    for by_draw, on in read:
        summary, seen, (view, listed, card, ordered, checked, plain, unconfirmed, late) = runs[by_draw, on]
        assert ("did" in checked["result"], "what_it_did" in plain["result"], "expected_strength" in card["result"]["item"]) == (on, on, on)
        assert ("expected_from_here" in plain["result"], "expected" in listed["result"]["strategies"]["columns"]) == (on, on)
        assert (unconfirmed["status"], ordered["status"]) == (("ok",) * 2 if on else ("rejected",) * 2)
        assert "unavailable" not in late["result"]["time_shift"] and late["result"]["time_shift"]["delayed"] if on else late["rejection"]["message"].startswith("unknown input field(s): time_shift")
        assert ("at least 0.1 t a year" in seen["system_prompt"]) == on == ("at least 0.1 t a year" in json.dumps(view))
        # the records say what was drawn, and nothing where nothing was
        record = ledger.read_run(summary["run"])
        assert summary.get("features") == record.get("features") and ("features" in record) == by_draw
        if by_draw:
            assert {name: about["share"] for name, about in record["features"].items()} == dict.fromkeys(FEATURES, float(on))
        # and the session is not told
        assert not re.search(r'drawn|agents\.yaml|developer_features|"features"|"chosen"', json.dumps([seen["argv"], seen["system_prompt"], *runs[by_draw, on][2]]))


def test_its_strategy_is_judged_by_what_its_own_session_was_allowed(made, capsys, monkeypatch):
    inst, ledger, folder = made
    lines(inst, False)
    set_config(inst, "agents", developer_features=dict.fromkeys(FEATURES, 1))
    summary, _, replies = session(inst, folder, [["run_research_backtest", {"code": GOOD}], ["submit_strategy", dict(FORM, code=GOOD)]])
    assert [r["status"] for r in replies] == ["ok", "ok"] and "features" not in json.dumps(replies[1])
    spec = ledger.read_strategy(STRATEGY)
    assert spec["features"] == ledger.read_run(spec["run"])["features"] == summary["features"]
    assert spec["signal_rule"]["signals"][SID]["confirmation"]["status"] == "unconfirmed"

    # from here on every session and every check goes by the file, which says confirmed
    set_config(inst, "agents", developer_features=dict.fromkeys(FEATURES, 0))
    said = []
    assert registered.run(inst, settings_of(inst), said.append), said
    (found,) = ledger.evaluations(STRATEGY)
    assert found["report"]["gates"] and found["failure_category"] != confirmation.UNCONFIRMED_SIGNAL and found["holdout_requested"] is False
    line = {row["id"]: row for row in ledger.strengths()}[STRATEGY]
    assert line["strength"] is not None and line["paper"] == "started", line

    def command(*args) -> str:
        capsys.readouterr()
        assert main([*args, "--instance", str(inst.path)]) == 0
        return capsys.readouterr().out

    monkeypatch.setattr(time_shift, "LEAST_DAYS", 100)
    similar, shift, ranked = command("strategies", "similar"), command("strategies", "shift", "--strategy", STRATEGY), command("strategies", "rank")
    assert f"Group 1  {STRATEGY}" in similar and "could not be compared" not in similar
    assert f"Without the timing of {SID}" in shift or "all signals late" in shift, shift
    assert STRATEGY in ranked and "could not be run" not in ranked
    command("trace", "--strategy", STRATEGY)
    page = (inst.reports_dir / f"traces/{STRATEGY}.md").read_text()
    assert "What allowed its signals" in page and f"`{SID}` when submitted: unconfirmed (range includes zero), expected strength" in page
    command("handoff", "--run", spec["run"])
    page = (inst.reports_dir / f"handoffs/{spec['run']}.md").read_text()
    assert "backtest_details yes, backtest_time_shift yes, strategy_signals yes, strength_shown yes" in page and "Its session chose signals by strength" in page


def test_a_later_developer_sees_it_and_is_compared_with_it(made):
    inst, ledger, folder = made
    lines(inst, False)
    set_config(inst, "agents", developer_features=dict.fromkeys(FEATURES, 0))
    code = GOOD.replace(SID, "sig-0002").replace('"weight": 0.8', '"weight": 0.5')
    _, _, (listed, card, tried, unused, tested, refused) = session(inst, folder, [
        ["search_ledger", {}], ["search_ledger", {"id": STRATEGY}], ["search_ledger", {"versions_of": SID}], ["search_ledger", {"not_used_in": "strategies"}],
        ["run_research_backtest", {"code": code}], ["run_research_backtest", {"code": GOOD}]])
    assert ledger_rows(listed["result"])[SID]["strategies"] == [STRATEGY] and STRATEGY in ledger_rows(listed["result"], "strategies")
    assert card["result"]["item"]["signals"] == [SID] and not {"features", "signal_rule"} & set(card["result"]["item"])
    assert STRATEGY in [row[-1] for row in tried["result"]["tried"]["rows"]]
    assert list(ledger_rows(unused["result"])) == ["sig-0002"]
    overlap = tested["result"]["overlap"]
    assert overlap["compared"] == 1 and overlap["rows"][0][0] == STRATEGY and "left_out" not in overlap
    # its own strategy goes by its own session: confirmed signals only
    assert refused["rejection"]["check"] == "signals" and f"{SID} is unconfirmed (range includes zero)" in refused["rejection"]["message"]
    assert "drew" not in json.dumps([listed, card, tried]) and '"chosen"' not in json.dumps([listed, card, tried])
