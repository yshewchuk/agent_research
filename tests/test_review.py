"""Only an evidenced code review can stop a submission before the fixed gates."""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from engine import evaluation
from engine.agents.toolserver import ToolSession
from engine.config import ConfigError
from engine.ledger import Ledger
from engine.runner import RunnerConfig
from engine.runs import RunContext, end_run, start_run
from engine.storage import open_storage
from engine.tools import ROLE_TOOLS, ToolError, call_tool
from engine.tools.strategies import code_checksum
from tests.agentkit import make_instance, set_budget
from tests.stores import set_config
from tests.test_toolserver import with_client

SIGNAL = 'def signal(data):\n    return data.series("AAA")\n'
CODE = """PARAMS = {"size": 0.5}
SIGNALS = ["sig-0001"]
def decide(data, state, params):
    if state.signal("sig-0001").iloc[-1] > 0:
        return {"AAA": params["size"]}
    return {}
"""
EVIDENCE = {"source": "signal", "quote": '    return data.series("AAA")', "why": "This reads a price level."}
REJECT = {"finding": "reject", "category": "description", "evidence": [dict(EVIDENCE, source="sig-0001")],
          "notes": "private doubts"}


def submit(ledger, store="disguised", seen=5019, code=CODE, signal_id="sig-0001", **extra):
    params, signals = {"size": 0.5}, [signal_id]
    spec = {"status": "submitted", "title": "Flow", "description": "Follow demand", "rationale": "Momentum",
            "params": params, "signals": signals, "store": store, "seen_through": seen, "run": None,
            "checksum": code_checksum(code, params, signals), "development": {"hidden_backtest": "never shown"},
            **extra}
    return ledger.write_strategy(spec, code)[0]["strategy_id"]


@pytest.fixture
def inst(tmp_path):
    inst = make_instance(tmp_path / "inst", n=40, cap_bars=20)
    ledger = Ledger(inst.ledger_dir)
    ledger.write_signal(dict(store="disguised", seen_through=5019, title="Activity", predicts="Activity tomorrow",
                             reason="Demand persists", status="registered"), SIGNAL)
    submit(ledger)
    return inst


def start(inst, role="evaluator"):
    return start_run(inst, open_storage(inst), role, "disguised")["id"]


def test_concurrent_owner_release_stops_evaluator_before_loading_holdout(inst, monkeypatch):
    ledger = Ledger(inst.ledger_dir)
    set_config(inst, "evaluation", agent_may_release_holdout=True)
    rid = start(inst)
    args = {"strategy_id": "str-0001"}
    assert call_tool(inst, rid, "review_code", dict(args, finding="clean"))["status"] == "ok"
    loaded = []
    load = evaluation._load

    def spy(instance, storage, store, cap, symbols=None):
        loaded.append(cap)
        return load(instance, storage, store, cap, symbols)

    def raced(subject, development, *, release_holdout, **kwargs):
        assert subject.prior_holdout_runs == 0
        ledger.record_holdout_release(dict(checksum="a" * 64, strategy_id="str-0002",
                                           signals=["sig-0001"], prior_holdout_runs=0))
        release_holdout()
        pytest.fail("a stale release should have stopped before loading any holdout bar")

    monkeypatch.setattr(evaluation, "_load", spy)
    monkeypatch.setattr(evaluation, "evaluate", raced)
    monkeypatch.setattr(evaluation, "_signal_values", lambda *args: {"sig-0001": np.zeros(20)})
    reply = call_tool(inst, rid, "evaluate", args)
    assert reply["status"] == "rejected" and reply["rejection"]["check"] == "holdout", reply
    assert loaded == [5019] and not ledger.evaluations()
    assert [r["strategy_id"] for r in ledger.holdout_releases()] == ["str-0002"]
    assert call_tool(inst, rid, "evaluate", args)["rejection"]["check"] == "evaluated"
    assert call_tool(inst, rid, "nothing_to_evaluate")["rejection"]["check"] == "assignment"


def test_late_assignment_close_preserves_the_ended_run(inst, monkeypatch):
    rid = start(inst)
    args = {"strategy_id": "str-0001"}
    assert call_tool(inst, rid, "review_code", dict(args, **REJECT))["status"] == "ok"
    evaluate = evaluation.evaluate_strategy
    closed = {}

    def finish_while_evaluating(*args, **kwargs):
        assert kwargs["runner"].config == RunnerConfig.from_instance(inst)       # the run's own: it prepares none
        result = evaluate(*args, **kwargs)
        closed.update(end_run(inst, rid))
        return result

    monkeypatch.setattr(evaluation, "evaluate_strategy", finish_while_evaluating)
    assert call_tool(inst, rid, "evaluate", args)["status"] == "ok"
    record = Ledger(inst.ledger_dir).read_run(rid)
    assert record["assignment_closed"]["by"] == "evaluate"
    assert record["status"] == "closed"
    assert record["ended"] == closed["ended"] and record["totals"] == closed["totals"]


def test_offered_tools_and_role_isolation(inst):
    expected = ["list_universe", "list_submissions", "read_submission", "review_code", "evaluate",
                "nothing_to_evaluate", "request_tool"]
    rid = start(inst)

    async def offered(client):
        return [t.name for t in (await client.list_tools()).tools]

    assert with_client(inst, rid, offered) == expected
    for role in ("developer", "finder"):
        other = start(inst, role)
        for run, denied in ((rid, set(ROLE_TOOLS[role]) - set(expected)), (other, expected[1:-1])):
            for name in denied:
                with pytest.raises(ToolError):
                    call_tool(inst, run, name)
                assert ToolSession(inst, run).call(name, {}).failed


def test_a_hidden_storage_label_cannot_change_an_assigned_strategy_id(inst):
    set_config(inst, "storage", s3={"lake_folder": "str"})
    sid = submit(Ledger(inst.ledger_dir), code=CODE + "# another\n", title="str allocation")
    rid = start(inst)
    server = ToolSession(inst, rid)
    for reply in (call_tool(inst, rid, "list_submissions"), server.call("list_submissions", {}).document):
        row = reply["result"]["submissions"][-1]
        assert row["strategy_id"] == sid and row["title"] == "[hidden] allocation"
    item = server.call("read_submission", {"strategy_id": sid}).document["result"]
    assert item["strategy_id"] == sid and item["title"] == "[hidden] allocation"
    review = server.call("review_code", {"strategy_id": sid, "finding": "clean"})
    assert review.document["result"]["strategy_id"] == sid


def test_queue_scope_earlier_verdict_and_submission_fields(inst):
    ledger = Ledger(inst.ledger_dir)
    foreign = submit(ledger, "noise")
    future = submit(ledger, seen=5020)
    decided = submit(ledger, code=CODE + "# earlier\n")
    last = submit(ledger, code=CODE + "# next\n")
    for sid, verdict in (("str-0001", "rejected"), (decided, "rejected")):
        # one weak at dearer costs whose late run the machine stopped, one that broke a rule of the account
        failed = ({"costs": {"secret_gate_result": 12}, "late_fills": {"error": "RunnerError: the sandbox did not start"}} if sid != decided
                  else {"account_rules": {"breach": "long_only"}})
        gate = {"name": "account_fit" if sid == decided else "stress", "passed": False,
                "checks": [{"name": name, "passed": False, "numbers": numbers} for name, numbers in failed.items()]}
        ledger.write_evaluation(dict(strategy_id=sid, verdict=verdict, failure_category=None, holdout_released=False,
                                     report={"verdict": verdict, "failure": None, "gates": [gate]}))
    run = start(inst)
    rows = call_tool(inst, run, "list_submissions")["result"]["submissions"]
    assert [s["strategy_id"] for s in rows] == ["str-0001", last]
    # the names of its weaknesses, and no figure
    assert rows[0]["evaluations"] == [{"verdict": "not_finished", "failure_category": None, "weaknesses": ["costs"]}]
    assert "secret_gate_result" not in json.dumps(rows)
    universe = call_tool(inst, run, "list_universe")["result"]
    assert "fixed" in universe["gates"] and "strategy" in universe["interface"]
    assert universe["account"]["benchmark_fund"] == "AAA"
    item = call_tool(inst, run, "read_submission", {"strategy_id": "str-0001"})["result"]
    assert item["code"] == CODE and item["params"] == {"size": 0.5}
    assert item["signals"] == [dict(signal_id="sig-0001", code=SIGNAL, predicts="Activity tomorrow",
                                    reason="Demand persists")]
    assert item["trials_behind"]["total"] == 1
    assert rows[0]["claim"] == item["claim"] == "return"                 # a submission from before claims existed
    calmer = submit(ledger, code=CODE + "# calmer\n", claim="lower_risk")
    assert call_tool(inst, start(inst), "read_submission", {"strategy_id": calmer})["result"]["claim"] == "lower_risk"
    assert not {"development", "report", "measurements", "holdout"} & set(item)
    assert "hidden_backtest" not in json.dumps(item)
    # Developer free text, signal card text, and unknown input keys pass through the reply filter.
    symbol = inst.all_tickers[0]
    private = f"{symbol} /tmp/scratch/private.txt"
    private_signal = ledger.write_signal(dict(store="disguised", seen_through=5019, title="Card",
                                              predicts=f"Moves in {private}", reason=f"From {private}",
                                              status="registered"), SIGNAL)["signal_id"]
    other = submit(ledger, code=CODE.replace("sig-0001", private_signal), signal_id=private_signal,
                   title=f"Title {private}", description=f"Desc {private}", rationale=f"Why {private}")
    server = ToolSession(inst, start(inst))
    for reply in (server.call("read_submission", {"strategy_id": other}),
                  server.call("list_submissions", {private: "str-0001"}), server.call(private, {})):
        assert symbol not in reply.text() and "/tmp/scratch" not in reply.text()
    for sid in (foreign, future, decided, "str-9999", "../../etc"):
        for tool in ("read_submission", "review_code", "evaluate"):
            args = {"strategy_id": sid}
            if tool == "review_code":
                args.update(finding="clean")
            assert call_tool(inst, run, tool, args)["status"] == "rejected"
    assert not ledger.read_run(run)["reviews"] and not ledger.read_run(run)["evaluations_started"]
    assert len(ledger.evaluations()) == 2 and not ledger.holdout_releases()


def test_traceback_comments_preserve_the_rest_of_both_sources_but_errors_stay_private(inst, monkeypatch):
    ledger = Ledger(inst.ledger_dir)
    header = "# Traceback (most recent call last):\n"
    card = ledger.write_signal(dict(store="disguised", seen_through=5019, status="registered", title="Flow",
                                    predicts="Demand", reason="Growth"), header + SIGNAL)
    signal_id = card["signal_id"]
    code = header + CODE.replace("sig-0001", signal_id)
    sid = submit(ledger, code=code, signal_id=signal_id)
    server = ToolSession(inst, start(inst))
    args = {"strategy_id": sid}
    item = server.call("read_submission", args).document["result"]
    assert item["code"] == code and item["signals"][0]["code"] == header + SIGNAL

    def broken(*args):
        raise RuntimeError("Traceback (most recent call last):\nprivate diagnostic")

    monkeypatch.setattr(evaluation, "trials_behind", broken)
    failure = server.call("read_submission", args)
    assert failure.document["status"] == "error"
    assert "Traceback" not in failure.text() and "private diagnostic" not in failure.text()


def test_every_displayed_strategy_and_signal_line_can_be_quoted(inst):
    ledger = Ledger(inst.ledger_dir)
    signal = ('def signal(data):\n    x = data.series("AAA")\n'
              '    y = x.mean()\n    z = x.std()\n    return x.iloc[0]/y/z + x\n')
    card = ledger.write_signal(dict(store="disguised", seen_through=5019, status="registered", title="Ratio",
                                    predicts="Demand", reason="Growth"), signal)
    signal_id = card["signal_id"]
    code = CODE.replace("sig-0001", signal_id).replace(
        "    if state", '    x = state.signal("' + signal_id + '")\n'
        '    y = x.mean()\n    z = x.std()\n    r = x[0]/y/z  # ratio\n    if state')
    args = {"strategy_id": submit(ledger, code=code, signal_id=signal_id)}
    rid = start(inst)
    server = ToolSession(inst, rid)
    item = server.call("read_submission", args).document["result"]
    assert item["code"] == code and item["signals"][0]["code"] == signal
    for name, text in (("strategy", item["code"]), (signal_id, item["signals"][0]["code"])):
        for number, quote in enumerate(text.splitlines(), 1):
            piece = dict(source=name, quote=quote, why="This line forms part of the ratio rule.")
            reply = server.call("review_code", dict(args, finding="reject", category="other", evidence=[piece]))
            assert reply.document["status"] == "ok", reply.document
            recorded, = ledger.read_run(rid)["reviews"][args["strategy_id"]]["evidence"]
            assert recorded == dict(piece, start_lines=[number])


def test_path_like_strings_and_comments_in_code_come_back_verbatim_and_are_quotable(inst):
    ledger = Ledger(inst.ledger_dir)
    symbol = inst.all_tickers[0]
    signal = (f'def signal(data):\n    path = "/srv/data/prices"\n    # ~/x/y {symbol} {inst.path.name}\n'
              '    return data.series("AAA") + len(path)\n')
    card = ledger.write_signal(dict(store="disguised", seen_through=5019, status="registered", title="Flow",
                                    predicts="Demand", reason="Growth"), signal)
    signal_id = card["signal_id"]
    extra = f'    path = "/srv/data/prices"\n    # ~/x/y {symbol} {inst.path.name}\n'
    code = CODE.replace("sig-0001", signal_id).replace("    if state", extra + "    if state")
    args = {"strategy_id": submit(ledger, code=code, signal_id=signal_id)}
    rid = start(inst)
    server = ToolSession(inst, rid)
    item = server.call("read_submission", args).document["result"]
    assert item == call_tool(inst, rid, "read_submission", args)["result"]
    assert item["code"] == code and item["signals"][0]["code"] == signal
    for source, line_no, quote in (("strategy", 4, '    path = "/srv/data/prices"'),
                                   ("strategy", 5, f"    # ~/x/y {symbol} {inst.path.name}"),
                                   (signal_id, 2, '    path = "/srv/data/prices"'),
                                   (signal_id, 3, f"    # ~/x/y {symbol} {inst.path.name}")):
        piece = dict(source=source, quote=quote, why="Path-like text can hide a constant via len().")
        reply = server.call("review_code", dict(args, finding="reject", category="hidden_number", evidence=[piece]))
        assert reply.document["status"] == "ok", reply.document
        recorded, = ledger.read_run(rid)["reviews"][args["strategy_id"]]["evidence"]
        assert recorded == dict(piece, start_lines=[line_no])
    bad = dict(source="strategy", quote='    path = "/srv/data/prices"', why="Extra field.", start_line=4)
    assert server.call("review_code", dict(args, finding="reject", category="other",
                                           evidence=[bad])).document["status"] == "rejected"


def test_review_must_quote_whole_lines_and_reject_stops_before_loading(inst, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("a rejection must not run the gates or load the store")

    monkeypatch.setattr(evaluation, "_load", forbidden)
    monkeypatch.setattr(evaluation, "evaluate", forbidden)
    monkeypatch.setattr(RunContext, "_table", forbidden)
    set_config(inst, "evaluation", agent_may_release_holdout=True)
    run = start(inst)
    ledger = Ledger(inst.ledger_dir)
    sid = {"strategy_id": "str-0001"}
    assert call_tool(inst, run, "evaluate", sid)["rejection"]["check"] == "review"
    assert call_tool(inst, run, "nothing_to_evaluate")["status"] == "rejected"
    for change in ({"category": "invalid"}, {"evidence": []}, {"evidence": [EVIDENCE]},
                   {"evidence": [dict(EVIDENCE, source="sig-0001", quote="data.series")]},
                   {"evidence": [dict(EVIDENCE, source="strategy", quote="    return {}", why=" ")]}):
        assert call_tool(inst, run, "review_code", {**sid, **REJECT, **change})["status"] == "rejected"
    assert call_tool(inst, run, "review_code", dict(sid, finding="clean"))["status"] == "ok"
    assert call_tool(inst, run, "review_code", dict(sid, **REJECT))["status"] == "ok"
    assert call_tool(inst, run, "evaluate", dict(sid, release=True))["status"] == "rejected"
    with ThreadPoolExecutor(2) as pool:
        replies = list(pool.map(lambda _: call_tool(inst, run, "evaluate", sid), range(2)))
    ok, refused = sorted(replies, key=lambda r: r["status"])
    assert ok["result"]["failure_category"] == "code_review" and ok["result"]["report"]["gates"] == []
    assert refused["rejection"]["check"] == "evaluated"
    assert call_tool(inst, run, "review_code", dict(sid, finding="clean"))["status"] == "rejected"
    record, = ledger.evaluations()
    assert record["verdict"] == "rejected" and record["review"]["evidence"][0]["start_lines"] == [2]
    assert ledger.read_run(run)["assignment_closed"]["by"] == "evaluate"
    assert ledger.holdout_releases() == []
    assert ledger.run_totals(run)["trials"] == 0 and all(t["trials"] == 0 for t in ledger.trials(run))
    developer = start(inst, "developer")
    view = call_tool(inst, developer, "search_ledger", {"id": "str-0001"})["result"]["item"]
    assert view["evaluations"] == [{"evaluation_id": record["evaluation_id"], "verdict": "rejected",
                                    "failure_category": "code_review", "weaknesses": []}]
    assert "private doubts" not in json.dumps(view) and EVIDENCE["why"] not in json.dumps(view)
    empty = start(inst)
    assert call_tool(inst, empty, "nothing_to_evaluate")["status"] == "ok"
    assert ledger.read_run(empty)["assignment_closed"]["by"] == "nothing_to_evaluate"


def test_nothing_to_evaluate_closes_when_assigned_work_is_decided_elsewhere(inst):
    ledger = Ledger(inst.ledger_dir)
    first, second = start(inst), start(inst)
    assert call_tool(inst, second, "nothing_to_evaluate")["rejection"]["check"] == "assignment"
    assert call_tool(inst, first, "review_code", dict(strategy_id="str-0001", **REJECT))["status"] == "ok"
    assert call_tool(inst, first, "evaluate", {"strategy_id": "str-0001"})["status"] == "ok"
    assert call_tool(inst, second, "list_submissions")["result"]["submissions"] == []
    assert call_tool(inst, second, "nothing_to_evaluate")["status"] == "ok"
    assert ledger.read_run(second)["assignment_closed"]["by"] == "nothing_to_evaluate"


def test_evaluator_budget_and_setting_are_enforced(inst):
    set_budget(inst, max_tool_calls=1)
    server = ToolSession(inst, start(inst))
    args = {"strategy_id": "str-0001"}
    assert server.call("review_code", dict(args, finding="clean")).document["status"] == "ok"
    assert server.call("evaluate", args).document["rejection"]["check"] == "budget"
    assert server.remaining()["trials_left"] == server.budget.max_trials
    set_config(inst, "evaluation", agent_may_release_holdout="false")
    with pytest.raises(ConfigError, match="agent_may_release_holdout"):
        evaluation.evaluation_config(inst)
