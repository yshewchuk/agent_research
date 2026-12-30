"""Finder sessions that do not see earlier work: nothing of an earlier session reaches them, their cards say what they
copy, a copy is no second chance, and the report shows no result early. Every market and ledger here is made up."""
import inspect
import json
import re

import pytest

from engine.agents import AgentError, ROLE_TOOLS
from engine.agents.drawn import DRAWN, ENOUGH, SET
from engine.agents.fresh_eyes import ASSIGNMENT, NOTHING_EARLIER, choose, report
from engine.agents.launcher import FRESH_EYES, SUMMARY_FILE, fill_signal, run_agent
from engine.agents.settings import load_agents_config
from engine.agents.toolserver import ToolSession
from engine.cli import main
from engine.config import ConfigError
from engine.ledger import Ledger, LedgerError
from engine.own_work import PASSED_ON, OwnWork
from engine.runs import RunError, end_run, start_run
from engine.storage import open_storage
from engine.tools.records import OWN_WORK_RULE, VISIBILITY_RULE
from tests import agent_stub
from tests.agentkit import MODEL, ledger_rows, use_stub
from tests.stores import set_config
from tests.test_groups import GROUP, SOUND, STORE as FUNDS, inst as groups_inst, names  # noqa: F401
from tests.test_intraday_tools import PLANTED, TO_CLOSE, inst as five_minute_inst  # noqa: F401
from tests.test_stock_group_tool import CODE as STOCKS, OUTCOME, instance
from tests.test_stock_groups import needs_sandbox

pytestmark = pytest.mark.heavy
STORE = "curated"
WITHOUT = {"sees_record": False, "chosen": DRAWN, "share": 0.5}
WITH = {"sees_record": True, "chosen": DRAWN, "share": 0.5}
PAYOFF = dict(OUTCOME, claim="payoff")
MOMENTUM = "def signal(data):\n    return data.series('SPY').pct_change(5)\n"
NEARLY = "def signal(data):\n    return data.series('SPY').pct_change(5) + 0.05 * data.series('SPY').pct_change(6)\n"
OTHER = "def signal(data):\n    return data.series('BIL').pct_change(3)\n"
WORD = "zebra"                                  # in every text an earlier session left
EARLIER_IDS = 700                               # earlier signals are numbered from here, so that no example has their ids


def new_run(inst, about=None, role="finder", store=STORE) -> str:
    return start_run(inst, open_storage(inst), role, store, fresh_eyes=about)["id"]


def write(inst, files: dict) -> None:
    """Records as another session would have left them, in one commit."""
    ledger = Ledger(inst.ledger_dir)
    with ledger._writing("made-up records"):
        for name, record in files.items():
            f = ledger.path / name
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(record if isinstance(record, str) else json.dumps(record))


class Agent:
    """One session's calls through the tool server's own code, with the text of every reply."""

    def __init__(self, inst, about=None, store=STORE):
        self.session = ToolSession(inst, new_run(inst, about, store=store))
        self.run, self.replies, self.used = self.session.run_id, [], set()

    def call(self, name: str, **args) -> dict:
        reply = self.session.call(name, args)
        self.used.add(name)
        self.replies.append(reply.text())
        return reply.document

    def register(self, code: str, outcome: dict, title: str = "A title") -> dict:
        test = self.call("test_signal", code=code, outcome=outcome)
        assert test["status"] == "ok", test
        return self.call("register_signal", trial_id=test["trial_id"], title=title, predicts="p", reason="r", notes=title)


def earlier_work(inst) -> dict:
    """Two earlier sessions: three signals, one of which no longer runs, a report, a strategy and a decline."""
    code = Ledger(inst.ledger_dir)
    write(inst, {f"signals/sig-{EARLIER_IDS:04d}/card.json": {
        "signal_id": f"sig-{EARLIER_IDS:04d}", "title": f"{WORD} that fails", "predicts": WORD, "status": "registered", "store": STORE,
        "outcome": OUTCOME, "outcome_key": '["forward_return","SPY",1]', "seen_through": "2000-01-01", "run": "run-before",
        "registered": "2000-01-01T00:00:00Z", "code_sha256": code.store_code("def signal(data):\n    raise ValueError()\n")}})
    one = Agent(inst)
    found = {"copied": one.register(MOMENTUM, OUTCOME, f"{WORD} momentum"),
             "other claim": one.register(OTHER, PAYOFF, f"{WORD} bills")}
    ref = one.call("stock_group", code=STOCKS, combine="mean")["result"]["ref"]
    end_run(inst, one.run)
    two = Agent(inst)
    two.call("report_nothing_found", summary=f"{WORD} nothing", reasons=WORD, tried=WORD)
    end_run(inst, two.run)
    seen = {"store": STORE, "seen_through": "2000-01-01", "run": "run-developer", "signals": [found["copied"]["result"]["signal_id"]]}
    write(inst, {"strategies/str-0701/spec.json": dict(seen, strategy_id="str-0701", title=f"{WORD} strategy", submitted="2000-01-01"),
                 "declines/dc-0701.json": dict(seen, decline_id="dc-0701", signal_ids=seen["signals"], reasons=WORD, time="2000-01-01")})
    return {name: doc["result"]["signal_id"] for name, doc in found.items()} | {"runs": [one.run, two.run], "ref": ref}


def whole_session(agent: Agent, probe: str, trial: str, ref: str) -> None:
    """Every tool, and every way to ask for something of another session's: `probe`, its signal, `trial`, `ref`."""
    call = agent.call
    call("list_universe")
    for args in ({}, {"group": "signals"}, {"group": "strategies"}, {"group": "declines"}, {"group": "nothing_found"}, {"fund": "SPY"},
                 {"outcome_kind": "forward_return"}, {"query": WORD}, {"id": probe}, {"after": probe}, {"id": "nf-0001"}, {"id": "str-0701"}):
        call("search_ledger", **args)
    built = probe[:5] + "' + '" + probe[5:]
    for text in (f"'{probe}'", f"'{built}'"):
        call("explore", code=f"def explore(data):\n    return {{'x': data.signal({text}).mean()}}\n")
        call("chart", code=f"def chart(data):\n    return {{'x': data.signal({text})}}\n")
    call("explore", code=f"def explore(data):\n    return {{'x': data.ref('{ref}').mean()}}\n")
    call("chart", series=[{"ref": ref}])
    call("test_signal", code=f"def signal(data):\n    return data.ref('{ref}')\n", outcome=OUTCOME)
    call("test_signal", code=MOMENTUM, outcome=OUTCOME, beyond=[probe])
    call("register_signal", trial_id=trial, title="t", predicts="p", reason="r")
    call("correct_signal", signal_id=probe, correction="c")
    first = agent.register(MOMENTUM, OUTCOME)                      # what an earlier session registered, to the letter
    agent.register(OTHER, OUTCOME)                                 # another earlier signal, under the claim it did not make
    agent.register(NEARLY, OUTCOME)                                # a near-copy of its own
    agent.register(MOMENTUM, PAYOFF)                               # its own, under the other claim
    own = first["result"]["signal_id"]
    call("search_ledger")
    call("search_ledger", id=own)
    call("correct_signal", signal_id=own, correction="c")
    call("explore", code=f"def explore(data):\n    return {{'x': data.signal('{own}').mean()}}\n")
    call("stock_group", code=STOCKS, combine="median")
    call("request_tool", need="n", why="w")
    call("report_nothing_found", summary="s", reasons="r")
    call("search_ledger")


def without_own_ids(agent: Agent, inst) -> list[str]:
    """The replies, with the session's own ids replaced by their order."""
    ledger = Ledger(inst.ledger_dir)
    ids = [agent.run, *(c["signal_id"] for c in ledger.signals() if c.get("run") == agent.run),
           *(r["report_id"] for r in ledger.nothing_found() if r.get("run") == agent.run)]
    texts = agent.replies
    for i, own in enumerate(ids):
        texts = [t.replace(own, f"OWN-{i}") for t in texts]
    return texts


@pytest.fixture(scope="module")
def looked(tmp_path_factory):
    """The same session on a store with earlier work and on one without, neither of which it is shown."""
    folder = tmp_path_factory.mktemp("fresh")
    inst, empty = instance(folder / "inst"), instance(folder / "empty")
    before = earlier_work(inst)
    # work on another store, so that no id of the session is one it asks for or the sig-0001 of the tools' own examples
    write(empty, {"signals/sig-0800/card.json": {"signal_id": "sig-0800", "store": "noise", "run": "run-before"},
                  "nothing_found/nf-0800.json": {"report_id": "nf-0800", "store": "noise", "run": "run-before"}})
    agents = [Agent(where, WITHOUT) for where in (inst, empty)]
    for agent in agents:
        whole_session(agent, before["copied"], before["runs"][0] + "-t0001", before["ref"])
    return inst, before, agents[0], without_own_ids(agents[0], inst), without_own_ids(agents[1], empty)


# ---------- what the session sees ----------

@needs_sandbox
def test_no_reply_depends_on_earlier_work(looked):
    inst, before, agent, replies, with_nothing_there = looked
    assert agent.used == {*ROLE_TOOLS["finder"], "stock_group"} == set(agent.session.tool_names)
    assert [pair for pair in zip(replies, with_nothing_there, strict=True) if pair[0] != pair[1]] == []
    everything = "\n".join(replies)
    asked = before["copied"]                                        # which the session named itself
    forbidden = [WORD, f"sig-{EARLIER_IDS:04d}", before["other claim"], *before["runs"][1:], "dc-0701"]
    assert asked in everything and not [word for word in forbidden if word in everything]


@needs_sandbox
def test_it_is_told_of_its_own_work(looked):
    inst, before, agent, replies, _ = looked
    docs = [json.loads(r) for r in replies]
    by = lambda tool: [d for d in docs if d["tool"] == tool]
    first, *listed = by("search_ledger")
    assert first["result"]["rule"] == OWN_WORK_RULE and set(first["result"]["counts"].values()) == {0}
    last = listed[-1]["result"]
    assert last["counts"] == {"signals": 3, "nothing_found": 1, "strategies": 0, "declines": 0}
    copy, other_claim, near = ledger_rows(last).values().__reversed__()
    assert (copy["status"], other_claim["status"], near["status"]) == ("registered", "registered", "duplicate")
    assert near["duplicate_of"] == copy["id"] and copy["duplicate_of"] is None
    stranger, *registered, second_claim = by("register_signal")
    assert stranger["rejection"]["message"].startswith("there is no trial")
    assert [d["result"]["most_similar"] for d in registered][0] is None
    assert [d["result"]["not_compared_with"] for d in registered] == [[], [], []]
    assert [d["result"]["measurements"]["registered"]["compared"] for d in by("test_signal") if d["status"] == "ok"][:3] == [0, 1, 2]
    assert second_claim["rejection"]["check"] == "claim" and copy["id"] in second_claim["rejection"]["message"]


@needs_sandbox
@pytest.mark.parametrize("market, store, code, outcome", [("five_minute_inst", "intraday", PLANTED, TO_CLOSE),
                                                          ("groups_inst", "disguised", SOUND % names(FUNDS[:6]), GROUP)])
def test_the_same_on_five_minute_bars_and_for_a_group(request, market, store, code, outcome):
    inst = request.getfixturevalue(market)
    earlier = Agent(inst, store=store)
    original = earlier.register(code, outcome, f"{WORD} first")["result"]["signal_id"]
    end_run(inst, earlier.run)
    agent = Agent(inst, WITHOUT, store=store)
    agent.call("search_ledger")
    copy = agent.register(code, outcome)["result"]
    agent.call("search_ledger")
    shown = agent.call("search_ledger", id=copy["signal_id"])["result"]["item"]
    assert not [word for word in (WORD, original, earlier.run) if any(word in reply for reply in agent.replies)]
    assert copy["status"] == "registered" and shown["measurements"]["registered"]["compared"] == 0
    card = Ledger(inst.ledger_dir).read_signal(copy["signal_id"])
    assert (card["status"], card["duplicate_of"], card["fresh_eyes"]["copy_of_earlier"]) == ("duplicate", original, original)
    assert card["measurements"]["registered"]["compared"] == 1
    end_run(inst, agent.run)


def test_whatever_else_the_ledger_offers_is_refused(calibration_instance):
    """A tool that comes to read more of the ledger fails for such a session, and does not show it."""
    view = OwnWork(Ledger(calibration_instance.ledger_dir), "run-1")
    offered = {n for n, _ in inspect.getmembers(Ledger, inspect.isfunction) if not n.startswith("_")}
    own = {n for n, _ in inspect.getmembers(OwnWork, inspect.isfunction) if not n.startswith("_")}
    assert own <= offered and set(PASSED_ON) <= offered
    for name in offered - own - set(PASSED_ON):
        with pytest.raises(AttributeError):
            getattr(view, name)
    assert not {n for n in PASSED_ON if not n.startswith(("write_", "append_"))} - {"read_code"}
    for name in ("trials", "read_run", "run_totals"):
        with pytest.raises(LedgerError):
            getattr(view, name)("run-2")


# ---------- what the owner keeps ----------

@needs_sandbox
def test_the_cards_say_what_they_copy_and_a_copy_is_no_second_chance(looked):
    inst, before, agent, *_ = looked
    ledger = Ledger(inst.ledger_dir)
    copy, other_claim, near = (c for c in ledger.signals() if c.get("run") == agent.run)
    original = ledger.read_signal(before["copied"])
    failing = f"sig-{EARLIER_IDS:04d}"
    # the whole comparison, as any session's card has it
    assert (copy["status"], copy["duplicate_of"]) == ("duplicate", before["copied"])
    assert copy["most_similar"]["signal_id"] == before["copied"] and copy["not_compared_with"] == [failing]
    assert copy["measurements"]["registered"]["compared"] == 2 and copy["told"]["registered"]["compared"] == 0
    assert copy["confirmation"] == original["confirmation"] and "measurements" in copy["unseen"]      # measured as now
    assert copy["fresh_eyes"] == {**WITHOUT, "copy_of_earlier": before["copied"], "copy_of_own": None,
                                  "most_similar_earlier": copy["most_similar"], "not_compared_with_earlier": [failing]}
    assert near["fresh_eyes"]["copy_of_own"] == copy["signal_id"] and near["duplicate_of"] == before["copied"]
    # under the claim that was not chosen: kept, and not measured on the held-back bars again
    assert (other_claim["status"], other_claim["duplicate_of"]) == ("duplicate", before["other claim"])
    assert other_claim["fresh_eyes"]["second_claim"] and other_claim["fresh_eyes"]["copy_of_earlier"] == before["other claim"]
    assert set(other_claim["unseen"]) == {"unavailable"} and other_claim["confirmation"]["status"] == "unconfirmed"
    trial = [t for t in ledger.trials(agent.run) if t["signal_id"] == other_claim["signal_id"]]
    assert set(trial[0]["unseen"]) == {"unavailable"}
    # one family with what it copies, so a strategy on either has used the same final tests
    (family, used), = ledger.signal_families({before["copied"]})
    assert {copy["signal_id"], near["signal_id"], before["copied"]} <= set(family) and used == 0
    index = {line.get("signal_id") for line in ledger.index()}
    assert {before["copied"], copy["signal_id"]} <= index                       # the ledger's own index holds everything


@needs_sandbox
def test_a_developer_is_not_offered_a_copy_beside_what_it_copies(looked):
    inst, before, agent, *_ = looked
    copies = [c["signal_id"] for c in Ledger(inst.ledger_dir).signals() if c.get("run") == agent.run]
    from engine import tools
    run = new_run(inst, role="developer")
    listed = tools.search_ledger(inst, run)["result"]
    assert before["copied"] in ledger_rows(listed) and not set(copies) & set(ledger_rows(listed))
    said = tools.search_ledger(inst, run, {"id": copies[0]})["rejection"]["message"]
    assert said == f"{copies[0]} is a copy of {before['copied']}: send {before['copied']}"
    said = tools.explore(inst, run, {"code": f"def explore(data):\n    return {{'x': data.signal('{copies[0]}').mean()}}\n"})
    assert said["rejection"]["message"] == f"{copies[0]} is a copy of {before['copied']}: read {before['copied']}"
    end_run(inst, run)
    with pytest.raises(AgentError, match=f"is a copy of {before['copied']}"):
        fill_signal(inst, "developer", STORE, "Work on {signal_id}.", copies[0])


@needs_sandbox
def test_a_session_with_the_record_is_told_as_before_and_no_agent_reads_the_draw(looked):
    inst, before, agent, *_ = looked
    usual = Agent(inst, WITH)
    listed = usual.call("search_ledger")["result"]
    assert listed["rule"] == VISIBILITY_RULE and WORD in json.dumps(listed)
    refused = usual.register(OTHER, OUTCOME)                                    # the earlier signal, under the other claim
    assert refused["rejection"]["check"] == "claim" and before["other claim"] in refused["rejection"]["message"]
    copy = usual.register(MOMENTUM, OUTCOME)
    assert copy["result"]["status"] == "duplicate" and copy["result"]["duplicate_of"] == before["copied"]
    for card in Ledger(inst.ledger_dir).signals():
        usual.call("search_ledger", id=card["signal_id"])
    card = Ledger(inst.ledger_dir).read_signal(copy["result"]["signal_id"])
    assert card["fresh_eyes"]["sees_record"] is True and card["fresh_eyes"]["copy_of_earlier"] == before["copied"] and "told" not in card
    assert not [w for w in ("fresh_eyes", "sees_record", "told", "drawn", "second_claim") if any(w in r for r in usual.replies)]


@needs_sandbox
def test_of_two_registered_at_the_same_time_one_is_marked_as_the_copy(tmp_path, monkeypatch):
    agent = Agent(instance(tmp_path / "inst", enabled=False, table=False), WITHOUT)
    first, second = (agent.call("test_signal", code=MOMENTUM, outcome=OUTCOME)["trial_id"] for _ in range(2))
    register, write_signal, waiting = dict(title="t", predicts="p", reason="r"), Ledger.write_signal, [second]

    def the_other_call_is_faster(*args, **kwargs):          # it is written once this one has compared itself
        if waiting:
            assert agent.call("register_signal", trial_id=waiting.pop(), **register)["status"] == "ok"
        return write_signal(*args, **kwargs)

    monkeypatch.setattr(Ledger, "write_signal", the_other_call_is_faster)
    assert agent.call("register_signal", trial_id=first, **register)["status"] == "ok"
    before, after = Ledger(agent.session.inst.ledger_dir).signals()
    assert (before["trial_id"], after["trial_id"]) == (second, first)
    assert [c["fresh_eyes"]["copy_of_own"] for c in (before, after)] == [None, before["signal_id"]]


@needs_sandbox
def test_without_a_draw_no_record_says_anything_of_it(tmp_path):
    inst = instance(tmp_path / "inst")
    agent = Agent(inst)
    agent.register(MOMENTUM, OUTCOME)
    ledger = Ledger(inst.ledger_dir)
    for record in (ledger.read_run(agent.run), *ledger.signals(), *ledger.trials(agent.run)):
        assert not {"fresh_eyes", "told", "web", "idea"} & set(record)


# ---------- the draw ----------

def test_the_draw(calibration_instance, monkeypatch):
    inst, ask = calibration_instance, lambda wanted=None, text="Look around.": choose(inst, "finder", "disguised", assignment(text), wanted)
    folder = inst.path / "assignments"

    def assignment(text):
        (folder / "mine.md").write_text(text)
        return "mine.md"

    assert ask() is None and choose(inst, "developer", "disguised", "none.md") is None
    set_config(inst, "agents", fresh_eyes_share=0.3)
    assert ask() == {"sees_record": True, "chosen": NOTHING_EARLIER}            # there is nothing to leave out, and it would be untrue
    with pytest.raises(AgentError, match="no session has worked on the disguised store"):
        ask(True)
    write(inst, {"runs/run-1.json": {"id": "run-1", "store": "disguised"}})
    drawn = [ask() for _ in range(400)]
    assert all(d["chosen"] == DRAWN and d["share"] == 0.3 for d in drawn)
    assert 80 < sum(not d["sees_record"] for d in drawn) < 160
    assert ask(True) == {"sees_record": False, "chosen": SET} and ask(False) == {"sees_record": True, "chosen": SET}
    builds_on = "{needs_record}\nFind signals that add to the registered ones."
    assert ask(None, builds_on) == {"sees_record": True, "chosen": ASSIGNMENT}
    with pytest.raises(AgentError, match="must see the record"):
        ask(True, builds_on)
    for wanted in (True, False):
        with pytest.raises(AgentError, match="for finders"):
            choose(inst, "developer", "disguised", "none.md", wanted)
    with pytest.raises(RunError, match="only a finder"):
        start_run(inst, open_storage(inst), "developer", "disguised", fresh_eyes=WITHOUT)
    for bad in (1.5, -0.1, "half", True, float("nan")):
        set_config(inst, "agents", fresh_eyes_share=bad)
        with pytest.raises(ConfigError, match="fresh_eyes_share"):
            load_agents_config(inst)


# ---------- the session ----------

@needs_sandbox
@pytest.mark.parametrize("options, seen", [((), None), (("--fresh-eyes",), False), (("--no-fresh-eyes",), True)])
def test_the_command_tells_the_agent_and_writes_it_down(tmp_path, capsys, options, seen):
    inst = instance(tmp_path / "inst", enabled=False, table=False)
    earlier = new_run(inst)
    end_run(inst, earlier)
    (inst.path / "assignments" / "mine.md").write_text("Look around.\n" if seen is False else "{needs_record}\nLook around.\n")
    stub = use_stub(inst, tmp_path / "stub", {"mode": "tools", "calls": [
        ["test_signal", {"code": MOMENTUM, "outcome": OUTCOME}],
        ["register_signal", {"trial_id": "$last_test", "title": "t", "predicts": "p", "reason": "r"}]]}, tmp_path / "work")
    assert main(["agent", "run", "--instance", str(inst.path), "--role", "finder", "--store", STORE, "--assignment", "mine.md",
                 "--variant", "a", *options]) == 0
    prompt = agent_stub.observed(stub)[-1]["argv"][1]
    method = (inst.path / "assignments" / "finder_method_a.md").read_text().strip()
    told = [FRESH_EYES] if seen is False else []
    assert prompt.strip() == "\n\n".join(["Look around.", *told, method])
    ledger = Ledger(inst.ledger_dir)
    (run,), (card,) = [r for r in ledger.runs() if r["id"] != earlier], ledger.signals()
    summary = json.loads((inst.reports_dir / "runs" / run["id"] / SUMMARY_FILE).read_text())
    if seen is None:
        assert not any("fresh_eyes" in record for record in (run, card, summary))
    else:
        assert run["fresh_eyes"] == summary["fresh_eyes"] == {"sees_record": seen, "chosen": SET}
        assert card["fresh_eyes"].items() >= run["fresh_eyes"].items()
    capsys.readouterr()
    assert main(["handoff", "--run", run["id"], "--instance", str(inst.path)]) == 0
    assert ("not seen (set)" in capsys.readouterr().out) == (seen is False)


def test_the_sentence_is_short_and_says_nothing_of_a_comparison():
    assert FRESH_EYES.count(". ") == 1 and len(FRESH_EYES) < 300
    assert not re.search(r"compar|test|experiment|drawn|random|other sessions|benchmark", FRESH_EYES, re.I)


# ---------- the report ----------

def session_records(i: int, side: dict, signals: list[tuple[bool, bool, float]], model=MODEL, ended="finished", status="closed") -> dict:
    """A session with these signals: (held up, a copy of an earlier one, correlation with the closest earlier one)."""
    run = f"run-{model}-{side['sees_record']}-{i}"
    out = {f"runs/{run}.json": {"id": run, "role": "finder", "store": STORE, "model": model, "status": status, "unseen_through": "2020-01-01",
                                "fresh_eyes": side, "started": "2020-01-01T00:00:00Z"},
           f"../reports/runs/{run}/{SUMMARY_FILE}": {"ended": ended}}
    for k, (held, copied, rho) in enumerate(signals):
        sid = f"sig-{abs(hash((run, k))) % 10**9 + 1000:010d}"
        out[f"signals/{sid}/card.json"] = {
            "signal_id": sid, "run": run, "duplicate_threshold": 0.9, "measurements": {"rank_correlation": 0.1},
            "unseen": {"judged": {"range_90": [0.01, 0.1] if held else [-0.1, 0.1]}},
            "fresh_eyes": {**side, "copy_of_own": None, "copy_of_earlier": "sig-0001" if copied else None,
                           "most_similar_earlier": {"signal_id": "sig-0001", "rank_correlation": rho}}}
    return out


def test_no_result_before_there_are_enough_sessions(calibration_instance, capsys):
    inst, command = calibration_instance, ["agent", "fresh-eyes", "--instance", str(calibration_instance.path)]
    assert main(command) == 0 and "None yet" in capsys.readouterr().out
    records = {}
    for i in range(ENOUGH - 1):
        records |= session_records(i, WITHOUT, [(True, False, 0.2), (True, True, 0.95), (False, False, 0.1)] if i % 2 else [(True, False, -0.95)])
    for i in range(ENOUGH + 10):
        records |= session_records(i, WITH, [(True, False, 0.2)] if i % 2 else [])
    for i, more in enumerate((dict(ended="error"), dict(status="open"), dict(model="another"))):
        records |= session_records(900 + i, WITHOUT, [(True, False, 0.0)] * 9, **more)
    records |= session_records(903, {"sees_record": False, "chosen": SET}, [(True, False, 0.0)] * 9)
    records |= session_records(904, {"sees_record": False, "chosen": DRAWN, "share": 1.0}, [(True, False, 0.0)] * 9)
    write(inst, records)
    assert main(command) == 0
    before = capsys.readouterr().out
    assert f"{MODEL}: {ENOUGH - 1} sessions without earlier work, {ENOUGH + 10} with it" in before
    assert f"still missing for {ENOUGH} on each side: 1 without, 0 with" in before and "left out because they failed: 1 without, 0 with" in before
    assert "another: 1 session without earlier work, 0 with it" in before
    assert "difference" not in before and "sig-" not in before
    # no figure but the counts of sessions
    assert {int(n) for n in re.findall(r"\d+", before.replace(MODEL, ""))} == {0, 1, ENOUGH - 1, ENOUGH, ENOUGH + 10}

    assert main([*command, "--early"]) == 0
    early = capsys.readouterr().out
    assert "LOOKED AT EARLY" in early and "one side has no session" in early and "difference" in early

    write(inst, session_records(ENOUGH, WITHOUT, [(True, False, -0.95)]))
    assert main(command) == 0
    after = capsys.readouterr().out
    own = after.split(MODEL + ":")[1]
    assert "LOOKED" not in own and "missing" not in own and "sig-" not in after
    rows = [re.findall(r"[+-]?\d+\.\d\d", line) for line in own.splitlines() if re.search(r"\d\.\d\d ", line)]
    # 24 sessions with 3 signals, 2 of them held up, 1 new; 26 with one signal that is close to one with another target
    assert [row[:3] for row in rows] == [["1.96", "0.50", "+1.46"], ["1.48", "0.50", "+0.98"], ["1.00", "0.50", "+0.50"], ["0.48", "0.50", "-0.02"]]
    for _, _, gap, low, high in rows:
        assert float(low) < float(gap) < float(high)


def test_a_signal_not_compared_with_every_earlier_one_is_not_counted_as_new(calibration_instance):
    records = {}
    for i in range(ENOUGH):
        unchecked = session_records(i, WITHOUT, [(True, False, 0.2), (True, True, 0.95)])
        for name, record in unchecked.items():
            if name.startswith("signals/"):
                record["fresh_eyes"]["not_compared_with_earlier"] = ["sig-0002"]
        records |= unchecked | session_records(i, WITH, [(True, False, 0.2)])
    write(calibration_instance, records)
    rows = [re.findall(r"[+-]?\d+\.\d\d", line)[:2] for line in report(calibration_instance) if re.search(r"\d to [+-]", line)]
    # registered, held up, new, unlike any, and those of which it is not known: the one that copies an earlier signal is known
    assert rows == [["2.00", "1.00"], ["2.00", "1.00"], ["0.00", "1.00"], ["0.00", "1.00"], ["1.00", "0.00"]]
