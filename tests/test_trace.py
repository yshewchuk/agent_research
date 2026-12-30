"""Trace the records themselves, including damaged copies, without any market data."""
import fcntl
import re
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from engine.cli import main
from engine.ledger import Ledger
from engine.owner import Page
from engine.tools.strategies import code_checksum

NUMBER = "report.gates.0.checks.0.numbers.t"
CODE = "PARAMS = {}\n# a line\n# a line\n"
SIGNAL = "def signal(data):\n    return data.series('QAX')\n"


@pytest.fixture
def chain(calibration_instance):
    inst = calibration_instance
    ledger = Ledger(inst.ledger_dir)
    for role in ("finder", "developer", "evaluator"):
        ledger.write_run(dict(id=role, role=role, cap=150 if role == "finder" else 654,
                              assignment={"file": f"{role}.md"}, unseen_through=654))
    tested = ledger.append_trial("finder", dict(tool="test_signal", status="ok", trials=4), SIGNAL)
    card = ledger.write_signal(dict(run="finder", ancestry=[tested["id"]], duplicate_of="sig-0002",
                                    trial_id=tested["id"]), SIGNAL)
    ledger.write_signal({}, "# related")
    first = ledger.append_trial("developer", dict(tool="list_universe", status="ok", trials=0))
    second = ledger.append_trial("developer", dict(tool="explore", status="error", trials=1), "# different code")
    backtest = ledger.append_trial("developer", dict(tool="run_research_backtest", status="ok", trials=2), CODE)
    ids = [card["signal_id"]]
    checksum = code_checksum(CODE, {}, ids)
    spec, _ = ledger.write_strategy(dict(run="developer", params={}, signals=ids, checksum=checksum,
                                         seen_through=654, store="disguised", backtest_trial_id=backtest["id"],
                                         ancestry=[first["id"], second["id"], backtest["id"]]), CODE)
    review = dict(run="evaluator", finding="clean", checksum=checksum, evidence=[
        dict(source="strategy", quote="# a line", start_lines=[2, 3], why="Appears twice"),
        dict(source=ids[0], quote=SIGNAL, start_lines=[1], why="The calculation")])
    gate = dict(gate=4, name="screen", numbers={"trials": 7},
                checks=[dict(name="edge_t", numbers={"t": 1.23456789, "level": 2.0})])
    ev = dict(strategy_id=spec["strategy_id"], checksum=checksum, store="disguised", seen_through=654,
              params={}, signals=ids, verdict="holdout_not_released", failure_category=None, review=review,
              subject={"trials": {"total": 7}}, report={"gates": [gate]}, holdout_released=False,
              thresholds={"screen": {"min_t": 2.0}}, measured_with={
                  "engine_commit": "engine-revision", "store_index_sha256": "index-hash",
                  "settings": {"max_horizon": 12}, "simulator": {"benchmark_fund": "PrivateName",
                  "tradeable": ["PrivateName"], "costs": {"spread_bps_by_fund": {"PrivateName": 3}}}})
    return inst, ledger, ev


@pytest.mark.parametrize("args", [
    ["handoff", "--latest", "--role", "finder"],
    ["handoff", "--run", "finder"],
    ["trace", "--strategy", "str-0001"],
    ["trace", "--evaluation", "ev-0001"],
])
def test_owner_waits_for_write_and_unlocks_before_publishing(chain, monkeypatch, args):
    inst, ledger, ev = chain
    ledger.update_run("finder", "open finder", started="2000-01-01", status="open", store="disguised")
    ledger.write_evaluation(ev)
    waiting = Event()
    flock, publish = fcntl.flock, Page.publish

    def observe_lock(fd, mode):
        if mode == fcntl.LOCK_SH:
            waiting.set()
        return flock(fd, mode)

    def publish_unlocked(page, *args):
        with (ledger.path / ".git/research-engine.lock").open("r+") as lock:
            flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return publish(page, *args)

    monkeypatch.setattr(fcntl, "flock", observe_lock)
    monkeypatch.setattr(Page, "publish", publish_unlocked)
    path = ledger.path / "runs/finder.json"
    with ThreadPoolExecutor(1) as pool:
        with ledger._writing("update finder"):
            # Pause between truncating the run record and writing its new contents.
            record = path.read_text()
            path.write_text("")
            pending = pool.submit(main, [*args, "--instance", str(inst.path)])
            assert waiting.wait(timeout=5)
            assert not pending.done()
            path.write_text(record)
        assert pending.result(timeout=5) == 0


def trace(inst, capsys, ident="ev-0001", *, number=None, status=0):
    args = ["trace", "--instance", str(inst.path), "--strategy" if ident.startswith("str") else "--evaluation", ident]
    if number is not None:
        args += ["--number", number]
    assert main(args) == status
    out = capsys.readouterr()
    if status == 2:
        return out.err
    path = inst.reports_dir / "traces" / f"{ident}.md"
    text = path.read_text()
    assert out.out == f"{path}\n{text}"
    checked, held = map(int, re.search(r"(\d+) links checked, (\d+) hold\.$", text).groups())
    assert checked == text.count("**holds**") + text.count("**BROKEN**")
    assert held == text.count("**holds**") and (held == checked) == (status == 0)
    return text


def test_unevaluated_strategy_then_latest_without_a_release(chain, capsys):
    inst, ledger, ev = chain
    text = trace(inst, capsys, "str-0001")
    assert "No evaluation yet" in text and "## The review" not in text
    ledger.write_evaluation(ev)
    weak = {"name": "stress", "passed": False, "checks": [{"name": "costs", "passed": False, "numbers": {}}]}
    # an older record: rejected for what is a weakness today
    ledger.write_evaluation(dict(ev, verdict="rejected", failure_category="stress", report={"gates": [weak]}))
    text = trace(inst, capsys, "str-0001")
    assert "ev-0002" in text and "ev-0001" not in text and "Weaknesses**  dearer costs" in text
    assert "holdout_not_released" in text and "## The holdout release" not in text


def test_number_and_every_link(chain, capsys):
    inst, ledger, ev = chain
    release = dict(checksum=ev["checksum"], strategy_id=ev["strategy_id"], signals=ev["signals"])
    ledger.write_signal({}, "# unrelated at the time of release")
    ledger.record_holdout_release(dict(release, checksum="e" * 64, strategy_id="str-0010", signals=["sig-0003"]))
    ledger.record_holdout_release(dict(release, checksum="f" * 64, strategy_id="str-0011", signals=["sig-0002"],
                                       prior_holdout_runs=0))
    used = ledger.record_holdout_release(dict(release, prior_holdout_runs=1))
    ledger.write_evaluation(dict(ev, verdict="tested", holdout_released=True, release=used))
    # A later link changes today's count, but cannot change the original decision.
    ledger.write_signal(dict(duplicate_of="sig-0001", duplicate_threshold=0.8,
                             most_similar={"signal_id": "sig-0003", "rank_correlation": 0.9}), "# bridge")
    assert ledger.prior_holdout_runs(release) == 2
    text = trace(inst, capsys, number=NUMBER)
    for part in ("evaluations/ev-0001.json", "tested", "engine-revision", ledger.first_commit_id("evaluations/ev-0001.json"),
                 NUMBER, "1.23456789", "screen", ev["checksum"], "disguised", "index-hash", "max_horizon",
                 "min_t", "strategies/str-0001/spec.json", "developer.md", "signals/sig-0001/card.json", "finder.md",
                 "150", "654", "unseen_through", "duplicate_of", "sig-0002", "developer-t0002", "explore", "error",
                 "finder-t0001", "evaluator.md", "clean", "strategy lines 2, 3", "sig-0001 lines 1–2", SIGNAL,
                 "str-0011", "Earlier holdout runs counted (1)", used["time"], "3 (developer) + 4 (sig-0001) = 7"):
        assert part in text
    assert "PrivateName" not in text
    for trial in ledger.trials("developer") + ledger.trials("finder"):
        assert trial["time"] in text
        if trial["code_sha256"]:
            assert trial["code_sha256"] in text
    error = trace(inst, capsys, number="nonexistent", status=2)
    assert NUMBER in error and "seen_through" in error and "PrivateName" not in error
    assert "report.gates.screen.checks.edge_t.numbers.t" in error


@pytest.mark.parametrize("gate,check", [("screen", "edge_t"), ("screen", "0"), ("0", "edge_t")])
def test_gate_and_check_names_can_replace_positions(chain, capsys, gate, check):
    inst, ledger, ev = chain
    ledger.write_evaluation(ev)
    path = f"report.gates.{gate}.checks.{check}.numbers.t"
    text = trace(inst, capsys, number=path)
    assert f"`{path}` = 1.23456789" in text
    assert "**Gate**  screen" in text


def test_code_review_rejection_has_no_engine_commit_or_screen(chain, capsys):
    inst, ledger, ev = chain
    review = dict(ev["review"], finding="reject", category="history")
    ledger.write_evaluation(dict(strategy_id="str-0001", verdict="rejected", checksum=ev["checksum"],
                                 review=review, failure_category="code_review", report={"gates": []}))
    text = trace(inst, capsys)
    for part in ("history", "code_review", "Engine commit**  not recorded", "Evaluation trial count**  not recorded"):
        assert part in text


@pytest.mark.parametrize("damage", ["run", "log", "quote", "signal", "blob", "gate", "subject", "release", "strategy"])
def test_broken_links_exit_one_and_do_not_repair_anything(chain, capsys, damage):
    inst, ledger, ev = chain
    if damage == "quote":
        ev["review"]["evidence"][0]["start_lines"] = [1, 3]
    elif damage == "gate":
        ev["report"]["gates"][0]["numbers"]["trials"] += 1
    elif damage == "subject":
        ev["subject"]["trials"]["total"] += 1
    elif damage == "release":
        ev["holdout_released"] = True
    ledger.write_evaluation(ev)
    if damage == "run":
        (ledger.path / "runs/finder.json").unlink()
    elif damage == "log":
        (ledger.path / "trials/finder.jsonl").write_text("")
    elif damage == "signal":
        (ledger.path / "signals/sig-0001/code.py").write_text(SIGNAL.replace("QAX", "QBX"))
    elif damage == "blob":
        sha = ledger.trials("developer")[1]["code_sha256"]
        (ledger.path / f"code/{sha}.py").unlink()
    elif damage == "strategy":
        (ledger.path / "strategies/str-0001/code.py").write_text(CODE.replace("line", "mine", 1))
    before = ledger._git("status", "--short"), ledger.commit_count()
    text = trace(inst, capsys, status=1)
    broken = "\n".join(line for line in text.splitlines() if "BROKEN" in line)
    expected = {"run": "runs/finder", "log": "Trial count", "quote": "lines 1, 3", "signal": "sig-0001/code.py",
                "blob": "code/", "gate": "Trial count", "subject": "Trial count", "release": "Release record",
                "strategy": "Strategy checksum"}
    assert expected[damage] in broken
    assert before == (ledger._git("status", "--short"), ledger.commit_count())


def test_release_written_after_evaluation_is_broken(chain, capsys):
    inst, ledger, ev = chain
    ledger.write_evaluation(dict(ev, holdout_released=True))
    ledger.record_holdout_release(dict(checksum=ev["checksum"], strategy_id=ev["strategy_id"], signals=ev["signals"],
                                       prior_holdout_runs=0))
    text = trace(inst, capsys, status=1)
    assert any("precedes" in line and "BROKEN" in line for line in text.splitlines())
