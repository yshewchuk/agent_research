"""The trial helper, with the stub standing in for `claude`: each run gets its own throwaway
instance with an empty ledger. The stub's calls run no submitted code, so no sandbox is needed."""
import json
import shutil
import stat
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from engine.agents import AgentError
from engine.agents.settings import BenchAPI
from engine.agents.trial import _snapshot, make_trial_instance, run_trial
from engine.cli import main
from engine.config import ConfigError, Instance
from engine.instance import REPO_ROOT
from engine.ledger import Ledger
from engine.purge import purge_data
from engine.storage import open_storage
from tests.agentkit import MODEL, holding, make_instance, use_stub

SESSION = {"mode": "tools", "calls": [
    ["list_universe", {}], ["search_ledger", {}],
    ["report_nothing_found", {"summary": "nothing held up", "reasons": "a stub tested nothing", "tried": "nothing"}],
], "final_text": "Final report: nothing registered."}


def mode(path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


@pytest.fixture
def source(tmp_path):
    inst = make_instance(tmp_path / "source")
    use_stub(inst, tmp_path / "stub", SESSION, tmp_path / "agent-work")
    (inst.path / ".env").write_text("MASSIVE_API_KEY=" + "test-key-not-real\n")
    return inst


def test_a_throwaway_instance_shares_the_data_and_nothing_else(source, tmp_path):
    (source.path / "roles" / "finder.md").write_text("the source's own role text\n")
    copy = make_trial_instance(source, tmp_path / "copies" / "one")
    assert mode(copy.path) == 0o700 and mode(copy.path / ".env") == 0o600
    assert (copy.path / ".env").read_text() == (source.path / ".env").read_text()
    assert mode(copy.secrets_dir) == 0o700 and mode(copy.secrets_dir / "disguised_mapping.json") == 0o600
    for name in ("data", "universe", "runner", "research", "budgets", "agents"):
        assert copy.load_config(name) == source.load_config(name), name
    assert copy.load_config("storage")["local"]["lake_path"] == str(source.path / "lake")
    assert copy.load_config("instance") == {"kind": "calibration", "trial_copy_of": str(source.path)}
    assert (copy.path / "roles" / "finder.md").read_text() == "the source's own role text\n"
    assert (copy.path / "assignments" / "finder_open.md").is_file()
    # its own empty ledger, reports and cache
    assert Ledger(copy.ledger_dir).runs() == [] and (copy.ledger_dir / ".git").is_dir()
    assert list(copy.reports_dir.iterdir()) == [] and list(copy.cache_dir.iterdir()) == []
    # the same data: the store the source holds can be read through the copy
    assert open_storage(copy).exists("disguised/curated/store.json")
    # and it cannot be used to empty the lake it shares
    with pytest.raises(ConfigError, match="shares its data lake"):
        purge_data(copy, open_storage(copy))
    assert main(["purge-data", "--instance", str(copy.path), "--yes"]) == 2
    assert open_storage(source).exists("disguised/curated/store.json")


def test_a_throwaway_instance_cannot_be_made_inside_the_repository(source):
    from engine.instance import InitError
    with pytest.raises(InitError, match="outside the repository"):
        make_trial_instance(source, REPO_ROOT / "instance-copy")
    assert not (REPO_ROOT / "instance-copy").exists()


def test_maintenance_lock_can_disappear_during_a_trial_copy(source, tmp_path, monkeypatch):
    ledger = Ledger(source.ledger_dir)
    ledger.write_run({"id": "seed"})
    lock = ledger.path / ".git" / "objects" / "maintenance.lock"
    lock.touch()
    copyfile = shutil.copyfile

    def finish_maintenance(src, dst, **kwargs):
        if Path(src) == lock or Path(src).name == "seed.json":
            lock.unlink(missing_ok=True)
        return copyfile(src, dst, **kwargs)

    monkeypatch.setattr(shutil, "copyfile", finish_maintenance)
    with _snapshot(source) as snapshot:
        assert not lock.exists()
        assert not snapshot._git("status", "--porcelain")
        (snapshot.path / "untracked").symlink_to("runs/seed.json")
        copy = Ledger(make_trial_instance(source, tmp_path / "copy", snapshot).ledger_dir)
    assert not (copy.path / ".git" / "objects" / lock.name).exists()
    assert copy._git("rev-parse", "HEAD") == ledger._git("rev-parse", "HEAD")
    assert (copy.path / "untracked").is_symlink() and not copy._git("remote")
    assert copy._git("status", "--porcelain").strip() == "?? untracked"
    copy.write_run({"id": "next"})
    assert copy.commit_count() == 2 and ledger.commit_count() == 1


def test_other_copy_errors_still_fail_the_trial(source, tmp_path, monkeypatch):
    file = source.ledger_dir / "maintenance.lock"  # an ordinary file outside .git
    file.touch()
    copyfile = shutil.copyfile

    def disappear(src, dst, **kwargs):
        if Path(src) == file:
            file.unlink()
        return copyfile(src, dst, **kwargs)

    monkeypatch.setattr(shutil, "copyfile", disappear)
    with pytest.raises(shutil.Error, match="maintenance.lock"):
        make_trial_instance(source, tmp_path / "copy", source)


def test_a_trial_gives_each_run_its_own_ledger_and_writes_a_combined_report(source, tmp_path):
    answers = tmp_path / "answers.yaml"
    answers.write_text("store: disguised\nexpect_nothing: true\n")
    out = tmp_path / "trial-out"
    said = []
    manifest = run_trial(source, out, "disguised", variants=["a", "b"], runs=3, answers_file=answers, parallel=2,
                         say=said.append)

    runs = manifest["runs"]
    assert [r["label"] for r in runs] == ["01-a", "02-b", "03-a"] and [r["variant"] for r in runs] == ["a", "b", "a"]
    assert all(r["ended"] == "finished" and r["instance_kept"] for r in runs)
    assert manifest["effort"] == "medium" and "effort: medium" in (out / "report.txt").read_text()
    assert manifest["model"] == MODEL and manifest["parallel"] == 2 and manifest["store"] == "disguised"
    instances = [Instance(r["instance"]) for r in runs]
    assert len({i.path for i in instances}) == 3
    for r, inst in zip(runs, instances):
        assert inst.path.parent == out / "instances" and str(source.path) not in str(inst.path)
        ledger = Ledger(inst.ledger_dir)
        (record,) = ledger.runs()                                        # one run, and only its own, in each ledger
        assert record["id"] == r["run"] and record["status"] == "closed"
        assert len(ledger.nothing_found()) == 1 and len(ledger.trials(r["run"])) == 3
        searched = json.loads((inst.reports_dir / "runs" / r["run"] / "transcript.jsonl").read_text().splitlines()[4])
        seen = json.loads(searched["message"]["content"][0]["content"][0]["text"])
        assert seen["tool"] == "search_ledger" and set(seen["result"]["counts"].values()) == {0}
        records = out / "runs" / r["label"]
        assert r["records"] == str(records)
        assert json.loads((records / "agent_summary.json").read_text())["variant"] == r["variant"]
        assert (records / "transcript.jsonl").is_file() and not (records / "ledger-copy").exists()
    assert Ledger(source.ledger_dir).runs() == []                        # nothing was written to the source's ledger

    on_disk = json.loads((out / "trial.json").read_text())
    assert [r["run"] for r in on_disk["runs"]] == [r["run"] for r in runs] and on_disk["finished"]
    report = (out / "report.txt").read_text()
    assert "Run 01-a (method a)" in report and "Run 02-b (method b)" in report and "ended: finished" in report
    assert "Final report: nothing registered." in report and "Result: PASS (3 of 3 runs registered nothing)" in report
    assert manifest["scorecard"]["summary"]["passed"] is True
    assert (out / "scorecard.txt").is_file() and (out / "scorecard.json").is_file()
    assert mode(out) == 0o700 and mode(out / "report.txt") == 0o600
    assert any(str(instances[0].path) in line for line in said)          # the instances' paths are printed

    with pytest.raises(AgentError, match="already holds a trial"):
        run_trial(source, out, "disguised", say=said.append)


def test_a_trial_without_keep_copies_the_ledgers_and_deletes_the_instances(source, tmp_path, capsys):
    out = tmp_path / "trial-out"
    assert main(["agent", "trial", "--instance", str(source.path), "--store", "disguised", "--out", str(out),
                 "--runs", "2", "--no-keep", "--instances-dir", str(tmp_path / "throwaway")]) == 0
    printed = capsys.readouterr()
    manifest = json.loads((out / "trial.json").read_text())
    assert [r["label"] for r in manifest["runs"]] == ["01", "02"] and manifest["answers"] is None
    for r in manifest["runs"]:
        assert r["instance_kept"] is False
        assert not (tmp_path / "throwaway" / r["instance"].rsplit("/", 1)[1]).exists()
        copied = out / "runs" / r["label"] / "ledger-copy"
        assert (copied / "trials" / f"{r['run']}.jsonl").is_file() and (copied / "runs" / f"{r['run']}.json").is_file()
        assert not (copied / ".git").exists()
        assert f"run {r['label']}: finished" in printed.out and "(deleted)" in printed.out
    assert not (out / "scorecard.txt").exists() and "Report:" in printed.out


def test_a_trial_refuses_folders_in_the_repository_and_checks_before_it_makes_anything(source, tmp_path):
    with pytest.raises(AgentError, match="output folder must be outside the repository"):
        run_trial(source, REPO_ROOT / "trial-out", "disguised")
    with pytest.raises(AgentError, match="throwaway instances must be outside the repository"):
        run_trial(source, tmp_path / "out", "disguised", instances_dir=REPO_ROOT / "instances")
    with pytest.raises(AgentError, match="output folder must be outside the instance"):
        run_trial(source, source.path / "trial", "disguised")
    wrong = tmp_path / "answers.yaml"
    wrong.write_text("store: noise\nexpect_nothing: true\n")
    with pytest.raises(AgentError, match="for the noise store, not the disguised store"):
        run_trial(source, tmp_path / "out", "disguised", answers_file=wrong)
    with pytest.raises(AgentError, match="finder_method_q.md"):
        run_trial(source, tmp_path / "out", "disguised", variants=["q"])
    budgets = source.load_config("budgets")
    budgets["models"]["signal_finder"] = "REPLACE_WITH_MODEL"
    (source.config_dir / "budgets.yaml").write_text(yaml.safe_dump(budgets))
    with pytest.raises(AgentError, match="set models.signal_finder"):
        run_trial(source, tmp_path / "out", "disguised")
    assert not (tmp_path / "out").exists()
    seed = make_instance(tmp_path / "seed")
    with pytest.raises(AgentError, match="must be outside the instance directory"):
        run_trial(source, seed.path / "ledger" / "trial-out", "disguised", seed_ledger=seed.path)
    assert not (seed.ledger_dir / "trial-out").exists() and not (REPO_ROOT / "trial-out").exists()


def test_one_run_that_cannot_start_does_not_stop_the_others(source, tmp_path):
    # the noise store was never built in this instance, so every run fails to start: each is reported, none raises
    manifest = run_trial(source, tmp_path / "out", "noise", runs=2, parallel=2, say=lambda text: None)
    assert [r["ended"] for r in manifest["runs"]] == ["error", "error"]
    assert all("could not be started" in r["detail"] and r["run"] is None for r in manifest["runs"])
    assert "run: not started" in (tmp_path / "out" / "report.txt").read_text()
    assert main(["agent", "trial", "--instance", str(source.path), "--store", "noise", "--out", str(tmp_path / "out2")]) == 1


DEVELOPER_SESSION = {"mode": "tools", "calls": [
    ["list_universe", {}], ["search_ledger", {}],
    ["decline", {"signal_ids": ["sig-0001"], "reasons": "a stub tried nothing", "tried": "nothing"}],
], "final_text": "Final report: declined."}


def test_a_developer_trial_starts_every_run_from_a_copy_of_the_seed_ledger(tmp_path):
    seed = make_instance(tmp_path / "seed")
    cap = Ledger(seed.ledger_dir)
    cap.write_signal({"title": "Seeded signal", "store": "disguised", "seen_through": 0, "status": "registered",
                      "run": "run-seed", "outcome": {"kind": "forward_return", "symbol": "AAA", "horizon": 5}},
                     "def signal(data):\n    return data.series('AAA')\n")
    source = make_instance(tmp_path / "source")
    use_stub(source, tmp_path / "stub", DEVELOPER_SESSION, tmp_path / "agent-work")
    budgets = source.load_config("budgets")
    budgets["models"]["strategy_developer"] = MODEL
    (source.config_dir / "budgets.yaml").write_text(yaml.safe_dump(budgets))
    out = tmp_path / "trial-out"
    manifest = run_trial(source, out, "disguised", "developer_open.md", "developer", runs=2, parallel=2,
                         say=lambda text: None, seed_ledger=seed.path)
    assert manifest["seed_ledger"] == str(seed.path) and manifest["role"] == "developer"
    for r in manifest["runs"]:
        assert r["ended"] == "finished", r
        ledger = Ledger(Instance(r["instance"]).ledger_dir)
        assert [c["title"] for c in ledger.signals()] == ["Seeded signal"]     # the seed's work, in every copy
        (dec,) = ledger.declines()
        assert dec["run"] == r["run"] and dec["signal_ids"] == ["sig-0001"]
        assert r["summary"]["declines"] == [{"decline_id": "dc-0001", "signal_ids": ["sig-0001"]}]
        assert r["summary"]["strategies_submitted"] == [] and r["summary"]["backtests"] == 0
    assert Ledger(seed.ledger_dir).declines() == []                              # the seed itself is untouched
    report = (out / "report.txt").read_text()
    assert f"Each instance started with a copy of the ledger of {seed.path}" in report
    assert "backtests: 0; strategies submitted: 0; declined: 1" in report and "dc-0001: declined sig-0001" in report


def test_a_trial_refuses_a_seed_that_is_not_an_instance_with_a_ledger(source, tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ConfigError, match="is not an instance"):
        run_trial(source, tmp_path / "out", "disguised", seed_ledger=tmp_path / "empty")
    other = make_instance(tmp_path / "other")
    shutil.rmtree(other.ledger_dir / ".git")
    with pytest.raises(AgentError, match="holds no ledger"):
        run_trial(source, tmp_path / "out", "disguised", seed_ledger=other.path)
    assert not (tmp_path / "out").exists()
    seed = make_instance(tmp_path / "seed")
    with pytest.raises(AgentError, match="must be outside the instance directory"):
        run_trial(source, seed.path / "ledger" / "trial-out", "disguised", seed_ledger=seed.path)
    assert not (seed.ledger_dir / "trial-out").exists()


@pytest.mark.parametrize("each", [False, True])
def test_evaluator_discovers_and_copies_the_same_submissions(source, tmp_path, monkeypatch, each):
    from engine import evaluation
    from engine.agents import trial
    from tests.test_review import CODE, submit

    ledger = Ledger(source.ledger_dir)
    original = [submit(ledger), submit(ledger, code=CODE + "# second\n")]
    awaiting = evaluation.awaiting

    def discover_then_submit(*args):
        found = awaiting(*args)
        submit(ledger, code=CODE + "# late\n")
        return found

    def stand_in(inst, *args, **kwargs):
        # Inspect what this copy offers without launching a session.
        cap, _ = trial.store_cap(inst, open_storage(inst), "disguised")
        queue = awaiting(Ledger(inst.ledger_dir), "disguised", cap)
        return {"ended": "finished", "available": [s["strategy_id"] for s in queue]}

    monkeypatch.setattr(evaluation, "awaiting", discover_then_submit)
    monkeypatch.setattr(trial, "run_agent", stand_in)
    manifest = run_trial(source, tmp_path / "out", "disguised", role="evaluator", model=MODEL, each_strategy=each)
    assert len(ledger.strategies()) == 3
    assert [r["submissions"] for r in manifest["runs"]] == ([[sid] for sid in original] if each else [original])
    for entry in manifest["runs"]:
        assert entry["summary"]["available"] == original


@pytest.mark.parametrize("api", [None, BenchAPI("openrouter", "unused", "not-a-key")])
@pytest.mark.parametrize("ends, lost, counts", [
    ("finished", False, True), ("turn_limit", False, True), ("time_limit", False, True), ("time_limit", None, True), ("budget", False, True),
    ("time_limit", True, False), ("error", True, False), ("error", False, False), ("gate_failure", None, False)])
def test_a_session_is_scored_unless_it_was_lost_whichever_its_provider(source, tmp_path, monkeypatch, api, ends, lost, counts):
    from engine.agents import trial

    def session(inst, *args, **kwargs):
        Ledger(inst.ledger_dir).write_run({"id": "run-1", "role": "finder", "store": "disguised", "status": "closed"})
        return {"run": "run-1", "ended": ends, "detail": "", "lost_to_provider": lost}

    monkeypatch.setattr(trial, "run_agent", session)
    monkeypatch.setattr(trial, "score_run", lambda inst, run, answers, label: {"label": label, "run": run, "signals": []})
    monkeypatch.setattr(trial, "load_answers", lambda *a, **k: SimpleNamespace(store="disguised", as_dict=dict))
    monkeypatch.setattr(trial, "combine", lambda cards, answers: {"runs": cards})
    monkeypatch.setattr(trial, "write_scorecard", lambda *a: None)
    monkeypatch.setattr(trial, "format_scorecard", lambda *a: "")
    entry, = run_trial(source, tmp_path / "out", "disguised", model=MODEL, answers_file="answers", bench_api=api)["runs"]
    assert ("scoring_problem" in entry) is not counts
    assert entry["ended"] == ("error" if lost else ends)           # so no scorecard counts it among those a limit stopped


@pytest.mark.parametrize("role", ["finder", "developer", "evaluator"])
@pytest.mark.parametrize("ends", ["finished", "turn_limit", RuntimeError("it broke"), KeyboardInterrupt()], ids=["finished", "limit", "failure", "stop"])
def test_a_kept_instance_has_no_api_key_once_its_session_ended(source, tmp_path, monkeypatch, role, ends):
    from engine.agents import trial
    from tests.test_review import submit

    key, had = "sk-made-up-" + "for-this-test", []
    (source.path / ".env").write_text(f"MASSIVE_API_KEY=another\nANTHROPIC_API_KEY={key}\n")
    submit(Ledger(source.ledger_dir))

    def session(inst, *args, **kwargs):
        had.append(inst.env.get("ANTHROPIC_API_KEY"))
        if isinstance(ends, BaseException):
            raise ends
        return {"ended": ends}

    monkeypatch.setattr(trial, "run_agent", session)
    out, stopped = tmp_path / "out", isinstance(ends, KeyboardInterrupt)
    with pytest.raises(KeyboardInterrupt) if stopped else nullcontext():
        run_trial(source, out, "disguised", role=role, model=MODEL, runs=1 if role == "evaluator" else 3, parallel=1, keep=True)
    assert set(had) == {key} and holding(out, key) == []
    kept = list((out / "instances").glob("i-*/.env"))
    assert len(kept) == (1 if role == "evaluator" else 3) and all("MASSIVE_API_KEY=another" in f.read_text() for f in kept)


def test_the_whole_env_file_goes_when_it_cannot_be_written_again(source, tmp_path, monkeypatch):
    from engine.agents import trial

    key = "sk-made-up-" + "for-this-test"
    (source.path / ".env").write_text(f"MASSIVE_API_KEY=another\nANTHROPIC_API_KEY={key}\n")

    def full(path, text):
        path.with_name(f".{path.name}.new").write_text(text[:5])
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(trial, "_replace", full)
    monkeypatch.setattr(trial, "run_agent", lambda *a, **k: {"ended": "finished"})
    card = run_trial(source, tmp_path / "out", "disguised", model=MODEL, runs=2, parallel=1, keep=True)
    assert [r["ended"] for r in card["runs"]] == ["finished"] * 2 and holding(tmp_path / "out", key) == []
    assert not [f for f in (tmp_path / "out" / "instances").rglob("*.env*") if f.is_file()]
