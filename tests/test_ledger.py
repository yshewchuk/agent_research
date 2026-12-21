"""The ledger: its layout, a commit per write under a fixed identity, and the two counts."""
import hashlib
import json
import subprocess

import pytest

from engine.ledger import Ledger, LedgerError


@pytest.fixture
def ledger(tmp_path) -> Ledger:
    (tmp_path / "ledger").mkdir()
    return Ledger(tmp_path / "ledger")


def git(ledger, *args) -> str:
    return subprocess.run(["git", "-C", str(ledger.path), *args], capture_output=True, text=True, check=True).stdout


def trial(tool="test_signal", status="ok", trials=1, **more) -> dict:
    return dict({"role": "finder", "tool": tool, "store": "disguised", "cap": 5100, "outcome": None, "status": status,
                 "trials": trials, "signal_id": None, "measurements": None}, **more)


def test_a_missing_folder_is_refused_and_a_plain_folder_becomes_a_repository(tmp_path, ledger):
    with pytest.raises(LedgerError, match="research init"):
        Ledger(tmp_path / "nowhere")
    assert (ledger.path / ".git").is_dir() and ledger.commit_count() == 0 and ledger.commit_messages() == []
    assert ledger.runs() == [] and ledger.trials("run-a") == [] and ledger.signals() == [] and ledger.index() == []


def test_every_write_is_one_commit_by_the_engine_identity(ledger, monkeypatch):
    # whatever identity the surrounding environment carries, the ledger uses its own
    monkeypatch.setenv("GIT_AUTHOR_NAME", "Somebody Else")
    monkeypatch.setenv("GIT_COMMITTER_EMAIL", "else@example.invalid")
    ledger.write_run({"id": "run-a", "role": "finder", "status": "open"})
    assert ledger.commit_count() == 1
    first = ledger.append_trial("run-a", trial("explore"), code="def explore(data):\n    return 1\n")
    assert ledger.commit_count() == 2
    ledger.append_trial("run-a", trial(status="rejected", trials=0), code="def signal(data):\n    return 2\n")
    assert ledger.commit_count() == 3
    card = ledger.write_signal({"title": "A signal", "status": "registered", "store": "disguised", "ancestry": [first["id"]]},
                               "def signal(data):\n    return 3\n")
    assert ledger.commit_count() == 4
    ledger.write_nothing_found({"run": "run-a", "summary": "nothing"})
    assert ledger.commit_count() == 5
    assert git(ledger, "status", "--porcelain") == ""
    who = set(git(ledger, "log", "--format=%an <%ae> | %cn <%ce>").splitlines())
    assert who == {"research-engine <research-engine@localhost> | research-engine <research-engine@localhost>"}
    assert ledger.commit_messages() == ["nothing found in run-a", "signal: A signal", "trial: test_signal (rejected) in run-a",
                                        "trial: explore (ok) in run-a", "run run-a: record"]
    # rewriting a record with the same content writes nothing and so commits nothing
    ledger.write_run({"id": "run-a", "role": "finder", "status": "open"})
    assert ledger.commit_count() == 5
    assert card["signal_id"] == "sig-0001"


def test_layout_and_code_stored_once_by_content_hash(ledger):
    code = "def signal(data):\n    return data.series('AAA')\n"
    ledger.write_run({"id": "run-a", "role": "finder", "status": "open"})
    a = ledger.append_trial("run-a", trial(), code=code)
    b = ledger.append_trial("run-a", trial(), code=code)
    c = ledger.append_trial("run-a", trial("list_universe", trials=0))
    sha = hashlib.sha256(code.encode()).hexdigest()
    assert a["code_sha256"] == b["code_sha256"] == sha and c["code_sha256"] is None
    assert [p.name for p in (ledger.path / "code").iterdir()] == [f"{sha}.py"] and ledger.read_code(sha) == code
    assert (a["id"], b["id"], c["id"]) == ("run-a-t0001", "run-a-t0002", "run-a-t0003")
    assert a["time"].endswith("Z") and a["run"] == "run-a"
    card = ledger.write_signal({"title": "T", "status": "registered", "store": "disguised", "outcome": {"kind": "forward_return"},
                                "seen_through": 5100, "run": "run-a", "ancestry": [a["id"], b["id"]]}, code)
    ledger.write_nothing_found({"run": "run-a", "summary": "nothing"})
    files = sorted(str(p.relative_to(ledger.path)) for p in ledger.path.rglob("*") if p.is_file() and ".git" not in p.parts)
    assert files == [f"code/{sha}.py", "index.jsonl", "nothing_found/nf-0001.json", "runs/run-a.json",
                     "signals/sig-0001/card.json", "signals/sig-0001/code.py", "trials/run-a.jsonl"]
    lines = (ledger.path / "trials" / "run-a.jsonl").read_text().splitlines()
    assert [json.loads(line)["id"] for line in lines] == [a["id"], b["id"], c["id"]]
    assert ledger.find_trial("run-a-t0002") == b and ledger.find_trial("run-a-t0099") is None
    assert ledger.find_trial("../../etc/passwd-t0001") is None and ledger.find_trial(None) is None
    assert ledger.index() == [{"signal_id": "sig-0001", "status": "registered", "title": "T", "store": "disguised",
                               "outcome": {"kind": "forward_return"}, "seen_through": 5100, "run": "run-a",
                               "duplicate_of": None}]
    assert ledger.read_signal("sig-0001") == card and card["code_sha256"] == sha
    second = ledger.write_signal({"title": "U", "status": "duplicate", "duplicate_of": "sig-0001", "store": "disguised"}, code)
    assert second["signal_id"] == "sig-0002" and len(ledger.index()) == 2 and ledger.index()[1]["duplicate_of"] == "sig-0001"


def test_the_trial_log_only_grows(ledger):
    ledger.append_trial("run-a", trial())
    first = (ledger.path / "trials" / "run-a.jsonl").read_text()
    ledger.append_trial("run-a", trial("chart"))
    assert (ledger.path / "trials" / "run-a.jsonl").read_text().startswith(first)
    # the history shows the first line untouched by the second write
    assert git(ledger, "diff", "HEAD~1", "HEAD", "--numstat", "--", "trials/run-a.jsonl").split()[:2] == ["1", "0"]


def test_the_two_counts(ledger):
    ids = []
    for t in (trial("list_universe", trials=0), trial("explore"), trial("chart"), trial(trials=4),
              trial(status="rejected", trials=0), trial(status="error", trials=0), trial(trials=1)):
        ids.append(ledger.append_trial("run-a", t)["id"])
    ledger.append_trial("run-b", trial(trials=7))
    totals = ledger.run_totals("run-a")
    assert totals == {"run": "run-a", "calls": 7, "trials": 7,
                      "by_tool": {"list_universe": {"calls": 1, "trials": 0}, "explore": {"calls": 1, "trials": 1},
                                  "chart": {"calls": 1, "trials": 1}, "test_signal": {"calls": 4, "trials": 5}},
                      "by_status": {"ok": 5, "rejected": 1, "error": 1}}
    assert ledger.run_totals("run-b")["trials"] == 7 and ledger.run_totals("run-none")["calls"] == 0
    # a signal registered after the fourth call descends from the first four trials only
    card = ledger.write_signal({"title": "T", "status": "registered", "store": "disguised", "ancestry": ids[:4]}, "x = 1\n")
    assert ledger.trials_behind_signal(card["signal_id"]) == {"signal_id": "sig-0001", "trial_ids": ids[:4], "trials": 6,
                                                              "missing": []}
    lost = ledger.write_signal({"title": "U", "status": "registered", "store": "disguised",
                                "ancestry": [ids[1], "run-zzz-t0001"]}, "x = 2\n")
    assert ledger.trials_behind_signal(lost["signal_id"]) == {"signal_id": "sig-0002", "trial_ids": [ids[1], "run-zzz-t0001"],
                                                              "trials": 1, "missing": ["run-zzz-t0001"]}


def test_bad_identifiers_and_entries_are_refused(ledger):
    for bad in ("", "../x", "a/b", "run a", ".hidden", None):
        with pytest.raises(LedgerError):
            ledger.write_run({"id": bad})
        with pytest.raises(LedgerError):
            ledger.append_trial(bad, trial())
    with pytest.raises(LedgerError):
        ledger.append_trial("run-a", trial(status="maybe"))
    with pytest.raises(LedgerError):
        ledger.read_code("../../etc/passwd")
    with pytest.raises(LedgerError):
        ledger.read_run("run-none")
    with pytest.raises(LedgerError):
        ledger.read_signal("sig-9999")
    with pytest.raises(ValueError):
        ledger.append_trial("run-a", trial(measurements={"x": float("nan")}))     # strict JSON only
    assert ledger.trials("run-a") == [] and ledger.commit_count() == 0
    assert not (ledger.path / "trials" / "run-a.jsonl").exists() and not (ledger.path / "code").exists()
