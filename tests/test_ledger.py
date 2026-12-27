"""The ledger: its layout, a commit per write under a fixed identity, and the two counts."""
import contextlib
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event

import pytest

from engine.ledger import AlreadyRegistered, HoldoutCountChanged, Ledger, LedgerError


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


def test_maintenance_stays_in_the_foreground_even_for_an_existing_ledger(ledger):
    for setting in ("maintenance.autoDetach", "gc.autoDetach"):
        git(ledger, "config", setting, "true")
        assert Ledger(ledger.path)._git("config", "--get", setting).strip() == "false"
        assert git(ledger, "config", "--get", setting).strip() == "true"


def test_concurrent_releases_must_use_a_current_shared_signal_count(ledger):
    for _ in range(3):
        ledger.write_signal({}, "# signal")
    before = ledger.commit_count()
    ready = Barrier(2)

    def release(i):
        writer = Ledger(ledger.path)
        request = dict(checksum=str(i) * 64, strategy_id=f"str-{i:04d}", signals=["sig-0001", "sig-0002"])
        request["prior_holdout_runs"] = writer.prior_holdout_runs(request)
        ready.wait(timeout=10)
        try:
            writer.record_holdout_release(request)
        except HoldoutCountChanged:
            return request

    with ThreadPoolExecutor(2) as pool:
        refused, = [r for r in pool.map(release, (1, 2)) if r]
    first, = ledger.holdout_releases()
    assert ledger.commit_count() == before + 1 and first["prior_holdout_runs"] == 0
    assert ledger.holdout_release(refused["checksum"]) is None
    other = dict(checksum="3" * 64, strategy_id="str-0003", signals=["sig-0003"], prior_holdout_runs=0)
    ledger.record_holdout_release(other)
    # One release counts once even when two signals overlap. An unrelated release adds nothing.
    refused["prior_holdout_runs"] = ledger.prior_holdout_runs(refused)
    assert ledger.record_holdout_release(refused)["prior_holdout_runs"] == 1


def test_families_follow_links_both_ways_and_count_each_release_once(ledger):
    def signal(**fields):
        return ledger.write_signal(fields, "# signal")["signal_id"]

    a = signal(duplicate_threshold=0.99)
    b = signal(duplicate_of=a)
    c = signal(most_similar={"signal_id": b, "rank_correlation": -0.81}, duplicate_threshold=0.8)
    d = signal(most_similar={"signal_id": a, "rank_correlation": 0.95}, duplicate_threshold=0.95)
    e = signal()

    def spec(number, *signals):
        return dict(checksum=str(number) * 64, signals=list(signals))

    ledger.record_holdout_release(spec(1, a, b))
    with pytest.raises(HoldoutCountChanged):
        ledger.record_holdout_release(spec(2, c))
    ledger.record_holdout_release(dict(spec(2, c), prior_holdout_runs=1))
    ledger.record_holdout_release(spec(3, d, e))
    assert ledger.prior_holdout_runs(spec(4, a)) == ledger.prior_holdout_runs(spec(4, c)) == 2
    assert ledger.prior_holdout_runs(spec(4, d)) == 1
    assert ledger.prior_holdout_runs(spec(4, b, d)) == 3
    assert ledger.prior_holdout_runs(spec(1, a, b)) == 1
    assert ledger.prior_holdout_runs(spec(4)) == 0


def test_missing_family_cards_cannot_hide_an_earlier_test(ledger):
    with pytest.raises(LedgerError, match="sig-0001"):
        ledger.prior_holdout_runs({"signals": ["sig-0001"], "checksum": "a"})
    ledger.write_signal({}, "# first")
    ledger.record_holdout_release({"signals": ["sig-0001"], "checksum": "a" * 64})
    ledger.write_signal({}, "# second")
    (ledger.path / "signals/sig-0001/card.json").unlink()
    with pytest.raises(LedgerError, match="sig-0001"):
        ledger.prior_holdout_runs({"signals": ["sig-0002"], "checksum": "b"})


def test_a_dangling_duplicate_link_names_the_missing_signal(ledger):
    ledger.write_signal({"duplicate_of": "sig-0042"}, "# signal")
    with pytest.raises(LedgerError, match="sig-0042"):
        ledger.prior_holdout_runs({"signals": ["sig-0001"], "checksum": "a"})


def test_latest_verdict_after_four_digit_evaluation_ids(ledger):
    spec, _ = ledger.write_strategy({"title": "Test"}, "# frozen")
    sid = spec["strategy_id"]
    folder = ledger.path / "evaluations"
    folder.mkdir()
    older = dict(evaluation_id="ev-9999", strategy_id=sid, verdict="holdout_not_released")
    (folder / "ev-9999.json").write_text(json.dumps(older))
    latest = ledger.write_evaluation(dict(strategy_id=sid, verdict="passed"))
    assert latest["evaluation_id"] == "ev-10000"
    assert ledger.evaluations() == ledger.evaluations(sid) == [older, latest]
    assert ledger.index()[0]["latest_verdict"] == "passed"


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
    assert ledger.trials("run-a") == [] and ledger.commit_count() == 0
    assert not (ledger.path / "trials").exists() and not (ledger.path / "code").exists()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_a_trial_that_is_not_strict_json_is_refused_and_leaves_nothing_behind(ledger, value):
    """NaN and infinity are not JSON. Such an entry is refused before anything is written: no
    line in the log, no stored code (although code came with it), no commit."""
    code = "def signal(data):\n    return data.series('AAA')\n"
    with pytest.raises(ValueError, match="Out of range float values are not JSON compliant"):
        ledger.append_trial("run-a", trial(measurements={"rank_correlation": value}), code=code)
    assert ledger.trials("run-a") == [] and ledger.commit_count() == 0
    assert not (ledger.path / "trials").exists() and not (ledger.path / "code").exists()
    assert git(ledger, "status", "--porcelain") == ""
    # the same on a ledger that has history: the log keeps its one line, and the code is not stored
    kept = ledger.append_trial("run-a", trial(measurements={"rank_correlation": 0.1}), code="x = 1\n")
    with pytest.raises(ValueError, match="Out of range float values are not JSON compliant"):
        ledger.append_trial("run-a", trial(measurements={"nested": [1.0, {"deep": value}]}), code=code)
    assert ledger.trials("run-a") == [kept] and ledger.commit_count() == 1
    assert [f.name for f in (ledger.path / "code").iterdir()] == [hashlib.sha256(b"x = 1\n").hexdigest() + ".py"]
    assert git(ledger, "status", "--porcelain") == ""
    for writer in (lambda: ledger.write_run({"id": "run-a", "score": value}),
                   lambda: ledger.write_signal({"title": "T", "measurements": {"x": value}}, code),
                   lambda: ledger.write_nothing_found({"run": "run-a", "numbers": [value]})):
        with pytest.raises(ValueError, match="Out of range float values are not JSON compliant"):
            writer()
        assert git(ledger, "status", "--porcelain") == "" and ledger.commit_count() == 1
    assert ledger.signals() == [] and ledger.nothing_found() == [] and ledger.runs() == []


def test_a_trial_is_registered_once_and_the_ledger_decides_it_under_its_lock(ledger, monkeypatch):
    first = ledger.append_trial("run-a", trial(), code="x = 1\n")
    other = ledger.append_trial("run-a", trial(), code="x = 2\n")
    card = ledger.write_signal({"title": "T", "status": "registered", "trial_id": first["id"]}, "x = 1\n")
    commits, before = ledger.commit_count(), files(ledger)
    with pytest.raises(AlreadyRegistered, match=f"trial {first['id']} is already registered as sig-0001") as e:
        ledger.write_signal({"title": "The same trial again", "status": "registered", "trial_id": first["id"]}, "x = 1\n")
    assert (e.value.signal_id, e.value.trial_id) == ("sig-0001", first["id"]) and isinstance(e.value, LedgerError)
    assert ledger.commit_count() == commits and files(ledger) == before and git(ledger, "status", "--porcelain") == ""
    assert [c["signal_id"] for c in ledger.signals()] == [card["signal_id"]]
    # another trial, and a card that names no trial, are written as before
    assert ledger.write_signal({"title": "U", "status": "registered", "trial_id": other["id"]}, "x = 2\n")["signal_id"] == "sig-0002"
    assert ledger.write_signal({"title": "V", "status": "registered"}, "x = 3\n")["signal_id"] == "sig-0003"
    assert ledger.write_signal({"title": "W", "status": "registered"}, "x = 3\n")["signal_id"] == "sig-0004"

    # the check reads the cards while the lock is held: whoever holds the lock sees every card written so far
    held = []
    real_signals, real_writing = ledger.signals, ledger._writing

    @contextlib.contextmanager
    def watched(message):
        with real_writing(message):
            held.append("locked")
            try:
                yield
            finally:
                held.append("unlocked")

    def signals_under_lock():
        assert held and held[-1] == "locked", "the cards were read for the check outside the lock"
        return real_signals()

    monkeypatch.setattr(ledger, "_writing", watched)
    monkeypatch.setattr(ledger, "signals", signals_under_lock)
    with pytest.raises(AlreadyRegistered):
        ledger.write_signal({"title": "X", "status": "registered", "trial_id": other["id"]}, "x = 2\n")
    assert held == ["locked", "unlocked"]


# ---------- a failed write leaves nothing behind ----------

def files(ledger) -> list[str]:
    return sorted(str(f.relative_to(ledger.path)) for f in ledger.path.rglob("*")
                  if f.is_file() and ".git" not in f.relative_to(ledger.path).parts)


def last_commit_files(ledger) -> list[str]:
    return sorted(git(ledger, "show", "--name-only", "--format=", "HEAD").split())


def test_a_write_that_fails_part_way_is_undone_before_the_lock_is_let_go(ledger, monkeypatch):
    """write_signal makes a folder, a card, a code file and the index. If it fails after some of
    that, none of it stays: the next write's commit holds the next write only."""
    first = ledger.append_trial("run-a", trial(), code="x = 1\n")
    before, commits = files(ledger), ledger.commit_count()
    log_text = (ledger.path / "trials" / "run-a.jsonl").read_text()

    def broken_index():
        (ledger.path / "index.jsonl").write_text("half written")
        raise OSError("disk full")

    monkeypatch.setattr(ledger, "_write_index", broken_index)
    with pytest.raises(OSError, match="disk full"):
        ledger.write_signal({"title": "T", "status": "registered", "ancestry": [first["id"]]}, "y = 2\n")
    assert files(ledger) == before and ledger.commit_count() == commits
    assert not (ledger.path / "signals").exists() and git(ledger, "status", "--porcelain") == ""
    monkeypatch.undo()

    # the same when the body changed a file that is already in the ledger
    def then_fail(code):
        with open(ledger.path / "trials" / "run-a.jsonl", "a") as fh:
            fh.write("a line that must not stay\n")
        raise RuntimeError("stopped")

    monkeypatch.setattr(ledger, "store_code", then_fail)
    with pytest.raises(RuntimeError, match="stopped"):
        ledger.append_trial("run-a", trial(), code="z = 3\n")
    monkeypatch.undo()
    assert (ledger.path / "trials" / "run-a.jsonl").read_text() == log_text
    assert files(ledger) == before and git(ledger, "status", "--porcelain") == ""

    second = ledger.append_trial("run-a", trial("explore"), code="w = 4\n")
    assert second["id"] == "run-a-t0002" and ledger.commit_count() == commits + 1
    assert last_commit_files(ledger) == sorted([f"code/{second['code_sha256']}.py", "trials/run-a.jsonl"])
    card = ledger.write_signal({"title": "T", "status": "registered", "ancestry": [first["id"]]}, "y = 2\n")
    assert card["signal_id"] == "sig-0001"                       # the failed attempt used up no number
    assert last_commit_files(ledger) == sorted([f"code/{card['code_sha256']}.py", "index.jsonl",
                                                "signals/sig-0001/card.json", "signals/sig-0001/code.py"])


def test_a_commit_that_fails_is_undone_too(ledger, monkeypatch):
    kept = ledger.append_trial("run-a", trial(), code="x = 1\n")
    before, commits = files(ledger), ledger.commit_count()
    real_git = ledger._git

    def failing_commit(*args):
        if args[0] == "commit":
            raise LedgerError("git commit failed in the ledger: no space left")
        return real_git(*args)

    monkeypatch.setattr(ledger, "_git", failing_commit)
    with pytest.raises(LedgerError, match="no space left"):
        ledger.append_trial("run-a", trial(), code="lost = 1\n")
    with pytest.raises(LedgerError, match="no space left"):
        ledger.write_run({"id": "run-a", "status": "open"})
    monkeypatch.undo()
    assert files(ledger) == before and ledger.commit_count() == commits and ledger.trials("run-a") == [kept]
    assert git(ledger, "status", "--porcelain") == "" and git(ledger, "diff", "--cached", "--name-only") == ""
    nxt = ledger.write_nothing_found({"run": "run-a", "summary": "nothing"})
    assert last_commit_files(ledger) == [f"nothing_found/{nxt['report_id']}.json"]
    assert ledger.commit_messages()[0] == "nothing found in run-a"


def test_a_failed_first_write_leaves_an_empty_ledger(ledger, monkeypatch):
    real_git = ledger._git

    def failing_commit(*args):
        if args[0] == "commit":
            raise LedgerError("git commit failed in the ledger")
        return real_git(*args)

    monkeypatch.setattr(ledger, "_git", failing_commit)
    with pytest.raises(LedgerError):
        ledger.append_trial("run-a", trial(), code="x = 1\n")
    monkeypatch.undo()
    assert files(ledger) == [] and ledger.commit_count() == 0
    assert git(ledger, "status", "--porcelain") == ""
    ledger.write_run({"id": "run-a", "status": "open"})
    assert last_commit_files(ledger) == ["runs/run-a.json"] and ledger.commit_count() == 1


def test_trials_behind_a_signal_reads_each_runs_log_once(ledger, monkeypatch):
    a = [ledger.append_trial("run-a", trial(trials=n))["id"] for n in (1, 2, 3, 0, 4)]
    b = [ledger.append_trial("run-b", trial(trials=n))["id"] for n in (5, 6)]
    ancestry = [a[0], b[1], a[2], "run-zzz-t0001", a[4], b[0], "not a trial id", "run-a-t0099", a[1], None]
    card = ledger.write_signal({"title": "T", "status": "registered", "ancestry": ancestry}, "x = 1\n")
    read, real = [], ledger.trials

    def counting(run_id):
        read.append(run_id)
        return real(run_id)

    monkeypatch.setattr(ledger, "trials", counting)
    behind = ledger.trials_behind_signal(card["signal_id"])
    assert behind == {"signal_id": "sig-0001", "trial_ids": ancestry, "trials": 1 + 6 + 3 + 4 + 5 + 2,
                      "missing": ["run-zzz-t0001", "not a trial id", "run-a-t0099", None]}
    assert sorted(read) == ["run-a", "run-b", "run-zzz"]              # once each, for ten ids


def test_ledger_reads_wait_for_an_in_progress_write(ledger, monkeypatch):
    import fcntl

    card = ledger.write_signal({"title": "T", "status": "registered"}, "x = 1\n")
    card_file = ledger.path / "signals" / card["signal_id"] / "card.json"
    saved = card_file.read_text()
    waiting, real_flock = Event(), fcntl.flock

    def observe(fd, mode):
        if mode == fcntl.LOCK_SH:
            waiting.set()
        return real_flock(fd, mode)

    monkeypatch.setattr(fcntl, "flock", observe)
    with ThreadPoolExecutor(1) as pool:
        with ledger._writing("rewrite card"):
            card_file.write_text("")                       # half-written file while lock is held
            pending = pool.submit(lambda: Ledger(ledger.path).signals())
            assert waiting.wait(timeout=5)
            assert not pending.done()
            card_file.write_text(saved)
        got = pending.result(timeout=5)
    assert [c["signal_id"] for c in got] == [card["signal_id"]]
