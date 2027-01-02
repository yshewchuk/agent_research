"""The research ledger: an instance's private record of runs, trials, signals and reports.

It lives in <instance>/ledger, which is its own git repository (created by `research init`).
Every write is committed, with a fixed engine identity given on the command line, so the
record of what was tried has a history that cannot be quietly rewritten.

    runs/<run id>.json             one record per run
    trials/<run id>.jsonl          the trial log: one line per tool call, append-only
    outputs/<run id>/<trial id>.json  what an `explore` call returned, beside its trial line
    code/<sha256>.py               submitted code, stored once by content hash
    signals/<signal id>/card.json  one folder per signal card, with code.py beside it, and
                                   rechecks.jsonl once the owner has re-checked it: one line per
                                   re-check, added beside the card, which is never rewritten;
                                   corrections.jsonl the same way, once its finder has corrected it
    stock_signals/<signal id>/     the same for signals that rank single stocks (engine/stock_ranking.py): apart, so
                                   that nothing that goes through all signals meets one
    nothing_found/<id>.json        reports that an assignment produced no signal
    strategies/<id>/spec.json      one folder per submitted strategy spec, with code.py beside it
    declines/<id>.json             signals a developer closed with no strategy, and why
    ideas/<run id>.jsonl           ideas a developer run handed back to the finders, one per line,
                                   for the owner only: no agent tool returns them
    tool_requests/<id>.json        one per thing an agent asked for to work better, never rewritten;
                                   for the owner only: no agent tool returns them or their number
    tool_requests/marks.jsonl      the owner's answers, one line per request marked, append-only
    holdouts/<checksum>.json       one per holdout release, keyed by the strategy's checksum,
                                   committed before any holdout bar is loaded
    evaluations/<id>.json          one per evaluation of a strategy (engine/evaluation.py)
    paper/<strategy id>/           what a passed strategy did on paper, day by day, for the owner only:
                                   no agent tool reads it (engine/paper.py)
    new_days/<number>.jsonl        registered signals measured on days after them, one line per signal,
                                   for the owner only: no agent tool reads it (engine/ranking/new_days.py)
    strengths/log.jsonl            what each signal and strategy was expected to be worth when it was new, one
                                   line each, append-only; for the owner only: no agent tool returns the lines or
                                   says that there are any (engine/registered.py)
    time_shifts/<strategy id>.jsonl  a strategy run again with its signals late, together and one by one, a line each time,
                                   for the owner only: no agent tool reads it (engine/ranking/strategy_shift.py)
    index.jsonl                    generated: one line per signal, then one per strategy

Counting trials: a successful `test_signal` call counts 1 plus one per free-form value, and
`explore` and `chart` count 1 each; other tools count 0 when they succeed. A rejected or
failed call counts 1 if the code submitted in it ran on the data (an exception, refused
output, a limit, a look-ahead or free-form rejection) and 0 if it did not (bad input, the
static check, a closed assignment, a sandbox that did not start). The tools decide the number
(`engine/tools/common.py`, `trials_counted`); the ledger stores it in each line of the trial
log and adds the lines up. Every call is logged, whatever it counts, but one: a `request_tool`
call is kept in tool_requests/ alone, because a run's number of calls shows in what later agents
read (a strategy's card gives it), and no agent may learn that another asked for something.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import subprocess
import threading
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

GIT_IDENTITY = ["-c", "user.name=research-engine", "-c", "user.email=research-engine@localhost",
                "-c", "commit.gpgsign=false"]
# Git still packs objects at its usual thresholds, but finishes before the writer
# releases the ledger lock. Older Git versions use gc.autoDetach for this.
GIT_FOREGROUND = ["-c", "maintenance.autoDetach=false", "-c", "gc.autoDetach=false"]
STATUSES = ("ok", "rejected", "error")
OPEN_REQUEST = "open"
REQUEST_MARKS = ("planned", "built", "declined", OPEN_REQUEST)     # open again: takes back a mistaken mark
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,80}")


SIGNAL_FOLDERS = {"sig-": "signals", "stk-": "stock_signals"}     # by how an id begins


class LedgerError(Exception):
    pass


class AssignmentClosed(LedgerError):
    """A write that needs the run's assignment open found it closed."""

    def __init__(self, by: str):
        super().__init__(f"this run's assignment was closed by {by}")
        self.by = by


class HoldoutUsed(LedgerError):
    """A holdout release is already recorded for this checksum."""

    def __init__(self, checksum: str, release: dict):
        super().__init__(f"the holdout of the strategy with checksum {checksum[:12]}... was released already, "
                         f"for {release.get('strategy_id')} at {release.get('time')}")
        self.checksum, self.release = checksum, release


class HoldoutCountChanged(LedgerError):
    """The family's count changed while the gates were running."""


class TooManyRequests(LedgerError):
    """A run has recorded as many tool requests as one run may."""


class AlreadyRegistered(LedgerError):
    """The trial a card was to be registered from already has a signal card."""

    def __init__(self, trial_id: str, signal_id: str):
        super().__init__(f"trial {trial_id} is already registered as {signal_id}")
        self.trial_id, self.signal_id = trial_id, signal_id


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _check_id(value: str) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise LedgerError(f"not a valid identifier: {value!r}")
    return value


def _run_of_trial(trial_id) -> str | None:
    """The run a trial id belongs to (`<run id>-t0001`), or None when it is not a trial id."""
    m = re.fullmatch(r"(.+)-t(\d{4,})", trial_id if isinstance(trial_id, str) else "")
    return m.group(1) if m and _ID.fullmatch(m.group(1)) else None


def _dump(obj) -> str:
    return json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _evaluation_number(path: Path) -> int:
    return int(path.stem.removeprefix("ev-"))


def _request_number(path: Path) -> int:
    return int(path.stem.removeprefix("req-"))


_HELD = threading.local()


def _held() -> dict[str, int]:
    held = getattr(_HELD, "locks", None)
    if held is None:
        held = _HELD.locks = {}
    return held


@contextlib.contextmanager
def _shared_lock(path: Path) -> Iterator[None]:
    """Hold the ledger's shared lock unless this thread already holds a lock on it."""
    key = os.path.realpath(path / ".git" / "research-engine.lock")
    held = _held()
    if held.get(key):
        yield
        return
    lock = os.open(path / ".git" / "research-engine.lock", os.O_CREAT | os.O_RDONLY, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_SH)
        held[key] = 1
        try:
            yield
        finally:
            held.pop(key, None)
    finally:
        os.close(lock)


@contextlib.contextmanager
def read_ledger(path: Path) -> Iterator[Ledger]:
    """Read records and their Git history together, between committed writes."""
    # Ledger would initialise a new repository if the history were missing.
    if not (path / ".git").is_dir():
        raise LedgerError("the instance has no ledger history")
    with _shared_lock(path):
        yield Ledger(path)


class Ledger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.is_dir():
            raise LedgerError(f"{self.path} is not a directory; create the instance with `research init`")
        if not (self.path / ".git").exists():
            self._git("init", "-q")

    # ----- git -----

    def _git(self, *args: str) -> str:
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        r = subprocess.run(["git", "-C", str(self.path), *GIT_FOREGROUND, *GIT_IDENTITY, *args],
                           capture_output=True, text=True, env=env)
        if r.returncode != 0:
            raise LedgerError(f"git {args[0]} failed in the ledger: {r.stderr.strip()[:300]}")
        return r.stdout

    @contextlib.contextmanager
    def _reading(self) -> Iterator[None]:
        """Hold the ledger's shared lock so reads never see half-written or uncommitted files."""
        with _shared_lock(self.path):
            yield

    @contextlib.contextmanager
    def _writing(self, message: str) -> Iterator[None]:
        """Hold the ledger's lock for a write, then commit it.

        All or nothing: if the write or the commit fails, the folder is put back to the last
        commit before the lock is let go, so a half-made write is never swept into the next
        commit under another write's message."""
        key = os.path.realpath(self.path / ".git" / "research-engine.lock")
        held = _held()
        lock = os.open(self.path / ".git" / "research-engine.lock", os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            held[key] = held.get(key, 0) + 1
            try:
                yield
                self._git("add", "-A")
                if self._git("status", "--porcelain").strip():
                    self._git("commit", "-q", "-m", message)
            except BaseException:
                self._discard_uncommitted()
                raise
            finally:
                held[key] -= 1
                if not held[key]:
                    del held[key]
        finally:
            os.close(lock)

    def _discard_uncommitted(self) -> None:
        """Put the folder back to the last commit (to empty, before the first). Called with the
        lock held, after a failed write. A failure here must not hide the error that led to it."""
        try:
            if self._has_commits():
                self._git("reset", "-q", "--hard", "HEAD")
            else:
                self._git("rm", "-r", "-q", "--cached", "--ignore-unmatch", ".")
            self._git("clean", "-q", "-fd")
        except LedgerError:
            pass

    def _has_commits(self) -> bool:
        try:
            self._git("rev-parse", "-q", "--verify", "HEAD")
            return True
        except LedgerError:
            return False

    def commit_messages(self) -> list[str]:
        """Subjects of the ledger's commits, newest first (empty before the first write)."""
        try:
            return self._git("log", "--format=%s").splitlines()
        except LedgerError:
            return []

    def first_commit_id(self, relative: str) -> str | None:
        """The id of the commit that first added a ledger file."""
        try:
            added = self._git("log", "--diff-filter=A", "--format=%H", "--", relative).split()
        except LedgerError:
            return None
        return added[-1] if added else None

    def first_committed(self, relative: str) -> str | None:
        """The text of a ledger file as the commit that added it holds it, or None when no
        commit added it."""
        commit = self.first_commit_id(relative)
        return self._git("show", f"{commit}:{relative}") if commit else None

    def precedes(self, earlier: str, later: str) -> bool:
        """Did one commit come strictly before another in the ledger history?"""
        return earlier != later and self._git("merge-base", earlier, later).strip() == earlier

    def commit_count(self) -> int:
        return len(self.commit_messages())

    # ----- runs -----

    def write_run(self, record: dict, message: str | None = None) -> None:
        run_id = _check_id(record["id"])
        with self._writing(message or f"run {run_id}: record"):
            (self.path / "runs").mkdir(exist_ok=True)
            (self.path / "runs" / f"{run_id}.json").write_text(_dump(record))

    def update_run(self, run_id: str, message: str, **changes) -> dict:
        """Change only the named fields, keeping anything written while a tool was running."""
        with self._writing(message):
            record = self.read_run(run_id)
            record.update(changes)
            (self.path / "runs" / f"{run_id}.json").write_text(_dump(record))
        return record

    def read_run(self, run_id: str) -> dict:
        with self._reading():
            f = self.path / "runs" / f"{_check_id(run_id)}.json"
            if not f.is_file():
                raise LedgerError(f"no such run: {run_id}")
            return json.loads(f.read_text())

    def runs(self) -> list[dict]:
        with self._reading():
            d = self.path / "runs"
            return [json.loads(f.read_text()) for f in sorted(d.glob("*.json"))] if d.is_dir() else []

    # ----- submitted code -----

    def store_code(self, code: str) -> str:
        """Keep submitted code once, under its content hash. Call it inside a write (the lock
        held): the file is committed with that write, and removed again if the write fails."""
        sha = hashlib.sha256(code.encode("utf-8")).hexdigest()
        f = self.path / "code" / f"{sha}.py"
        if not f.exists():
            f.parent.mkdir(exist_ok=True)
            f.write_text(code)
        return sha

    def read_code(self, sha: str) -> str:
        if not re.fullmatch(r"[0-9a-f]{64}", sha or ""):
            raise LedgerError("not a code hash")
        with self._reading():
            return (self.path / "code" / f"{sha}.py").read_text()

    # ----- the trial log -----

    def append_trial(self, run_id: str, entry: dict, code: str | None = None, output: dict | None = None) -> dict:
        """Append one line to the run's trial log and commit. Fills in id, time and code hash.
        `output`, what the call returned (kept for `explore`), is written in the same commit to
        outputs/<run id>/<trial id>.json, and the line names that file under `output`."""
        _check_id(run_id)
        if entry.get("status") not in STATUSES:
            raise LedgerError("a trial needs a status: ok, rejected or error")
        with self._writing(f"trial: {entry.get('tool')} ({entry.get('status')}) in {run_id}"):
            log = self.path / "trials" / f"{run_id}.jsonl"
            log.parent.mkdir(exist_ok=True)
            number = (len(log.read_text().splitlines()) if log.exists() else 0) + 1
            trial_id = f"{run_id}-t{number:04d}"
            entry = dict(entry, id=trial_id, time=now_utc(), run=run_id,
                         code_sha256=hashlib.sha256(code.encode("utf-8")).hexdigest() if code is not None else None)
            kept = None
            if output is not None:
                entry["output"] = f"outputs/{run_id}/{trial_id}.json"
                kept = _dump(output)                                        # fails here too, before any write
            line = json.dumps(entry, sort_keys=True, allow_nan=False) + "\n"     # fails here, before anything is written
            if code is not None:
                self.store_code(code)
            if kept is not None:
                folder = self.path / "outputs" / run_id
                folder.mkdir(parents=True, exist_ok=True)
                (folder / f"{trial_id}.json").write_text(kept)
            with open(log, "a") as fh:
                fh.write(line)
        return entry

    def read_output(self, trial: dict) -> dict | None:
        """What a logged call returned, if the ledger keeps it (an `explore` call's table)."""
        relative = trial.get("output")
        if not isinstance(relative, str) or not re.fullmatch(r"outputs/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\.json", relative):
            return None
        with self._reading():
            f = self.path / relative
            return json.loads(f.read_text()) if f.is_file() else None

    def trials(self, run_id: str) -> list[dict]:
        with self._reading():
            log = self.path / "trials" / f"{_check_id(run_id)}.jsonl"
            if not log.is_file():
                return []
            return [json.loads(line) for line in log.read_text().splitlines() if line.strip()]

    def find_trial(self, trial_id: str) -> dict | None:
        run_id = _run_of_trial(trial_id)
        if run_id is None:
            return None
        for t in self.trials(run_id):
            if t["id"] == trial_id:
                return t
        return None

    def backtests(self, signal_id: str | None = None) -> list[dict]:
        """The logged run_research_backtest calls of every run that gave a result; with `signal_id`, only
        those whose line names that signal. A log line can be long, so the others are not parsed."""
        named = '"tool": "run_research_backtest"', f'"{signal_id}' if signal_id else ""
        with self._reading():
            found = [json.loads(line) for log in sorted((self.path / "trials").glob("*.jsonl"))
                     for line in log.read_text().splitlines() if all(text in line for text in named)]
        return [t for t in found if t["tool"] == "run_research_backtest" and t["status"] == "ok"]

    # ----- signal cards -----

    def signals(self) -> list[dict]:
        return self._cards("signals")

    def stock_signals(self) -> list[dict]:
        """Signals that rank single stocks (engine/stock_ranking.py). They lie apart, under ids of their own, so that
        whatever goes through all signals, or reads one by its id for a strategy, does not meet them."""
        return self._cards("stock_signals")

    def _cards(self, kind: str) -> list[dict]:
        with self._reading():
            d = self.path / kind
            if not d.is_dir():
                return []
            return [self._card(p) for p in sorted(d.iterdir()) if (p / "card.json").is_file()]

    @staticmethod
    def _card(folder: Path) -> dict:
        """The card and, under `rechecks` and `corrections`, what was added beside it since (oldest first)."""
        card = json.loads((folder / "card.json").read_text())
        for name in ("rechecks", "corrections"):
            added = folder / f"{name}.jsonl"
            if added.is_file():
                card[name] = [json.loads(line) for line in added.read_text().splitlines() if line.strip()]
        return card

    def read_signal(self, signal_id: str) -> dict:
        return self._read_card("signals", signal_id)

    def read_stock_signal(self, signal_id: str) -> dict:
        return self._read_card("stock_signals", signal_id)

    def _read_card(self, kind: str, signal_id: str) -> dict:
        with self._reading():
            folder = self.path / kind / _check_id(signal_id)
            if not (folder / "card.json").is_file():
                raise LedgerError(f"no such signal: {signal_id}")
            return self._card(folder)

    def add_recheck(self, signal_id: str, recheck: dict) -> bool:
        """Add the owner's re-check beside a signal card (engine/recheck.py). False, and nothing
        written, when the card has one by the same rule already."""
        with self._writing(f"re-check: {_check_id(signal_id)} by rule {recheck['rule']}"):
            if any(r.get("rule") == recheck["rule"] for r in self.read_signal(signal_id).get("rechecks", [])):
                return False
            line = json.dumps(dict(recheck, date=now_utc()), sort_keys=True, allow_nan=False) + "\n"
            with open(self.path / "signals" / signal_id / "rechecks.jsonl", "a") as fh:
                fh.write(line)
        return True

    def add_correction(self, signal_id: str, text: str, most: int) -> int | None:
        """Add its finder's correction beside a signal card, which stays as it was written. Returns how many
        the card has now, or None, and nothing written, when it has `most` already."""
        kind = SIGNAL_FOLDERS.get(signal_id[:4], "signals")
        with self._writing(f"correction: {_check_id(signal_id)}"):
            have = len(self._read_card(kind, signal_id).get("corrections", []))
            if have >= most:
                return None
            line = json.dumps({"text": text, "date": now_utc()}, sort_keys=True, allow_nan=False) + "\n"
            with open(self.path / kind / signal_id / "corrections.jsonl", "a") as fh:
                fh.write(line)
        return have + 1

    def write_signal(self, card: dict, code: str, check: Callable[[], object] | None = None) -> dict:
        """Record a new signal card in its own folder, give it the next id, and rebuild the index.

        A trial is registered once: if a card already names the card's `trial_id`, nothing is
        written and AlreadyRegistered is raised. The check is made here, with the lock held, so
        that two callers registering the same trial at the same moment cannot both pass it.
        `check` is called there too, before anything is written: what it raises stops the write."""
        return self._write_card("sig-", card, code, check, lambda existing: True)

    def write_stock_signal(self, card: dict, code: str, check: Callable[[], object] | None = None) -> dict:
        """The same for a signal that ranks single stocks. One trial may hold several outcomes, each registered once."""
        return self._write_card("stk-", card, code, check, lambda existing: existing.get("outcome_key") == card["outcome_key"])

    def _write_card(self, prefix: str, card: dict, code: str, check, same: Callable[[dict], bool]) -> dict:
        with self._writing(f"signal: {card.get('title', '')[:60]}"):
            trial_id, kind = card.get("trial_id"), SIGNAL_FOLDERS[prefix]
            if trial_id is not None:
                for existing in self._cards(kind):
                    if existing.get("trial_id") == trial_id and same(existing):
                        raise AlreadyRegistered(trial_id, existing["signal_id"])
            if check is not None:
                check()
            base = self.path / kind
            base.mkdir(exist_ok=True)
            number = 1 + max([int(p.name.split("-")[1]) for p in base.iterdir()
                              if re.fullmatch(prefix + r"\d{4,}", p.name)] or [0])
            card = dict(card, signal_id=f"{prefix}{number:04d}", registered=now_utc(), code_sha256=self.store_code(code))
            folder = base / card["signal_id"]
            folder.mkdir()
            (folder / "card.json").write_text(_dump(card))
            (folder / "code.py").write_text(code)
            self._write_index()
        return card

    def _write_index(self) -> None:
        from .gates.tested import read_verdict       # here, since the gates load the whole simulator

        lines = [json.dumps({
            "signal_id": c["signal_id"], "status": c.get("status"), "title": c.get("title"), "store": c.get("store"),
            "outcome": c.get("outcome"), "seen_through": c.get("seen_through"), "run": c.get("run"),
            "duplicate_of": c.get("duplicate_of"),
        }, sort_keys=True) for c in self.signals()]
        latest = {e.get("strategy_id"): read_verdict(e)[0] for e in self.evaluations()}
        lines += [json.dumps({
            "strategy_id": s["strategy_id"], "status": s.get("status"), "title": s.get("title"),
            "store": s.get("store"), "signals": s.get("signals"), "seen_through": s.get("seen_through"),
            "run": s.get("run"), "latest_verdict": latest.get(s["strategy_id"]),
        }, sort_keys=True) for s in self.strategies()]
        (self.path / "index.jsonl").write_text("".join(line + "\n" for line in lines))

    # ----- strategy specs -----

    def strategies(self) -> list[dict]:
        with self._reading():
            d = self.path / "strategies"
            if not d.is_dir():
                return []
            return [json.loads((p / "spec.json").read_text()) for p in sorted(d.iterdir()) if (p / "spec.json").is_file()]

    def read_strategy(self, strategy_id: str) -> dict:
        with self._reading():
            f = self.path / "strategies" / _check_id(strategy_id) / "spec.json"
            if not f.is_file():
                raise LedgerError(f"no such strategy: {strategy_id}")
            return json.loads(f.read_text())

    @staticmethod
    def same_strategy(spec: dict, existing: list[dict]) -> dict | None:
        """The one of the `existing` specs that is identical to `spec`, or None: the same checksum over code, parameters and
        signals, on the same store and seen-through day."""
        return next((s for s in existing if s.get("checksum") == spec.get("checksum")
                     and s.get("store") == spec.get("store") and s.get("seen_through") == spec.get("seen_through")), None)

    def write_strategy(self, spec: dict, code: str, check=None, ideas: list[str] | None = None) -> tuple[dict, bool]:
        """Freeze a strategy spec in its own folder under the next id, with its code, and rebuild
        the index. Returns (spec, True).

        A spec identical to one already frozen (`same_strategy`) is not written again: the existing
        spec is returned, with False. `check(existing specs, that spec or None)` runs with the
        lock held, before anything is written, and may raise to refuse the write (the limit on
        strategies per signal is applied there, so two submissions at the same moment cannot
        both slip under it). `ideas` handed back with the submission go to ideas/<run>.jsonl in
        the same commit."""
        with self._writing(f"strategy: {spec.get('title', '')[:60]}"):
            existing = self.strategies()
            same = self.same_strategy(spec, existing)
            if check is not None:
                check(existing, same)
            if same is not None:
                self._append_ideas(spec.get("run"), {"strategy_id": same["strategy_id"]}, ideas)
                return same, False
            base = self.path / "strategies"
            base.mkdir(exist_ok=True)
            number = 1 + max([int(p.name.split("-")[1]) for p in base.iterdir()
                              if re.fullmatch(r"str-\d{4,}", p.name)] or [0])
            spec = dict(spec, strategy_id=f"str-{number:04d}", submitted=now_utc(), code_sha256=self.store_code(code))
            folder = base / spec["strategy_id"]
            folder.mkdir()
            (folder / "spec.json").write_text(_dump(spec))
            (folder / "code.py").write_text(code)
            self._write_index()
            self._append_ideas(spec.get("run"), {"strategy_id": spec["strategy_id"]}, ideas)
        return spec, True

    def read_strategy_code(self, strategy_id: str) -> str:
        with self._reading():
            f = self.path / "strategies" / _check_id(strategy_id) / "code.py"
            if not f.is_file():
                raise LedgerError(f"no code for strategy {strategy_id}")
            return f.read_text()

    # ----- holdout releases -----

    def _holdout_file(self, checksum: str) -> Path:
        if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
            raise LedgerError("a holdout release is keyed by a strategy's SHA-256 checksum")
        return self.path / "holdouts" / f"{checksum}.json"

    def holdout_release(self, checksum: str) -> dict | None:
        """The recorded holdout release for this checksum, or None."""
        with self._reading():
            f = self._holdout_file(checksum)
            return json.loads(f.read_text()) if f.is_file() else None

    def holdout_releases(self) -> list[dict]:
        with self._reading():
            d = self.path / "holdouts"
            return [json.loads(f.read_text()) for f in sorted(d.glob("*.json"))] if d.is_dir() else []

    def prior_holdout_runs(self, spec: dict) -> int:
        """Count each other release in any of this strategy's signal families once."""
        with self._reading():
            return self._family_history(spec)[1]

    def _family_history(self, spec: dict) -> tuple[set[str], int]:
        """The signals linked to any of the strategy's signals, and tests already used.
        Links come from the cards, never from two signals being used together."""
        signals = set(spec.get("signals") or [])
        if not signals:
            return signals, 0
        links, releases = self._family_links(signals)
        family = self._connected(links, signals)
        used = sum(1 for r in releases if r["checksum"] != spec["checksum"]
                   and family.intersection(r.get("signals") or []))
        return family, used

    def signal_families(self, signals: set[str]) -> list[tuple[list[str], int]]:
        """Members and tests used for each distinct family, including every recorded release."""
        if not signals:
            return []
        with self._reading():
            links, releases = self._family_links(signals)
            seen, result = set(), []
            for sid in sorted(signals):
                if sid not in seen:
                    family = self._connected(links, {sid})
                    seen.update(family)
                    used = sum(1 for r in releases if family.intersection(r.get("signals") or []))
                    result.append((sorted(family), used))
            return result

    def _family_links(self, signals: set[str]) -> tuple[dict, list[dict]]:
        cards = self.signals()
        links = {card["signal_id"]: set() for card in cards}
        releases = self.holdout_releases()

        def require_card(sid):
            if sid not in links:
                raise LedgerError(f"cannot count family tests, missing signal card: {sid}")

        for sid in signals:
            require_card(sid)
        for release in releases:
            for sid in release.get("signals") or []:
                require_card(sid)
        for card in cards:
            sid = card["signal_id"]
            similar = card.get("most_similar")
            threshold = card.get("duplicate_threshold")
            related = [card.get("duplicate_of")]
            if similar:
                require_card(similar["signal_id"])
                correlation = similar.get("rank_correlation")
                if correlation is not None and threshold is not None and abs(correlation) > threshold:
                    related.append(similar["signal_id"])
            for other in related:
                if other is not None:
                    require_card(other)
                    links[sid].add(other)
                    links[other].add(sid)
        return links, releases

    @staticmethod
    def _connected(links: dict, signals: set[str]) -> set[str]:
        pending = list(signals)
        while pending:
            new = links[pending.pop()] - signals
            pending.extend(new)
            signals.update(new)
        return signals

    def record_holdout_release(self, release: dict) -> dict:
        """Record that the holdout of the strategy with `release["checksum"]` is being released,
        and commit, before any holdout bar is loaded. Once this returns, the holdout counts as
        used whatever happens next. Raises HoldoutUsed, writing nothing, if a release is
        already recorded for that checksum, under whatever strategy id. Refuse a stale
        family count before writing anything."""
        f = self._holdout_file(release.get("checksum"))
        with self._writing(f"holdout released: {release.get('strategy_id')} ({release['checksum'][:12]})"):
            if f.is_file():
                raise HoldoutUsed(release["checksum"], json.loads(f.read_text()))
            # The gates used this count to set the holdout bar. Recheck it under the
            # same lock as the write, so two releases cannot use the same stale count.
            family, used = self._family_history(release)
            if release.get("prior_holdout_runs", 0) != used:
                raise HoldoutCountChanged("the family's test count changed during evaluation. "
                                          "This holdout is unused. Run the evaluation again.")
            f.parent.mkdir(exist_ok=True)
            # A later card can connect families. Trace this decision with the links known now.
            release = dict(release, time=now_utc(), family_signals=sorted(family))
            f.write_text(_dump(release))
        return release

    # ----- evaluations -----

    def write_evaluation(self, record: dict) -> dict:
        with self._writing(f"evaluation of {record.get('strategy_id')}: {record.get('verdict')}"):
            base = self.path / "evaluations"
            base.mkdir(exist_ok=True)
            number = 1 + max(map(_evaluation_number, base.glob("ev-*.json")), default=0)
            record = dict(record, evaluation_id=f"ev-{number:04d}", recorded=now_utc())
            (base / f"{record['evaluation_id']}.json").write_text(_dump(record))
            self._write_index()
        return record

    def evaluations(self, strategy_id: str | None = None) -> list[dict]:
        with self._reading():
            d = self.path / "evaluations"
            files = sorted(d.glob("ev-*.json"), key=_evaluation_number)
            found = [json.loads(f.read_text()) for f in files]
            return found if strategy_id is None else [e for e in found if e.get("strategy_id") == strategy_id]

    def read_evaluation(self, evaluation_id: str) -> dict:
        with self._reading():
            f = self.path / "evaluations" / f"{_check_id(evaluation_id)}.json"
            if not f.is_file():
                raise LedgerError(f"no such evaluation: {evaluation_id}")
            return json.loads(f.read_text())

    # ----- declines -----

    def write_decline(self, decline: dict, ideas: list[str] | None = None) -> tuple[dict, dict]:
        """Record a decline and close its run's assignment, in one write. Refused with
        AssignmentClosed, and nothing written, when the run's assignment is closed already.
        `ideas` handed back with it go to ideas/<run>.jsonl in the same commit. Returns the
        decline and the run's new record."""
        run_id = _check_id(decline["run"])
        with self._writing(f"run {run_id}: assignment closed, declined"):
            record = self.read_run(run_id)
            if record.get("assignment_closed"):
                raise AssignmentClosed(record["assignment_closed"].get("by") or "an earlier call")
            base = self.path / "declines"
            base.mkdir(exist_ok=True)
            number = 1 + max([int(p.stem.split("-")[1]) for p in base.glob("dc-*.json")] or [0])
            decline = dict(decline, decline_id=f"dc-{number:04d}", time=now_utc())
            (base / f"{decline['decline_id']}.json").write_text(_dump(decline))
            record = dict(record, assignment_closed={"by": "decline", "decline_id": decline["decline_id"],
                                                     "time": decline["time"]})
            (self.path / "runs" / f"{run_id}.json").write_text(_dump(record))
            self._append_ideas(run_id, {"decline_id": decline["decline_id"]}, ideas)
        return decline, record

    # ----- ideas handed back to the finders -----

    def _append_ideas(self, run_id, source: dict, ideas: list[str] | None) -> None:
        """Within a write: one line per idea in ideas/<run id>.jsonl."""
        if not ideas:
            return
        _check_id(run_id)
        f = self.path / "ideas" / f"{run_id}.jsonl"
        f.parent.mkdir(exist_ok=True)
        time = now_utc()
        with open(f, "a") as fh:
            for text in ideas:
                fh.write(json.dumps({"run": run_id, **source, "idea": text, "time": time}, sort_keys=True) + "\n")

    def ideas(self, run_id: str | None = None) -> list[dict]:
        """Ideas handed back to the finders, of one run or of all, in the order written. For the
        owner's pages: no agent tool returns them."""
        with self._reading():
            d = self.path / "ideas"
            if not d.is_dir():
                return []
            files = [d / f"{_check_id(run_id)}.jsonl"] if run_id is not None else sorted(d.glob("*.jsonl"))
            return [json.loads(line) for f in files if f.is_file() for line in f.read_text().splitlines() if line.strip()]

    # ----- tool requests -----

    def write_tool_request(self, request: dict, limit: int) -> dict:
        """Record what an agent asked for, under the next id. The file is never rewritten. A run
        that has recorded `limit` of them already is refused with TooManyRequests; the count is
        made here, with the lock held, so that calls sent together cannot pass it."""
        run_id = _check_id(request["run"])
        with self._writing(f"tool request in {run_id}"):
            base = self.path / "tool_requests"
            base.mkdir(exist_ok=True)
            files = list(base.glob("req-*.json"))
            if sum(json.loads(f.read_text()).get("run") == run_id for f in files) >= limit:
                raise TooManyRequests(f"at most {limit} requests are recorded for one run")
            number = 1 + max(map(_request_number, files), default=0)
            request = dict(request, request_id=f"req-{number:04d}", time=now_utc())
            (base / f"{request['request_id']}.json").write_text(_dump(request))
        return request

    def mark_tool_requests(self, request_ids: list[str], status: str, note: str) -> None:
        """Add the owner's answer to one or several requests, beside them: all of them or, when
        one is unknown, none."""
        if status not in REQUEST_MARKS:
            raise LedgerError(f"a request is marked as one of: {', '.join(REQUEST_MARKS)}")
        base = self.path / "tool_requests"
        with self._writing(f"tool request {', '.join(map(_check_id, request_ids))}: {status}"):
            unknown = [r for r in request_ids if not (base / f"{r}.json").is_file()]
            if unknown:
                raise LedgerError(f"no such tool request: {', '.join(unknown)}")
            time = now_utc()
            with open(base / "marks.jsonl", "a") as fh:
                for request_id in request_ids:
                    fh.write(json.dumps({"request_id": request_id, "status": status, "note": note, "time": time},
                                        sort_keys=True) + "\n")

    def tool_requests(self) -> list[dict]:
        """Every request, oldest first, with the owner's `marks` on it (oldest first) and its
        `status`: the last mark's, or open. For the owner's command: no agent tool returns them."""
        with self._reading():
            base = self.path / "tool_requests"
            found = [json.loads(f.read_text()) for f in sorted(base.glob("req-*.json"), key=_request_number)]
            log = base / "marks.jsonl"
            marks = [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.is_file() else []
            for request in found:
                request["marks"] = [m for m in marks if m["request_id"] == request["request_id"]]
                request["status"] = request["marks"][-1]["status"] if request["marks"] else OPEN_REQUEST
            return found

    def declines(self) -> list[dict]:
        with self._reading():
            d = self.path / "declines"
            return [json.loads(f.read_text()) for f in sorted(d.glob("dc-*.json"))] if d.is_dir() else []

    def index(self) -> list[dict]:
        with self._reading():
            f = self.path / "index.jsonl"
            return [json.loads(line) for line in f.read_text().splitlines()] if f.is_file() else []

    # ----- nothing-found reports -----

    def write_nothing_found(self, report: dict) -> dict:
        with self._writing(f"nothing found in {report.get('run')}"):
            base = self.path / "nothing_found"
            base.mkdir(exist_ok=True)
            number = 1 + max([int(p.stem.split("-")[1]) for p in base.glob("nf-*.json")] or [0])
            report = dict(report, report_id=f"nf-{number:04d}", time=now_utc())
            (base / f"{report['report_id']}.json").write_text(_dump(report))
        return report

    def add_new_days(self, rows: list[dict]) -> str:
        """Keep one measurement of the registered signals on new days. Returns the file's name."""
        with self._writing(f"new days: {len(rows)} signals"):
            base = self.path / "new_days"
            base.mkdir(exist_ok=True)
            name, written = f"{1 + max([int(p.stem) for p in base.glob('*.jsonl')] or [0]):04d}.jsonl", now_utc()
            (base / name).write_text("".join(json.dumps(dict(row, written=written), sort_keys=True, allow_nan=False) + "\n"
                                             for row in rows))
        return f"new_days/{name}"

    def new_days(self) -> list[dict]:
        """Every row kept by `add_new_days`, the oldest first."""
        with self._reading():
            return [json.loads(line) for f in sorted((self.path / "new_days").glob("*.jsonl"), key=lambda f: int(f.stem))
                    for line in f.read_text().splitlines()]

    def add_strengths(self, rows: list[dict]) -> list[dict]:
        """Add what these signals and strategies are expected to be worth now. A line is never changed."""
        with self._writing(f"strength: {', '.join(row['id'] for row in rows)}"[:200]):
            rows = [dict(row, written=now_utc()) for row in rows]
            lines = "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows)      # fails here, before anything is written
            base = self.path / "strengths"
            base.mkdir(exist_ok=True)
            with open(base / "log.jsonl", "a") as fh:
                fh.write(lines)
        return rows

    def strengths(self) -> list[dict]:
        """Every line `add_strengths` kept, the oldest first."""
        with self._reading():
            log = self.path / "strengths" / "log.jsonl"
            return [json.loads(line) for line in log.read_text().splitlines()] if log.is_file() else []

    def add_time_shift(self, row: dict) -> None:
        """Keep one time shift of a strategy beside the earlier ones."""
        with self._writing(f"time shift: {row['strategy_id']}"):
            base = self.path / "time_shifts"
            base.mkdir(exist_ok=True)
            with (base / f"{_check_id(row['strategy_id'])}.jsonl").open("a") as file:
                file.write(json.dumps(dict(row, written=now_utc()), sort_keys=True, allow_nan=False) + "\n")

    def time_shifts(self, strategy_id: str) -> list[dict]:
        """Every row kept by `add_time_shift` for a strategy, the oldest first."""
        with self._reading():
            file = self.path / "time_shifts" / f"{_check_id(strategy_id)}.jsonl"
            return [json.loads(line) for line in file.read_text().splitlines()] if file.exists() else []

    def nothing_found(self) -> list[dict]:
        with self._reading():
            d = self.path / "nothing_found"
            return [json.loads(f.read_text()) for f in sorted(d.glob("nf-*.json"))] if d.is_dir() else []

    # ----- the two counts -----

    def run_totals(self, run_id: str) -> dict:
        """Totals for one run: calls and counted trials, by tool and by status. A call refused for
        its form (`uses_call` false, engine/tools/common.py) is in the log and in `by_status`, and
        is not one of the calls."""
        trials = self.trials(run_id)
        by_tool: dict[str, dict] = {}
        by_status = {s: 0 for s in STATUSES}
        for t in trials:
            tool = by_tool.setdefault(t["tool"], {"calls": 0, "trials": 0})
            tool["calls"] += t.get("uses_call", True)
            tool["trials"] += int(t.get("trials", 0))
            by_status[t["status"]] += 1
        return {"run": run_id, "calls": sum(t.get("uses_call", True) for t in trials), "trials": sum(int(t.get("trials", 0)) for t in trials),
                "by_tool": by_tool, "by_status": by_status}

    def trials_behind_signal(self, signal_id: str) -> dict:
        """Trials behind a signal, through its ancestry: every trial the card descends from."""
        with self._reading():
            card = self._read_card(SIGNAL_FOLDERS.get(signal_id[:4], "signals"), signal_id)
            ids, total, missing = list(card.get("ancestry") or []), 0, []
            logs: dict[str, dict[str, dict]] = {}              # each run's trial log is read once
            for trial_id in ids:
                run_id = _run_of_trial(trial_id)
                if run_id is not None and run_id not in logs:
                    logs[run_id] = {t["id"]: t for t in self.trials(run_id)}
                t = logs.get(run_id, {}).get(trial_id)
                if t is None:
                    missing.append(trial_id)
                else:
                    total += int(t.get("trials", 0))
            return {"signal_id": signal_id, "trial_ids": ids, "trials": total, "missing": missing}
