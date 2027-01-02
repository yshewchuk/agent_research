"""The runner: executes submitted Python in a separate, locked-down process.

The parent (this module, trusted) writes a job directory:

    <jobs dir>/job-.../input/   job.json, code.py, bars.npz, splits.npz, dividends.npz
                                (and series.npz, signals.npz, clock.npz where the job has them)
    <jobs dir>/job-.../output/  empty; the child's working directory

and starts the child (`engine/sandbox/child.py`), which loads everything, locks itself down
(resource limits, no_new_privs, no capabilities, Landlock, seccomp; optionally as an
unprivileged user) and only then executes the submitted code. The input tables are already
capped or truncated: the child never receives data it is not allowed to see. Once locked down
it cannot read the input directory again; the submitted code reaches the data only through
the `data` object.

What comes back is `result.json` and `.npy` arrays. Everything in the output directory is
treated as hostile: files are opened without following links, must be regular files within a
size limit, arrays are loaded with allow_pickle=False and must have the expected type and
shape, and the JSON is checked field by field. Nothing is ever unpickled. The job directory
is deleted afterwards, whatever happened.

The runner fails closed: where the lockdown cannot be applied (another architecture, no
Landlock, no seccomp) it raises RunnerError and no submitted code runs.
"""
from __future__ import annotations

import contextlib
import ctypes
import grp
import hashlib
import io
import json
import math
import os
import pwd
import re
import select
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .sandbox import lockdown, study
from .sandbox.child import MAX_RESULT_BYTES
from .sandbox.fills import DEFAULT_PLACEMENT_BARS
from .sandbox.market import CLOCK_FIELDS, FIELDS, MarketData, day_keys, market_from_columns
from .sandbox.stock_groups import SCORES
from .sandbox.strategy import HEADER, MAX_REPLY_BYTES, write_frame
from .sandbox.tables import MAX_NAME

REPO_ROOT = Path(__file__).resolve().parent.parent
ENGINE_MODULE = "engine.sandbox.child"
RUNTIME_MODULE = "research_sandbox.child"
RUNTIME_PACKAGE = "research_sandbox"
AUTOMATIC = "auto"         # `runtime_dir` in config/runner.yaml: the engine prepares the runtime (engine/runtimes.py)


def _contents(*files: Path) -> dict[str, str]:
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(files)}


# The code this process runs, by content: the sandbox's own files, and the engine's side of the
# isolation. Read once, as this module loads. A checkout that changes while a benchmark runs must
# not make the benchmark's process take another sandbox than the one its code belongs to.
SANDBOX_FILES = _contents(*(REPO_ROOT / "engine" / "sandbox").glob("*.py"))
ENGINE_SIDE = _contents(*(REPO_ROOT / "engine" / f for f in ("runner.py", "runnercheck.py", "runner_setup.py",
                                                             "sim/sandboxed.py")))

# pyarrow is blocked before anything is imported: it starts a thread on import, and the child
# must be single-threaded when it locks down.
BOOTSTRAP = (
    "import sys; sys.modules['pyarrow'] = None; "
    "sys.argv[1] and sys.path.insert(0, sys.argv[1]); "
    "import importlib; "
    "sys.exit(importlib.import_module(sys.argv[2]).main(sys.argv[3], int(sys.argv[4])))"
)

MAX_STATUS_BYTES = 16 * 1024
MAX_MESSAGE = 300
MAX_EXTRAS = 1000          # hard bound on what is parsed; tools apply their own, lower limit
MAX_CELLS = 400
MAX_TEXT = 40
MAX_SERIES = 6
MAX_OUTCOMES, MAX_OUTCOME = 500, 400     # outcomes a job's account names, and characters of one
MAX_ASKED = 10_000         # series a job may say it asked for, or read: a bound on what is parsed
MAX_LEFT_OUT = 10          # calls of `study` in one job of which a reply says what they left out
ENTRIES = ("signal", "explore", "chart", "probe")     # one job, one result (a strategy has its own way in)
MIN_OUTPUT_FILES = MAX_SERIES + 2    # what a chart job writes: result.json and one file per series, and one to spare
# The names of the errors by which the runner says that it stopped a job. Only it can, so `_check_error` takes none of them from a process
STOPS = ("TimeLimit", "CpuLimit", "Killed")      # a stop by the machine (engine/stops.py)
OUTPUT_LIMIT = "OutputLimit"         # the job wrote more than its folder or a file may hold
OUTPUT_POLL_SECONDS = 0.2            # how often the parent looks at a running job's output folder
# Jobs on five-minute bars that one process runs at a time, whatever number of calls asks for them: each
# holds a few hundred MB. One look-ahead test has all of its jobs at once (lookahead.py, MAX_PARALLEL).
FIVE_MINUTE_JOBS = threading.BoundedSemaphore(7)
STARTUP_SECONDS = 60.0               # for the child to start, load the data and lock down, before any code runs
# A strategy's two limits count the processor time of its process. Code that neither computes nor answers uses none, so the
# clock on the wall ends it, at this many times each limit: 120 seconds for a bar and an hour for a simulation at the defaults.
# That has to be longer than a busy machine holds up a process that is fine: a start took 69 seconds once (docs/evaluation.md).
CLOCK_TIMES = 12
FIRST_LOOK_SECONDS = 0.1             # a bar answered within this costs no reading of the processor time

BAR_COLUMNS = ("open", "high", "low", "close", "volume", "vwap")


class RunnerError(Exception):
    """The runner itself could not do its job (not an error in submitted code)."""


class NotReady(RunnerError):
    """There is no sandbox that fits the code in use, or it could not be prepared or proven.
    Nothing was started. The message says why, and what to do."""


class StrategyError(Exception):
    """A strategy's child failed: the code raised, was stopped by a limit, crashed, or sent
    something the parent refuses. `error` is {"type", "message", "line"}, safe to show."""

    def __init__(self, error: dict):
        self.error = error
        super().__init__(f"{error.get('type')}: {error.get('message')}")

    def __reduce__(self):                        # so that it can come from another process
        return type(self), (self.error,), self.__dict__


@dataclass(frozen=True)
class Limits:
    wall_seconds: float = 60.0
    cpu_seconds: int = 30
    memory_mb: int = 1024
    file_size_mb: int = 64               # largest single file (the kernel's limit, set in the child)
    open_files: int = 64
    output_total_mb: int = 256           # everything in the job's output folder together (checked by the parent)
    output_files: int = 64               # entries in the job's output folder (checked by the parent)
    decision_seconds: float = 10.0       # a strategy's answer for one bar (processor time, see CLOCK_TIMES)
    simulation_seconds: float = 300.0    # a strategy's answers for one whole simulation (the same)

    @classmethod
    def from_mapping(cls, m: dict | None) -> "Limits":
        m = m or {}
        d = cls()
        limits = cls(
            wall_seconds=float(m.get("wall_seconds", d.wall_seconds)),
            cpu_seconds=int(m.get("cpu_seconds", d.cpu_seconds)),
            memory_mb=int(m.get("memory_mb", d.memory_mb)),
            file_size_mb=int(m.get("file_size_mb", d.file_size_mb)),
            open_files=int(m.get("open_files", d.open_files)),
            output_total_mb=int(m.get("output_total_mb", d.output_total_mb)),
            output_files=int(m.get("output_files", d.output_files)),
            decision_seconds=float(m.get("decision_seconds", d.decision_seconds)),
            simulation_seconds=float(m.get("simulation_seconds", d.simulation_seconds)),
        )
        if not (0 < limits.decision_seconds <= limits.simulation_seconds) or not math.isfinite(limits.simulation_seconds):
            raise RunnerError("limits: decision_seconds must be above 0 and at most simulation_seconds")
        if limits.output_total_mb < 1 or limits.output_files < MIN_OUTPUT_FILES:
            raise RunnerError(f"limits: output_total_mb must be at least 1 and output_files at least "
                              f"{MIN_OUTPUT_FILES} (a chart job writes that many files)")
        return limits

    def as_dict(self) -> dict:
        return {"wall_seconds": self.wall_seconds, "cpu_seconds": self.cpu_seconds, "memory_mb": self.memory_mb,
                "file_size_mb": self.file_size_mb, "open_files": self.open_files,
                "output_total_mb": self.output_total_mb, "output_files": self.output_files,
                "decision_seconds": self.decision_seconds, "simulation_seconds": self.simulation_seconds}


@dataclass(frozen=True)
class Automatic:
    """`runtime_dir: auto`: where the engine keeps the runtimes it prepares, and how it builds them."""
    root: Path
    python: str = "/usr/bin/python3"
    copy_from_engine: bool = False
    remove_after_days: int = 14
    jobs_dir: Path | None = None         # `jobs_dir` where the settings name one; else each runtime has its own

    @classmethod
    def from_mapping(cls, m: dict | None, jobs_dir: Path | None) -> "Automatic":
        m = {} if m is None else m
        known = {"root", "python", "copy_from_engine", "remove_after_days"}
        if not isinstance(m, dict) or set(m) - known:
            raise RunnerError(f"automatic (config/runner.yaml) may hold: {', '.join(sorted(known))}")
        root = Path(str(m.get("root") or "/opt/research-runtimes")).expanduser()
        python, copy, days = str(m.get("python") or cls.python), m.get("copy_from_engine", False), m.get("remove_after_days", 14)
        if not root.is_absolute() or not Path(python).is_absolute():
            raise RunnerError("automatic.root and automatic.python (config/runner.yaml) must be absolute paths")
        if not isinstance(copy, bool):
            raise RunnerError("automatic.copy_from_engine (config/runner.yaml) must be true or false")
        if isinstance(days, bool) or not isinstance(days, int) or days < 1:
            raise RunnerError("automatic.remove_after_days (config/runner.yaml) must be a whole number of at least 1")
        return cls(root, python, copy, days, jobs_dir)


@dataclass(frozen=True)
class RunnerConfig:
    jobs_dir: Path
    runtime_dir: Path | None = None      # in automatic mode None, until `runner_for` has chosen a runtime
    user: str | None = None
    limits: Limits = field(default_factory=Limits)
    parallel: int = 4                    # strategy simulations run at once by one tool call
    automatic: Automatic | None = None

    @classmethod
    def from_mapping(cls, m: dict | None, default_jobs_dir: Path) -> "RunnerConfig":
        m = m or {}
        runtime = str(m.get("runtime_dir") or "").strip()
        user = str(m.get("user") or "").strip()
        jobs = str(m.get("jobs_dir") or "").strip()
        automatic = None
        if runtime == AUTOMATIC:
            if not user:
                raise RunnerError("runtime_dir: auto needs a user in config/runner.yaml (such as research-runner)")
            automatic = Automatic.from_mapping(m.get("automatic"), Path(jobs).expanduser() if jobs else None)
        runtime_dir = Path(runtime).expanduser() if runtime and automatic is None else None
        if jobs:
            jobs_dir = Path(jobs).expanduser()
        elif automatic is not None:
            jobs_dir = automatic.root / "jobs"         # there is none: each runtime has its own
        elif user and runtime_dir is not None:
            jobs_dir = runtime_dir / "jobs"
        else:
            jobs_dir = default_jobs_dir
        parallel = m.get("parallel_simulations", 4)
        if isinstance(parallel, bool) or not isinstance(parallel, int) or parallel < 1:
            raise RunnerError("parallel_simulations must be a whole number of at least 1")
        return cls(jobs_dir=jobs_dir, runtime_dir=runtime_dir, user=user or None,
                   limits=Limits.from_mapping(m.get("limits")), parallel=parallel, automatic=automatic)

    @classmethod
    def from_instance(cls, inst) -> "RunnerConfig":
        f = inst.config_dir / "runner.yaml"
        m = (yaml.safe_load(f.read_text()) or {}) if f.is_file() else {}
        if not isinstance(m, dict):
            raise RunnerError(f"{f} must hold a mapping")
        return cls.from_mapping(m, inst.cache_dir / "jobs")


# ---------- the tables a job is given ----------

class JobData:
    """Input tables as plain columns, ready to be written into a job directory.

    `ticker` columns hold positions in `symbols`; day columns hold int64 day keys. `truncated`
    gives a copy that ends at a given day, which is how the look-ahead test withholds the future.
    """

    def __init__(self, symbols: list[str], calendar: bool, store_kind: str, bars: dict, splits: dict,
                 dividends: dict, signals: dict | None = None, clock: dict | None = None,
                 series: dict | None = None, series_names: list[str] | None = None,
                 placement_bars: int = DEFAULT_PLACEMENT_BARS):
        self.symbols = list(symbols)
        self.calendar = bool(calendar)
        self.store_kind = store_kind
        self.bars, self.splits, self.dividends = bars, splits, dividends
        self.signals = dict(signals or {})       # registered signals' values, one per bar, by id
        # five-minute bars: the schedule, {"key": bar end in minutes, "session", "since_open",
        # "to_close"}, one entry per scheduled bar (engine/intraday.py); None on daily bars
        self.clock = clock
        self.placement_bars = placement_bars     # how long an order takes to place (engine/sandbox/fills.py)
        # series that are read and never held: their rows, {"name": positions in series_names,
        # "date", "known_date", "value"}. A job is given only those its code names (`naming`).
        self.series_names = list(series_names or [])
        self.series = series if series is not None else empty_series()
        if set(self.series_names) & set(self.symbols):
            raise RunnerError("a series may not have the name of a fund")
        self._market: MarketData | None = None

    @property
    def interval(self) -> str:
        return "1d" if self.clock is None else "5m"

    @classmethod
    def from_frames(cls, bars, splits, dividends, store_kind: str, series=None,
                    series_names: list[str] | None = None) -> "JobData":
        """series: the rows of `series_daily` (ticker, date, known_date, value), or None.
        series_names: the series the data is to have (by default those that have rows); one with
        no row yet is still there, as NaN on every bar."""
        if bars is None or len(bars) == 0:
            raise RunnerError("the working copy holds no bars")
        keys, calendar = day_keys(bars["date"])
        tickers = bars["ticker"].astype(object).to_numpy()
        symbols = sorted(set(tickers.tolist()))
        code = {s: i for i, s in enumerate(symbols)}

        def numbers(frame, name):
            return np.asarray(frame[name].astype("float64").to_numpy(), dtype=np.float64)

        b = {"ticker": np.array([code[t] for t in tickers], dtype=np.int32), "date": keys}
        b.update({c: numbers(bars, c) for c in BAR_COLUMNS})

        def events(frame, columns):
            if frame is None or len(frame) == 0:
                return {"ticker": np.empty(0, np.int32), "known_date": np.empty(0, np.int64),
                        **{c: np.empty(0, np.float64) for c in columns}}
            ek, is_calendar = day_keys(frame["known_date"])
            if is_calendar != calendar:
                raise RunnerError("bars and events disagree on whether days are dates or day numbers")
            et = frame["ticker"].astype(object).to_numpy()
            keep = np.array([t in code for t in et], dtype=bool)
            out = {"ticker": np.array([code[t] for t in et[keep]], dtype=np.int32), "known_date": ek[keep]}
            out.update({c: numbers(frame, c)[keep] for c in columns})
            return out

        names, table = series_columns(series, calendar, series_names)
        return cls(symbols, calendar, store_kind, b, events(splits, ("split_from", "split_to")),
                   events(dividends, ("cash_amount",)), series=table, series_names=names)

    def market(self) -> MarketData:
        """The adjusted market, built by the same code the child uses."""
        if self._market is None:
            self._market = market_from_columns(self.symbols, self.calendar, self.store_kind, self.bars,
                                               self.splits, self.dividends, self.signals, self.clock,
                                               self.series, self.series_names, self.placement_bars)
        return self._market

    def with_signals(self, signals: dict) -> "JobData":
        """The same tables, with these registered signals' values given to the code as well."""
        out = JobData(self.symbols, self.calendar, self.store_kind, self.bars, self.splits, self.dividends, signals,
                      self.clock, self.series, self.series_names, self.placement_bars)
        m = self.market()
        out._market = MarketData(m.keys, m.calendar, m.symbols, m.arrays, m.store_kind, check_signal_values(m, signals),
                                 m.clock, m.reference, m.placement_bars)
        return out

    def naming(self, code: str, also: list[str] | tuple = ()) -> "JobData":
        """The same tables, with only the series whose names the code writes out in full, and those in
        `also`. A job is given no other series, so which ones a piece of code read is known from its
        text, or, in explore and chart, from what it asked for (engine/tools/exploring.py)."""
        named = series_named(code, self.series_names)
        return self.reading([name for name in self.series_names if name in named or name in also])

    def reading(self, wanted: list[str]) -> "JobData":
        """The same tables, with only these of the series, in the order they have here."""
        wanted = [name for name in self.series_names if name in wanted]
        if wanted == self.series_names:
            return self
        keep_codes = [i for i, name in enumerate(self.series_names) if name in wanted]
        recode = np.full(len(self.series_names) + 1, -1, dtype=np.int64)
        recode[keep_codes] = np.arange(len(keep_codes))
        codes = recode[np.asarray(self.series["name"], dtype=np.int64)]
        keep = codes >= 0
        table = {k: (codes[keep].astype(np.int32) if k == "name" else v[keep]) for k, v in self.series.items()}
        out = JobData(self.symbols, self.calendar, self.store_kind, self.bars, self.splits, self.dividends,
                      self.signals, self.clock, table, wanted, self.placement_bars)
        if self._market is not None:
            m = self._market
            out._market = MarketData(m.keys, m.calendar, m.symbols, m.arrays, m.store_kind, m.signals, m.clock,
                                     {name: m.reference[name] for name in wanted}, m.placement_bars)
        return out

    def truncated(self, last_key: int) -> "JobData":
        def cut(table: Mapping, day_column: str) -> Mapping:
            return _Rows(table, table[day_column] <= last_key)

        kept = int(np.searchsorted(self.market().keys, last_key, side="right"))
        # on five-minute bars the schedule is cut too: the shortened market ends at the cut, inside
        # its session if that is where it falls, and holds no empty rows for the rest of the day
        clock = None if self.clock is None else {k: v[:kept] for k, v in self.clock.items()}
        # a series is cut on the day its values became known, like every other table: what was not
        # yet known at the cut is not in the job's files at all
        return JobData(self.symbols, self.calendar, self.store_kind, cut(self.bars, "date"),
                       cut(self.splits, "known_date"), cut(self.dividends, "known_date"),
                       {k: v[:kept] for k, v in self.signals.items()}, clock,
                       cut(self.series, "known_date"), self.series_names, self.placement_bars)

    def write(self, input_dir: Path) -> None:
        for name, table in (("bars", self.bars), ("splits", self.splits), ("dividends", self.dividends)):
            _write_table(input_dir / f"{name}.npz", table)
        if self.clock is not None:
            with open(input_dir / "clock.npz", "wb") as fh:
                np.savez(fh, allow_pickle=False, **{k: np.asarray(v, dtype=np.int64) for k, v in self.clock.items()})
        if self.series_names:
            _write_table(input_dir / "series.npz", self.series)
        if self.signals:
            with open(input_dir / "signals.npz", "wb") as fh:
                np.savez(fh, allow_pickle=False, **{f"signal_{i}": np.asarray(v, dtype=np.float64)
                                                    for i, v in enumerate(self.signals.values())})


class _Rows(Mapping):
    """Some rows of a table of columns. Each column is cut out when it is read and not kept, so that the
    shortened jobs of a look-ahead test, several at once, do not each hold a copy of the bars."""

    def __init__(self, table: Mapping, keep: np.ndarray):
        self._table, self._keep = table, keep

    def __getitem__(self, column: str) -> np.ndarray:
        return self._table[column][self._keep]

    def __iter__(self):
        return iter(self._table)

    def __len__(self) -> int:
        return len(self._table)


def _write_table(path: Path, table: Mapping) -> None:
    """What np.savez writes, one column at a time: np.savez would first hold them all."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED, allowZip64=True) as out:
        for name in table:
            with out.open(f"{name}.npy", "w", force_zip64=True) as fh:
                np.lib.format.write_array(fh, np.asanyarray(table[name]), allow_pickle=False)


def empty_series() -> dict:
    return {"name": np.empty(0, np.int32), "date": np.empty(0, np.int64), "known_date": np.empty(0, np.int64),
            "value": np.empty(0, np.float64)}


def series_columns(frame, calendar: bool, names: list[str] | None = None) -> tuple[list[str], dict]:
    """The rows of `series_daily` as plain columns: the names, and the table a job is given.
    Rows without a finite value are left out (a gap is the absence of a row). With `names`, the
    series are exactly those, in sorted order, and rows of any other are left out."""
    if frame is None or len(frame) == 0:
        return sorted(set(names or [])), empty_series()
    dates, is_calendar = day_keys(frame["date"])
    known, known_calendar = day_keys(frame["known_date"])
    if is_calendar != calendar or known_calendar != calendar:
        raise RunnerError("bars and series disagree on whether days are dates or day numbers")
    values = np.asarray(frame["value"].astype("float64").to_numpy(), dtype=np.float64)
    tickers = frame["ticker"].astype(object).to_numpy()
    keep = np.isfinite(values)
    if names is None:
        names = sorted(set(tickers[keep].tolist()))
    else:
        names = sorted(set(names))
        keep &= np.isin(tickers, names)
    code = {s: i for i, s in enumerate(names)}
    return names, {"name": np.array([code[t] for t in tickers[keep]], dtype=np.int32), "date": dates[keep],
                   "known_date": known[keep], "value": values[keep]}


def text_constants(code: str) -> set[str]:
    """The string constants written in a piece of code. Code that does not parse has none (it is
    rejected before it runs anyway)."""
    import ast

    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return set()
    return {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}


def series_named(code: str, names) -> list[str]:
    """Which of these series a piece of code names: those that appear in it as a whole string constant."""
    names = list(names)
    written = text_constants(code) if names else set()
    return [name for name in names if name in written]


def check_signal_values(market: MarketData, signals: dict) -> dict:
    out = {}
    for name, values in signals.items():
        values = np.asarray(values, dtype=np.float64)
        if values.shape != (len(market),):
            raise RunnerError(f"signal {name!r} must have one value per bar")
        out[name] = values
    return out


# ---------- results ----------

@dataclass
class JobResult:
    ok: bool
    error: dict | None = None            # {"type", "message", "line"} when not ok
    payload: dict = field(default_factory=dict)
    arrays: dict = field(default_factory=dict)
    lockdown: dict = field(default_factory=dict)
    seconds: float = 0.0
    asked: list = field(default_factory=list)    # series the code asked for and was not given (then not ok)
    read: list = field(default_factory=list)     # in explore and chart: series it was given and read, by its process's account
    looked: dict | None = None                   # the funds, fields and outcomes it read, by the same account (`_looked`)


class _BadOutput(Exception):
    pass


def _read_limited(path: Path, limit: int) -> bytes:
    """Read a file the child wrote: regular files only, no links followed, bounded size."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError:
        raise _BadOutput(f"{path.name} is missing or is not a plain file") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise _BadOutput(f"{path.name} is not a plain file")
        if st.st_size > limit:
            raise _BadOutput(f"{path.name} is larger than allowed")
        chunks, total = [], 0
        while total <= limit:
            chunk = os.read(fd, min(1 << 20, limit + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        if total > limit:
            raise _BadOutput(f"{path.name} is larger than allowed")
        return b"".join(chunks)
    finally:
        os.close(fd)


def output_problem(output: Path, limits: Limits) -> str | None:
    """What a job's output folder holds beyond the limits, in words, or None.

    The limit on file size bounds one file, not how many a job writes, so the parent adds up the
    folder itself while it waits. It looks at each entry with lstat and never follows a link or
    opens anything. It does not descend: a job cannot create directories, so a directory is
    itself a violation. A file counts as the larger of its length and the space allocated to it,
    which covers both sparse files and space reserved beyond the end of a file.
    """
    allowed = limits.output_total_mb * 1024 * 1024
    total = entries = 0
    with os.scandir(output) as listing:
        for item in listing:
            entries += 1
            if entries > limits.output_files:
                return f"the code created more than {limits.output_files} files in its output folder"
            try:
                st = item.stat(follow_symlinks=False)
            except FileNotFoundError:
                continue                                  # removed since it was listed
            if stat.S_ISDIR(st.st_mode):
                return "the code created a directory in its output folder"
            total += max(st.st_size, st.st_blocks * 512)
            if total > allowed:
                return f"the code wrote more than {limits.output_total_mb} MB to its output folder"
    return None


def _load_array(path: Path, bars: int, columns: int | None = None) -> np.ndarray:
    """One float per bar, or with `columns` one per bar and column."""
    shape = (bars,) if columns is None else (bars, columns)
    raw = _read_limited(path, 8 * bars * (columns or 1) + 4096)
    try:
        arr = np.load(io.BytesIO(raw), allow_pickle=False)
    except Exception:
        raise _BadOutput(f"{path.name} is not a plain numeric array") from None
    if not isinstance(arr, np.ndarray) or arr.dtype != np.float64 or arr.shape != shape:
        raise _BadOutput(f"{path.name} must hold one 64-bit float per bar" + (" and fund" if columns else ""))
    return arr


def _is_number(v) -> bool:
    """A finite number that fits a float. JSON allows whole numbers of any length; one too
    large for a float is not accepted as a number."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(float(v))
    except OverflowError:
        return False


def _check_cell(v, what: str):
    if v is None or isinstance(v, bool) or _is_number(v):
        return v
    if isinstance(v, str) and len(v) <= MAX_TEXT:
        return v
    raise _BadOutput(f"{what} holds something other than a number or a string of at most {MAX_TEXT} characters")


def _check_table(t) -> tuple[dict, int]:
    """A table from the child, checked, and how many cells it counts for."""
    if not isinstance(t, dict) or not all(isinstance(t.get(k), list) for k in ("columns", "index", "rows")):
        raise _BadOutput("the table is malformed")
    cols, idx, rows = t["columns"], t["index"], t["rows"]
    if len(rows) != len(idx) or any(not isinstance(r, list) or len(r) != len(cols) for r in rows):
        raise _BadOutput("the table's rows do not match its columns and index")
    if len(rows) * len(cols) > MAX_CELLS or len(rows) > MAX_CELLS or len(cols) > MAX_CELLS:
        raise _BadOutput(f"the table has more than {MAX_CELLS} cells")
    return ({"columns": [_check_cell(c, "a column label") for c in cols],
             "index": [_check_cell(i, "a row label") for i in idx],
             "rows": [[_check_cell(v, "a cell") for v in r] for r in rows]},
            max(1, len(rows), len(cols), len(rows) * len(cols)))


def _check_left_out(given) -> list[dict]:
    """What `study` left out (engine/sandbox/study.py, `_left_out`): names of its functions and counts, no text."""
    fields = ({"call", "shown", "of"}, {"call", "made", "asked"}, {"call", "values", "of"})
    if not isinstance(given, list) or len(given) > MAX_LEFT_OUT or not all(
            isinstance(d, dict) and set(d) in fields and d["call"] in study.__all__
            and all(type(v) is int and 0 <= v < 10 ** 9 for k, v in d.items() if k != "call") for d in given):
        raise _BadOutput("the note on what was left out is malformed")
    return given


def _first_rows(t: dict, name: str | None) -> list[dict]:
    """For the same list: a checked table of the code's own that holds only the first of its rows."""
    if "of" not in t:
        return []
    shown, of = len(t["rows"]), t["of"]
    if type(of) is not int or not shown < of < 10 ** 9:
        raise _BadOutput("the number of rows of a table is malformed")
    return [{"table": name, "shown": shown, "of": of}]


def _check_error(e) -> dict:
    """The error that a sandboxed process reports. Its words are the code's own, and so is the name: one of the runner's would pass
    the code's error off as a stop."""
    if not isinstance(e, dict):
        raise _BadOutput("the error report is malformed")
    kind = e.get("type")
    if not isinstance(kind, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]{0,63}", kind) or kind in (*STOPS, OUTPUT_LIMIT):
        kind = "Error"
    message = e.get("message")
    message = message if isinstance(message, str) else ""
    message = "".join(ch if ch.isprintable() or ch in "\n\t" else " " for ch in message)[:MAX_MESSAGE]
    line = e.get("line")
    line = line if isinstance(line, int) and not isinstance(line, bool) and 0 < line < 10 ** 7 else None
    return {"type": kind, "message": message, "line": line}


def _check_names(given) -> list[str]:
    """Names of series, as a child gives them."""
    if not isinstance(given, list) or len(given) > MAX_ASKED or not all(isinstance(n, str) and len(n) <= MAX_NAME for n in given):
        raise _BadOutput("a list of series is malformed")
    return given


def _looked(given, symbols: list[str]) -> dict | None:
    """What a child says its code read, for the trial log: {"funds": {fund: [fields]}, "all_funds": [fields read of
    every fund at once], "outcomes": [...]}, and "cut": true where there was too much for all of it. It decides nothing, so
    what is malformed is left out and never fails a job."""
    if not isinstance(given, dict):
        return None
    known = set(symbols)

    def fields(names):
        return [f for f in FIELDS if f in names] if isinstance(names, list) else []

    funds, outcomes = given.get("funds"), given.get("outcomes")
    outcomes = [o for o in outcomes if isinstance(o, str)] if isinstance(outcomes, list) else []
    kept = [o for o in outcomes if len(o) <= MAX_OUTCOME][:MAX_OUTCOMES]
    return {"funds": {f: fields(names) for f, names in funds.items() if f in known} if isinstance(funds, dict) else {},
            "all_funds": fields(given.get("all_funds")), "outcomes": kept,
            **({"cut": True} if given.get("cut") is True or len(kept) < len(outcomes) else {})}


def _validate(entry: str, doc, output: Path, bars: int, columns: int | list[tuple[int, int]] | None = None) -> JobResult:
    """`columns`: how many a signal on a group has, or for scores of stocks the (days, columns) of every table."""
    if not isinstance(doc, dict) or not isinstance(doc.get("ok"), bool):
        raise _BadOutput("result.json is malformed")
    if not doc["ok"]:
        return JobResult(ok=False, error=_check_error(doc.get("error")), asked=_check_names(doc.get("asked", [])))
    if entry == "stock_group":
        if set(doc) != {"ok"}:
            raise _BadOutput("unexpected stock group output")
        if columns is None:
            return JobResult(ok=True, arrays={"daily": _load_array(output / "daily.npy", bars)})
        tables = {f"scores_{i}": shape for i, shape in enumerate(columns)}
        if set(os.listdir(output)) != {"result.json", *(f"{name}.npy" for name in tables)}:
            raise _BadOutput("the files are not one for each year of scores")
        return JobResult(ok=True, arrays={name: _load_array(output / f"{name}.npy", *shape) for name, shape in tables.items()})
    if entry == "signal":
        extras = doc.get("extras", {})
        if not isinstance(extras, dict) or len(extras) > MAX_EXTRAS:
            raise _BadOutput("the free-form result is malformed")
        clean = {}
        for k, v in extras.items():
            if not isinstance(k, str) or len(k) > MAX_TEXT or not (v is None or _is_number(v)):
                raise _BadOutput("the free-form result must map short names to numbers")
            clean[k] = None if v is None else float(v)
        return JobResult(ok=True, arrays={"signal": _load_array(output / "signal.npy", bars, columns)},
                         payload={"extras": clean})
    if entry == "chart":
        names = doc.get("names")
        if not isinstance(names, list) or not 1 <= len(names) <= MAX_SERIES or not all(
                isinstance(n, str) and len(n) <= MAX_TEXT for n in names):
            raise _BadOutput("the chart's series names are malformed")
        arrays = {f"series_{i}": _load_array(output / f"series_{i}.npy", bars) for i in range(len(names))}
        return JobResult(ok=True, arrays=arrays, payload={"names": list(names)})
    if entry == "explore":
        missing = _check_left_out(doc.get("left_out", []))
        if "tables" not in doc:
            table = _check_table(doc.get("table"))[0]
            missing = [*missing, *_first_rows(doc["table"], None)]
            return JobResult(ok=True, payload={"table": table, **({"left_out": missing} if missing else {})})
        given = doc["tables"]
        if not isinstance(given, dict) or not 1 <= len(given) <= MAX_CELLS or not all(len(k) <= MAX_NAME for k in given):
            raise _BadOutput("the tables are malformed")
        checked = {name: _check_table(t) for name, t in given.items()}
        if sum(cells for _, cells in checked.values()) > MAX_CELLS:
            raise _BadOutput(f"the tables have more than {MAX_CELLS} cells")
        missing = [*missing, *(said for name, t in given.items() for said in _first_rows(t, name))]
        return JobResult(ok=True, payload={"tables": {name: t for name, (t, _) in checked.items()},
                                           **({"left_out": missing} if missing else {})})
    if entry == "probe":
        return JobResult(ok=True, payload={"value": doc.get("value")})
    raise _BadOutput("unknown entry")


def clean_environment(home: Path) -> dict[str, str]:
    """The child's whole environment. Built from nothing: no variable of the parent's is passed
    on, so no proxy setting, token or key can travel with it."""
    return {
        "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
        "HOME": str(home), "TMPDIR": str(home),
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "BLIS_NUM_THREADS": "1",
        "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", "PYTHONSAFEPATH": "1",
    }


def _signal_error(sig: int, limits: Limits) -> dict:
    if sig == signal.SIGXCPU:
        return {"type": "CpuLimit", "line": None,
                "message": f"the code used more than {limits.cpu_seconds} seconds of processor time and was stopped"}
    if sig == signal.SIGKILL:
        return {"type": "Killed", "line": None,
                "message": "the process was killed (processor time or memory limit)"}
    return {"type": "Crashed", "line": None, "message": f"the process ended on signal {sig}"}


def _ended(pid: int, timeout: float) -> bool:
    """Wait up to `timeout` seconds for child process `pid` to end, without reaping it. True
    when it has ended. An ended child that is not reaped keeps its pid, so the pid can still be
    signalled safely afterwards."""
    end = time.monotonic() + timeout
    delay = 0.0005
    while True:
        if os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None:
            return True
        remaining = end - time.monotonic()
        if remaining <= 0:
            return False
        delay = min(delay * 2, remaining, 0.05)
        time.sleep(delay)


class Runner:
    """Runs submitted code with a given configuration. The engine opens one with `runner_for`,
    which first makes sure that the sandbox is the right one."""

    def __init__(self, config: RunnerConfig):
        if config.automatic is not None and config.runtime_dir is None:
            raise RunnerError("no runtime has been chosen: open the runner with runner_for")
        self.config = config

    # ----- how the child is started -----

    def support(self) -> dict:
        return lockdown.support()

    def _identity(self) -> tuple[int, int] | None:
        """(uid, gid) to switch to, or None when the child runs as the engine's own user."""
        user = self.config.user
        if not user:
            return None
        try:
            pw = pwd.getpwnam(user)
        except KeyError:
            raise RunnerError(f"runner user {user!r} does not exist; create it with `research setup-runner`") from None
        if pw.pw_uid == 0:
            raise RunnerError("the runner user must not be root")
        if os.geteuid() != 0:
            if pw.pw_uid == os.geteuid():
                return None
            raise RunnerError(f"cannot switch to user {user!r}: the engine is not running as root")
        if self.config.runtime_dir is None:
            raise RunnerError("a runner user needs a runtime that user can read: run `research setup-runner` "
                              "and set runtime_dir in config/runner.yaml")
        return pw.pw_uid, pw.pw_gid

    def _command(self, job: Path, status_fd: int) -> list[str]:
        rt = self.config.runtime_dir
        if rt is None:
            python, parent, module = sys.executable, str(REPO_ROOT), ENGINE_MODULE
        else:
            python, parent, module = str(rt / "venv" / "bin" / "python"), "", RUNTIME_MODULE
            if not os.path.exists(python):
                raise RunnerError(f"no runtime at {rt}: run `research setup-runner --dir {rt}`")
        return [python, "-P", "-s", "-B", "-c", BOOTSTRAP, parent, module, str(job), str(status_fd)]

    def describe(self) -> dict:
        """The configuration in words, for check-runner."""
        ident = self._identity()
        return {
            "interpreter": str(self.config.runtime_dir / "venv" / "bin" / "python") if self.config.runtime_dir
            else f"{sys.executable} (the engine's own)",
            "user": self.config.user if ident else "the engine's own user (no switch)",
            "jobs_dir": str(self.config.jobs_dir),
            "limits": self.config.limits.as_dict(),
        }

    def _make_job_dir(self, tag: str, ident) -> Path:
        base = self.config.jobs_dir
        try:
            base.mkdir(parents=True, exist_ok=True)
            job = Path(tempfile.mkdtemp(prefix=f"job-{tag}-" if tag else "job-", dir=base))
            (job / "input").mkdir()
            (job / "output").mkdir()
        except OSError as e:
            raise RunnerError(f"cannot create a job directory under {base}: {e}") from e
        return job

    @staticmethod
    def _hand_over(job: Path, ident) -> None:
        """Permissions for an unprivileged child: it may read input and write output, through
        its group only. Everything stays owned by root."""
        if ident is None:
            return
        _uid, gid = ident
        for p, mode in ((job, 0o750), (job / "input", 0o750), (job / "output", 0o770)):
            os.chown(p, 0, gid)
            os.chmod(p, mode)
        for f in (job / "input").iterdir():
            os.chown(f, 0, gid)
            os.chmod(f, 0o640)

    # ----- one job -----

    def run(self, entry: str, code: str, data: JobData, tag: str = "", limits: Limits | None = None,
            group: tuple[str, ...] | None = None, also: list[str] | tuple = ()) -> JobResult:
        """Run `entry(data)` from the submitted code on exactly the tables in `data`. `group`, for
        a signal that ranks funds: those funds; the values then have one column for each, in
        that order, in place of one value per bar. `also`: series to hand over beside those the
        code names. A result with `asked` says which others explore or chart code asked for, and
        `read` which of those it was given it read."""
        if entry not in ENTRIES:
            raise RunnerError(f"unknown entry {entry!r}")
        offered = data.series_names
        data = data.naming(code, also)      # of the series, only those the code names
        # The five-minute schedule already gives the exact row count. Avoid building
        # a second full market in the parent for every shortened look-ahead job.
        bars = len(data.clock["key"]) if data.clock is not None else len(data.market())
        job = {
            "entry": entry, "symbols": data.symbols, "calendar": data.calendar,
            "store_kind": data.store_kind, "signals": list(data.signals), "series": data.series_names,
            "offered": [name for name in offered if name not in data.series_names],
            **({"group": list(group)} if group else {}),
            "interval": data.interval, "placement_bars": data.placement_bars,
            "max_cells": MAX_CELLS, "max_text": MAX_TEXT, "max_series": MAX_SERIES, "max_left_out": MAX_LEFT_OUT,
        }
        with contextlib.nullcontext() if data.clock is None else FIVE_MINUTE_JOBS:
            return self._one_job(code, job, data.write, tag, limits or self.config.limits, bars, len(group) if group else None)

    def stock_group(self, code, combine, minimum, panels, bars, cutoffs, tag):
        """Give this child only the anonymous stock arrays. It can return one daily array, or with SCORES
        a table for each block, of its days by its columns."""
        blocks, tables, limits = [], [], self.config.limits

        def write(folder):
            for start, warm, panel in panels:
                np.savez(folder / f"stocks_{len(blocks)}.npz", allow_pickle=False, **panel)
                blocks.append((start, warm))
                tables.append((len(panel["is_member"]) - warm, panel["is_member"].shape[1]))

        job = {"entry": "stock_group", "combine": combine, "minimum": minimum, "blocks": blocks,
               "bars": bars, "cutoffs": cutoffs}
        self._remove_old_stock_jobs()
        result = self._one_job(code, job, write, tag, limits, bars, tables if combine == SCORES else None)
        most = limits.file_size_mb * 1024 * 1024 - 128                # of numbers, after the file's own header
        if combine == SCORES and not result.ok and any(8 * days * columns > most for days, columns in tables):
            result.error = {"type": OUTPUT_LIMIT, "line": None,
                            "message": f"the scores of one year take more than the {limits.file_size_mb} MB that a file may have"}
        return result

    def _remove_old_stock_jobs(self) -> None:
        """A job's folder goes when the job ends. One whose engine was killed stays until its run is closed, and the
        stock arrays in it are large, so the next job of this kind removes those left more than an hour ago."""
        before = time.time() - 3600 - self.config.limits.wall_seconds
        for held in self.config.jobs_dir.glob("job-*/input/stocks_0.npz"):
            with contextlib.suppress(OSError):
                if held.stat().st_mtime < before:
                    shutil.rmtree(held.parent.parent, ignore_errors=True)

    def _one_job(self, code, description, write, tag, limits, bars, columns=None):
        sup = self.support()
        if not sup["ok"]:
            raise RunnerError("refusing to run submitted code: " + "; ".join(sup["missing"]))
        ident = self._identity()
        job = self._make_job_dir(re.sub(r"[^A-Za-z0-9_.-]", "", tag)[:60], ident)
        started = time.monotonic()
        try:
            write(job / "input")
            (job / "input" / "code.py").write_text(code)
            (job / "input" / "job.json").write_text(json.dumps(dict(description, limits=limits.as_dict())))
            self._hand_over(job, ident)
            result = self._execute(description["entry"], job, ident, limits, bars, columns)
            result.seconds = time.monotonic() - started
            result.looked = _looked(result.looked, description.get("symbols") or [])
            return result
        finally:
            shutil.rmtree(job, ignore_errors=True)

    def start_strategy(self, code: str, market: MarketData, stop: int, funds: list[str], params: dict,
                       signals: dict[str, np.ndarray] | None = None, tag: str = "",
                       limits: Limits | None = None) -> StrategyProcess:
        """Start a strategy's child with the history of bars [0, stop) and nothing later. The
        caller sends it bar `stop` and each one after that through `exchange`, and closes it."""
        return _start_strategy(self, code, market, stop, funds, params, dict(signals or {}), tag, limits)

    def _execute(self, entry: str, job: Path, ident, limits: Limits, bars: int,
                 columns: int | None = None) -> JobResult:
        output = job / "output"
        r, w = os.pipe()
        extra: dict[str, Any] = {}
        if ident is not None:
            extra = {"user": ident[0], "group": ident[1], "extra_groups": []}
        try:
            proc = subprocess.Popen(
                self._command(job, w), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, cwd=str(output), env=clean_environment(output), close_fds=True,
                pass_fds=(w,), start_new_session=True, **extra)
        except BaseException:
            os.close(r)
            os.close(w)
            raise
        os.close(w)
        status_raw, late, timed_out, over = b"", False, False, None
        try:
            # 1. The child starts its interpreter, imports numpy and pandas, loads the data, locks
            # itself down and reports. No submitted code runs in this part, so it does not use up
            # the job's time limit; it has a generous limit of its own.
            start_by = time.monotonic() + STARTUP_SECONDS
            while len(status_raw) <= MAX_STATUS_BYTES:
                remaining = start_by - time.monotonic()
                if remaining <= 0 or not select.select([r], [], [], remaining)[0]:
                    late = True
                    break
                chunk = os.read(r, 65536)
                if not chunk:
                    break
                status_raw += chunk
            # 2. The status is in, and the child closes that pipe just before it starts the
            # submitted code: the time limit counts from here. Wait for the code, looking at
            # what it has written a few times a second.
            deadline = time.monotonic() + limits.wall_seconds
            while not late and not timed_out and over is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                if _ended(proc.pid, min(OUTPUT_POLL_SECONDS, remaining)):
                    break
                over = output_problem(output, limits)
        finally:
            os.close(r)
            # Kill the whole process group, whether or not the child itself has ended. Nothing
            # above reaps the child, so its pid, which is also the group's id, is still its own
            # here and cannot have been given to another process. Once it is reaped that no
            # longer holds, so the group is never signalled after that.
            if proc.returncode is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
            proc.wait()

        if late:
            raise RunnerError(f"the sandbox did not start within {STARTUP_SECONDS:g} seconds (starting Python, loading "
                              "the data and locking down); no submitted code ran")
        status = self._check_status(status_raw, ident, bars)
        if timed_out:
            return JobResult(ok=False, lockdown=status, error={
                "type": "TimeLimit", "line": None,
                "message": f"the code ran past the time limit of {limits.wall_seconds:g} seconds and was stopped"})
        # once more now that nothing is running: what it wrote since the last look, or just before it ended
        over = over or output_problem(output, limits)
        if over:
            return JobResult(ok=False, lockdown=status, error={
                "type": OUTPUT_LIMIT, "line": None, "message": over + "; the job was stopped and its output discarded"})
        if proc.returncode < 0:
            return JobResult(ok=False, lockdown=status, error=_signal_error(-proc.returncode, limits))
        if proc.returncode != 0:
            return JobResult(ok=False, lockdown=status, error={
                "type": "Exited", "line": None, "message": f"the process ended early with status {proc.returncode}"})
        try:
            doc = json.loads(_read_limited(output / "result.json", MAX_RESULT_BYTES).decode("utf-8"))
            result = _validate(entry, doc, output, bars, columns)
            result.read = _check_names(doc.get("read", []))
            result.looked = doc.get("looked")            # as the child gives it: _one_job checks it
        except _BadOutput as e:
            result = JobResult(ok=False, error={"type": "BadOutput", "message": str(e)[:MAX_MESSAGE], "line": None})
        except (ValueError, RecursionError):
            result = JobResult(ok=False, error={"type": "BadOutput", "message": "result.json is not valid JSON",
                                                "line": None})
        except (ArithmeticError, TypeError, LookupError, AttributeError):
            # whatever a result document does to the checks above, it is the output that is bad:
            # refuse it here; nothing a child writes may raise out of the runner
            result = JobResult(ok=False, error={"type": "BadOutput", "message": "result.json could not be checked",
                                                "line": None})
        result.lockdown = status
        return result

    @staticmethod
    def _check_status(raw: bytes, ident, bars: int) -> dict:
        """The child's own statement, written before any submitted code ran, of what is active.
        Without it, or with any required layer missing, the job's output is not used."""
        try:
            status = json.loads(raw.decode("utf-8"))
            if not isinstance(status, dict):
                raise ValueError
        except (ValueError, UnicodeDecodeError, RecursionError):
            raise RunnerError("the sandbox did not start (no status from the child process)") from None
        if not status.get("ok"):
            raise RunnerError(f"the sandbox did not start: {status.get('stage')}: {status.get('error')}")
        for layer in ("no_new_privs", "capabilities_dropped", "landlock_files", "seccomp"):
            if status.get(layer) is not True:
                raise RunnerError(f"the sandbox is incomplete: {layer} is not active")
        if ident is not None and (status.get("uid") != ident[0] or status.get("gid") != ident[1]
                                  or status.get("groups") not in ([], [ident[1]])):
            raise RunnerError("the child did not run as the configured user")
        if status.get("bars") != bars:
            raise RunnerError("the child loaded a different number of bars than it was given")
        return status


# ---------- a strategy, one bar at a time ----------

def _pairs(items):
    out = {}
    for k, v in items:
        if k in out:
            raise ValueError("repeated key")
        out[k] = v
    return out


def _constant(name):
    raise ValueError(f"{name} is not allowed")


_STRICT = json.JSONDecoder(object_pairs_hook=_pairs, parse_constant=_constant)


def _strict_json(raw: bytes):
    """JSON with no NaN or infinity, no repeated keys, no non-UTF-8 text."""
    return _STRICT.decode(raw.decode("utf-8"))


def _processor_clock(pid: int) -> int:
    """The clock on which the kernel counts the processor time of child process `pid`, all its threads together, for
    `time.clock_gettime`. The parent asks the kernel and the child has no part in it. It stays the child's until the
    child is reaped."""
    clock = ctypes.c_int()
    if error := ctypes.CDLL(None).clock_getcpuclockid(ctypes.c_int(pid), ctypes.byref(clock)):
        raise RunnerError(f"the processor time of the sandbox cannot be read: {os.strerror(error)}")
    return clock.value


class StrategyProcess:
    """One locked-down child that answers for one simulation, bar by bar.

    It is started with the history up to the first decision bar (`Runner.start_strategy`).
    `exchange` sends one bar and returns the child's reply, parsed but not yet interpreted.
    Nothing is sent before the child has answered for the bar before, so it never holds a
    later bar. Every failure raises StrategyError and stops the child; `close` kills the
    whole process group and removes the job directory, and may be called any number of times.

    The time limits count the processor time the child uses. A child that waits for its turn on a
    busy machine uses none, and is not stopped for it (`_time_left`).
    """

    def __init__(self, proc: subprocess.Popen, job: Path, request_fd: int, reply_fd: int, limits: Limits,
                 status: dict):
        self._clock = _processor_clock(proc.pid)
        self.proc, self.job, self.limits, self.status = proc, job, limits, status
        self._request, self._reply = request_fd, reply_fd
        self._started, self._used = time.monotonic(), time.clock_gettime(self._clock)
        # when to look whether the whole simulation's time is used up. Code with several threads may be done with it
        # sooner: then the kernel ends it, with the limit that the child set for itself when it locked down
        self._look_at = self._started + limits.simulation_seconds
        self._asked, self._bar_used = self._started, None                # the bar under way, see `exchange`
        self._closed = False
        self._buf = bytearray()
        self.decisions = 0
        os.set_blocking(request_fd, False)

    def _fail(self, kind: str, message: str):
        self.close()
        raise StrategyError({"type": kind, "line": None, "message": message})

    def _died(self):
        """The child closed its end: say why, from how it ended."""
        if not _ended(self.proc.pid, 2.0):
            self._fail("BadOutput", "the strategy's process closed its end of the pipe")
        self.close()
        code = self.proc.returncode
        if code is not None and code < 0:
            raise StrategyError(_signal_error(-code, replace(self.limits, cpu_seconds=self._cpu_seconds())))
        raise StrategyError({"type": "Exited", "line": None,
                             "message": f"the strategy's process ended early (status {code})"})

    def _cpu_seconds(self) -> int:
        return int(math.ceil(self.limits.simulation_seconds))

    def _time_left(self, what: str = "to decide on one bar") -> float:
        """Stop the child if its time is up. If not, in how many seconds to look again."""
        limits, now, used = self.limits, time.monotonic(), time.clock_gettime(self._clock)
        if self._bar_used is None:
            self._bar_used = used
        in_all, for_bar = used - self._used, used - self._bar_used
        if in_all >= limits.simulation_seconds:
            self._fail("TimeLimit", f"the strategy ran past the time limit of {limits.simulation_seconds:g} "
                                    "seconds for one simulation and was stopped")
        if for_bar >= limits.decision_seconds:
            self._fail("TimeLimit", f"the strategy took more than {limits.decision_seconds:g} seconds {what} "
                                    "and was stopped")
        again = "seconds of processor time: the machine may have been busy, and the same call can be tried again"
        clock_all, clock_bar = CLOCK_TIMES * limits.simulation_seconds, CLOCK_TIMES * limits.decision_seconds
        if now - self._started >= clock_all:
            self._fail("TimeLimit", f"one simulation was not done after {clock_all:g} seconds and was stopped. The "
                                    f"strategy had used only {in_all:.1f} {again}")
        if now - self._asked >= clock_bar:
            self._fail("TimeLimit", f"the strategy gave no answer for one bar in {clock_bar:g} seconds and was stopped. "
                                    f"It had used only {for_bar:.1f} {again}")
        left = min(limits.simulation_seconds - in_all, self._started + clock_all - now)
        self._look_at = now + max(left, 0.01)
        # at least once a second: several threads use up processor time faster than the clock runs
        return max(min(left, limits.decision_seconds - for_bar, self._asked + clock_bar - now, 1.0), 0.01)

    def _wait(self, fd: int, write: bool, what: str) -> None:
        """Until the child has taken or sent something. Its time is not looked at before FIRST_LOOK_SECONDS, and what
        it used up to then is not counted for the bar."""
        ready = False
        while not ready:
            left = self._asked + FIRST_LOOK_SECONDS - time.monotonic()
            ready = any(select.select([] if write else [fd], [fd] if write else [], [],
                                      left if left > 0 else self._time_left(what)))

    def _read(self, count: int) -> bytes:
        while len(self._buf) < count:
            self._wait(self._reply, False, "to decide on one bar")
            chunk = os.read(self._reply, max(1 << 16, count - len(self._buf)))
            if not chunk:
                self._died()
            self._buf.extend(chunk)
        out = bytes(self._buf[:count])
        del self._buf[:count]
        return out

    def exchange(self, request: dict, payload: bytes = b"") -> dict:
        if self._closed:
            raise StrategyError({"type": "Stopped", "line": None, "message": "the strategy's process has stopped"})
        self._asked, self._bar_used = time.monotonic(), None
        if self._asked >= self._look_at:
            self._time_left()
            self._bar_used = None       # that look was for the whole simulation: `_wait` begins the count for the bar
        body = json.dumps(request).encode("utf-8")
        frame = HEADER.pack(len(body)) + body
        view = memoryview(frame + payload if payload else frame)
        while view:
            try:
                view = view[os.write(self._request, view):]
            except BlockingIOError:
                self._wait(self._request, True, "to take the next bar")
            except BrokenPipeError:
                self._died()
        (size,) = HEADER.unpack(self._read(HEADER.size))
        if size > MAX_REPLY_BYTES:
            self._fail("BadOutput", f"the strategy's answer is larger than {MAX_REPLY_BYTES} bytes")
        raw = self._read(size)
        try:
            reply = _strict_json(raw)
        except (ValueError, UnicodeDecodeError, RecursionError):
            self._fail("BadOutput", "the strategy's answer is not valid JSON")
        if not isinstance(reply, dict):
            self._fail("BadOutput", "the strategy's answer is malformed")
        self.decisions += 1
        return reply

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for fd in (self._request, self._reply):
            with contextlib.suppress(OSError):
                os.close(fd)
        # the group is signalled only while its leader is unreaped (see Runner._execute)
        if self.proc.returncode is None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(self.proc.pid, signal.SIGKILL)
        self.proc.wait()
        shutil.rmtree(self.job, ignore_errors=True)

    def __del__(self):
        with contextlib.suppress(Exception):
            self.close()


def strategy_history(market: MarketData, stop: int, signals: dict[str, np.ndarray]) -> dict:
    """What a strategy's child is given before it starts: bars [0, stop) and nothing later."""
    out = {"keys": np.array(market.keys[:stop], dtype=np.int64)}
    if market.clock is not None:
        for f in CLOCK_FIELDS:
            out[f"clock_{f}"] = np.array(market.clock[f][:stop], dtype=np.int64)
    for f in FIELDS:
        out[f"field_{f}"] = np.array(market.arrays[f][:stop], dtype=np.float64)
    for i, values in enumerate(signals.values()):
        out[f"signal_{i}"] = np.array(values[:stop], dtype=np.float64)
    return out


def _start_strategy(runner: "Runner", code: str, market: MarketData, stop: int, funds: list[str], params: dict,
                    signals: dict[str, np.ndarray], tag: str = "", limits: Limits | None = None) -> StrategyProcess:
    sup = runner.support()
    if not sup["ok"]:
        raise RunnerError("refusing to run submitted code: " + "; ".join(sup["missing"]))
    limits = limits or runner.config.limits
    ident = runner._identity()
    job = runner._make_job_dir(re.sub(r"[^A-Za-z0-9_.-]", "", tag)[:60], ident)
    fds: list[int] = []
    proc = None
    try:
        status_r, status_w = os.pipe()
        fds += [status_r, status_w]
        request_r, request_w = os.pipe()
        fds += [request_r, request_w]
        reply_r, reply_w = os.pipe()
        fds += [reply_r, reply_w]
        for fd in (status_r, request_w, reply_r):
            os.set_inheritable(fd, False)
        with open(job / "input" / "history.npz", "wb") as fh:
            np.savez(fh, allow_pickle=False, **strategy_history(market, stop, signals))
        (job / "input" / "code.py").write_text(code)
        child_limits = replace(limits, cpu_seconds=int(math.ceil(limits.simulation_seconds)))
        (job / "input" / "job.json").write_text(json.dumps({
            "entry": "strategy", "symbols": market.symbols, "calendar": market.calendar,
            "store_kind": market.store_kind, "interval": market.interval, "limits": child_limits.as_dict(),
            "signals": list(signals), "funds": list(funds), "params": params,
            "request_fd": request_r, "reply_fd": reply_w,
        }))
        runner._hand_over(job, ident)
        extra: dict[str, Any] = {}
        if ident is not None:
            extra = {"user": ident[0], "group": ident[1], "extra_groups": []}
        proc = subprocess.Popen(
            runner._command(job, status_w), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, cwd=str(job / "output"), env=clean_environment(job / "output"),
            close_fds=True, pass_fds=(status_w, request_r, reply_w), start_new_session=True, **extra)
        for fd in (status_w, request_r, reply_w):
            os.close(fd)
            fds.remove(fd)
        raw, start_by = b"", time.monotonic() + STARTUP_SECONDS
        while len(raw) <= MAX_STATUS_BYTES:
            remaining = start_by - time.monotonic()
            if remaining <= 0 or not select.select([status_r], [], [], remaining)[0]:
                raise RunnerError(f"the sandbox did not start within {STARTUP_SECONDS:g} seconds (starting Python, "
                                  "loading the data and locking down); no submitted code ran")
            chunk = os.read(status_r, 65536)
            if not chunk:
                break
            raw += chunk
        os.close(status_r)
        fds.remove(status_r)
        status = runner._check_status(raw, ident, stop)
        process = StrategyProcess(proc, job, request_w, reply_r, limits, status)
        fds.clear()
        return process
    except BaseException:
        for fd in fds:
            with contextlib.suppress(OSError):
                os.close(fd)
        if proc is not None and proc.returncode is None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        shutil.rmtree(job, ignore_errors=True)
        raise


def runner_for(inst, run: dict | None = None) -> Runner:
    """Open an instance's runner. The engine has no other way to one: this is where the sandbox is
    prepared, or checked against the code in use, before any submitted code runs (runtimes.py).
    Raises NotReady when it does not fit.

    `run` is an open run's record: its tool calls keep the runtime the run started with, and an
    agent's call never makes the engine build one."""
    from .runtimes import resolve

    return Runner(resolve(RunnerConfig.from_instance(inst), run))


def with_limits(limits: Limits, **changes) -> Limits:
    return replace(limits, **changes)


def group_name(gid: int) -> str:
    try:
        return grp.getgrgid(gid).gr_name
    except KeyError:
        return str(gid)
