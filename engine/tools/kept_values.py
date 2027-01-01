"""What the engine keeps between calls and sessions in the instance's cache: the values of registered signals
(`KeptValues`, in signal_values/) and the daily series of stock groups (`KeptGroups`, in stock_group_series/).

Every new signal is compared with those registered before it, so a session needs the values of all of them on its own
data. Each is a job in the sandbox, and from one session to the next only the few new signals differ.

A kept value is used only where a new job is bound to give the same. It lies under checksums of everything the job is
given and run with: a folder for what the signals of a session share (`_shared`), and a file for what is the signal's
own (`_own`). When any of it changes, so does the name, and nothing is found under it. The run's cap is part of it, and
so is every number of the data behind it, so two caps never share a value. Of the series (engine/series.py) a name covers
those that the signal's code names, as a job is given no other. So sessions that are offered different series share the
values, and a new source has nothing worked out again. A file begins with a checksum of its name and its content: one
that is damaged, or lies where it does not belong, is worked out again.

A signal whose code fails is not kept, so the next session tries it again. Nor is one that reads the clock or draws
random numbers (`_repeats`): another day may give it other values.

The daily series of a stock group is kept in the same way, a file each, because every call that reads one would work
it out from the stock table again. Its name covers what it rests on (`KeptGroups._name`), and before one is used the
year files behind it are compared with their checksums (`Storage.holds`), as working it out does. The file holds one number a
day and nothing about a single stock. A series is there only once `compute` in engine/stock_groups.py has worked it
out, with its look-ahead check, or `rank_stocks`, with the same: it keeps the daily returns of the best stocks by its
score. The tool `stock_group` itself never uses one: each of its calls is a trial with a check of its own. Nor do
evaluations, paper accounts, the owner's re-check and the scoring of a benchmark.

How a registered score orders the single stocks (`KeptOrders`, in stock_orders/) is kept by the same rules, since every new
one is compared with it: on every tenth session, the place of each stock in steps of 1/250 and no ID.

Only root can enter the folders, no tool offers what is in them, and `research purge-data` empties them with the rest
of the cache.
"""
from __future__ import annotations

import ast
import contextlib
import fcntl
import functools
import hashlib
import io
import os
import shutil
import uuid
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pyarrow as pa

from .. import runtimes
from .. import stock_ranking as measuring
from ..cache import dir_size
from ..curated import load_index_document
from ..runner import ENGINE_SIDE, SANDBOX_FILES, JobData, RunnerError, _contents
from ..runner_setup import SetupError
from ..runs import RunContext
from ..stock_groups import GroupError
from ..stock_table import DATASET as STOCKS
from ..storage import Storage, open_storage
from ..util import canonical_json, sha256_hex

FOLDER = "signal_values"
OTHERS = 3                # folders that stay beside a new one: finders and developers, on daily and on five-minute bars
OTHERS_SHARE = 0.25       # of `cache_limit_mb`, what those may take together
GROUPS_FOLDER = "stock_group_series"
# bytes of kept series, in all: 2,500 to 5,000 of them. Each start of a run goes through the cache's files about a hundred
# times (`Cache.check`), so many more would be felt there
GROUPS_LIMIT = 100 * 1024 * 1024
GROUPS_SHARE = 0.1        # and no more than this share of `cache_limit_mb`, where that is less
ORDERS_FOLDER = "stock_orders"
ORDERS_LIMIT = 300 * 1024 * 1024       # about 300 scores over ten years
SERIES = ("series", "series_names")     # of JobData: each signal is given its own (`_own`)
SEAL = 32                 # bytes of the checksum a file begins with
VARIES = {"now", "today", "utcnow", "random", "sample", "samples"}     # how allowed code reaches the clock or chance
# the engine's code between the tables and the sandbox, by content. Read once, like the rest of the code
ENGINE = [ENGINE_SIDE, SANDBOX_FILES, _contents(Path(__file__), Path(__file__).parent.parent / "stock_groups.py", Path(measuring.__file__))]
# and for a stock group: what draws the cut-offs of its look-ahead check, and what reads the table and fills the panels
GROUPS_ENGINE = [_contents(Path(__file__).parent.parent / "lookahead.py"), f"numpy {np.__version__}", f"pyarrow {pa.__version__}"]


class KeptValues:
    """The kept values as one run may use them."""

    def __init__(self, ctx: RunContext):
        self._ctx = ctx
        self._folder: Path | None = None          # None: nothing is kept, and everything is worked out
        with contextlib.suppress(OSError, RunnerError, SetupError):
            self._sandbox = runtimes.identity(ctx.runner.config)
            self._folder = ctx.inst.cache_dir / FOLDER / sha256_hex(canonical_json(_shared(ctx, self._sandbox)))
            if self._folder.is_dir():
                os.utime(self._folder)            # last used now: see `_remove_old`

    def values(self, card: dict, group: tuple[str, ...] | None, code: str, shape: tuple[int, ...]) -> np.ndarray | None:
        """What this card's code gives on the run's own data, kept or worked out now, or None where it fails."""
        name = self._own(card, group, code)
        values = self._read(name, shape)
        if values is None:
            values = self._work_out(card, group, code)
            if values is not None:
                self._write(name, values)
        return values

    def known(self, card: dict, group: tuple[str, ...] | None, code: str, shape: tuple[int, ...]) -> np.ndarray | None:
        """What is kept of this card's values, or None. Nothing is worked out and nothing is kept: the owner's reports
        read several sets of data in a row, and keeping each would push out those the sessions use."""
        return self._read(self._own(card, group, code), shape)

    def _work_out(self, card, group, code) -> np.ndarray | None:
        ctx = self._ctx
        try:
            data = ctx.signal_data(card, ctx.whole_data)
        except GroupError:
            return None
        run = ctx.runner.run("signal", code, data, tag=ctx.run_id, group=group)
        return run.arrays["signal"] if run.ok else None

    def _own(self, card, group, code) -> str | None:
        """The file of this card's values, or None when they may not be kept. The signal's id is not in it: the same
        code has the same values under any id, whichever outcome of one fund or pair it was registered for."""
        if self._folder is None or not _repeats(code):
            return None
        own = {"code": sha256_hex(code.encode()), "group": group}
        given = self._ctx.whole_data.naming(code)
        if given.series_names:
            own["series"] = checksum(given, SERIES)
        if definitions := card.get("stock_groups"):
            if self._stock_files is None:
                return None
            own["stocks"] = [definitions, self._ctx.settings["lookahead_bands"], self._stock_files]
        return sha256_hex(canonical_json(own))

    @functools.cached_property
    def _stock_files(self) -> list | None:
        """The files of the stock table up to the cap's year, by content: a card's daily numbers on stocks come from
        them, and they are not in the run's data. None when the store is not the one the run started with: such
        numbers then cannot be worked out, and a kept value would hide that."""
        try:
            files = _year_files(self._ctx, open_storage(self._ctx.inst))
        except Exception:  # noqa: BLE001 - whatever is wrong with the store, as in engine/stock_groups.py
            return None
        last = f"year={str(self._ctx.cap)[:4]}"
        return None if files is None else [[e["partition"], e["sha256"]] for e in files if e["partition"] <= last]

    # ---------- files ----------

    def _read(self, name: str | None, shape: tuple[int, ...]) -> np.ndarray | None:
        return None if name is None else _read_sealed(self._folder / name, shape)

    def _write(self, name: str | None, values: np.ndarray) -> None:
        """Whole, or not at all. Where it cannot be written nothing is lost but the next session's time."""
        if name is None or not _same_sandbox(self._ctx, self._sandbox):
            return
        with contextlib.suppress(OSError):
            self._make_folder()
            _write_sealed(self._folder / name, _sealed(self._folder / name, values))

    def _make_folder(self) -> None:
        if self._folder.is_dir():
            return
        self._folder.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._folder.mkdir(mode=0o700, exist_ok=True)
        with contextlib.suppress(OSError):        # another session is removing them too
            self._remove_old()

    def _remove_old(self) -> None:
        """Called when a new folder is made: of the others the last used stay, OTHERS of them at most and no more than
        fit in their share of the cache. A session whose folder is removed works its values out again."""
        room = self._ctx.inst.cache_limit_bytes * OTHERS_SHARE
        others = [f for f in self._folder.parent.iterdir() if f != self._folder]
        for i, folder in enumerate(sorted(others, key=lambda f: f.stat().st_mtime, reverse=True)):
            room -= dir_size(folder)
            if i >= OTHERS or room < 0:
                shutil.rmtree(folder, ignore_errors=True)


class KeptGroups:
    """The kept daily series of stock groups, as one call may use them on the days `keys`."""

    def __init__(self, ctx: RunContext, keys: np.ndarray):
        self._ctx, self._shape, self._limit, self._type = ctx, (len(keys),), GROUPS_LIMIT, np.float64
        self._folder = ctx.inst.cache_dir / GROUPS_FOLDER
        self._rests_on: dict | None = None        # None: nothing is kept, and everything is worked out
        if ctx.role not in ("finder", "developer"):
            return
        with contextlib.suppress(Exception):      # whatever is wrong, working the series out says so, as without a cache
            self._storage = open_storage(ctx.inst)
            files = _year_files(ctx, self._storage)
            if files is None:
                return
            years = {f"year={y}" for y in np.unique(keys.astype("datetime64[D]").astype("datetime64[Y]")).astype(str)}
            self._files = [f for f in files if f["partition"] in years]      # as `Panels` in engine/stock_groups.py
            self._sandbox = runtimes.identity(ctx.runner.config)
            self._rests_on = {
                "role": ctx.role, "store": ctx.store, "cap": ctx.cap,
                "days": [keys.dtype.str, len(keys), hashlib.sha256(np.ascontiguousarray(keys)).hexdigest()],
                "stocks": sorted([f["partition"], f["sha256"]] for f in self._files),
                "lookahead_bands": ctx.settings["lookahead_bands"], "engine": [ENGINE, GROUPS_ENGINE],
                "sandbox": self._sandbox, "limits": ctx.runner.config.limits.as_dict(), "machine": _machine()}

    def read(self, definition: dict) -> np.ndarray | None:
        """The group's number for each day, or None when it has to be worked out."""
        name = self._name(definition)
        daily = None if name is None else self._kept(name)
        return daily if daily is not None and self._files_hold else None

    def write(self, definition: dict, daily: np.ndarray) -> None:
        """Keep what `compute` in engine/stock_groups.py gave: it has passed the look-ahead check, on files that matched
        their checksums. Whole, or not at all."""
        name = self._name(definition)
        if name is None or not _same_sandbox(self._ctx, self._sandbox):
            return
        with contextlib.suppress(OSError):
            self._folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            content = _sealed(self._folder / name, daily, self._type)
            with _held(self._folder):             # one at a time, so that all of them together never pass the limit
                if self._kept(name) is None and self._make_room(len(content)):
                    _write_sealed(self._folder / name, content)

    def _kept(self, name: str) -> np.ndarray | None:
        daily = _read_sealed(self._folder / name, self._shape, self._type)
        if daily is not None:
            with contextlib.suppress(OSError):
                os.utime(self._folder / name)     # last used now: see `_make_room`
        return daily

    def _name(self, definition: dict) -> str | None:
        """The file of this group's series, or None when it may not be kept."""
        if self._rests_on is None or not _repeats(definition["code"]):
            return None
        return sha256_hex(canonical_json(dict(self._rests_on, group=definition)))

    @functools.cached_property
    def _files_hold(self) -> bool:
        """Whether the year files are what the index says, which working a series out would find too. Looked at once for
        all the groups that are read together."""
        try:
            return all(self._storage.holds(f["key"], f["sha256"]) for f in self._files)
        except Exception:  # noqa: BLE001 - a file that cannot be read stops the working out too
            return False

    def _make_room(self, size: int) -> bool:
        """Remove the series unused for longest until one of `size` bytes fits. False when none ever would."""
        room = int(min(self._limit, self._ctx.inst.cache_limit_bytes * GROUPS_SHARE)) - size
        if room < 0:
            return False
        with os.scandir(self._folder) as listing:
            files = sorted(((s := f.stat(follow_symlinks=False)).st_mtime_ns, f.name, s.st_size) for f in listing)
        room -= sum(held for *_, held in files)
        for _, name, held in files:
            if room >= 0:
                break
            (self._folder / name).unlink()
            room += held
        return True


class KeptOrders(KeptGroups):
    """The kept orders of scores of single stocks. `shape`: that of the order of any score on these days, whose columns
    are the stocks that were members in them."""

    def __init__(self, ctx: RunContext, keys: np.ndarray, shape: tuple[int, int]):
        super().__init__(ctx, keys)
        self._shape, self._limit, self._type = shape, ORDERS_LIMIT, np.uint8
        self._folder = ctx.inst.cache_dir / ORDERS_FOLDER


# ---------- what they use ----------

def _year_files(ctx: RunContext, storage: Storage) -> list[dict] | None:
    """What the store's index says of every year of the stock table, or None when it is not the index the run
    started with."""
    index, digest = load_index_document(storage)
    if digest != ctx.record["measured_with"]["store_index_sha256"]:
        return None
    return [e for e in index["files"] if e["dataset"] == STOCKS]


def _same_sandbox(ctx: RunContext, sandbox: list) -> bool:
    """Whether the sandbox is still the one a name was made with: without a prepared runtime it is the engine's own
    checkout and packages, which may be updated while a session is open."""
    with contextlib.suppress(OSError, RunnerError, SetupError):
        return runtimes.identity(ctx.runner.config) == sandbox
    return False


def _seal(file: Path, content: bytes) -> bytes:
    return hashlib.sha256(f"{file.parent.name}/{file.name}\n".encode() + content).digest()


def _sealed(file: Path, values: np.ndarray, kind=np.float64) -> bytes:
    """What `file` is to hold: the checksum of its name and content, and the content."""
    out = io.BytesIO()
    np.save(out, np.asarray(values, dtype=kind), allow_pickle=False)
    return _seal(file, out.getvalue()) + out.getvalue()


def _read_sealed(file: Path, shape: tuple[int, ...], kind=np.float64) -> np.ndarray | None:
    try:
        raw = file.read_bytes()
        if raw[:SEAL] != _seal(file, raw[SEAL:]):
            return None
        values = np.load(io.BytesIO(raw[SEAL:]), allow_pickle=False)
    except (OSError, ValueError, EOFError):
        return None
    return values if values.dtype == kind and values.shape == shape else None


def _write_sealed(file: Path, content: bytes) -> None:
    part = file.with_name(f"{uuid.uuid4().hex}.part")
    try:
        part.write_bytes(content)
        os.replace(part, file)
    except OSError:
        with contextlib.suppress(OSError):
            part.unlink()


@contextlib.contextmanager
def _held(folder: Path):
    """Hold the folder's lock."""
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _repeats(code: str) -> bool:
    """Whether the code is bound to give the same on another day. That a signal passed the look-ahead test does not say
    so: the test runs it again at once, and forgives a difference in the tenth digit. What counts is what the code
    calls, imports or writes as a text of its own; a comment, or a variable called `today`, does not."""
    try:
        nodes = list(ast.walk(ast.parse(code)))
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False
    words = set()
    for node in nodes:
        for text in (getattr(node, field, None) for field in ("attr", "name", "module", "value")):
            if isinstance(text, str):
                words.update(part.strip() for part in text.lower().split("."))
    return not words & VARIES


# ---------- what the values of every signal of a run rest on ----------

def _shared(ctx: RunContext, sandbox: list) -> dict:
    parts = [name for name in vars(ctx.whole_data) if name not in SERIES]
    return {"store": ctx.store, "cap": ctx.cap, "data": checksum(ctx.whole_data, parts),
            "sandbox": sandbox, "limits": ctx.runner.config.limits.as_dict(),
            "engine": ENGINE, "machine": _machine()}


def checksum(data: JobData, parts=None) -> str:
    """Of all that a job can be given, or of these `parts`: every column of every table, and everything else JobData holds
    (the funds, the kind of store, the names of the series, ...). What JobData gains later is in it without a change here."""
    digest = hashlib.sha256()
    for name, held in sorted(vars(data).items()):
        if name == "_market" or parts is not None and name not in parts:       # the market is worked out from the rest
            continue
        if not isinstance(held, Mapping):
            digest.update(canonical_json([name, held]))
            continue
        digest.update(canonical_json([name, list(held)]))
        for column, values in held.items():
            values = np.ascontiguousarray(values)
            digest.update(canonical_json([name, column, values.dtype.str, values.shape]))
            digest.update(values)
    return digest.hexdigest()


def _machine() -> list[str]:
    """numpy and its linear algebra choose their routines by what the processor can do, and take some functions from the
    system's C library. Either may show in a last digit."""
    first = Path("/proc/cpuinfo").read_text().split("\n\n")[0].splitlines()
    told_by = ("vendor_id", "cpu family", "model", "model name", "stepping", "flags")
    return [os.confstr("CS_GNU_LIBC_VERSION"), *(line for line in first if line.split("\t")[0] in told_by)]
