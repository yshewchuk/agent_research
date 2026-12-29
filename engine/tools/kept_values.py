"""The values of registered signals, kept between sessions in the instance's cache/signal_values/.

Every new signal is compared with those registered before it, so a session needs the values of all of them on its own
data. Each is a job in the sandbox, and from one session to the next only the few new signals differ.

A kept value is used only where a new job is bound to give the same. It lies under checksums of everything the job is
given and run with: a folder for what the signals of a session share (`_shared`), and a file for what is the signal's
own (`_own`). When any of it changes, so does the name, and nothing is found under it. The run's cap is part of it, and
so is every number of the data behind it, so two caps never share a value. A file begins with a checksum of its name and
its content: one that is damaged, or lies where it does not belong, is worked out again.

A signal whose code fails is not kept, so the next session tries it again. Nor is one that reads the clock or draws
random numbers (`_repeats`): another day may give it other values. Only root can enter the folder, no tool
offers what is in it, and `research purge-data` empties it with the rest of the cache.
"""
from __future__ import annotations

import ast
import contextlib
import functools
import hashlib
import io
import os
import shutil
import uuid
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .. import runtimes
from ..cache import dir_size
from ..curated import load_index_document
from ..runner import ENGINE_SIDE, SANDBOX_FILES, JobData, RunnerError, _contents
from ..runner_setup import SetupError
from ..runs import RunContext
from ..stock_groups import GroupError
from ..stock_table import DATASET as STOCKS
from ..storage import open_storage
from ..util import canonical_json, sha256_hex

FOLDER = "signal_values"
OTHERS = 3                # folders that stay beside a new one: finders and developers, on daily and on five-minute bars
OTHERS_SHARE = 0.25       # of `cache_limit_mb`, what those may take together
SEAL = 32                 # bytes of the checksum a file begins with
VARIES = {"now", "today", "utcnow", "random", "sample", "samples"}     # how allowed code reaches the clock or chance
# the engine's code between the tables and the sandbox, by content. Read once, like the rest of the code
ENGINE = [ENGINE_SIDE, SANDBOX_FILES, _contents(Path(__file__), Path(__file__).parent.parent / "stock_groups.py")]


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

    def _unchanged(self) -> bool:
        """Whether the sandbox is still the one the folder is named by: without a prepared runtime it is the engine's
        own checkout and packages, which may be updated while a session is open."""
        with contextlib.suppress(OSError, RunnerError, SetupError):
            return runtimes.identity(self._ctx.runner.config) == self._sandbox
        return False

    def _work_out(self, card, group, code) -> np.ndarray | None:
        ctx = self._ctx
        try:
            data = ctx.signal_data(card)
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
            index, digest = load_index_document(open_storage(self._ctx.inst))
        except Exception:  # noqa: BLE001 - whatever is wrong with the store, as in engine/stock_groups.py
            return None
        if digest != self._ctx.record["measured_with"]["store_index_sha256"]:
            return None
        last = f"year={str(self._ctx.cap)[:4]}"
        return [[e["partition"], e["sha256"]] for e in index["files"] if e["dataset"] == STOCKS and e["partition"] <= last]

    # ---------- files ----------

    def _seal(self, name: str, content: bytes) -> bytes:
        return hashlib.sha256(f"{self._folder.name}/{name}\n".encode() + content).digest()

    def _read(self, name: str | None, shape: tuple[int, ...]) -> np.ndarray | None:
        if name is None:
            return None
        try:
            raw = (self._folder / name).read_bytes()
            if raw[:SEAL] != self._seal(name, raw[SEAL:]):
                return None
            values = np.load(io.BytesIO(raw[SEAL:]), allow_pickle=False)
        except (OSError, ValueError, EOFError):
            return None
        return values if values.dtype == np.float64 and values.shape == shape else None

    def _write(self, name: str | None, values: np.ndarray) -> None:
        """Whole, or not at all. Where it cannot be written nothing is lost but the next session's time."""
        if name is None or not self._unchanged():
            return
        out = io.BytesIO()
        np.save(out, np.asarray(values, dtype=np.float64), allow_pickle=False)
        content = out.getvalue()
        part = self._folder / f"{uuid.uuid4().hex}.part"
        try:
            self._make_folder()
            part.write_bytes(self._seal(name, content) + content)
            os.replace(part, self._folder / name)
        except OSError:
            with contextlib.suppress(OSError):
                part.unlink()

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
    return {"store": ctx.store, "cap": ctx.cap, "data": checksum(ctx.data),
            "sandbox": sandbox, "limits": ctx.runner.config.limits.as_dict(),
            "engine": ENGINE, "machine": _machine()}


def checksum(data: JobData) -> str:
    """Of all that a job can be given: every column of every table, and everything else JobData holds (the funds, the
    kind of store, the names of the series, ...). What JobData gains later is in it without a change here."""
    digest = hashlib.sha256()
    for name, held in sorted(vars(data).items()):
        if name == "_market":                     # worked out from the rest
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
