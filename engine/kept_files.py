"""The files of a remote lake that this machine keeps, so that nothing is fetched twice until it changes.

`open_storage` gives a remote storage a `KeptFiles` under `kept`, and the storage itself asks it at every `get` and hands it
what it `put`s (engine/storage/base.py), so readers need not know of it. A lake on this machine has none, and nor has the
throwaway instance of a trial, which the owner's purge would not reach (trial_copy_of in config/instance.yaml).

Each object of the lake has a folder here under its own key, and in it a file for each version that is kept, named by the
checksum of its content and compared with it at every read. So nothing has to be written down beside the files, and one that
a stopping machine left half written is found out. A file's mtime says when it was kept, its atime when it was last used.

The files hold days that agents may not see. Only root can enter the folder, and no job of the sandbox gets near it.
docs/stock-table.md, "The copies on this machine", says what is removed when.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import time
import uuid
from collections.abc import Callable, Iterable, Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import NamedTuple

from .cache import KEPT_FILES, held
from .util import sha256_hex

LEAST_FREE = 5 * 1024 ** 3               # of the disk, after a file is kept; with less, no more are
UNUSED = timedelta(days=14)              # a file that nobody read for this long goes
IN_USE = timedelta(hours=1)              # an index read this recently may be that of a run that is starting, or of a check
OPEN_FOR = timedelta(days=2)             # a run that started earlier and was never closed is one that a stopped machine left
LOOK_AGAIN = 60.0                        # seconds for which the size of the folder is added up instead of looked at
NEVER = ("raw/external/", "raw/eodhd/intraday_1m/", "raw/eodhd/symbols/", "raw/eodhd/foreign_", "raw/eodhd/bulk/",
         "ledger_copies/")               # what is written once and read once at most
RAW = "raw/"                             # no run reads these: an old version goes at once
INDEX = "/index.json"                    # of a store: names the files that belong together
TIDIED = "tidied"


class _File(NamedTuple):
    path: Path
    key: str
    size: int
    kept: int                            # both in nanoseconds
    used: int


class KeptFiles:
    """The folder. `count` is told how many bytes were read from it and removed from it (engine/downloads.py)."""

    def __init__(self, cache_dir: Path, ledger_dir: Path, limit: int, count: Callable[[str, int], None] = lambda what, size: None):
        self.folder, self.limit, self._runs, self._count = cache_dir / KEPT_FILES, limit, ledger_dir / "runs", count
        self._size, self._looked = 0, -LOOK_AGAIN

    @staticmethod
    def takes(key: str) -> bool:
        return not key.startswith(NEVER)

    def has(self, key: str, sha256: str) -> bool:
        return _is_checksum(sha256) and (self.folder / key / sha256).is_file()

    def read(self, key: str, sha256: str) -> bytes | None:
        """This version of an object, or None. A file that is not what its name says is removed."""
        if not _is_checksum(sha256):                             # an index may say anything, and this becomes a file's name
            return None
        file = self.folder / key / sha256
        try:
            raw = file.read_bytes()
        except OSError:
            return None
        if sha256_hex(raw) != sha256:
            with contextlib.suppress(OSError):
                file.unlink()
            return None
        with contextlib.suppress(OSError):
            os.utime(file, ns=(time.time_ns(), file.stat().st_mtime_ns))
        self._count("read", len(raw))
        return raw

    def get(self, key: str, sha256: str, fetch: Callable[[], bytes]) -> bytes:
        """This version, or else what `fetch` gives, which is kept as the version that it is. One process fetches an object at
        a time: another that needs it waits, and then finds it here."""
        if key.endswith(INDEX):
            self._tidy_now_and_then()
        if (raw := self.read(key, sha256)) is not None:
            return raw
        with self._alone(self.folder / key):
            if (raw := self.read(key, sha256)) is None:
                raw = fetch()
                self.keep(key, sha256_hex(raw), raw)
        return raw

    def keep(self, key: str, sha256: str, raw: bytes) -> None:
        """Whole, or not at all. Where it cannot be kept nothing is lost but the next reader's time."""
        folder = self.folder / key
        part = folder / f"{sha256}.{uuid.uuid4().hex}.part"
        with contextlib.suppress(OSError, ValueError):           # the latter of a run's record that cannot be read
            with self._alone(self.folder):                       # one at a time, so that all together never pass the limit
                self._make(folder)
                if not self._make_room(len(raw)):
                    return
                try:
                    with open(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
                        f.write(raw)
                    os.replace(part, folder / sha256)
                finally:
                    part.unlink(missing_ok=True)
            if key.startswith(RAW):
                for file in folder.iterdir():
                    if file.name != sha256 and file.is_file():
                        self._remove(file)

    def tidy(self) -> int:
        """Remove what nobody needs any more, and give the bytes that are left: versions that a newer one has replaced and
        neither the newest index nor that of an open run names, what was unused for 14 days, and what a stopped machine left
        half written. A build writes its index last, so until then the files of the one before are still the store's."""
        left = 0
        with contextlib.suppress(OSError, ValueError), self._alone(self.folder):
            (self.folder / TIDIED).touch()
            files, now, newest = list(self._files()), time.time_ns(), {}
            for f in files:
                if not f.path.suffix:
                    newest[f.key] = max(newest.get(f.key, 0), f.kept)
            needed = self._needed(files)
            current = self._named(f for f in files if f.key.endswith(INDEX) and f.kept == newest.get(f.key))
            for f in files:
                replaced = not f.path.suffix and f.kept < newest[f.key] and f.path not in current
                if f.path.suffix or f.path not in needed and (replaced or now - f.used > _ns(UNUSED)):
                    self._remove(f.path)
                else:
                    left += f.size
            for folder, _, _ in os.walk(self.folder, topdown=False):
                if folder != str(self.folder):
                    with contextlib.suppress(OSError):           # it holds something
                        os.rmdir(folder)
            self._size, self._looked = left, time.monotonic()
            self._make_room(0)
            left = self._size
        return left

    # ---------- inside ----------

    def _make(self, folder: Path) -> None:
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)

    @contextlib.contextmanager
    def _alone(self, folder: Path) -> Iterator[None]:
        with contextlib.ExitStack() as lock:
            with contextlib.suppress(OSError):                   # without the folder nothing is kept, and every file is fetched
                self._make(folder)
                lock.enter_context(held(folder))
            yield

    def _files(self) -> Iterator[_File]:
        for folder, _, names in os.walk(self.folder):
            for name in names if folder != str(self.folder) else ():
                with contextlib.suppress(OSError):               # removed since it was listed
                    path = Path(folder, name)
                    its = path.stat()
                    yield _File(path, os.path.relpath(folder, self.folder), its.st_size, its.st_mtime_ns, its.st_atime_ns)

    def _needed(self, files: list[_File]) -> set[Path]:
        """What the index of an open run names, or one that was read within the hour: its own file and those of its store."""
        open_runs, now = self._of_open_runs(), time.time_ns()
        return self._named(f for f in files if f.key.endswith(INDEX) and (f.path.name in open_runs or now - f.used < _ns(IN_USE)))

    def _named(self, indexes: Iterable[_File]) -> set[Path]:
        found = set()
        for f in indexes:
            with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
                found |= {f.path, *(self.folder / e["key"] / e["sha256"] for e in json.loads(f.path.read_bytes())["files"])}
        return found

    def _of_open_runs(self) -> set[str]:
        """The checksums of the indexes that open runs started with. Read without the ledger's lock, which the caller may hold."""
        since, found = (datetime.now(timezone.utc) - OPEN_FOR).strftime("%Y-%m-%dT%H:%M:%SZ"), set()
        for file in self._runs.glob("*.json"):
            run = json.loads(file.read_text())
            if run.get("status") == "open" and str(run.get("started")) >= since:
                found.add((run.get("measured_with") or {}).get("store_index_sha256"))
        return found

    def _make_room(self, size: int) -> bool:
        """Remove the files unused for longest until one of `size` bytes fits, but none that an open run may still read.
        False where it does not fit."""
        if size > self.limit or shutil.disk_usage(self.folder).free - size < LEAST_FREE:
            return False
        if time.monotonic() - self._looked > LOOK_AGAIN:
            self._size, self._looked = sum(f.size for f in self._files()), time.monotonic()
        if self._size + size > self.limit:
            files = sorted(self._files(), key=lambda f: f.used)
            self._size, needed = sum(f.size for f in files), self._needed(files)
            for f in files:
                if self._size + size > self.limit and f.path not in needed:
                    self._remove(f.path)
                    self._size -= f.size
        if self._size + size > self.limit:
            return False
        self._size += size
        return True

    def _remove(self, file: Path) -> None:
        with contextlib.suppress(OSError):
            size = file.stat().st_size
            file.unlink()
            self._count("removed", size)

    def _tidy_now_and_then(self) -> None:
        with contextlib.suppress(OSError):
            if time.time() - (self.folder / TIDIED).stat().st_mtime < IN_USE.total_seconds():
                return
        self.tidy()


def _is_checksum(text: str) -> bool:
    return isinstance(text, str) and re.fullmatch("[0-9a-f]{64}", text) is not None


def _ns(span: timedelta) -> int:
    return int(span.total_seconds() * 1e9)
