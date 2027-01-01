"""The files of the stock table that this machine keeps after their first fetch, in the instance's cache.

Every ranking and group test reads the table a year at a time, about 450 MB in all, and every session reads the same
years. Where the lake is on a remote storage, `open_storage` gives the storage a `StockFiles` under `kept`, and the three
functions here read through it: what is kept is read from the disk, and anything else is fetched once and kept. A lake
on this machine is read where it lies, with no second copy, and so is that of a trial's throwaway instance, whose cache
`purge-data` of the instance that owns the lake would not reach.

A file is kept under the checksum that the index gives for it, and is compared with it at every read. The index is
kept too, under its own checksum. A run reads the index it started with, so once its files are here it needs no
connection, and it goes on with the same table when a new version is built.

Only root can enter the folder, no job of the sandbox can read it and no tool tells of it. `research purge-data` removes
it with the rest of the cache: the data licence asks for that.
"""
from __future__ import annotations

import contextlib
import json
import os
import shutil
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .cache import STOCK_FILES, held
from .curated import index_key, load_index_document
from .stock_table import DATASET
from .storage import Storage
from .util import sha256_hex

LIMIT = 2 * 1024 ** 3                    # bytes of the whole folder. It is no part of `cache_limit_mb`
LEAST_FREE = 5 * 1024 ** 3               # of the disk, after a file is kept; with less, no more are
OPEN_FOR = timedelta(days=2)             # a run that started earlier and was never closed is one that a stopped machine left
INDEX, YEAR, PART = ".json", ".parquet", ".part"


def _kept(storage: Storage) -> "StockFiles | None":
    return getattr(storage, "kept", None)               # a made-up market's lake in memory is no `Storage`


def index_of(storage: Storage, sha256: str) -> dict:
    """The store's index with this checksum. ValueError where the store has another one by now and this one is not kept."""
    if (kept := _kept(storage)) is not None:
        return json.loads(kept.get(sha256 + INDEX, lambda: storage.get(index_key())))
    index, now = load_index_document(storage)
    if now != sha256:
        raise ValueError("the store changed")
    return index


def keep_index(storage: Storage, raw: bytes) -> None:
    """Keep the index that a run starts with, so that the run can go on with its table after a new version is built."""
    if (kept := _kept(storage)) is not None and any(e["dataset"] == DATASET for e in json.loads(raw)["files"]):
        kept.get(sha256_hex(raw) + INDEX, lambda: raw)


def read_year(storage: Storage, entry: dict) -> bytes:
    """The file of this entry of the index. ValueError where the store has another one by now and this one is not kept."""
    if (kept := _kept(storage)) is not None:
        return kept.get(entry["sha256"] + YEAR, lambda: storage.get(entry["key"]))
    raw = storage.get(entry["key"])
    if sha256_hex(raw) != entry["sha256"]:
        raise ValueError("the stock table changed")
    return raw


def year_holds(storage: Storage, entry: dict) -> bool:
    """Whether `read_year` would find the file that the index names."""
    if (kept := _kept(storage)) is not None and kept.read(entry["sha256"] + YEAR) is not None:
        return True
    return storage.holds(entry["key"], entry["sha256"])


class StockFiles:
    """The folder. A file's name is the checksum of its content and what kind of file it is."""

    def __init__(self, cache_dir: Path, ledger_dir: Path):
        self.folder, self._runs = cache_dir / STOCK_FILES, ledger_dir / "runs"

    def read(self, name: str) -> bytes | None:
        """What is kept under this name, or None. A file that is not what its name says is removed."""
        file = self.folder / name
        try:
            raw = file.read_bytes()
        except OSError:
            return None
        with contextlib.suppress(OSError):
            if sha256_hex(raw) == file.stem:
                os.utime(file)                     # last used now: see `_make_room`
                return raw
            file.unlink()
        return None

    def get(self, name: str, fetch: Callable[[], bytes]) -> bytes:
        """What is kept under this name, or else what `fetch` gives, which is kept. ValueError where that is not what the
        name says. One session fetches at a time: another that needs the same file waits, and then finds it here."""
        if (raw := self.read(name)) is not None:
            return raw
        with self._alone():
            if (raw := self.read(name)) is None:
                raw = fetch()
                if sha256_hex(raw) != Path(name).stem:
                    raise ValueError("the store changed")
                self._keep(name, raw)
        return raw

    @contextlib.contextmanager
    def _alone(self) -> Iterator[None]:
        with contextlib.ExitStack() as lock:
            with contextlib.suppress(OSError):     # without the folder nothing is kept, and every file is fetched
                self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
                lock.enter_context(held(self.folder))
            yield

    def _keep(self, name: str, raw: bytes) -> None:
        """Whole, or not at all. Where it cannot be kept nothing is lost but the next call's time."""
        part = self.folder / (name + PART)
        with contextlib.suppress(OSError, ValueError):
            for left in self.folder.glob("*" + PART):           # by a machine that stopped: only one session writes at a time
                left.unlink()
            if not self._make_room(len(raw)):
                return
            try:
                with open(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
                    f.write(raw)
                    f.flush()
                    os.fsync(f.fileno())           # or a machine that stops could leave the name without the content
                os.replace(part, self.folder / name)
            finally:
                part.unlink(missing_ok=True)
            if name.endswith(INDEX):
                self._remove_old(name)

    def _make_room(self, size: int) -> bool:
        """Remove the files unused for longest until one of `size` bytes fits, but none that an open run may still read.
        False where it does not fit."""
        if shutil.disk_usage(self.folder).free - size < LEAST_FREE:
            return False
        files = sorted(((s := f.stat()).st_mtime_ns, f, s.st_size) for f in self.folder.iterdir())
        room = LIMIT - size - sum(held for *_, held in files)
        if room < 0:
            needed = self._named(self._of_open_runs())
            for _, file, held in files:
                if room < 0 and file.name not in needed:
                    file.unlink()
                    room += held
        return room >= 0

    def _remove_old(self, newest: str) -> None:
        """The table has a new version, whose index is `newest`: what neither it nor an open run names goes."""
        needed = self._named({newest, *self._of_open_runs()})
        for file in self.folder.iterdir():
            if file.name not in needed:
                file.unlink()

    def _named(self, indexes: set[str]) -> set[str]:
        """These indexes, as far as they are kept, and the files they name. A run whose index is not kept has read nothing here."""
        found = set()
        for name in indexes:
            if (raw := self.read(name)) is not None:
                found |= {name, *(e["sha256"] + YEAR for e in json.loads(raw)["files"])}
        return found

    def _of_open_runs(self) -> set[str]:
        """The indexes that open runs started with. Read without the ledger's lock, which the caller may hold."""
        since, found = (datetime.now(timezone.utc) - OPEN_FOR).strftime("%Y-%m-%dT%H:%M:%SZ"), set()
        for file in self._runs.glob("*.json"):
            run = json.loads(file.read_text())
            if run.get("status") == "open" and str(run.get("started")) >= since:
                found.add(f"{(run.get('measured_with') or {}).get('store_index_sha256')}{INDEX}")
        return found
