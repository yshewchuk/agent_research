"""Copies of the ledger in the instance's storage, beside the data (docs/ledger-copies.md).

    ledger_copies/<mark>-<time>.tar.gz   the packed folders
    ledger_copies/<mark>-<time>.json     its size and checksum, written once it has been read back and found the same

A packed file without that note does not count as a copy. The mark is the instance's own, so instances that share a
storage leave each other's copies alone. The packing holds the ledger's shared lock: no write is half done in a copy,
and an agent's write waits until the packing is over, not the upload.
"""
from __future__ import annotations

import json
import re
import secrets
import tarfile
from contextlib import nullcontext, suppress
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .cache import Cache
from .config import ConfigError, Instance, resolve_instance
from .ledger import read_ledger
from .storage import LocalStorage, Storage, StorageError, open_storage
from .util import pretty_json, sha256_hex

FOLDER = "ledger_copies"            # in the lake folder, the only one the engine's credentials reach
DEFAULTS = {"folders": ["ledger"], "keep_daily": 14, "keep_monthly": 12}
_STAMP = "%Y%m%dT%H%M%SZ"
_PACKED = re.compile(FOLDER + r"/(([0-9a-f]{12})-(\d{8}T\d{6}Z))\.tar\.gz")


class CopyError(StorageError):
    pass


@dataclass(frozen=True)
class Copy:
    mark: str
    made: datetime
    checked: bool = True

    @property
    def name(self) -> str:
        return f"{self.mark}-{self.made.strftime(_STAMP)}"

    @property
    def packed(self) -> str:
        return f"{FOLDER}/{self.name}.tar.gz"

    @property
    def note(self) -> str:
        return f"{FOLDER}/{self.name}.json"

    @property
    def when(self) -> str:
        return f"{self.made:%Y-%m-%d %H:%M} UTC"


def settings(inst: Instance) -> dict:
    """`ledger_copies` in config/storage.yaml, checked."""
    given = inst.load_config("storage").get("ledger_copies") or {}
    if not isinstance(given, dict):
        raise ConfigError("ledger_copies in config/storage.yaml must be a mapping")
    found = {**DEFAULTS, **given}
    folders = found["folders"]
    if not isinstance(folders, list) or "ledger" not in folders or len(set(map(str, folders))) != len(folders):
        raise ConfigError("ledger_copies.folders in config/storage.yaml must be a list of folders, each once, with ledger among them")
    never = [d.resolve() for d in (inst.secrets_dir, inst.cache_dir, inst.path / "lake")]
    for name in folders:
        # one plain name, so neither `.env` nor a way out of the instance; a link is judged by where it leads
        plain = isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name)
        path = (inst.path / name).resolve() if plain else inst.path
        if str(name).lower() in ("secrets", "cache", "lake") or inst.path not in path.parents or _overlaps(path, never):
            raise ConfigError(f"ledger_copies.folders in config/storage.yaml: {name!r} cannot be copied. Name folders that lie "
                              "in the instance, never its secrets, .env, cache or lake")
    for key in ("keep_daily", "keep_monthly"):
        if type(found[key]) is not int or found[key] < 0:
            raise ConfigError(f"ledger_copies.{key} in config/storage.yaml must be a whole number, 0 or more")
    return found


def _overlaps(path: Path, others: list[Path]) -> bool:
    return any(path == o or o in path.parents or path in o.parents for o in others)


def own_mark(inst: Instance, create: bool = False) -> str | None:
    """The instance's mark, or None before its first copy. Its random part is kept in config/copies_mark. The path
    is worked in, so that a duplicate made of the whole folder has another mark."""
    f = inst.config_dir / "copies_mark"
    if create and not f.exists():
        f.write_text(secrets.token_hex(16) + "\n")
    return sha256_hex(f"{f.read_text().strip()}\n{inst.path}".encode())[:12] if f.exists() else None


def copies(storage: Storage, mark: str | None = None) -> list[Copy]:
    """The copies in the storage, or only those of one instance, the oldest first. Any other file is passed over."""
    keys, found = set(storage.list(FOLDER)), []
    for key in keys:
        m = _PACKED.fullmatch(key)
        if m and mark in (None, m[2]):
            with suppress(ValueError):          # digits that are no date: not a copy
                made = datetime.strptime(m[3], _STAMP).replace(tzinfo=timezone.utc)
                found.append(Copy(m[2], made, f"{FOLDER}/{m[1]}.json" in keys))
    return sorted(found, key=lambda c: (c.made, c.mark))


def _own(inst: Instance, storage: Storage) -> list[Copy]:
    mark = own_mark(inst)
    return copies(storage, mark) if mark else []


def own_good(inst: Instance, storage: Storage) -> list[Copy]:
    """This instance's copies that count, the oldest first: those with a note that can be read."""
    good = []
    for c in _own(inst, storage):
        with suppress(CopyError):
            if c.checked and _read_note(storage, c):
                good.append(c)
    return good


def _pack(inst: Instance, folders: list[str], dest: Path) -> int:
    """Pack the folders into one file, a file at a time. Returns the number of files."""
    files = 0

    def wanted(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        nonlocal files
        # Only a writer has a use for git's lock files. One found while nobody can write was left by a killed one.
        if not (info.isdir() or info.isfile() or info.islnk()) or ("/.git/" in info.name and info.name.endswith(".lock")):
            return None
        files += not info.isdir()
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        info.mtime = int(info.mtime)            # a fraction costs a second header for every file
        return info

    with tarfile.open(dest, "w:gz", compresslevel=1) as tar:
        for name in folders:
            with read_ledger(inst.ledger_dir) if name == "ledger" else nullcontext():
                tar.add((inst.path / name).resolve(), arcname=name, filter=wanted)
    return files


def make(inst: Instance, storage: Storage, at: datetime) -> Copy:
    """Pack the folders, store the file, read it back and note it as good. Call it with the instance's lock held."""
    if inst.load_config("instance").get("trial_copy_of"):
        raise ConfigError("this instance is a trial copy that shares its storage with another instance; its ledger is not copied there")
    folders = settings(inst)["folders"]
    if isinstance(storage, LocalStorage) and _overlaps(storage.root, [(inst.path / name).resolve() for name in folders]):
        raise ConfigError("ledger_copies.folders in config/storage.yaml names the lake; copies hold no market data")
    copy = Copy(own_mark(inst, create=True), at.astimezone(timezone.utc).replace(microsecond=0))
    while storage.exists(copy.packed) or storage.exists(copy.note):       # never write over a copy
        copy = Copy(copy.mark, copy.made + timedelta(seconds=1))
    for left in inst.cache_dir.glob("ledger-copy-*"):                     # by a copy that was killed
        Cache.remove(left)
    work = Cache(inst).new_workdir("ledger-copy")
    try:
        files = _pack(inst, folders, work / "packed")
        sha, size = storage.put_large(copy.packed, work / "packed")
    finally:
        Cache.remove(work)
    try:
        storage.put(copy.note, pretty_json({"sha256": sha, "size": size, "files": files, "folders": folders}))
    except BaseException:                       # it may be there all the same, and wrong
        with suppress(Exception):
            storage.delete(copy.note)
        raise
    return copy


def tidy(inst: Instance, storage: Storage) -> int:
    """Remove this instance's older copies: all but the newest good one of each of the last days and months that have
    one. What does not count goes too, once a good copy has followed it. Returns how many were removed."""
    kept, own, good = settings(inst), _own(inst, storage), own_good(inst, storage)
    if not good:
        return 0
    keep = {good[-1]}
    for period, number in (("%Y-%m-%d", kept["keep_daily"]), ("%Y-%m", kept["keep_monthly"])):
        newest = list({c.made.strftime(period): c for c in good}.values())
        keep.update(newest[max(0, len(newest) - number):])
    gone = [c for c in own if c not in keep and c.made < good[-1].made]
    for c in gone:
        _remove(storage, c)
    return len(gone)


def _remove(storage: Storage, copy: Copy) -> None:
    if copy.checked:
        storage.delete(copy.note)               # first, so that no note is left without its file
    storage.delete(copy.packed)


def remove_own(inst: Instance, storage: Storage) -> int:
    """Remove every copy of this instance, the newest too. Only `research purge-data --ledger-copies` does."""
    own = _own(inst, storage)
    for c in own:
        _remove(storage, c)
    return len(own)


def _read_note(storage: Storage, copy: Copy) -> dict:
    try:
        note = json.loads(storage.get(copy.note))
        return {"sha256": str(note["sha256"]), "size": int(note["size"]), "files": int(note["files"])}
    except (ValueError, KeyError, TypeError) as e:
        raise CopyError(f"the note of {copy.name} cannot be read") from e


def unpack(inst: Instance, storage: Storage, name: str, folder: str | Path) -> tuple[Path, int]:
    """Unpack a copy of any instance into an empty folder, or a new one. Returns the folder and the number of files.

    All the work is done in `.unpacking` inside that folder. Only one call can create it, so it claims the folder."""
    target = Path(folder).expanduser().resolve()
    refused = CopyError(f"{target} is not an empty folder; nothing was unpacked")
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise refused
    if target == inst.path or inst.path in target.parents:
        raise CopyError("name a folder outside the instance; nothing was unpacked")
    copy = next((c for c in copies(storage) if c.name == name and c.checked), None)
    if copy is None:
        raise CopyError(f"no good copy is called {name!r} (research ledger-copies list)")
    note = _read_note(storage, copy)
    created, work, placed = not target.exists(), target / ".unpacking", []
    target.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        work.mkdir(mode=0o700)
    except FileExistsError:
        raise refused from None
    try:
        if list(target.iterdir()) != [work]:    # filled since it was looked at
            raise refused
        if storage.get_large(copy.packed, work / "packed") != (note["sha256"], note["size"]):
            raise CopyError(f"{name} is no longer what was stored: its size or checksum differs; nothing was unpacked")
        with tarfile.open(work / "packed", "r:gz") as tar:
            tar.extractall(work / "files", filter="data")
        for child in sorted((work / "files").iterdir()):
            placed.append(child.rename(target / child.name))
        Cache.remove(work)
    except BaseException:                       # only what was made here, so that a second try is not refused
        for path in (*placed, work):
            Cache.remove(path)
        if created:
            with suppress(OSError):             # somebody else has put something into it
                target.rmdir()
        raise
    return target, note["files"]


def place(storage: Storage) -> str:
    return "on this machine (local storage)" if isinstance(storage, LocalStorage) else "in S3 storage"


def megabytes(size: int) -> str:
    return f"{size / 1e6:,.1f} MB"


def cmd_make(args) -> int:
    inst = resolve_instance(args.instance)
    storage = open_storage(inst)
    try:
        with inst.alone():
            copy = make(inst, storage, datetime.now(timezone.utc))
            note = _read_note(storage, copy)
            print(f"{copy.name}: {note['files']:,} files, {megabytes(note['size'])}, kept {place(storage)}, read back and checked.")
            if gone := tidy(inst, storage):
                print(f"Older copies removed: {gone}.")
    except BlockingIOError:
        raise CopyError("a daily update, another copy or an ingest is at work for this instance; a daily update ends with a copy") from None
    return 0


def cmd_list(args) -> int:
    inst = resolve_instance(args.instance)
    storage = open_storage(inst)
    mark, found = own_mark(inst), copies(storage)
    print(f"Copies {place(storage)}, the oldest first: {len(found)}")
    for c in found:
        what = "not checked: it does not count"
        if c.checked:
            try:
                note = _read_note(storage, c)
                what = f"{note['files']:,} files, {megabytes(note['size'])}"
            except CopyError as e:
                what = str(e)
        print(f"{c.name}  {c.when}  {'this' if c.mark == mark else 'another'} instance  {what}")
    return 0


def cmd_unpack(args) -> int:
    inst = resolve_instance(args.instance)
    folder, files = unpack(inst, open_storage(inst), args.name, args.folder)
    print(f"Unpacked {files:,} files into {folder}. Its ledger is {folder / 'ledger'}; docs/ledger-copies.md says how to go on.")
    return 0


def add_parsers(sub, add_instance) -> None:
    p = sub.add_parser("ledger-copies", help="copies of the ledger in the instance's storage: make, list or unpack one")
    csub = p.add_subparsers(dest="what", required=True)
    c = csub.add_parser("make", help="copy the ledger now, as `research daily` does at its end, and tidy older copies")
    add_instance(c)
    c.set_defaults(func=cmd_make)
    c = csub.add_parser("list", help="every copy in the storage, those of other instances too")
    add_instance(c)
    c.set_defaults(func=cmd_list)
    c = csub.add_parser("unpack", help="unpack a copy into an empty folder outside the instance; it never writes over a ledger")
    add_instance(c)
    c.add_argument("name", help="the copy's name, from the list")
    c.add_argument("folder", help="an empty folder, or one to create")
    c.set_defaults(func=cmd_unpack)
