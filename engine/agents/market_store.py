"""Built markets, kept from one benchmark to the next.

    <store>/about.txt          what the folder is and how to empty it
    <store>/<key>/market.json  what the market was made from, what the bench keeps of it, and every file's checksum
                  <part>/      `instance`, whose lake holds the market, without the agents' texts; `no-series`, the same
                               without series; `private`, the answers
    <store>/locks/<key>        held while a market is built, checked or copied
    <store>/unfinished-*/      one being built. Never used

**The key** is a checksum of all that decides a market: suite, seed, sizes and settings, the whole engine, the settings
the templates bring, the pinned packages, and the interpreter, packages and processor in use. Fewer of the engine's
files would do for some suites, but a market's code reaches most of them, and what is left out cannot be shown to be
all that may be. So a market made by other code is never found. The agents' role and assignment texts decide nothing of
a market. They are not kept: each copy gets those of the present templates.

**A benchmark works on a copy.** Each file is compared with its checksum as it is copied. If one differs, is missing or
does not belong there, the stored market is thrown away and built again, and the benchmark says so. A market is built
beside its place, in a process that read the engine after the key was taken, and moved there once it is complete and the
engine is still the same. Two benchmarks that want one market at the same moment wait for each other by the lock, which
the system frees when its holder ends, however it ends.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import platform
import resource
import shutil
import sys
import tempfile
import time
from collections.abc import Callable
from functools import lru_cache
from importlib import metadata
from pathlib import Path

from .. import instance as instances
from . import AgentError
from .settings import check_outside

FORMAT = 1
ABOUT, MARKET, LOCKS, UNFINISHED, PRIVATE = "about.txt", "market.json", "locks", "unfinished-", "private"
ABOUT_TEXT = """Markets built for `research agent bench`, kept to be used again (docs/bench.md, "Built markets are kept").
They hold answers: keep this folder from the agents. To empty it, delete it while no benchmark is building its markets.
Whatever is missing is built again.
"""


# ---------- what decides a market ----------

def code_digest() -> str:
    """SHA-256 of the engine, the settings of the templates and the pinned packages, as the files stand now."""
    engine, templates = Path(__file__).resolve().parents[1], instances.TEMPLATES
    files = {f"engine/{f.relative_to(engine)}": f for f in engine.rglob("*") if "__pycache__" not in f.parts and "_templates" not in f.parts}
    files |= {f"templates/{at}": f for f in templates.rglob("*")
              if (at := f.relative_to(templates)).parts[0] not in instances.TEXT_FOLDERS}
    files["uv.lock"] = instances.REPO_ROOT / "uv.lock"
    h = hashlib.sha256()
    for name, f in sorted(files.items()):
        if f.is_file():
            data = f.read_bytes()
            h.update(f"{name}:{len(data)}:".encode() + data)
    return h.hexdigest()


@lru_cache(maxsize=1)
def _machine() -> list:
    """Another interpreter, package or processor may round a sum differently."""
    processor = platform.processor()
    with contextlib.suppress(OSError):
        processor = next((x for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith("model name")), processor)
    return [sys.version, platform.machine(), processor, sorted({f"{d.name}=={d.version}" for d in metadata.distributions()})]


def key_of(about: dict, code: str) -> str:
    return hashlib.sha256(json.dumps([FORMAT, about, code, _machine()], sort_keys=True).encode()).hexdigest()[:32]


# ---------- the store ----------

class Damaged(Exception):
    """A stored market is not as it was built."""


def open_store(folder: str | Path, apart: list[Path]) -> Path:
    """The store's folder, made if it is not there. It must lie apart from the folders named."""
    folder = check_outside(Path(folder), None, "the market store")
    for other in apart:
        if folder == other or folder in other.parents or other in folder.parents:
            raise AgentError(f"the market store {folder} and {other} must lie apart")
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    if any(folder.iterdir()) and not (folder / ABOUT).is_file():
        raise AgentError(f"{folder} is not a market store: name a new or empty folder with --market-store")
    if folder.stat().st_uid != os.getuid():
        raise AgentError(f"the market store {folder} belongs to another user")
    os.chmod(folder, 0o700)
    if not (folder / ABOUT).is_file():
        (folder / ABOUT).write_text(ABOUT_TEXT)
    (folder / LOCKS).mkdir(exist_ok=True, mode=0o700)
    for left in folder.glob(f"{UNFINISHED}*"):                     # of a benchmark that was cut off, unless its lock is held
        with contextlib.suppress(BlockingIOError), _alone(folder, left.name.split("-")[1], fcntl.LOCK_NB):
            shutil.rmtree(left, ignore_errors=True)
    return folder


@contextlib.contextmanager
def _alone(store: Path, key: str, how: int = 0):
    with open(os.open(store / LOCKS / key, os.O_CREAT | os.O_RDWR, 0o600), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | how)
        yield


def _sum(doc: dict) -> str:
    return hashlib.sha256(json.dumps({k: v for k, v in doc.items() if k != "sha256"}, sort_keys=True).encode()).hexdigest()


def _inside(entry: Path) -> dict[str, Path]:
    return {str(p.relative_to(entry)): p for p in entry.rglob("*") if p != entry / MARKET}


def _contents(entry: Path) -> tuple[dict, dict]:
    """({file: [checksum, mode]}, {folder: mode}) of a market as it was just built."""
    files, folders = {}, {}
    for name, p in _inside(entry).items():
        mode = p.lstat().st_mode & 0o777
        if p.is_symlink():
            raise AgentError(f"a built market holds a link: {name}")
        if p.is_dir():
            folders[name] = mode
        else:
            files[name] = [hashlib.sha256(p.read_bytes()).hexdigest(), mode]
    return files, folders


def _copy(entry: Path, targets: dict[str, Path]) -> dict:
    """Copy the parts of a stored market that `targets` names, and return what the bench keeps of the market. Every
    file of the market is checked, whether it is wanted or not."""
    try:
        doc = json.loads((entry / MARKET).read_text(encoding="utf-8"))
        sound = doc["sha256"] == _sum(doc)
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise Damaged(f"{MARKET} cannot be read: {type(e).__name__}") from None
    if not sound:
        raise Damaged(f"{MARKET} was changed")
    if odd := set(_inside(entry)) ^ {*doc["files"], *doc["folders"]}:
        raise Damaged(f"{min(odd)} is missing or does not belong there")

    def place(name: str) -> Path | None:
        part, _, rest = name.partition("/")
        return targets[part] / rest if part in targets else None

    for name in sorted(doc["folders"]):
        if to := place(name):
            to.mkdir(parents=True, exist_ok=True, mode=0o700)
    for name, (sha, mode) in doc["files"].items():
        try:
            data = (entry / name).read_bytes()
        except OSError as e:
            raise Damaged(f"{name} cannot be read: {type(e).__name__}") from None
        if hashlib.sha256(data).hexdigest() != sha:
            raise Damaged(f"{name} was changed")
        if to := place(name):
            with open(os.open(to, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600), "wb") as fh:
                fh.write(data)
            os.chmod(to, mode)
    for name, mode in sorted(doc["folders"].items(), reverse=True):          # last: it may forbid writing
        if to := place(name):
            os.chmod(to, mode)
    for part, to in targets.items():
        if part != PRIVATE:
            for texts in instances.TEXT_FOLDERS:
                shutil.copytree(instances.TEMPLATES / texts, to / texts)
    return doc["facts"]


def _facts(facts: dict) -> dict:
    return json.loads(json.dumps(facts))                  # the same whether the market was kept or not


def _keep(store: Path, about: dict, code: str, build: Callable) -> None:
    """Build a market beside its place and move it there. The caller holds its lock."""
    key = key_of(about, code)
    shutil.rmtree(store / key, ignore_errors=True)
    work = Path(tempfile.mkdtemp(prefix=f"{UNFINISHED}{key}-", dir=store))
    try:
        facts = _facts(build(about, {part: work / part for part in about["parts"]}))
        for part in about["parts"]:
            if part != PRIVATE:
                for texts in instances.TEXT_FOLDERS:
                    shutil.rmtree(work / part / texts)
        files, folders = _contents(work)
        doc = {"about": about, "facts": facts, "files": files, "folders": folders}
        with open(work / MARKET, "w", encoding="utf-8") as fh:
            json.dump({**doc, "sha256": _sum(doc)}, fh)
        if code_digest() != code:
            raise AgentError("the engine's files changed while a market was built: start the benchmark again")
        os.rename(work, store / key)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def held(store: Path | None, about: dict, code: str, targets: dict[str, Path]) -> tuple[dict | None, str]:
    """(what the bench keeps of a stored market, now copied to `targets`, or None when there is no sound one; why)."""
    key = key_of(about, code)
    if store is None or not (store / key).exists():
        return None, ""
    with _alone(store, key):
        try:
            facts = _copy(store / key, targets)
            os.utime(store / key)                          # when it was last used
            return facts, "taken from the store"
        except Damaged as e:
            for half in targets.values():
                shutil.rmtree(half, ignore_errors=True)
            shutil.rmtree(store / key, ignore_errors=True)
            return None, f"the stored one was damaged ({e}), so it was built again; "


def make(store: Path | None, about: dict, code: str, targets: dict[str, Path], build: Callable, why: str = "") -> tuple[dict, str]:
    """Build a market, keep it in the store if there is one, and put the parts wanted in `targets`. If another benchmark
    built it meanwhile, that one is taken. `build(about, targets)` writes the parts it is given and returns facts."""
    begun = time.monotonic()
    if store is None:
        facts = _facts(build(about, targets))
    else:
        key = key_of(about, code)
        with _alone(store, key):
            if not (store / key).exists():
                _keep(store, about, code, build)
                key = None
        facts, bad = held(store, about, code, targets)
        if facts is None:
            raise AgentError(f"a market was damaged in the store as soon as it was built: {bad}")
        if key is not None:
            return facts, why + "built meanwhile by another benchmark and taken from the store"
    used = max(resource.getrusage(who).ru_maxrss for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)) // 1024
    return facts, f"{why}built in {time.monotonic() - begun:.0f} s, {used} MB at most in its process"
