"""The instance's local cache: staging area and size limit. Never the only copy of data."""
from __future__ import annotations

import contextlib
import fcntl
import os
import shutil
import threading
import uuid
from pathlib import Path

from .config import Instance
from .storage import Storage


KEPT_FILES = "kept_files"              # has a limit of its own, and is no part of the cache's (engine/kept_files.py)


class CacheLimitExceeded(Exception):
    pass


def dir_size(path: Path, but: Path | None = None) -> int:
    """The bytes of every file under `path`, links left out, and the folder `but`. Asked for each file of a working copy, so it is kept quick:
    the cache holds thousands of small files (tools/kept_values.py)."""
    total, folders, leave = 0, [str(path)], str(but)
    while folders:
        with contextlib.suppress(OSError):
            with os.scandir(folders.pop()) as listing:
                for entry in listing:
                    with contextlib.suppress(OSError):              # removed since it was listed
                        if entry.is_dir(follow_symlinks=False):
                            if entry.path != leave:
                                folders.append(entry.path)
                        elif not entry.is_symlink():
                            total += entry.stat().st_size
    return total


@contextlib.contextmanager
def held(folder: Path):
    """Hold the folder's lock."""
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


class Cache:
    def __init__(self, inst: Instance):
        self.dir = inst.cache_dir
        self.limit = inst.cache_limit_bytes
        self.dir.mkdir(exist_ok=True)
        self._lock = threading.Lock()

    def size(self) -> int:
        return dir_size(self.dir, self.dir / KEPT_FILES)

    def check(self, extra: int = 0) -> None:
        if self.size() + extra > self.limit:
            raise CacheLimitExceeded(
                f"cache would exceed its limit of {self.limit} bytes (cache_limit_mb in config/data.yaml)"
            )

    def stage_and_upload(self, storage: Storage, key: str, data: bytes) -> str:
        """Stage in the cache, upload with verification, then delete the staged copy."""
        staging = self.dir / "staging"
        staged = staging / f"{uuid.uuid4().hex}.part"
        try:
            with self._lock:  # the capacity check and the write are one step; uploads run in parallel
                self.check(len(data))
                staging.mkdir(exist_ok=True)
                staged.write_bytes(data)
            return storage.put_file(key, staged)
        finally:
            staged.unlink(missing_ok=True)

    def cleanup_staging(self) -> None:
        try:
            (self.dir / "staging").rmdir()
        except OSError:
            pass

    def new_workdir(self, prefix: str = "workingcopy") -> Path:
        d = self.dir / f"{prefix}-{uuid.uuid4().hex[:12]}"
        d.mkdir(parents=True)
        return d

    @staticmethod
    def remove(path: Path) -> None:
        shutil.rmtree(path, ignore_errors=True)
