"""The instance's local cache: staging area and size limit. Never the only copy of data."""
from __future__ import annotations

import os
import shutil
import threading
import uuid
from pathlib import Path

from .config import Instance
from .storage import Storage


class CacheLimitExceeded(Exception):
    pass


def dir_size(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for dirpath, _d, files in os.walk(path):
        for f in files:
            fp = Path(dirpath) / f
            try:
                if not fp.is_symlink():
                    total += fp.stat().st_size
            except OSError:
                pass
    return total


class Cache:
    def __init__(self, inst: Instance):
        self.dir = inst.cache_dir
        self.limit = inst.cache_limit_bytes
        self.dir.mkdir(exist_ok=True)
        self._lock = threading.Lock()

    def size(self) -> int:
        return dir_size(self.dir)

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
