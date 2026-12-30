"""Local-folder backend."""
from __future__ import annotations

import hashlib
import os
import shutil
import uuid
from pathlib import Path

from .base import ChecksumMismatch, OutsideLakeError, Storage, StorageError


class LocalStorage(Storage):
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        if self.root == Path(self.root.anchor):
            raise StorageError("the filesystem root cannot be a lake folder")
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        if ".part-" in key:
            raise StorageError("'.part-' is reserved for temporary files and cannot appear in a key")
        p = (self.root / key).resolve()
        if p != self.root and self.root not in p.parents:
            raise OutsideLakeError(f"path resolves outside the lake folder: {key!r}")
        return p

    def _put(self, key, data, sha256):
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + f".part-{uuid.uuid4().hex}")
        try:
            if isinstance(data, bytes):
                tmp.write_bytes(data)
            else:
                with open(tmp, "wb") as f:
                    shutil.copyfileobj(data, f, 1 << 20)
            os.replace(tmp, p)
        finally:
            tmp.unlink(missing_ok=True)

    def _verify(self, key, sha256, size):
        data = self._path(key).read_bytes()
        if len(data) != size or hashlib.sha256(data).hexdigest() != sha256:
            raise ChecksumMismatch(f"checksum mismatch after writing {key}")

    def _get(self, key):
        p = self._path(key)
        if not p.is_file():
            raise FileNotFoundError(key)
        return p.read_bytes()

    def _open(self, key):
        return open(self._path(key), "rb")

    def _exists(self, key):
        return self._path(key).is_file()

    def _size(self, key):
        return self._path(key).stat().st_size

    def _list(self, prefix):
        base = self._path(prefix) if prefix else self.root
        if base.is_file():
            return [prefix]
        if not base.is_dir():
            return []
        out = []
        for dirpath, _dirs, files in os.walk(base):
            for f in files:
                if ".part-" in f:
                    continue
                full = Path(dirpath) / f
                if full.is_symlink():
                    continue
                out.append(full.relative_to(self.root).as_posix())
        return out

    def _delete(self, key):
        p = self._path(key)
        if p.is_file() or p.is_symlink():
            p.unlink()
        parent = p.parent
        while parent != self.root and self.root in parent.parents:
            try:
                parent.rmdir()
            except OSError:
                break
            parent = parent.parent

    def _after_delete_all(self):
        # remove stray temporary parts and symlinks inside the lake folder only (never following links)
        for dirpath, dirs, files in os.walk(self.root, followlinks=False):
            for name in files + dirs:
                full = Path(dirpath) / name
                if full.is_symlink() or (".part-" in name and full.is_file()):
                    full.unlink()
