"""Storage interface with a guard that confines every operation to the lake folder.

Keys are always relative to the lake folder. A key that is absolute, empty-segmented,
or that climbs out with '..' is refused before any backend is touched.
"""
from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any, BinaryIO


class StorageError(Exception):
    pass


class OutsideLakeError(StorageError):
    """An operation tried to leave the lake folder."""


class ChecksumMismatch(StorageError):
    pass


class Unreachable(StorageError):
    """The line to the storage was down, or kept breaking off, for longer than a reader waits. The trial log keeps the text,
    so it names the kind of error and no bucket, key or address."""


class BeingRebuilt(Unreachable):
    """A build is replacing the files of a store, so that they do not belong together. For a reader that is as if the storage
    could not be reached: nothing is wrong with what was asked, and a few minutes later it works."""

    def __init__(self):
        super().__init__("the data store is being rebuilt; try again in a few minutes")


def normalize_key(key: str, allow_empty: bool = False) -> str:
    if not isinstance(key, str):
        raise OutsideLakeError("key must be a string")
    if "\x00" in key or "\\" in key:
        raise OutsideLakeError(f"key not allowed: {key!r}")
    if key.startswith("/"):
        raise OutsideLakeError(f"absolute key refused: {key!r}")
    key = key.rstrip("/")
    if key == "":
        if allow_empty:
            return ""
        raise OutsideLakeError("empty key refused")
    for part in key.split("/"):
        if part in ("", ".", ".."):
            raise OutsideLakeError(f"key escapes or is malformed: {key!r}")
    return key


def _digest(source: BinaryIO, dest: BinaryIO | None = None) -> tuple[str, int]:
    """The sha256 and size of what is read from `source`, a piece at a time, written to `dest` if there is one."""
    sha, size = hashlib.sha256(), 0
    while piece := source.read(1 << 20):
        sha.update(piece)
        size += len(piece)
        if dest is not None:
            dest.write(piece)
    return sha.hexdigest(), size


class Storage(ABC):
    """Guarded storage. Subclasses implement the underscore methods, which only ever
    receive keys that have passed the guard."""

    kept = None        # of a remote one: the files that this machine keeps of it (engine/kept_files.py)

    # --- public, guarded API ---
    def put(self, key: str, data: bytes) -> str:
        """Write and verify by checksum. Returns the sha256 hex digest."""
        key = normalize_key(key)
        sha = hashlib.sha256(data).hexdigest()
        self._put(key, data, sha)
        self._verify(key, sha, len(data))
        if self.kept is not None and self.kept.takes(key):
            self.kept.keep(key, sha, data)
        return sha

    def put_file(self, key: str, path: str | Path) -> str:
        return self.put(key, Path(path).read_bytes())

    def get(self, key: str, sha256: str | None = None) -> bytes:
        """What is stored under `key`. `sha256`: the checksum that an index or a manifest gives for it, in 64 hexadecimal digits. A version that this
        machine keeps under it is read from the disk without a request. Without one, or where that version is not kept, the
        backend is asked for the checksum of what it holds now, and that version is read from the disk or fetched. So what
        comes back need not be the version asked for: a caller that depends on it compares, as it would without a copy."""
        key = normalize_key(key)
        if self.kept is None or not self.kept.takes(key):
            return self._get(key)
        if sha256 is None or not self.kept.has(key, sha256):
            sha256 = self._stored_sha256(key)
            if sha256 is None:                       # the backend cannot say, or has no such object
                return self._get(key)
        return self.kept.get(key, sha256, lambda: self._get(key))

    def holds(self, key: str, sha256: str) -> bool:
        """Whether what is stored under `key` has this checksum. The backend is asked for the one it keeps, where it
        keeps one of the whole content; otherwise the content is read."""
        key = normalize_key(key)
        return (self._stored_sha256(key) or hashlib.sha256(self._get(key)).hexdigest()) == sha256

    def get_to_file(self, key: str, path: str | Path) -> int:
        data = self.get(key)
        Path(path).write_bytes(data)
        return len(data)

    def put_large(self, key: str, path: str | Path) -> tuple[str, int]:
        """Write a file without holding it in memory, then read all of it back and compare. Returns its sha256 and size."""
        key = normalize_key(key)
        with open(path, "rb") as f:
            sha, size = _digest(f)
            f.seek(0)
            self._put(key, f, sha)

        def read_back():
            with self._open(key) as stored:
                return _digest(stored)

        if self._patiently(read_back) != (sha, size):
            raise ChecksumMismatch(f"what was read back of {key} is not what was written")
        return sha, size

    def get_large(self, key: str, path: str | Path) -> tuple[str, int]:
        """Read into a file without holding it in memory. Returns the sha256 and size of what was read."""
        key = normalize_key(key)

        def read():
            with self._open(key) as stored, open(path, "wb") as f:
                return _digest(stored, f)

        return self._patiently(read)

    def exists(self, key: str) -> bool:
        return self._exists(normalize_key(key))

    def size(self, key: str) -> int:
        return self._size(normalize_key(key))

    def list(self, prefix: str = "") -> list[str]:
        """Sorted keys (relative to the lake folder) under a prefix folder."""
        return sorted(self._list(normalize_key(prefix, allow_empty=True)))

    def delete(self, key: str) -> None:
        self._delete(normalize_key(key))

    def delete_all(self, keep: str | None = None) -> int:
        """Empty the lake folder, but for the folder `keep` in it. Returns the number of objects removed."""
        kept = f"{normalize_key(keep)}/" if keep else None
        keys = [k for k in self.list("") if not (kept and k.startswith(kept))]
        for k in keys:
            self._delete(k)
        self._after_delete_all()
        return len(keys)

    # --- backend hooks ---
    def _patiently(self, read: Callable[[], Any]) -> Any:
        """What `read` gives. A backend at the end of a line tries again when it breaks off."""
        return read()

    @abstractmethod
    def _put(self, key: str, data: bytes | BinaryIO, sha256: str) -> None: ...

    @abstractmethod
    def _verify(self, key: str, sha256: str, size: int) -> None: ...

    @abstractmethod
    def _get(self, key: str) -> bytes: ...

    @abstractmethod
    def _open(self, key: str) -> BinaryIO: ...

    def _stored_sha256(self, key: str) -> str | None:
        """The checksum that the backend itself worked out over the whole content, or None when it has none."""
        return None

    @abstractmethod
    def _exists(self, key: str) -> bool: ...

    @abstractmethod
    def _size(self, key: str) -> int: ...

    @abstractmethod
    def _list(self, prefix: str) -> list[str]: ...

    @abstractmethod
    def _delete(self, key: str) -> None: ...

    def _after_delete_all(self) -> None:
        pass
