"""Storage interface with a guard that confines every operation to the lake folder.

Keys are always relative to the lake folder. A key that is absolute, empty-segmented,
or that climbs out with '..' is refused before any backend is touched.
"""
from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from pathlib import Path


class StorageError(Exception):
    pass


class OutsideLakeError(StorageError):
    """An operation tried to leave the lake folder."""


class ChecksumMismatch(StorageError):
    pass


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


class Storage(ABC):
    """Guarded storage. Subclasses implement the underscore methods, which only ever
    receive keys that have passed the guard."""

    # --- public, guarded API ---
    def put(self, key: str, data: bytes) -> str:
        """Write and verify by checksum. Returns the sha256 hex digest."""
        key = normalize_key(key)
        sha = hashlib.sha256(data).hexdigest()
        self._put(key, data, sha)
        self._verify(key, sha, len(data))
        return sha

    def put_file(self, key: str, path: str | Path) -> str:
        return self.put(key, Path(path).read_bytes())

    def get(self, key: str) -> bytes:
        return self._get(normalize_key(key))

    def holds(self, key: str, sha256: str) -> bool:
        """Whether what is stored under `key` has this checksum. The backend is asked for the one it keeps, where it
        keeps one of the whole content; otherwise the content is read."""
        key = normalize_key(key)
        return (self._stored_sha256(key) or hashlib.sha256(self._get(key)).hexdigest()) == sha256

    def get_to_file(self, key: str, path: str | Path) -> int:
        data = self.get(key)
        Path(path).write_bytes(data)
        return len(data)

    def exists(self, key: str) -> bool:
        return self._exists(normalize_key(key))

    def size(self, key: str) -> int:
        return self._size(normalize_key(key))

    def list(self, prefix: str = "") -> list[str]:
        """Sorted keys (relative to the lake folder) under a prefix folder."""
        return sorted(self._list(normalize_key(prefix, allow_empty=True)))

    def delete(self, key: str) -> None:
        self._delete(normalize_key(key))

    def delete_all(self) -> int:
        """Empty the lake folder. Returns the number of objects removed."""
        keys = self.list("")
        for k in keys:
            self._delete(k)
        self._after_delete_all()
        return len(keys)

    # --- backend hooks ---
    @abstractmethod
    def _put(self, key: str, data: bytes, sha256: str) -> None: ...

    @abstractmethod
    def _verify(self, key: str, sha256: str, size: int) -> None: ...

    @abstractmethod
    def _get(self, key: str) -> bytes: ...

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
