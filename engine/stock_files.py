"""How the readers of the stock table get its index and its yearly files: always those that a run started with.

Every ranking and group test reads the table a year at a time, and every session reads the same years. A remote storage keeps
what it fetched (engine/kept_files.py), so once the files of its index are here a run needs no connection, and it goes on with
the same table when a new version is built.
"""
from __future__ import annotations

import json

from .curated import index_key, load_index_document
from .storage import Storage, normalize_key
from .util import sha256_hex


def _kept(storage: Storage):
    return getattr(storage, "kept", None)               # a made-up market's lake in memory is no `Storage`


def index_of(storage: Storage, sha256: str) -> dict:
    """The store's index with this checksum. ValueError where the store has another one by now and this one is not kept."""
    if (kept := _kept(storage)) is not None and (raw := kept.read(index_key(), sha256)) is not None:
        return json.loads(raw)
    index, now = load_index_document(storage)
    if now != sha256:
        raise ValueError("the store changed")
    return index


def read_year(storage: Storage, entry: dict) -> bytes:
    """The file of this entry of the index. ValueError where the store has another one by now and this one is not kept."""
    raw = storage.get(entry["key"]) if _kept(storage) is None else storage.get(entry["key"], entry["sha256"])
    if sha256_hex(raw) != entry["sha256"]:
        raise ValueError("the stock table changed")
    return raw


def year_holds(storage: Storage, entry: dict) -> bool:
    """Whether `read_year` would find the file that the index names."""
    kept = _kept(storage)
    return kept is not None and kept.read(normalize_key(entry["key"]), entry["sha256"]) is not None or storage.holds(entry["key"], entry["sha256"])
