"""Delete an instance's data: the lake folder and the cache, nothing else. The copies of the ledger lie in the lake
folder too, but hold measurements and no market data: they stay, unless the owner asks for this instance's to go."""
from __future__ import annotations

import os
import shutil

from .cache import Cache
from .config import ConfigError, Instance
from .ledger_copies import FOLDER, CopyError, copies, remove_own
from .storage import Storage


def purge_data(inst: Instance, storage: Storage, ledger_copies: bool = False) -> dict[str, int]:
    if not ledger_copies:
        return _purge(inst, storage, False)
    try:
        with inst.alone():                      # or a copy that is being made could lose its file and be noted as good
            return _purge(inst, storage, True)
    except BlockingIOError:
        raise CopyError("a daily update, a ledger copy or an ingest is at work for this instance; nothing was removed") from None


def _purge(inst: Instance, storage: Storage, ledger_copies: bool) -> dict[str, int]:
    if inst.load_config("instance").get("trial_copy_of"):
        # a trial's throwaway instance reads another instance's lake; emptying it would empty that one
        raise ConfigError("this instance is a trial copy that shares its data lake with another instance; "
                          "delete its directory instead of purging it")
    cache = inst.cache_dir.resolve()
    if cache.parent != inst.path or cache.name != "cache":  # checked before anything is deleted
        raise RuntimeError("cache directory is not <instance>/cache; refusing to purge")
    removed_objects = storage.delete_all(keep=FOLDER)  # the guard confines this to the lake folder
    removed_copies = remove_own(inst, storage) if ledger_copies else 0
    removed_cache = 0
    if cache.is_dir():
        for child in cache.iterdir():  # contents only; symlinks are unlinked, never followed
            if child.is_symlink() or child.is_file():
                child.unlink()
            else:
                shutil.rmtree(child)
            removed_cache += 1
    return {"lake_objects": removed_objects, "cache_entries": removed_cache,
            "copies_removed": removed_copies, "copies_kept": len(copies(storage))}
