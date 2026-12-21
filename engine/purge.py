"""Delete an instance's data: the lake folder and the cache, nothing else."""
from __future__ import annotations

import os
import shutil

from .cache import Cache
from .config import ConfigError, Instance
from .storage import Storage


def purge_data(inst: Instance, storage: Storage) -> dict[str, int]:
    if inst.load_config("instance").get("trial_copy_of"):
        # a trial's throwaway instance reads another instance's lake; emptying it would empty that one
        raise ConfigError("this instance is a trial copy that shares its data lake with another instance; "
                          "delete its directory instead of purging it")
    cache = inst.cache_dir.resolve()
    if cache.parent != inst.path or cache.name != "cache":  # checked before anything is deleted
        raise RuntimeError("cache directory is not <instance>/cache; refusing to purge")
    removed_objects = storage.delete_all()  # the guard confines this to the lake folder
    removed_cache = 0
    if cache.is_dir():
        for child in cache.iterdir():  # contents only; symlinks are unlinked, never followed
            if child.is_symlink() or child.is_file():
                child.unlink()
            else:
                shutil.rmtree(child)
            removed_cache += 1
    return {"lake_objects": removed_objects, "cache_entries": removed_cache}
