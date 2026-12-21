"""Manifests record what has been downloaded, so ingestion can resume."""
from __future__ import annotations

import json
import threading

from ..storage import Storage
from ..util import pretty_json


class Manifest:
    def __init__(self, storage: Storage, key: str, default: dict):
        self.storage = storage
        self.key = key
        self._lock = threading.Lock()
        self.data = json.loads(storage.get(key)) if storage.exists(key) else default

    def save(self) -> None:
        with self._lock:
            self.storage.put(self.key, pretty_json(self.data))
