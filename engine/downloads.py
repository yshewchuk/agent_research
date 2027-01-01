"""How many bytes are fetched from a remote lake, which is paid by the byte, beside what is read from this machine's copies.

One small file in the instance's reports, by the hour and by the kind of command: {hour: {"fetched", "read" or "removed":
{kind: bytes}}}. Hours become days after two days, and days go after two months. It names no object of the lake. Every
process of the engine adds to it, and nothing that goes wrong here stops a read.
"""
from __future__ import annotations

import contextlib
import json
import os
from collections import Counter
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .cache import held

FILE = "downloads.json"
KINDS = {"session": ("agent", "tool-server", "tool", "run"), "check": ("evaluate", "calibrate-evaluator", "recheck-signals"),
         "scoring": ("score-registered", "signals", "strategies"), "paper": ("paper",),
         "update": ("daily", "ingest", "build-curated", "check-data")}
OTHER = "other"
HOUR, DAY = "%Y-%m-%dT%H", "%Y-%m-%d"
AS_HOURS, AS_DAYS = timedelta(days=2), timedelta(days=62)

_kind = OTHER


def of_command(command: str) -> None:
    """What this process fetches from now on is counted under the kind of this command."""
    global _kind
    _kind = next((kind for kind, commands in KINDS.items() if command in commands), OTHER)


@contextlib.contextmanager
def counted_as(kind: str) -> Iterator[None]:
    """The same for a part of a command that is of another kind."""
    global _kind
    before, _kind = _kind, kind
    try:
        yield
    finally:
        _kind = before


class Downloads:
    def __init__(self, reports_dir: Path):
        self.file = reports_dir / FILE

    def add(self, what: str, size: int, now: datetime | None = None) -> None:
        now = now or datetime.now(timezone.utc)
        with contextlib.suppress(Exception), held(self.file.parent):
            hours = {}
            for at, counts in self._read().items():
                day = at[:10]
                if day < (now - AS_DAYS).strftime(DAY):
                    continue
                to = hours.setdefault(at if at > (now - AS_HOURS).strftime(HOUR) else day, {})
                for name, kinds in counts.items():
                    to[name] = dict(Counter(to.get(name, {})) + Counter(kinds))
            kinds = hours.setdefault(now.strftime(HOUR), {}).setdefault(what, {})
            kinds[_kind] = kinds.get(_kind, 0) + size
            new = self.file.with_suffix(".part")
            new.write_text(json.dumps(hours))
            os.replace(new, self.file)

    def since(self, what: str, start: str) -> Counter:
        """Bytes by kind from this hour or day on."""
        found = Counter()
        for at, counts in self._read().items():
            if at >= start:
                found.update(counts.get(what, {}))
        return found

    def _read(self) -> dict:
        try:
            found = json.loads(self.file.read_text())
        except (OSError, ValueError):
            found = None
        return found if isinstance(found, dict) else {}      # none yet, or damaged: counted from now on
