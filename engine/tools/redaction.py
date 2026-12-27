"""Mask private locations and instance names before text reaches an agent."""
from __future__ import annotations

import contextlib
import re
import sys
from pathlib import Path

import yaml

from ..config import Instance
from ..instance import REPO_ROOT
from ..runner import RunnerConfig

HIDDEN = "[hidden]"


def hidden_strings(inst: Instance) -> list[str]:
    """Every string that would tell an agent where the engine, the instance or the data live.
    Longest first, so a path is replaced before a shorter path inside it."""
    found: set[str] = set()

    def add(value) -> None:
        text = str(value or "").strip()
        if len(text) > 1:
            found.add(text)

    for p in (inst.path, REPO_ROOT, Path(sys.prefix), Path(sys.base_prefix), Path(sys.executable).parent, Path.home()):
        add(p)
        with contextlib.suppress(OSError):
            add(Path(p).resolve())
    with contextlib.suppress(Exception):
        runner = RunnerConfig.from_instance(inst)
        add(runner.jobs_dir)
        add(runner.runtime_dir)
        if runner.automatic is not None:
            add(runner.automatic.root)
    with contextlib.suppress(Exception):
        storage = yaml.safe_load((inst.config_dir / "storage.yaml").read_text()) or {}
        lake = str((storage.get("local") or {}).get("lake_path") or "")
        if lake:
            add(lake if Path(lake).is_absolute() else inst.path / lake)
        for key in ("bucket", "lake_folder", "role_arn", "endpoint_url"):
            value = str((storage.get("s3") or {}).get(key) or "")
            if value and not value.startswith("REPLACE_WITH"):
                add(value)
    found.discard("/")
    return sorted(found, key=len, reverse=True)


class Scrubber:
    """Removes the hidden strings from everything in a reply. A hidden path goes together with
    whatever follows it inside the same path, so nothing below it shows either. The instance
    directory's own name is also removed where it stands as a word (so an instance should not
    be named after a word the tools use)."""

    _REST_OF_PATH = r"(?:/[^\s\"'<>|,;:()\[\]{}]*)?"

    def __init__(self, inst: Instance, *, extra_patterns=()):
        # a path is hidden where it starts: "/root" inside "square/root" is not one
        parts = [(r"(?<![A-Za-z0-9_])" + re.escape(s) + self._REST_OF_PATH) if s.startswith("/") else re.escape(s)
                 for s in hidden_strings(inst)]
        name = inst.path.name
        if len(name) >= 3:
            parts.append(r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])")
        parts.extend(extra_patterns)
        self._pattern = re.compile("|".join(parts)) if parts else None

    def text(self, value: str) -> str:
        return self._pattern.sub(HIDDEN, value) if self._pattern is not None else value

    def clean(self, obj):
        if isinstance(obj, str):
            return self.text(obj)
        if isinstance(obj, dict):
            return {self.text(k) if isinstance(k, str) else k: self.clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self.clean(v) for v in obj]
        return obj
