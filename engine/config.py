"""Instance directory access: configuration, environment file, standard paths."""
from __future__ import annotations

import contextlib
import fcntl
import os
from pathlib import Path
from typing import Any, Iterator

import yaml


class ConfigError(Exception):
    pass


ENV_VAR = "RESEARCH_INSTANCE"


def parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "'\"":
            val = val[1:-1]
        if val:
            values[key.strip()] = val
    return values


class Instance:
    """An instance directory (outside the repository). Never searches elsewhere."""

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser().resolve()
        if not (self.path / "config" / "instance.yaml").is_file():
            raise ConfigError(f"{self.path} is not an instance (no config/instance.yaml); create one with `research init`")
        self._env: dict[str, str] | None = None

    # paths
    @property
    def config_dir(self) -> Path:
        return self.path / "config"

    @property
    def cache_dir(self) -> Path:
        return self.path / "cache"

    @property
    def reports_dir(self) -> Path:
        return self.path / "reports"

    @property
    def secrets_dir(self) -> Path:
        return self.path / "secrets"

    @property
    def ledger_dir(self) -> Path:
        return self.path / "ledger"

    @contextlib.contextmanager
    def alone(self) -> Iterator[None]:
        """One daily update, ledger copy or ingest of daily series at a time; BlockingIOError when another is at work. The directory
        itself is locked: no lock file to create, remove or leave behind."""
        lock = os.open(self.path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield
        finally:
            os.close(lock)

    # config
    def load_config(self, name: str) -> dict[str, Any]:
        f = self.config_dir / f"{name}.yaml"
        if not f.is_file():
            raise ConfigError(f"missing config file {f}")
        data = yaml.safe_load(f.read_text()) or {}
        if not isinstance(data, dict):
            raise ConfigError(f"{f} must hold a mapping")
        return data

    @property
    def kind(self) -> str:
        return str(self.load_config("instance").get("kind", ""))

    @property
    def data_settings(self) -> dict[str, Any]:
        return self.load_config("data")

    @property
    def universe(self) -> dict[str, list[str]]:
        u = self.load_config("universe")
        out = {}
        for k in ("tradeable", "non_traded"):
            v = u.get(k) or []
            if not isinstance(v, list) or not all(isinstance(t, str) for t in v):
                raise ConfigError(f"universe.yaml: '{k}' must be a list of ticker strings, e.g. [SPY, QQQ]")
            out[k] = list(v)
        return out

    @property
    def all_tickers(self) -> list[str]:
        u = self.universe
        return sorted(set(u["tradeable"]) | set(u["non_traded"]))

    @property
    def cache_limit_bytes(self) -> int:
        return int(float(self.data_settings.get("cache_limit_mb", 2048)) * 1024 * 1024)

    @property
    def kept_files_limit_bytes(self) -> int:
        return int(float(self.data_settings.get("kept_files_limit_mb", 4096)) * 1024 * 1024)

    @property
    def kept_reports_days(self) -> float:
        value = self.data_settings.get("kept_reports_days")
        return 14.0 if value is None else float(value)

    # environment (instance .env, then process environment as fallback)
    @property
    def env(self) -> dict[str, str]:
        if self._env is None:
            self._env = parse_env_file(self.path / ".env")
        return self._env

    def secret(self, name: str) -> str:
        val = self.env.get(name) or os.environ.get(name)
        if not val:
            raise ConfigError(f"{name} is not set in {self.path / '.env'}")
        return val


def resolve_instance(arg: str | None) -> Instance:
    value = arg or os.environ.get(ENV_VAR)
    if not value:
        raise ConfigError(f"no instance given: use --instance PATH or set {ENV_VAR}")
    return Instance(value)
