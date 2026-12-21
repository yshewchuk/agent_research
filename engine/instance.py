"""Create an instance directory from the templates."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATES = REPO_ROOT / "templates"
KINDS = ("research", "calibration")


class InitError(Exception):
    pass


def init_instance(path: str | Path, kind: str = "research") -> Path:
    if kind not in KINDS:
        raise InitError(f"kind must be one of {KINDS}")
    target = Path(path).expanduser().resolve()
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise InitError(f"{target} already exists and is not empty; refusing to overwrite")
    if target == REPO_ROOT or REPO_ROOT in target.parents:
        raise InitError("an instance must live outside the repository")
    target.mkdir(parents=True, exist_ok=True)
    os.chmod(target, 0o700)

    shutil.copyfile(TEMPLATES / ".env.example", target / ".env")
    os.chmod(target / ".env", 0o600)

    cfg = target / "config"
    cfg.mkdir()
    src = TEMPLATES / "config"
    shutil.copyfile(src / f"universe.{kind}.yaml", cfg / "universe.yaml")
    for name in ("data", "storage", "costs", "budgets", "constraints"):
        shutil.copyfile(src / f"{name}.yaml", cfg / f"{name}.yaml")
    (cfg / "instance.yaml").write_text(yaml.safe_dump({"kind": kind}))

    for d in ("cache", "ledger", "reports"):
        (target / d).mkdir()
    if kind == "calibration":
        (target / "secrets").mkdir()
        os.chmod(target / "secrets", 0o700)
    subprocess.run(["git", "init", "-q", str(target / "ledger")], check=True)
    return target
