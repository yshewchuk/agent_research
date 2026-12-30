"""Create an instance directory from the templates."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import yaml

from .ledger import GIT_FOREGROUND

REPO_ROOT = Path(__file__).resolve().parent.parent
# From a checkout the templates sit beside the package; an installed wheel carries a copy inside it.
TEMPLATES = REPO_ROOT / "templates" if (REPO_ROOT / "templates").is_dir() else Path(__file__).resolve().parent / "_templates"
KINDS = ("research", "calibration")
TEXT_FOLDERS = ("roles", "assignments")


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
    created = not target.exists()
    try:
        target.mkdir(parents=True, exist_ok=True)
        os.chmod(target, 0o700)

        shutil.copyfile(TEMPLATES / ".env.example", target / ".env")
        os.chmod(target / ".env", 0o600)

        cfg = target / "config"
        cfg.mkdir()
        src = TEMPLATES / "config"
        shutil.copyfile(src / f"universe.{kind}.yaml", cfg / "universe.yaml")
        for name in ("data", "storage", "costs", "budgets", "constraints", "runner", "research", "agents",
                     "evaluation", "assignment_sets"):
            shutil.copyfile(src / f"{name}.yaml", cfg / f"{name}.yaml")
        if kind == "calibration":
            shutil.copyfile(src / "known_answers.example.yaml", cfg / "known_answers.example.yaml")
        (cfg / "instance.yaml").write_text(yaml.safe_dump({"kind": kind}))
        for folder in TEXT_FOLDERS:               # what agents are told: role instructions and assignments
            shutil.copytree(TEMPLATES / folder, target / folder)

        for d in ("cache", "ledger", "reports"):
            (target / d).mkdir()
        if kind == "calibration":
            (target / "secrets").mkdir()
            os.chmod(target / "secrets", 0o700)
        subprocess.run(["git", *GIT_FOREGROUND, "init", "-q", str(target / "ledger")], check=True)
        return target
    except BaseException:
        # leave nothing half-made behind, so a corrected retry is not refused as "non-empty"
        if created:
            shutil.rmtree(target, ignore_errors=True)
        else:
            for child in target.iterdir():
                shutil.rmtree(child, ignore_errors=True) if child.is_dir() else child.unlink(missing_ok=True)
        raise
