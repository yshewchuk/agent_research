"""Refuse commits that contain credentials, data, ledger or results.

Looks at every tracked file and every staged file in a git repository (paths and, for text
files, content). Used as `research check-repo` and as a pre-commit hook.
"""
from __future__ import annotations

import re
import stat
import subprocess
from pathlib import Path, PurePosixPath

FORBIDDEN_DIRS = {"data", "cache", "ledger", "reports", "results", "instance", "secrets", "lake"}
FORBIDDEN_SUFFIXES = (
    ".parquet", ".pq", ".duckdb", ".csv", ".tsv", ".feather", ".sqlite", ".sqlite3", ".db",
    ".gz", ".zst", ".pem", ".p12", ".pfx",
)
CONTENT_PATTERNS = [
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "looks like an AWS access key id"),
    (re.compile(r"(?i)aws_secret_access_key\s*[=:]\s*['\"]?[A-Za-z0-9/+=]{30,}"), "looks like an AWS secret key"),
    (re.compile(r"(?i)massive_api_key\s*[=:]\s*['\"]?[A-Za-z0-9_\-]{16,}"), "looks like a Massive API key"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "contains a private key"),
]
MAX_SCAN_BYTES = 1_000_000


class RepoCheckError(Exception):
    pass


def _git(repo: Path, *args: str) -> bytes:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True)
    if r.returncode != 0:
        raise RepoCheckError(f"git {' '.join(args)} failed: {r.stderr.decode(errors='replace').strip()}")
    return r.stdout


def bad_path_reason(path: str) -> str | None:
    p = PurePosixPath(path)
    name = p.name
    if name == ".env" or (name.startswith(".env.") and name != ".env.example"):
        return "credentials file"
    for part in p.parts[:-1]:
        if part in FORBIDDEN_DIRS:
            return f"inside a '{part}/' folder (instance material)"
    if name.lower().endswith(FORBIDDEN_SUFFIXES):
        return "data or key file type"
    return None


def check_repo(repo: str | Path) -> list[str]:
    repo = Path(repo)
    top = Path(_git(repo, "rev-parse", "--show-toplevel").decode().strip())
    tracked = _git(top, "ls-files", "-z").decode().split("\0")
    staged = _git(top, "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z").decode().split("\0")
    paths = sorted({p for p in tracked + staged if p})
    problems: list[str] = []
    for path in paths:
        reason = bad_path_reason(path)
        if reason:
            problems.append(f"{path}: {reason}")
            continue
        try:
            mode = _git(top, "ls-files", "-s", "--", path).split(b" ")[0]
            if mode == b"120000":  # symlink
                continue
            blob = subprocess.run(["git", "-C", str(top), "show", f":{path}"], capture_output=True).stdout
        except RepoCheckError:
            continue
        if len(blob) > MAX_SCAN_BYTES or b"\0" in blob[:4096]:
            continue
        text = blob.decode("utf-8", errors="ignore")
        for pat, why in CONTENT_PATTERNS:
            if pat.search(text):
                problems.append(f"{path}: {why}")
    return problems


HOOK = """#!/bin/sh
# Installed by `research install-hook`: refuse commits that contain data, ledger or credentials.
root="$(git rev-parse --show-toplevel)"
exec uv run --quiet --project "$root" research check-repo --repo "$root"
"""


def install_hook(repo: str | Path) -> Path:
    repo = Path(repo)
    hooks = Path(_git(repo, "rev-parse", "--git-path", "hooks").decode().strip())
    if not hooks.is_absolute():
        hooks = repo / hooks
    hooks.mkdir(parents=True, exist_ok=True)
    target = hooks / "pre-commit"
    if target.exists() and target.read_text() != HOOK:
        raise RepoCheckError(f"{target} already exists with other content; not overwriting")
    target.write_text(HOOK)
    target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return target
