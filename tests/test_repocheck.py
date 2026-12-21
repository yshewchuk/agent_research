import os
import stat
import subprocess
from pathlib import Path

import pytest

from engine.cli import main
from engine.repocheck import check_repo, install_hook

REPO = Path(__file__).resolve().parent.parent


def git(repo, *a):
    subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "r"
    r.mkdir()
    git(r, "init", "-q")
    git(r, "config", "user.email", "t@example.invalid")
    git(r, "config", "user.name", "t")
    (r / "code.py").write_text("print('hi')\n")
    git(r, "add", "code.py")
    return r


def stage(repo, rel, content=b"x"):
    p = repo / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(content)
    git(repo, "add", "-f", rel)


def test_clean_repo_passes(repo):
    assert check_repo(repo) == []
    assert main(["check-repo", "--repo", str(repo)]) == 0


@pytest.mark.parametrize("rel", [
    "bars.parquet", "x.duckdb", "prices.csv", "raw/2020-01-01.json.gz", "data/anything.txt",
    "cache/a.txt", "ledger/e.json", "reports/r.md", "results/x.txt", "instance/config.yaml",
    "sub/secrets/m.json", ".env", ".env.local", "deep/.env",
])
def test_staged_forbidden_files_refused(repo, rel):
    stage(repo, rel)
    problems = check_repo(repo)
    assert any(p.startswith(rel) for p in problems), problems
    assert main(["check-repo", "--repo", str(repo)]) == 1


def test_env_example_allowed(repo):
    stage(repo, ".env.example", b"MASSIVE_API_KEY=\n")
    assert check_repo(repo) == []


def test_credential_content_refused(repo):
    fake_key = "AK" + "IA" + "ABCDEFGHIJKLMNOP"  # built at runtime: a made-up key shape
    stage(repo, "notes.txt", f"key {fake_key}\n".encode())
    assert any("AWS access key" in p for p in check_repo(repo))


def test_tracked_files_checked_too(repo):
    stage(repo, "d.parquet")
    git(repo, "commit", "-q", "-m", "x")
    assert check_repo(repo)


def test_hook_installs_and_is_executable(repo):
    h = install_hook(repo)
    assert h.exists() and os.access(h, os.X_OK)
    assert "check-repo" in h.read_text()
    install_hook(repo)  # idempotent


def test_this_repository_is_clean():
    assert check_repo(REPO) == []
