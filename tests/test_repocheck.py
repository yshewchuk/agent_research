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


def _instance(tmp_path, bucket="madeup-lake-bucket-x1", role="arn:aws:iam::" + "123456789012" + ":role/made-up-role"):
    inst = tmp_path / "inst"
    (inst / "config").mkdir(parents=True)
    (inst / "config" / "storage.yaml").write_text(
        f"backend: s3\ns3:\n  bucket: {bucket}\n  lake_folder: f\n  region: r\n  role_arn: {role}\n")
    return inst


def test_arn_with_account_id_refused_but_template_placeholder_allowed(repo):
    stage(repo, "ok.yaml", b"role_arn: arn:aws:iam::<account>:role/<name>\n")
    assert check_repo(repo) == []
    stage(repo, "bad.yaml", ("role: arn:aws:iam::" + "210987654321" + ":role/anything\n").encode())
    problems = check_repo(repo)
    assert problems == ["bad.yaml: contains an AWS ARN with an account id"]


def test_instance_identifiers_flagged_without_printing_values(repo, tmp_path, capsys):
    inst = _instance(tmp_path)
    stage(repo, "a.md", b"we use madeup-lake-bucket-x1 for data\n")
    stage(repo, "b.md", b"account 123456789012 is ours\n")
    stage(repo, "c.md", ("role arn:aws:iam::" + "123456789012" + ":role/made-up-role\n").encode())
    stage(repo, "d.md", b"nothing here, madeup-lake-bucket-x10 differs, 1234567890123 too\n")
    problems = check_repo(repo, inst)
    assert "a.md: contains this instance's bucket name" in problems
    assert "b.md: contains this instance's account id" in problems
    assert "c.md: contains this instance's role identifier" in problems
    assert "c.md: contains this instance's account id" in problems
    assert not any(p.startswith("d.md") for p in problems)
    assert not any("madeup" in p or "123456789012" in p for p in problems)
    assert check_repo(repo) and not any("instance's" in p for p in check_repo(repo))  # no instance, no such check
    assert main(["check-repo", "--repo", str(repo), "--instance", str(inst)]) == 1
    err = capsys.readouterr().err
    assert "madeup" not in err and "123456789012" not in err


def test_instance_from_environment_and_placeholders_ignored(repo, tmp_path, monkeypatch):
    stage(repo, "a.md", b"madeup-lake-bucket-x1\n")
    monkeypatch.setenv("RESEARCH_INSTANCE", str(_instance(tmp_path)))
    assert main(["check-repo", "--repo", str(repo)]) == 1
    placeholder = tmp_path / "ph"
    (placeholder / "config").mkdir(parents=True)
    (placeholder / "config" / "storage.yaml").write_text("s3:\n  bucket: REPLACE_WITH_BUCKET_NAME\n  role_arn: ''\n")
    assert check_repo(repo, placeholder) == []


def test_hook_passes_instance_through():
    from engine.repocheck import HOOK
    assert '--instance "$RESEARCH_INSTANCE"' in HOOK


def test_oversized_text_file_is_scanned_not_skipped(repo):
    fake = "AK" + "IA" + "ABCDEFGHIJKLMNOP"
    stage(repo, "big.txt", b"filler line\n" * 150_000 + f"{fake}\n".encode())  # about 1.8 MB
    assert any("AWS access key" in p for p in check_repo(repo))


def test_inherited_git_variables_do_not_redirect_the_check(repo, tmp_path, monkeypatch):
    clean = tmp_path / "clean"
    clean.mkdir()
    git(clean, "init", "-q")
    stage(repo, "bars.parquet")
    monkeypatch.setenv("GIT_DIR", str(clean / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(clean))
    assert any(p.startswith("bars.parquet") for p in check_repo(repo))
    h = install_hook(repo)
    assert str(repo) in str(h)


def test_missing_instance_config_is_an_error_not_a_pass(repo, tmp_path, capsys):
    with pytest.raises(Exception, match="storage.yaml"):
        check_repo(repo, tmp_path / "typo")
    assert main(["check-repo", "--repo", str(repo), "--instance", str(tmp_path / "typo")]) == 2


def test_bucket_name_in_s3_hostname_flagged_but_near_match_not(repo, tmp_path):
    inst = _instance(tmp_path)
    stage(repo, "h.md", b"see https://madeup-lake-bucket-x1.s3.us-west-2.amazonaws.com/data\n")
    stage(repo, "e.md", b"the bucket is madeup-lake-bucket-x1.\n")
    stage(repo, "n.md", b"madeup-lake-bucket-x1.example.org and madeup-lake-bucket-x10.s3.amazonaws.com\n")
    problems = check_repo(repo, inst)
    assert "h.md: contains this instance's bucket name" in problems
    assert "e.md: contains this instance's bucket name" in problems
    assert not any(p.startswith("n.md") for p in problems)


def test_nul_byte_does_not_hide_credentials_or_identifiers(repo, tmp_path):
    fake = "AK" + "IA" + "ABCDEFGHIJKLMNOP"
    stage(repo, "a.bin.txt", b"\x00" + f"{fake}".encode())
    stage(repo, "b.dat", b"\x00\x01 madeup-lake-bucket-x1 \x00")
    problems = check_repo(repo, _instance(tmp_path))
    assert "a.bin.txt: looks like an AWS access key id" in problems
    assert "b.dat: contains this instance's bucket name" in problems


def test_size_limit_rejects_above_not_at_the_limit(repo, monkeypatch):
    import engine.repocheck as rc
    monkeypatch.setattr(rc, "MAX_SCAN_BYTES", 100)
    stage(repo, "at.txt", b"a" * 100)
    stage(repo, "over.txt", b"a" * 101)
    problems = check_repo(repo)
    assert "over.txt: file too large to scan for credentials" in problems
    assert not any(p.startswith("at.txt") for p in problems)
