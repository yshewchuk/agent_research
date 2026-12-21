import stat
import subprocess

import pytest

from engine.cli import main
from engine.instance import InitError, init_instance


def mode(p):
    return stat.S_IMODE(p.stat().st_mode)


def test_init_research_layout(tmp_path):
    p = init_instance(tmp_path / "r", "research")
    for name in ("config", "cache", "ledger", "reports"):
        assert (p / name).is_dir()
    assert not (p / "secrets").exists()
    assert (p / ".env").is_file() and mode(p / ".env") == 0o600
    assert mode(p) == 0o700
    for f in ("universe", "costs", "constraints", "data", "storage", "budgets"):
        assert (p / "config" / f"{f}.yaml").is_file()
    assert (p / "ledger" / ".git").is_dir()
    assert subprocess.run(["git", "-C", str(p / "ledger"), "rev-parse", "--git-dir"], capture_output=True).returncode == 0
    text = (p / "config" / "universe.yaml").read_text()
    assert "SPY" in text and "BIL" in text and "GLD" not in text


def test_init_calibration_layout(tmp_path):
    p = init_instance(tmp_path / "c", "calibration")
    assert (p / "secrets").is_dir() and mode(p / "secrets") == 0o700
    assert "GLD" in (p / "config" / "universe.yaml").read_text()
    assert "TBF" in (p / "config" / "universe.yaml").read_text()


def test_init_refuses_to_overwrite(tmp_path):
    p = init_instance(tmp_path / "r")
    marker = p / "config" / "data.yaml"
    before = marker.read_text()
    marker.write_text(before + "# edited\n")
    with pytest.raises(InitError):
        init_instance(p)
    assert marker.read_text().endswith("# edited\n")
    assert main(["init", str(p)]) == 2


def test_init_refuses_inside_repository():
    from engine.instance import REPO_ROOT
    with pytest.raises(InitError):
        init_instance(REPO_ROOT / "instance")


def test_templates_hold_placeholders_only():
    from engine.instance import TEMPLATES
    env = (TEMPLATES / ".env.example").read_text()
    for line in env.splitlines():
        if "=" in line and not line.startswith("#"):
            assert line.split("=", 1)[1] == ""
    assert "REPLACE_WITH" in (TEMPLATES / "config" / "storage.yaml").read_text()
