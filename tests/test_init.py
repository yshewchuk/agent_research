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
    for f in ("universe", "costs", "constraints", "data", "storage", "budgets", "evaluation", "assignment_sets"):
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


def test_failed_init_leaves_nothing_and_can_be_retried(tmp_path, monkeypatch):
    import subprocess as sp
    real = sp.run

    def failing(*a, **k):
        raise sp.CalledProcessError(1, "git")

    monkeypatch.setattr(sp, "run", failing)
    with pytest.raises(sp.CalledProcessError):
        init_instance(tmp_path / "i")
    assert not (tmp_path / "i").exists()
    # an existing empty directory is emptied again, not left half-made
    (tmp_path / "e").mkdir()
    with pytest.raises(sp.CalledProcessError):
        init_instance(tmp_path / "e")
    assert list((tmp_path / "e").iterdir()) == []
    monkeypatch.setattr(sp, "run", real)
    assert init_instance(tmp_path / "i").is_dir()


def test_scalar_universe_entry_rejected(research_instance):
    from engine.config import ConfigError, Instance
    (research_instance.config_dir / "universe.yaml").write_text("tradeable: SPY\nnon_traded: [BIL]\n")
    with pytest.raises(ConfigError):
        Instance(research_instance.path).universe
    (research_instance.config_dir / "universe.yaml").write_text("tradeable: [SPY]\nnon_traded: [BIL]\n")
    assert Instance(research_instance.path).all_tickers == ["BIL", "SPY"]


def test_template_directory_resolves():
    from engine.instance import TEMPLATES
    assert (TEMPLATES / ".env.example").is_file()
