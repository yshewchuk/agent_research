"""Benchmark providers. Only generated markets and a local HTTP server."""
import pytest

from engine.agents import STORES
from engine.cli import main
from tests.stores import set_config


@pytest.mark.parametrize("provider", ["openrouter", "openai-compatible"])
def test_other_providers_refused_before_run_or_trial(calibration_instance, provider, tmp_path, capsys):
    inst = calibration_instance
    set_config(inst, "agents", provider=provider)
    out = tmp_path / "trial"
    for store in STORES:
        for command, args in (("run", ["--assignment", "finder_open.md"]), ("trial", ["--out", str(out)])):
            assert main(["agent", command, "--instance", str(inst.path), "--role", "finder",
                         "--store", store, *args]) != 0
            assert "only allowed on markets made by agent bench" in capsys.readouterr().err
            assert not out.exists()
