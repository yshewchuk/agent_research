"""The owner's similarity commands on capped copies of closed, made-up runs."""
import numpy as np
import pandas as pd
import pytest

from engine import cli, ledger, paper, runs, similar
from engine.storage import open_storage
from tests.paperkit import HOLD, MOMENTUM, SEEN, World


@pytest.fixture
def world(tmp_path, monkeypatch):
    w = World(tmp_path / "similar", monkeypatch)
    monkeypatch.setattr(similar, "sandbox_factory", paper.sandbox_factory)
    monkeypatch.setattr(runs, "Runner", lambda config: w.runner)
    real = runs.build_working_copy

    def capped(storage, cache, cap, *args, **kwargs):
        assert cap == SEEN
        return real(storage, cache, cap, *args, **kwargs)

    monkeypatch.setattr(runs, "build_working_copy", capped)
    return w


def closed(world, role):
    run = runs.start_run(world.inst, open_storage(world.inst), role, "curated")
    runs.end_run(world.inst, run["id"])
    return run["id"]


def command(world, capsys, kind, *args):
    before = world.ledger.commit_count(), world.ledger.holdout_releases()
    assert cli.main([kind, "similar", "--instance", str(world.inst.path), *args]) == 0
    assert before == (world.ledger.commit_count(), world.ledger.holdout_releases())
    assert world.ledger.evaluations() == []
    assert not list(world.inst.cache_dir.glob("workingcopy-*"))
    return capsys.readouterr().out


def test_copies_from_different_runs_and_a_different_fund(world, capsys):
    one, two = closed(world, "developer"), closed(world, "developer")
    code = 'SIGNALS = ["sig-0001"]\n' + HOLD
    world.signal()
    world.ledger.record_holdout_release({"strategy_id": "str-old", "checksum": "a" * 64, "signals": ["sig-0001"]})
    for run, text, t in [(one, code, 1), (two, code + "\n# copy", 3), (two, code.replace("AAA", "BBB"), 2)]:
        world.strategy(text, verdict=None, run=run, rationale=f"idea {t}",
                       development={"outlook": {"screen": {"t": t}}})
    result = command(world, capsys, "strategies")
    assert "Group 1  str-0001, str-0002\n" in result and "Group 2  str-0003\n" in result
    assert "100.00% holdings overlap" in result and "idea 3" in result and "idea 1" not in result
    assert "sig-0001  2 of 3 tests left" in result


def test_signals_use_registration_date_and_signed_correlations_without_changing_families(world, capsys, monkeypatch):
    one, two = closed(world, "finder"), closed(world, "finder")

    def register(run, code, day, strength, **more):
        monkeypatch.setattr(ledger, "now_utc", lambda: f"2025-12-{day:02}T00:00:00Z")
        world.ledger.write_signal(dict(run=run, store="curated", seen_through=str(SEEN), reason=f"reason {day}",
                                       measurements={"rank_correlation": strength}, **more), code)

    register(one, MOMENTUM, 1, 0.8)
    register(one, MOMENTUM, 2, 0.1)
    register(two, MOMENTUM.replace("return ", "return -1 * (").rstrip() + ")\n", 3, -0.4)
    register(two, 'def signal(data):\n    return data.series("CCC")\n', 4, 0.05, duplicate_of="sig-0001")
    world.ledger.record_holdout_release({"strategy_id": "str-old", "checksum": "b" * 64,
                                         "signals": ["sig-0001", "sig-0004"]})
    result = command(world, capsys, "signals", "--since", "2025-12-02", "--store", "curated")
    assert "Group 1  sig-0002, sig-0003\n" in result and "Group 2  sig-0004\n" in result
    assert "rank correlation -1.0000" in result and "reason 3" in result and "reason 1" not in result
    assert "sig-0002  3 of 3 tests left" in result and "sig-0003  3 of 3 tests left" in result
    assert "sig-0001, sig-0004  2 of 3 tests left" in result
    assert "No matching signals" in command(world, capsys, "signals", "--since", "2025-12-05")


def test_shared_dates_and_fund_names_matter_for_ranked_signals():
    a = pd.DataFrame(np.random.default_rng(1).normal(size=(10, 6)), columns=list("ABCDEF"))
    b = a.iloc[3:, ::-1]
    assert list(similar._groups({"a": a, "b": b}, False, 0.9))[0][0] == ["a", "b"]
    assert similar._correlation(a, a.rename(columns=lambda c: c + "2")) is None
