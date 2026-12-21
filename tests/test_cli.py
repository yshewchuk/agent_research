"""End to end through the command line, on the local backend, with the fake transport."""
import json
import stat

import pytest

from engine import cli
from engine.ingest.massive import MassiveClient
from tests.fakes import FakeMassive


@pytest.fixture
def fake(monkeypatch):
    f = FakeMassive()
    monkeypatch.setattr(cli, "make_client", lambda inst: MassiveClient("test-key-not-real", f, sleep=lambda s: None))
    return f


def test_full_flow(tmp_path, fake, capsys):
    inst = tmp_path / "inst"
    assert cli.main(["init", str(inst)]) == 0
    (inst / "config" / "universe.yaml").write_text("tradeable: [AAA, BBB]\nnon_traded: [CCC]\n")
    d = (inst / "config" / "data.yaml").read_text().replace('"2016-12-22"', '"2020-01-01"')
    (inst / "config" / "data.yaml").write_text(d)
    I = ["--instance", str(inst)]
    assert cli.main(["ingest", "funds", *I, "--to", "2021-12-31"]) == 0
    assert cli.main(["ingest", "market-days", *I, "--from", "2021-12-20", "--to", "2021-12-31"]) == 0
    assert cli.main(["build-curated", *I]) == 0
    assert (inst / "lake" / "curated" / "index.json").exists()
    assert cli.main(["check-data", *I]) == 0
    assert (inst / "reports" / "data_quality_curated.md").exists()
    assert cli.main(["working-copy", *I, "--cap", "2021-06-30", "--keep"]) == 0
    assert len([p for p in (inst / "cache").iterdir()]) == 1
    assert cli.main(["purge-data", *I]) == 2  # no --yes: refuses
    assert any((inst / "lake").rglob("*.parquet"))
    assert cli.main(["purge-data", *I, "--yes"]) == 0
    assert not any(p.is_file() for p in (inst / "lake").rglob("*"))
    assert list((inst / "cache").iterdir()) == []
    assert (inst / "config" / "data.yaml").exists() and (inst / "ledger" / ".git").is_dir()


def test_no_hidden_default_instance(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["build-curated"]) == 2
    assert "no instance given" in capsys.readouterr().err


def test_instance_from_environment(tmp_path, monkeypatch, fake):
    cli.main(["init", str(tmp_path / "i")])
    monkeypatch.setenv("RESEARCH_INSTANCE", str(tmp_path / "i"))
    assert cli.main(["build-curated"]) == 0


def test_check_data_exit_code_on_hard_error(tmp_path, fake):
    import pandas as pd
    from engine.config import Instance
    from engine.curated import SORT_KEYS, build_curated, load_index, save_index, write_dataset, year_partition
    from engine.storage import open_storage
    cli.main(["init", str(tmp_path / "i")])
    inst = Instance(tmp_path / "i")
    storage = open_storage(inst)
    from datetime import date
    df = pd.DataFrame({"ticker": ["AAA"] * 2, "date": [date(2021, 1, 4)] * 2, "known_date": [date(2021, 1, 4)] * 2,
                       "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0, "vwap": 1.0, "trades": 1})
    idx = load_index(storage)
    write_dataset(storage, idx, "curated", "bars_daily", df, year_partition, "x")
    save_index(storage, idx)
    assert cli.main(["check-data", "--instance", str(tmp_path / "i")]) == 1


def test_credentials_never_in_output(tmp_path, monkeypatch, capsys):
    # keep make_client (and so credential loading) real; replace only the HTTP transport
    monkeypatch.setattr("engine.ingest.massive.UrllibTransport", lambda *a, **k: FakeMassive())
    inst = tmp_path / "inst"
    cli.main(["init", str(inst)])
    (inst / ".env").write_text("MASSIVE_API_KEY=" + "sekrit-value-123456\n")
    (inst / "config" / "universe.yaml").write_text("tradeable: [AAA]\nnon_traded: []\n")
    assert cli.main(["ingest", "funds", "--instance", str(inst), "--to", "2020-03-31"]) == 0
    out = capsys.readouterr()
    assert "sekrit" not in out.out + out.err
