"""The run, tool and runner commands of the `research` command line."""
import io
import json
import os

import pytest

from engine import cli, runnercheck
from engine.cli import main
from engine.config import Instance
from engine.ledger import Ledger
from engine.runnercheck import Probe
from engine.sandbox import lockdown
from tests.stores import write_store
from tests.synth import FIRST_DAY_NUMBER, two_fund_market

SUPPORT = lockdown.support()
needs_sandbox = pytest.mark.skipif(
    not SUPPORT["ok"], reason="runner isolation needs x86_64 Linux with Landlock and seccomp: " + "; ".join(SUPPORT["missing"]))
CAP = FIRST_DAY_NUMBER + 79


@pytest.fixture
def instance(tmp_path, capsys) -> str:
    path = tmp_path / "cal"
    assert main(["init", str(path), "--kind", "calibration"]) == 0
    write_store(Instance(path), "disguised", *two_fund_market(100, calendar=False), cap=CAP)
    capsys.readouterr()
    return str(path)


def out_json(capsys) -> dict:
    return json.loads(capsys.readouterr().out)


def test_init_copies_the_runner_and_research_settings(instance):
    inst = Instance(instance)
    assert inst.load_config("runner") == {"runtime_dir": "", "user": "", "jobs_dir": "",      # init copies auto and
        "automatic": {"root": "/opt/research-runtimes", "python": "/usr/bin/python3",         # research-runner; see
                      "copy_from_engine": False, "remove_after_days": 14}, "limits": {        # tests/conftest.py
        "wall_seconds": 60, "cpu_seconds": 30, "memory_mb": 1024, "file_size_mb": 64, "open_files": 64,
        "output_total_mb": 256, "output_files": 64, "decision_seconds": 10, "simulation_seconds": 300},
        "parallel_simulations": 4}
    assert inst.load_config("research") == {"max_horizon": 20, "duplicate_threshold": 0.9, "bootstrap_samples": 1000,
                                            "bootstrap_seed": 20240229, "lookahead_bands": 5,
                                            "lookahead_bands_at_registration": 16, "walk_forward_train_bars": 756,
                                            "walk_forward_test_bars": 252, "walk_forward_gap": 5,
                                            "max_strategies_per_signal": None,
                                            "finder_unseen_bars": 0,     # init copies 504; write_store sets 0
                                            "min_independent_windows": 0,     # init copies 30; write_store sets 0
                                            "closing_step": False, "dead_ends": False,
                                            "strategy_funds_from_signals": False}    # init copies true; write_store
                                                                                     # sets false


@needs_sandbox
def test_run_and_tool_commands(instance, capsys, tmp_path, monkeypatch):
    assert main(["run", "list", "--instance", instance]) == 0
    assert capsys.readouterr().out.strip() == "No runs."
    assert main(["run", "start", "--instance", instance, "--role", "finder", "--store", "disguised"]) == 0
    captured = capsys.readouterr()
    rid = captured.out.strip()
    assert rid.startswith("run-") and "\n" not in rid                 # stdout is the run id alone
    assert f"cap {CAP}" in captured.err and "160 bars" in captured.err

    assert main(["tool", "list_universe", "--instance", instance, "--run", rid]) == 0
    doc = out_json(capsys)
    assert doc["tool"] == "list_universe" and doc["status"] == "ok" and doc["result"]["cap"] == CAP

    good = {"code": "def signal(data):\n    return ta.zscore(data.series('AAA'), 10)\n",
            "outcome": {"kind": "forward_return", "symbol": "AAA", "horizon": 2}}
    assert main(["tool", "test_signal", "--instance", instance, "--run", rid, "--json", json.dumps(good)]) == 0
    doc = out_json(capsys)
    assert doc["status"] == "ok" and doc["trials"] == 1 and doc["result"]["measurements"]["bars"] == 80

    planted = dict(good, code="def signal(data):\n    return data.series('AAA').shift(-1)\n")
    assert main(["tool", "test_signal", "--instance", instance, "--run", rid, "--json", json.dumps(planted)]) == 1
    doc = out_json(capsys)
    assert doc["status"] == "rejected" and doc["rejection"]["check"] == "look_ahead"
    assert doc["trials"] == 1                                         # rejected, but its code ran

    request = tmp_path / "explore.json"
    request.write_text(json.dumps({"code": "def explore(data):\n    return data.frame().corr()\n"}))
    monkeypatch.setenv("RESEARCH_INSTANCE", instance)                 # the instance may come from the environment
    assert main(["tool", "explore", "--run", rid, "--input", str(request)]) == 0
    assert out_json(capsys)["result"]["table"]["columns"] == ["AAA", "BBB"]
    assert main(["tool", "chart", "--run", rid, "--json", '{"series": [{"symbol": "AAA"}, {"symbol": "BBB"}], "rebase": true}']) == 0
    chart = out_json(capsys)["result"]["path"]
    assert chart.endswith("chart-0001.png") and chart.startswith(instance)
    assert main(["tool", "search_ledger", "--run", rid]) == 0         # no input is an empty object
    assert out_json(capsys)["result"]["counts"]["signals"] == 0

    # what cannot be a call at all is an error on stderr with exit status 2, and is not logged
    calls = len(Ledger(Instance(instance).ledger_dir).trials(rid))
    assert calls == 6
    assert main(["tool", "explore", "--run", rid, "--json", "{not json"]) == 2
    assert "not valid JSON" in capsys.readouterr().err
    # an input file that is missing, is a folder, cannot be read, is not text or is not JSON: one line each
    not_json = tmp_path / "not.json"
    not_json.write_text("{not json")
    not_text = tmp_path / "binary.json"
    not_text.write_bytes(b"\xff\xfe\x00{")
    locked = tmp_path / "locked.json"
    locked.write_text("{}")
    locked.chmod(0)
    cases = [(str(tmp_path / "missing.json"), "cannot read the input file"), (str(tmp_path), "cannot read the input file"),
             (str(not_json), "is not valid JSON"), (str(not_text), "it is not UTF-8 text")]
    if os.geteuid() != 0:                                             # root reads a file whatever its mode
        cases.append((str(locked), "cannot read the input file"))
    for path, message in cases:
        assert main(["tool", "explore", "--run", rid, "--input", path]) == 2
        err = capsys.readouterr().err
        assert err.startswith("error: ") and message in err and err.count("\n") == 1 and "Traceback" not in err, err
    monkeypatch.setattr("sys.stdin", io.StringIO("[1, 2"))
    assert main(["tool", "explore", "--run", rid, "--input", "-"]) == 2
    assert "standard input is not valid JSON" in capsys.readouterr().err
    # the same for the assignment file of a run
    assert main(["run", "start", "--role", "finder", "--store", "disguised", "--assignment", str(not_text)]) == 2
    err = capsys.readouterr().err
    assert "cannot read the assignment file" in err and "Traceback" not in err and err.count("\n") == 1
    assert main(["run", "start", "--role", "finder", "--store", "disguised", "--assignment", str(tmp_path / "none.md")]) == 2
    assert "is missing" in capsys.readouterr().err
    assert main(["tool", "explore", "--run", "run-19990101T000000Z-ffffff", "--json", "{}"]) == 2
    assert "no such run" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["tool", "run_holdout", "--run", rid])
    capsys.readouterr()
    assert len(Ledger(Instance(instance).ledger_dir).trials(rid)) == calls

    assert main(["run", "list"]) == 0
    listing = capsys.readouterr().out
    assert rid in listing and " open " in listing and "disguised" in listing and f"cap {CAP}" in listing
    assert main(["run", "end", rid]) == 0
    assert "6 tool calls, 4 trials counted" in capsys.readouterr().out
    assert main(["run", "list"]) == 0
    assert " closed " in capsys.readouterr().out
    assert main(["tool", "list_universe", "--run", rid]) == 2
    assert "has ended" in capsys.readouterr().err
    assert list(Instance(instance).cache_dir.iterdir()) == []


def test_run_start_reports_a_missing_store_and_a_bad_role(instance, capsys):
    assert main(["run", "start", "--instance", instance, "--role", "finder", "--store", "noise"]) == 2
    assert "store.json" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["run", "start", "--instance", instance, "--role", "unknown", "--store", "disguised"])
    assert main(["run", "end", "--instance", instance, "run-19990101T000000Z-ffffff"]) == 2
    assert "no such run" in capsys.readouterr().err
    assert Ledger(Instance(instance).ledger_dir).runs() == []


@needs_sandbox
def test_check_runner_reports_the_layers_and_every_probe(instance, capsys):
    assert main(["check-runner", "--instance", instance]) == 0
    out = capsys.readouterr().out
    for line in ("Landlock files:     yes", "seccomp filter:     yes", "no_new_privs:       yes",
                 "capabilities:       all dropped", "All probes were blocked."):
        assert line in out, out
    assert out.count("blocked  ") == len(runnercheck.PROBES) + len(runnercheck.STRATEGY_PROBES) and "FAILED" not in out
    for what in ("read a file outside the job directory", "list the directory above the output directory",
                 "open a TCP socket", "open a UDP socket", "change the mode of a file it owns",
                 "allocate more memory than the limit", "keep running past the time limit",
                 "create a file outside the output directory", "read a file, from a strategy run bar by bar",
                 "open a TCP socket, from a strategy run bar by bar", "obtain a later bar through the data interface",
                 "find a later bar anywhere in the strategy's process", "read the next bar from the pipe"):
        assert what in out
    assert list(Instance(instance).cache_dir.glob("jobs/*")) == []


@needs_sandbox
def test_check_runner_fails_when_a_probe_gets_through(instance, capsys, monkeypatch):
    allowed = Probe("write_own_output", "write a file in its own output directory (allowed, so this must be reported)",
                    "def attempt():\n    open('note.txt', 'w').write('x')\n")
    monkeypatch.setattr(runnercheck, "PROBES", (runnercheck.PROBES[0], allowed))
    assert main(["check-runner", "--instance", instance]) == 1
    out = capsys.readouterr().out
    assert "FAILED   write a file in its own output directory" in out and "THE ATTEMPT SUCCEEDED" in out
    assert "At least one probe was NOT blocked." in out
    assert out.count("blocked  ") == 1 + len(runnercheck.STRATEGY_PROBES)


def test_check_runner_refuses_where_the_runner_cannot_run(instance, capsys, monkeypatch):
    monkeypatch.setattr(lockdown, "architecture_supported", lambda: False)
    assert main(["check-runner", "--instance", instance]) == 2
    assert "cannot run submitted code here" in capsys.readouterr().err


def test_setup_runner_command_passes_its_options_and_touches_nothing_itself(capsys, monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(cli, "setup_runner", lambda *a, **k: calls.append((a, k)))
    assert main(["setup-runner"]) == 0
    assert main(["setup-runner", "--dir", str(tmp_path / "rt"), "--user", "sandbox", "--python", "/usr/bin/python3",
                 "--copy-from-engine"]) == 0
    assert calls == [(("/opt/research-runner", "research-runner"), {"python": "/usr/bin/python3", "copy_from_engine": False}),
                     ((str(tmp_path / "rt"), "sandbox"), {"python": "/usr/bin/python3", "copy_from_engine": True})]
    assert not (tmp_path / "rt").exists()
