"""What a run is measured with: config/research.yaml is checked before a run starts, and the
run record freezes the settings, the engine's commit, the store's index and the config files."""
import hashlib
import platform
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import yaml

from engine import runs as runs_module
from engine import tools
from engine.config import ConfigError, Instance
from engine.instance import init_instance
from engine.ledger import Ledger
from engine.lookahead import choose_cutoffs, test_bands
from engine.runs import (CONFIG_FILES, DEFAULT_SETTINGS, RunError, check_settings, end_run, engine_commit, open_run,
                         research_settings, start_run)
from engine.sandbox import lockdown
from engine.storage import open_storage
from tests.stores import set_config, write_store
from tests.synth import FIRST_DAY_NUMBER, bars_frame, dividends_frame, splits_frame

SUPPORT = lockdown.support()
needs_sandbox = pytest.mark.skipif(
    not SUPPORT["ok"], reason="runner isolation needs x86_64 Linux with Landlock and seccomp: " + "; ".join(SUPPORT["missing"]))

BARS = 60
CAP_DAY = FIRST_DAY_NUMBER + BARS - 11          # 50 bars at or before the cap
REPO = Path(__file__).resolve().parent.parent


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def inst(tmp_path) -> Instance:
    """A calibration instance with a small disguised store."""
    instance = Instance(init_instance(tmp_path / "inst", "calibration"))
    rng = np.random.default_rng(5)
    closes = {s: 30.0 * np.cumprod(1 + rng.normal(0.0004, 0.01, BARS)) for s in ("AAA", "BBB")}
    write_store(instance, "disguised", bars_frame(closes, calendar=False), splits_frame(),
                dividends_frame(), cap=CAP_DAY)
    return instance


def research_file(inst) -> Path:
    return inst.config_dir / "research.yaml"


# ---------- config/research.yaml is checked ----------

def test_the_file_is_optional_and_an_empty_one_gives_the_defaults(inst):
    # the file init copies holds the defaults, but for the bars a finder holds back, which write_store sets to 0,
    # and the rule on the funds a strategy may hold, which it turns off
    assert research_settings(inst) == {**DEFAULT_SETTINGS, "strategy_funds_from_signals": False}
    research_file(inst).write_text("# nothing set\n")
    assert research_settings(inst) == DEFAULT_SETTINGS
    research_file(inst).unlink()
    assert research_settings(inst) == DEFAULT_SETTINGS
    set_config(inst, "research", max_horizon=7, duplicate_threshold=1, bootstrap_seed=0)
    got = research_settings(inst)
    assert got == {**DEFAULT_SETTINGS, "max_horizon": 7, "duplicate_threshold": 1.0, "bootstrap_seed": 0}
    assert isinstance(got["duplicate_threshold"], float)


@pytest.mark.parametrize("text, said", [
    ("max_horizons: 20\n", r"unknown setting max_horizons \(the settings are: max_horizon, "),
    ("colour: red\nshape: round\n", "unknown settings colour, shape"),
    ("max_horizon: 20.0\n", r"max_horizon must be a whole number, 1 or more, not 20\.0"),
    ("max_horizon: 2.5\n", r"max_horizon must be a whole number, 1 or more, not 2\.5"),
    ("max_horizon: '20'\n", "max_horizon must be a whole number, 1 or more, not '20'"),
    ("max_horizon: true\n", "max_horizon must be a whole number, 1 or more, not True"),
    ("max_horizon:\n", "max_horizon must be a whole number, 1 or more, not None"),
    ("max_horizon: [20]\n", r"max_horizon must be a whole number, 1 or more, not \[20\]"),
    ("max_horizon: 0\n", "max_horizon must be 1 or more, not 0"),
    ("bootstrap_samples: 1e3\n", "bootstrap_samples must be a whole number, 1 or more, not"),
    ("bootstrap_samples: 0\n", "bootstrap_samples must be 1 or more, not 0"),
    ("bootstrap_seed: -1\n", "bootstrap_seed must be from 0 to 9223372036854775807, not -1"),
    ("bootstrap_seed: 1.5\n", r"bootstrap_seed must be a whole number, from 0 to 9223372036854775807, not 1\.5"),
    ("lookahead_bands: 0\n", "lookahead_bands must be from 1 to 200, not 0"),
    ("lookahead_bands: 5.0\n", r"lookahead_bands must be a whole number, from 1 to 200, not 5\.0"),
    ("lookahead_bands_at_registration: 201\n", "lookahead_bands_at_registration must be from 1 to 200, not 201"),
    ("lookahead_bands_at_registration: many\n", "lookahead_bands_at_registration must be a whole number, from 1 to 200, not 'many'"),
    ("duplicate_threshold: 0\n", "duplicate_threshold must be a number above 0 and at most 1, not 0"),
    ("duplicate_threshold: 1.01\n", r"duplicate_threshold must be a number above 0 and at most 1, not 1\.01"),
    ("duplicate_threshold: high\n", "duplicate_threshold must be a number above 0 and at most 1, not 'high'"),
    ("duplicate_threshold: true\n", "duplicate_threshold must be a number above 0 and at most 1, not True"),
    ("duplicate_threshold: .nan\n", "duplicate_threshold must be a number above 0 and at most 1, not nan"),
    ("- max_horizon\n", "must hold settings as `name: value` lines"),
    ("just some words\n", "must hold settings as `name: value` lines"),
    ("max_horizon: [1, 2\n", "is not valid YAML"),
])
def test_an_unknown_key_or_a_value_of_the_wrong_kind_is_a_config_error(inst, text, said):
    research_file(inst).write_text(text)
    with pytest.raises(ConfigError, match=said) as e:
        research_settings(inst)
    assert "research.yaml" in str(e.value)


def test_every_problem_in_the_file_is_named_at_once(inst):
    research_file(inst).write_text("max_horizon: 5.5\nbootstrap_samples: none\nduplicate_threshold: 3\nextra: 1\n")
    with pytest.raises(ConfigError) as e:
        research_settings(inst)
    text = str(e.value)
    for part in ("unknown setting extra", "max_horizon must be a whole number", "bootstrap_samples must be a whole number",
                 "duplicate_threshold must be a number above 0"):
        assert part in text
    research_file(inst).write_bytes(b"max_horizon: \xff\xfe\n")
    with pytest.raises(ConfigError, match="is not valid YAML"):
        research_settings(inst)


def test_a_bad_research_file_stops_a_run_before_its_working_copy_is_made(inst):
    research_file(inst).write_text("max_horizon: 20.5\nlookahead_band: 4\n")
    with pytest.raises(ConfigError, match="unknown setting lookahead_band .*max_horizon must be a whole number"):
        start_run(inst, open_storage(inst), "finder", "disguised")
    assert not inst.cache_dir.exists() or list(inst.cache_dir.iterdir()) == []
    assert Ledger(inst.ledger_dir).runs() == []
    research_file(inst).write_text("max_horizon: 20\n")
    rid = start_run(inst, open_storage(inst), "finder", "disguised")["id"]
    end_run(inst, rid)


# ---------- the run record freezes what the run is measured with ----------

def test_the_run_record_says_what_the_run_is_measured_with(inst):
    (inst.config_dir / "budgets.yaml").unlink()                       # only the files that exist are hashed
    set_config(inst, "research", max_horizon=6, bootstrap_samples=40, lookahead_bands=3)
    storage = open_storage(inst)
    record = start_run(inst, storage, "finder", "disguised")
    try:
        assert Ledger(inst.ledger_dir).read_run(record["id"]) == record
        frozen = record["measured_with"]
        assert sorted(frozen) == ["config_sha256", "costs", "engine_commit", "engine_modified", "settings", "store_index_sha256",
                                  "versions"]
        assert frozen["costs"]["spread_bps"] == 2.0                      # shown beside the size of a move
        assert frozen["settings"] == {**DEFAULT_SETTINGS, "max_horizon": 6, "bootstrap_samples": 40, "lookahead_bands": 3,
                                      "strategy_funds_from_signals": False}
        assert frozen["store_index_sha256"] == sha256(storage.get("disguised/curated/index.json"))
        present = [n for n in CONFIG_FILES if n != "budgets"]
        assert present == ["research", "runner", "universe", "costs", "constraints"]
        assert frozen["config_sha256"] == {n: sha256((inst.config_dir / f"{n}.yaml").read_bytes()) for n in present}
        assert frozen["versions"] == {"python": platform.python_version(), "numpy": np.__version__,
                                      "pandas": pd.__version__, "pyarrow": pa.__version__}
        assert (frozen["engine_commit"], frozen["engine_modified"]) == engine_commit()
        if (REPO / ".git").exists():
            head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
            assert frozen["engine_commit"] == head and len(head) in (40, 64)
            assert frozen["engine_modified"] in (True, False)
        else:
            assert frozen["engine_commit"] is None and frozen["engine_modified"] is None
    finally:
        end_run(inst, record["id"])
    # the store changed: a later run records another index
    storage.put("disguised/curated/index.json", storage.get("disguised/curated/index.json") + b"\n")
    later = start_run(inst, storage, "finder", "disguised")
    try:
        assert later["measured_with"]["store_index_sha256"] != frozen["store_index_sha256"]
        assert later["measured_with"]["config_sha256"] == frozen["config_sha256"]
    finally:
        end_run(inst, later["id"])


def test_the_engine_commit_is_null_outside_a_git_checkout_and_says_when_files_differ(tmp_path, monkeypatch):
    plain = tmp_path / "plain" / "engine"
    plain.mkdir(parents=True)
    monkeypatch.setattr(runs_module, "__file__", str(plain / "runs.py"))
    assert engine_commit() == (None, None)

    checkout = tmp_path / "checkout"
    (checkout / "engine").mkdir(parents=True)
    (checkout / "engine" / "runs.py").write_text("one\n")
    (checkout / "notes.txt").write_text("outside the engine\n")

    def git(*args):
        done = subprocess.run(["git", "-C", str(checkout), "-c", "user.name=t", "-c", "user.email=t@localhost",
                               "-c", "commit.gpgsign=false", *args], capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        return done.stdout.strip()

    git("init", "-q")
    monkeypatch.setattr(runs_module, "__file__", str(checkout / "engine" / "runs.py"))
    assert engine_commit() == (None, None)                            # a checkout with no commit yet
    git("add", "engine/runs.py", "notes.txt")
    git("commit", "-q", "-m", "first")
    head = git("rev-parse", "HEAD")
    assert engine_commit() == (head, False)
    (checkout / "notes.txt").write_text("changed, but not part of the engine\n")
    (checkout / "engine" / "scratch.py").write_text("not tracked\n")
    assert engine_commit() == (head, False)
    (checkout / "engine" / "runs.py").write_text("two\n")
    assert engine_commit() == (head, True)


def test_an_open_run_keeps_its_settings_when_the_file_is_edited(inst):
    set_config(inst, "research", max_horizon=6, duplicate_threshold=0.8)
    storage = open_storage(inst)
    rid = start_run(inst, storage, "finder", "disguised")["id"]
    try:
        def seen():
            allowed = tools.list_universe(inst, rid)["result"]["limits"]
            return allowed["test_signal"]["max_horizon"], allowed["register_signal"]["duplicate_threshold"]

        assert seen() == (6, 0.8)
        set_config(inst, "research", max_horizon=15, duplicate_threshold=0.5, bootstrap_samples=7)
        assert seen() == (6, 0.8) and open_run(inst, rid).settings["bootstrap_samples"] == DEFAULT_SETTINGS["bootstrap_samples"]
        # not even a file that no longer passes its check disturbs the open run
        research_file(inst).write_text("max_horizon: twenty\nwhat: ever\n")
        assert seen() == (6, 0.8)
        with pytest.raises(ConfigError, match="unknown setting what"):
            start_run(inst, storage, "finder", "disguised")
        research_file(inst).unlink()
        assert seen() == (6, 0.8)
        # a run started now takes the file as it is now
        set_config(inst, "research", max_horizon=15)
        other = start_run(inst, storage, "finder", "disguised")["id"]
        assert open_run(inst, other).settings["max_horizon"] == 15 and seen() == (6, 0.8)
        end_run(inst, other)
    finally:
        end_run(inst, rid)


@needs_sandbox
def test_measurements_of_an_open_run_do_not_move_with_the_file(inst):
    """The same signal, tested before and after config/research.yaml is edited: the same
    look-ahead bands, the same bootstrap and the same limit on the horizon."""
    set_config(inst, "research", max_horizon=4, bootstrap_samples=30, bootstrap_seed=77, lookahead_bands=3)
    rid = start_run(inst, open_storage(inst), "finder", "disguised")["id"]
    code = "def signal(data):\n    return ta.roc(data.series('AAA'), 3) - ta.roc(data.series('BBB'), 3)\n"
    call = {"code": code, "outcome": {"kind": "forward_return", "symbol": "AAA", "horizon": 4}}
    try:
        before = tools.test_signal(inst, rid, call)
        assert before["status"] == "ok", before
        set_config(inst, "research", max_horizon=2, bootstrap_samples=500, bootstrap_seed=1, lookahead_bands=9)
        after = tools.test_signal(inst, rid, call)
        assert after["status"] == "ok", after                      # horizon 4 is still allowed in this run
        a, b = before["result"]["measurements"], after["result"]["measurements"]
        assert a["bootstrap"] == b["bootstrap"] and a["bootstrap"]["samples"] == 30
        assert a["rank_correlation_range_90"] == b["rank_correlation_range_90"]
        for entry in Ledger(inst.ledger_dir).trials(rid):
            cut = entry["lookahead"]
            # three bands and the second-to-last bar (which a band's own draw may also land on)
            assert cut["cutoffs"] == choose_cutoffs(50, cut["seed"], test_bands(3)) and len(cut["cutoffs"]) in (3, 4)
        too_long = tools.test_signal(inst, rid, {**call, "outcome": {"kind": "forward_return", "symbol": "AAA", "horizon": 5}})
        assert too_long["status"] == "rejected" and "horizon" in too_long["rejection"]["message"]
    finally:
        end_run(inst, rid)


def test_a_record_without_stored_settings_reads_the_file_and_a_damaged_one_is_refused(inst):
    set_config(inst, "research", max_horizon=6)
    rid = start_run(inst, open_storage(inst), "finder", "disguised")["id"]
    ledger = Ledger(inst.ledger_dir)
    try:
        record = ledger.read_run(rid)
        stored = record.pop("measured_with")                           # as written before settings were stored
        ledger.write_run(record)
        set_config(inst, "research", max_horizon=9)
        assert open_run(inst, rid).settings["max_horizon"] == 9
        for damaged, said in (({**stored, "settings": None}, "holds no usable research settings"),
                              ("gone", "holds no usable research settings"),
                              ({**stored, "settings": {**stored["settings"], "max_horizon": 2.5}}, "max_horizon must be a whole number"),
                              ({**stored, "settings": {**stored["settings"], "surprise": 1}}, "unknown setting surprise")):
            ledger.write_run({**record, "measured_with": damaged})
            with pytest.raises(RunError, match=said + ".*start a new run"):
                open_run(inst, rid)
        ledger.write_run({**record, "measured_with": stored})
        assert open_run(inst, rid).settings["max_horizon"] == 6
    finally:
        end_run(inst, rid)


def test_check_settings_takes_a_plain_mapping():
    assert check_settings(None, "x") == DEFAULT_SETTINGS and check_settings({}, "x") == DEFAULT_SETTINGS
    assert check_settings(yaml.safe_load("bootstrap_seed: 0\nlookahead_bands: 200\n"), "x") == {
        **DEFAULT_SETTINGS, "bootstrap_seed": 0, "lookahead_bands": 200}
    with pytest.raises(ConfigError, match="^the record: bootstrap_seed must be"):
        check_settings({"bootstrap_seed": 2**63}, "the record")
