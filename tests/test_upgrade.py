"""Offline tests for `research upgrade-instance` and `engine.upgrade`.

Every test builds a temporary instance via `init_instance` and edits it to look older.
No real instance or network is touched.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

import engine.instance
from engine import cli
from engine.agents.settings import load_agents_config, load_budget
from engine.config import Instance
from engine.evaluation import evaluation_config
from engine.instance import TEMPLATES, init_instance
from engine.runner import RunnerConfig
from engine.runs import research_settings
from engine.simconfig import simulator_settings
from engine.upgrade import (
    CHANGED_DEFAULTS_FILE,
    INSTANCE_ONLY_TITLE,
    RETIRED_HEADER,
    UpgradeError,
    apply_upgrade,
    format_report,
    inspect_instance,
    load_changed_defaults,
    rebuild_config_text,
    template_config_files,
    validate_instance_configs,
)


@pytest.fixture(autouse=True, scope="module")
def own_templates(templates_without_a_runtime):
    """These tests compare instances with the real templates, and run no submitted code."""
    engine.instance.TEMPLATES, copy = templates_without_a_runtime, engine.instance.TEMPLATES
    yield
    engine.instance.TEMPLATES = copy


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _age_research_instance(path: Path) -> None:
    """Edit a fresh research instance to look like an older, customized instance."""
    cfg = path / "config"

    # costs.yaml: remove cash_rate_flat_annual, customize spread_bps with an owner comment,
    # add nested value map spread_bps_by_fund with inner comment, add an unknown top-level key.
    (cfg / "costs.yaml").write_text(
        "# old header\n"
        "commission_per_order: 1.0  # broker flat fee\n"
        "commission_per_share: 0.0\n"
        "spread_bps: 1.5  # measured half-spread\n"
        "spread_bps_by_fund:  # per-fund spreads\n"
        "  SPY: 0.5  # very liquid\n"
        "  HYG: 3.0\n"
        "slippage_bps: 1.0\n"
        "cash_rate_source: BIL\n"
        "broker_account_note: tfsa  # owner note\n",
        encoding="utf-8",
    )

    # data.yaml: remove yahoo, intraday, funds_source, market_days_start and intraday quality keys;
    # keep custom history_start with inline comment and a nested unknown key under quality.
    (cfg / "data.yaml").write_text(
        "# Data settings.\n"
        "history_start: \"2020-01-01\"  # shorter local span\n"
        "cap_date: \"2024-12-31\"\n"
        "cache_limit_mb: 1024\n"
        "massive:\n"
        "  base_url: \"https://api.massive.com\"\n"
        "  max_concurrent_requests: 5\n"
        "quality:\n"
        "  jump_threshold: 0.30\n"
        "  max_listed_items: 25\n"
        "  owner_quality_note: reviewed  # custom nested key\n",
        encoding="utf-8",
    )

    # evaluation.yaml: old layout with retired `trials`, old default `evidence.threshold: 0.70`,
    # missing `screen` and `holdout`, and an owner comment on a line that had none in template.
    (cfg / "evaluation.yaml").write_text(
        "holdout_last_day:\n"
        "agent_may_release_holdout: false\n"
        "bars_per_year: 252  # US trading days\n"
        "edge:\n"
        "  min_block_bars: 10\n"
        "  holding_period_bars: [1, 126]\n"
        "  fixed_mix_every_bars: 21\n"
        "audit:\n"
        "  tolerance: 1.0e-9\n"
        "stress:\n"
        "  cost_multiples: [1, 2, 3]\n"
        "  cost_pass_multiple: 2\n"
        "  fill_delay_bars: 1  # next-open delay\n"
        "  missed_order_probability: 0.1\n"
        "  missed_order_seeds: 20\n"
        "  missed_order_pass_share: 0.8\n"
        "  resampling_samples: 1000\n"
        "  nearby_steps: [0.1, 0.2]\n"
        "  nearby_positive_steps: [0.1]\n"
        "  nearby_median_share: 0.5\n"
        "  seed: 0\n"
        "trials:\n"
        "  alpha: 0.05  # legacy trial alpha\n"
        "evidence:\n"
        "  alpha_holdout: 0.10\n"
        "  edge_share: 0.5\n"
        "  threshold: 0.70\n"
        "  min_position_changes: 30\n"
        "  samples: 2000\n"
        "  max_holdout_bars: 12600\n"
        "  seed: 0\n",
        encoding="utf-8",
    )

    # research.yaml: older file missing finder_unseen_bars and strategy_funds_from_signals.
    (cfg / "research.yaml").write_text(
        "max_horizon: 15  # shorter horizon\n"
        "duplicate_threshold: 0.9\n"
        "bootstrap_samples: 1000\n"
        "bootstrap_seed: 20240229\n"
        "lookahead_bands: 5\n"
        "lookahead_bands_at_registration: 16\n"
        "walk_forward_train_bars: 756\n"
        "walk_forward_test_bars: 252\n"
        "walk_forward_gap: 5\n"
        "max_strategies_per_signal:\n",
        encoding="utf-8",
    )

    # universe.yaml: block list with item comments, missing inverse_of.
    (cfg / "universe.yaml").write_text(
        "tradeable:\n"
        "  - SPY  # core equity\n"
        "  - QQQ\n"
        "  - TLT  # bonds\n"
        "# Downloaded for reference only, never traded (source of the cash interest rate).\n"
        "non_traded: [BIL]\n"
        "benchmark_fund: SPY\n",
        encoding="utf-8",
    )

    # Delete a whole settings file (added in a later milestone).
    (cfg / "agents.yaml").unlink()

    # Roles: edit finder.md, delete evaluator.md, add an owner custom note.
    finder_role = path / "roles" / "finder.md"
    finder_role.write_text(finder_role.read_text(encoding="utf-8") + "\nOwner note: focus on liquid ETFs.\n",
                           encoding="utf-8")
    (path / "roles" / "evaluator.md").unlink()

    # Assignments: delete one template assignment and add an owner's own assignment.
    (path / "assignments" / "evaluator_one.md").unlink()
    (path / "assignments" / "owner_custom_task.md").write_text("My private study assignment.\n", encoding="utf-8")


# ---------- changed defaults record ----------

def test_changed_defaults_record_is_seeded_and_matches_templates():
    entries = load_changed_defaults(CHANGED_DEFAULTS_FILE)
    assert entries, "expected at least one seeded changed default"
    eval_threshold = [e for e in entries if e.file == "evaluation.yaml" and e.setting == "evidence.threshold"]
    assert len(eval_threshold) == 1
    e = eval_threshold[0]
    assert e.old == 0.70 and e.new == 0.20 and e.why

    # Every recorded entry must point to a real template file and key, and the latest `new`
    # value for each (file, setting) must equal the current template's default.
    latest: dict[tuple[str, str], object] = {}
    for entry in entries:
        tmpl_path = TEMPLATES / "config" / entry.file
        assert tmpl_path.is_file(), f"missing template {entry.file}"
        latest[(entry.file, entry.setting)] = entry.new

    for (filename, setting), expected_new in latest.items():
        data = yaml.safe_load((TEMPLATES / "config" / filename).read_text(encoding="utf-8"))
        cur = data
        for part in setting.split("."):
            assert isinstance(cur, dict) and part in cur, f"{filename} missing {setting}"
            cur = cur[part]
        assert cur == expected_new, f"{filename} {setting}: template is {cur!r}, record says {expected_new!r}"


# ---------- fresh instance (up to date) ----------

@pytest.mark.parametrize("kind", ["research", "calibration"])
def test_fresh_instance_reports_nothing_and_apply_changes_nothing(tmp_path, capsys, kind):
    p = init_instance(tmp_path / f"inst-{kind}", kind)
    before = _snapshot(p)

    assert cli.main(["upgrade-instance", "--instance", str(p)]) == 0
    out = capsys.readouterr().out
    assert "Up to date" in out
    assert _snapshot(p) == before

    assert cli.main(["upgrade-instance", "--instance", str(p), "--apply"]) == 0
    out = capsys.readouterr().out
    assert "already up to date" in out
    assert not (p / "backups").exists()
    assert _snapshot(p) == before


# ---------- dry-run report ----------

def test_report_lists_all_differences_without_modifying_files(tmp_path, capsys):
    p = init_instance(tmp_path / "aged", "research")
    _age_research_instance(p)
    before = _snapshot(p)

    assert cli.main(["upgrade-instance", "--instance", str(p)]) == 0
    out = capsys.readouterr().out

    # Dry run changes nothing and makes no backup.
    assert _snapshot(p) == before
    assert not (p / "backups").exists()

    # Missing file
    assert "agents.yaml: missing file" in out
    # Missing settings with template value and comment (inline and preceding block comments)
    assert "cash_rate_flat_annual: 0.0" in out
    assert "yearly rate on idle cash" in out
    assert "screen.min_t: 2.0" in out
    assert "holdout.max_tests_per_family: 3" in out
    assert "Tests per family" in out
    assert "intraday.history_start: 2017-01-01" in out
    assert "quality.intraday_price_tolerance: 0.01" in out
    assert "strategy_funds_from_signals: true" in out
    assert "finder_unseen_bars: 504" in out
    assert "inverse_of: {}" in out
    # Retired vs unknown
    assert "trials:" in out and "[retired]" in out
    assert "broker_account_note: tfsa [unknown]" in out
    assert "quality.owner_quality_note: reviewed [unknown]" in out
    # Changed default flagged with old -> new and why
    assert "evidence.threshold: 0.7 (old default) -> 0.2 (new template default)" in out
    assert "why:" in out
    # Owner's choices
    assert "spread_bps: 1.5 (template: 2.0)" in out
    assert "max_horizon: 15 (template: 20)" in out
    # Roles: differing with short diff, and missing
    assert "finder.md: differs from template" in out
    assert "-Owner note: focus on liquid ETFs." in out
    assert "evaluator.md: missing" in out
    # Assignments: missing template assignment listed; owner's own assignment ignored
    assert "evaluator_one.md" in out
    assert "owner_custom_task.md" not in out


# ---------- --apply (keeping owner values, comments, unknown keys, roles, old defaults) ----------

def test_apply_rebuilds_configs_keeps_values_and_comments_and_backs_up(tmp_path, capsys):
    p = init_instance(tmp_path / "aged", "research")
    _age_research_instance(p)
    orig_finder_role = (p / "roles" / "finder.md").read_text(encoding="utf-8")
    orig_costs = (p / "config" / "costs.yaml").read_text(encoding="utf-8")

    assert cli.main(["upgrade-instance", "--instance", str(p), "--apply"]) == 0
    out = capsys.readouterr().out

    # Backup printed and contains original config/ and roles/.
    backup_lines = [line for line in out.splitlines() if line.startswith("Backup: ")]
    assert len(backup_lines) == 1
    backup_dir = Path(backup_lines[0].removeprefix("Backup: ").strip())
    assert backup_dir.is_dir() and backup_dir.parent == p / "backups"
    assert (backup_dir / "config" / "costs.yaml").read_text(encoding="utf-8") == orig_costs
    assert (backup_dir / "roles" / "finder.md").read_text(encoding="utf-8") == orig_finder_role
    assert not (backup_dir / "config" / "agents.yaml").exists()

    # Missing config file copied in verbatim.
    assert (p / "config" / "agents.yaml").read_text(encoding="utf-8") == (
        TEMPLATES / "config" / "agents.yaml"
    ).read_text(encoding="utf-8")

    # costs.yaml: template header & comments restored, owner values & nested map & inline comments kept,
    # unknown key placed under marked section at the end.
    costs_text = (p / "config" / "costs.yaml").read_text(encoding="utf-8")
    costs = yaml.safe_load(costs_text)
    assert costs["commission_per_order"] == 1.0
    assert costs["spread_bps"] == 1.5
    assert costs["spread_bps_by_fund"] == {"SPY": 0.5, "HYG": 3.0}
    assert costs["cash_rate_flat_annual"] == 0.0
    assert costs["broker_account_note"] == "tfsa"
    assert "# PLACEHOLDER ASSUMPTIONS" in costs_text
    assert "# broker flat fee" in costs_text
    assert "# measured half-spread" in costs_text
    assert "# per-fund spreads" in costs_text
    assert "# very liquid" in costs_text
    assert INSTANCE_ONLY_TITLE in costs_text
    assert "# owner note" in costs_text
    assert costs_text.index("cash_rate_flat_annual:") < costs_text.index(INSTANCE_ONLY_TITLE)
    assert costs_text.index(INSTANCE_ONLY_TITLE) < costs_text.index("broker_account_note:")

    # data.yaml: missing sections added, owner values & inline comment kept, nested unknown key kept under quality.
    data_text = (p / "config" / "data.yaml").read_text(encoding="utf-8")
    data = yaml.safe_load(data_text)
    assert data["history_start"] == "2020-01-01"
    assert data["funds_source"] == "massive"
    # the whole intraday block comes from the template, whatever settings the template has there
    assert data["intraday"]["history_start"] == "2017-01-01" and data["intraday"]["extended_hours"] is False
    assert data["intraday"] == yaml.safe_load((TEMPLATES / "config" / "data.yaml").read_text(encoding="utf-8"))["intraday"]
    assert data["yahoo"]["min_seconds_between_requests"] == 1.0
    assert data["quality"]["jump_threshold"] == 0.30
    assert data["quality"]["intraday_price_tolerance"] == 0.01
    assert data["quality"]["owner_quality_note"] == "reviewed"
    assert "# shorter local span" in data_text
    assert "# custom nested key" in data_text
    assert INSTANCE_ONLY_TITLE in data_text

    # evaluation.yaml: missing screen & holdout added, retired `trials` moved to commented footer,
    # old default `evidence.threshold: 0.70` NOT silently changed, owner inline comments kept.
    eval_text = (p / "config" / "evaluation.yaml").read_text(encoding="utf-8")
    ev = yaml.safe_load(eval_text)
    assert "trials" not in ev
    assert ev["screen"]["min_t"] == 2.0
    assert ev["holdout"]["max_tests_per_family"] == 3
    assert ev["evidence"]["threshold"] == 0.70
    assert "# US trading days" in eval_text
    assert "# next-open delay" in eval_text
    assert RETIRED_HEADER in eval_text
    assert "# trials:" in eval_text
    assert "#   alpha: 0.05  # legacy trial alpha" in eval_text

    # research.yaml: missing keys added, owner value & comment kept.
    res_text = (p / "config" / "research.yaml").read_text(encoding="utf-8")
    res = yaml.safe_load(res_text)
    assert res["max_horizon"] == 15
    assert res["finder_unseen_bars"] == 504
    assert res["strategy_funds_from_signals"] is True
    assert "# shorter horizon" in res_text

    # universe.yaml: block list & item comments kept without duplicating template comments; inverse_of added.
    uni_text = (p / "config" / "universe.yaml").read_text(encoding="utf-8")
    uni = yaml.safe_load(uni_text)
    assert uni["tradeable"] == ["SPY", "QQQ", "TLT"]
    assert uni["inverse_of"] == {}
    assert "# core equity" in uni_text
    assert "# bonds" in uni_text
    assert uni_text.count("Downloaded for reference only") == 1

    # Roles: differing finder.md kept (no --roles), missing evaluator.md copied in.
    assert (p / "roles" / "finder.md").read_text(encoding="utf-8") == orig_finder_role
    assert (p / "roles" / "evaluator.md").read_text(encoding="utf-8") == (
        TEMPLATES / "roles" / "evaluator.md"
    ).read_text(encoding="utf-8")

    # Assignments: missing template assignment copied; owner's own assignment untouched.
    assert (p / "assignments" / "evaluator_one.md").is_file()
    assert (p / "assignments" / "owner_custom_task.md").read_text(encoding="utf-8") == "My private study assignment.\n"

    # All engine readers succeed on the upgraded instance.
    inst = Instance(p)
    validate_instance_configs(inst)
    simulator_settings(inst)
    research_settings(inst)
    evaluation_config(inst)
    RunnerConfig.from_instance(inst)
    load_budget(inst)
    load_agents_config(inst)

    # Idempotency: a second `--apply` changes nothing and creates no second backup!
    after_first = _snapshot(p)
    backups_before = list((p / "backups").iterdir())
    assert cli.main(["upgrade-instance", "--instance", str(p), "--apply"]) == 0
    assert "already up to date" in capsys.readouterr().out
    assert _snapshot(p) == after_first
    assert list((p / "backups").iterdir()) == backups_before


# ---------- --take-new-defaults and --roles ----------

def test_take_new_defaults_and_roles_flags(tmp_path, capsys):
    p = init_instance(tmp_path / "aged", "research")
    _age_research_instance(p)

    # First apply without --take-new-defaults or --roles.
    assert cli.main(["upgrade-instance", "--instance", str(p), "--apply"]) == 0
    capsys.readouterr()
    assert yaml.safe_load((p / "config" / "evaluation.yaml").read_text())["evidence"]["threshold"] == 0.70

    # Now apply with --take-new-defaults and --roles.
    assert cli.main(["upgrade-instance", "--instance", str(p), "--apply", "--take-new-defaults", "--roles"]) == 0
    capsys.readouterr()

    eval_text = (p / "config" / "evaluation.yaml").read_text(encoding="utf-8")
    ev = yaml.safe_load(eval_text)
    assert ev["evidence"]["threshold"] == 0.20
    # Existing retired comment block is preserved and NOT duplicated!
    assert eval_text.count(RETIRED_HEADER) == 1
    assert eval_text.count("# trials:") == 1
    # Owner's other choices remain untouched!
    assert yaml.safe_load((p / "config" / "costs.yaml").read_text())["spread_bps"] == 1.5
    # Role text replaced with template.
    assert (p / "roles" / "finder.md").read_text(encoding="utf-8") == (
        TEMPLATES / "roles" / "finder.md"
    ).read_text(encoding="utf-8")

    # Another apply with both flags changes nothing.
    snap = _snapshot(p)
    assert cli.main(["upgrade-instance", "--instance", str(p), "--apply", "--take-new-defaults", "--roles"]) == 0
    assert "already up to date" in capsys.readouterr().out
    assert _snapshot(p) == snap


def test_take_new_defaults_leaves_owner_chosen_value_alone(tmp_path, capsys):
    p = init_instance(tmp_path / "inst", "research")
    # Set evidence.threshold to 0.55 (neither the recorded old default 0.70 nor current 0.20).
    eval_file = p / "config" / "evaluation.yaml"
    eval_file.write_text(eval_file.read_text(encoding="utf-8").replace("threshold: 0.20", "threshold: 0.55"),
                         encoding="utf-8")

    plan = inspect_instance(Instance(p))
    ev_report = next(c for c in plan.configs if c.name == "evaluation.yaml")
    assert not ev_report.changed_defaults
    assert any(o.path == "evidence.threshold" and o.instance_value == 0.55 for o in ev_report.owner_choices)

    assert cli.main(["upgrade-instance", "--instance", str(p), "--apply", "--take-new-defaults"]) == 0
    assert "already up to date" in capsys.readouterr().out
    assert yaml.safe_load(eval_file.read_text())["evidence"]["threshold"] == 0.55


def test_changed_defaults_chain_jumps_to_current_template_value(tmp_path):
    p = init_instance(tmp_path / "inst", "research")
    eval_file = p / "config" / "evaluation.yaml"
    eval_file.write_text(eval_file.read_text(encoding="utf-8").replace("threshold: 0.20", "threshold: 0.85"),
                         encoding="utf-8")
    custom_record = tmp_path / "changed_defaults.yaml"
    custom_record.write_text(
        "changes:\n"
        "  - file: evaluation.yaml\n"
        "    setting: evidence.threshold\n"
        "    old: 0.85\n"
        "    new: 0.70\n"
        "    why: first adjustment\n"
        "  - file: evaluation.yaml\n"
        "    setting: evidence.threshold\n"
        "    old: 0.70\n"
        "    new: 0.20\n"
        "    why: second adjustment\n",
        encoding="utf-8",
    )
    inst = Instance(p)
    plan = inspect_instance(inst, changed_defaults_path=custom_record)
    ev_report = next(c for c in plan.configs if c.name == "evaluation.yaml")
    assert len(ev_report.changed_defaults) == 1
    assert ev_report.changed_defaults[0].instance_value == 0.85
    assert ev_report.changed_defaults[0].template_value == 0.20

    apply_upgrade(inst, take_new_defaults=True, changed_defaults_path=custom_record)
    assert yaml.safe_load(eval_file.read_text())["evidence"]["threshold"] == 0.20


# ---------- full clean idempotency (second report reports nothing) ----------

def test_second_run_after_clean_upgrade_reports_nothing(tmp_path, capsys):
    p = init_instance(tmp_path / "old", "research")
    # Remove keys, add retired key, set old default, edit role, remove template assignment,
    # add owner's own assignment (no lasting custom values or unknown keys).
    (p / "config" / "agents.yaml").unlink()
    costs_lines = [line for line in (p / "config" / "costs.yaml").read_text().splitlines()
                   if not line.startswith("cash_rate_flat_annual:")]
    (p / "config" / "costs.yaml").write_text("\n".join(costs_lines) + "\n", encoding="utf-8")
    eval_text = (p / "config" / "evaluation.yaml").read_text(encoding="utf-8")
    eval_text = eval_text.replace("threshold: 0.20", "threshold: 0.70", 1) + "\ntrials:\n  alpha: 0.05\n"
    (p / "config" / "evaluation.yaml").write_text(eval_text, encoding="utf-8")
    (p / "roles" / "finder.md").write_text("outdated role\n", encoding="utf-8")
    (p / "assignments" / "finder_open.md").unlink()
    (p / "assignments" / "my_own.md").write_text("keep me\n", encoding="utf-8")

    assert cli.main(["upgrade-instance", "--instance", str(p), "--apply", "--roles", "--take-new-defaults"]) == 0
    capsys.readouterr()

    # Second run (report mode) reports nothing differing!
    assert cli.main(["upgrade-instance", "--instance", str(p)]) == 0
    out = capsys.readouterr().out
    assert "Up to date: nothing differs from the current templates." in out
    assert (p / "assignments" / "my_own.md").read_text(encoding="utf-8") == "keep me\n"


def test_misplaced_unknown_key_relocated_once_and_then_idempotent(tmp_path, capsys):
    p = init_instance(tmp_path / "inst", "research")
    costs = p / "config" / "costs.yaml"
    costs.write_text("custom_flag: true  # keep me\n" + costs.read_text(encoding="utf-8"), encoding="utf-8")

    assert cli.main(["upgrade-instance", "--instance", str(p), "--apply"]) == 0
    capsys.readouterr()
    text = costs.read_text(encoding="utf-8")
    assert INSTANCE_ONLY_TITLE in text
    assert text.index("cash_rate_flat_annual:") < text.index(INSTANCE_ONLY_TITLE) < text.index("custom_flag: true")
    assert "# keep me" in text

    # Second `--apply` is a no-op and makes no new backup.
    snap = _snapshot(p)
    assert cli.main(["upgrade-instance", "--instance", str(p), "--apply"]) == 0
    assert "already up to date" in capsys.readouterr().out
    assert _snapshot(p) == snap


# ---------- post-write validation & rollback ----------

@pytest.mark.parametrize("filename, corrupt_snippet, expected_error", [
    ("research.yaml", "unknown_research_key: 123\n", "unknown setting"),
    ("research.yaml", "walk_forward_gap: 900\n", "walk_forward_gap"),
    ("evaluation.yaml", "unknown_eval_key: 1\n", "unknown evaluation setting"),
    ("evaluation.yaml", "evidence:\n  threshold: 1.5\n", "evidence.threshold"),
    ("costs.yaml", "spread_bps: -2.0\n", "spread_bps"),
    ("universe.yaml", "benchmark_fund: NOT_IN_TRADEABLE\n", "benchmark_fund"),
    ("data.yaml", "funds_source: bogus_vendor\n", "funds_source"),
    ("data.yaml", "cache_limit_mb: .inf\n", "cache_limit_mb"),
    ("runner.yaml", "limits:\n  decision_seconds: 999\n", "decision_seconds"),
    ("budgets.yaml", "per_run:\n  max_trials: 0\n", "max_trials"),
    ("budgets.yaml", "efforts:\n  signal_finder: huge\n", "effort must be one of"),
    ("agents.yaml", "work_dir: relative/path\n", "work_dir"),
    ("storage.yaml", "backend: s3\n", "storage.s3.bucket"),
    ("storage.yaml", "backend: s3\ns3:\n  bucket: b\n  lake_folder: /\n  region: us-east-1\n", "storage.s3.lake_folder"),
    ("storage.yaml", "backend: s3\ns3:\n  bucket: b\n  lake_folder: ../escape\n  region: us-east-1\n", "storage.s3.lake_folder"),
])
def test_validation_failure_restores_backup_and_prints_error(
    tmp_path, capsys, filename, corrupt_snippet, expected_error
):
    p = init_instance(tmp_path / "broken", "research")
    # Trigger a real upgrade (missing agents.yaml or cash_rate_flat_annual + missing assignment)
    # alongside a corrupt value so `--apply` writes and then rolls back on validation failure.
    if filename != "agents.yaml":
        (p / "config" / "agents.yaml").unlink()
    else:
        costs_lines = [line for line in (p / "config" / "costs.yaml").read_text().splitlines()
                       if not line.startswith("cash_rate_flat_annual:")]
        (p / "config" / "costs.yaml").write_text("\n".join(costs_lines) + "\n", encoding="utf-8")
    (p / "assignments" / "evaluator_one.md").unlink()
    (p / "roles" / "finder.md").write_text("custom role before failure\n", encoding="utf-8")

    # Apply the corrupt snippet onto the target config file (keeping valid sibling keys).
    target = p / "config" / filename
    current = yaml.safe_load(target.read_text(encoding="utf-8"))
    patch = yaml.safe_load(corrupt_snippet)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(current.get(k), dict):
            current[k].update(v)
        else:
            current[k] = v
    target.write_text(yaml.safe_dump(current, sort_keys=False), encoding="utf-8")

    before_config = _snapshot(p / "config")
    before_roles = _snapshot(p / "roles")
    before_assignments = _snapshot(p / "assignments")

    rc = cli.main(["upgrade-instance", "--instance", str(p), "--apply", "--roles"])
    captured = capsys.readouterr()

    assert rc == 2
    assert "Backup:" in captured.out
    assert expected_error in captured.err
    assert "restored backup" in captured.err

    # Config, roles and assignments are restored identically to their pre-upgrade state!
    assert _snapshot(p / "config") == before_config
    assert _snapshot(p / "roles") == before_roles
    assert _snapshot(p / "assignments") == before_assignments


def test_storage_validation_works_offline_for_s3_and_does_not_create_lake_dir(tmp_path):
    p = init_instance(tmp_path / "local-inst", "research")
    assert not (p / "lake").exists()
    validate_instance_configs(Instance(p))
    assert not (p / "lake").exists(), "validation must not create lake/ as a side effect"

    # Valid S3 config passes offline without AWS credentials in .env or network calls.
    (p / "config" / "storage.yaml").write_text(
        "backend: s3\n"
        "local:\n"
        "  lake_path: lake\n"
        "s3:\n"
        "  bucket: example-test-bucket\n"
        "  lake_folder: research-lake\n"
        "  region: us-east-1\n"
        "  role_arn: \"\"\n"
        "  endpoint_url: \"\"\n"
        "  sts_endpoint_url: \"\"\n"
        "  use_sha256_checksum: true\n",
        encoding="utf-8",
    )
    validate_instance_configs(Instance(p))


# ---------- calibration instance & missing roles/assignments folders ----------

def test_calibration_instance_inverse_of_and_known_answers_example(tmp_path, capsys):
    p = init_instance(tmp_path / "cal", "calibration")
    # Customize inverse_of (should be treated as a single value map, not individual missing/unknown keys).
    (p / "config" / "universe.yaml").write_text(
        "tradeable: [SPY, QQQ, SH]\n"
        "non_traded: [BIL]\n"
        "benchmark_fund: SPY\n"
        "series: []\n"
        "more_series: []\n"
        "inverse_of: {SH: SPY}  # only SH\n",
        encoding="utf-8",
    )
    # Remove known_answers.example.yaml and customize relationships in a second check.
    (p / "config" / "known_answers.example.yaml").unlink()

    plan = inspect_instance(Instance(p))
    uni_rep = next(c for c in plan.configs if c.name == "universe.yaml")
    assert not uni_rep.missing_settings
    assert not uni_rep.extra_settings
    assert any(o.path == "inverse_of" and o.instance_value == {"SH": "SPY"} for o in uni_rep.owner_choices)
    ka_rep = next(c for c in plan.configs if c.name == "known_answers.example.yaml")
    assert ka_rep.missing_file

    assert cli.main(["upgrade-instance", "--instance", str(p), "--apply"]) == 0
    capsys.readouterr()
    assert (p / "config" / "known_answers.example.yaml").is_file()
    assert yaml.safe_load((p / "config" / "universe.yaml").read_text())["inverse_of"] == {"SH": "SPY"}

    # Customize relationships in known_answers.example.yaml and remove match_threshold to force rebuild;
    # verify template's `# Optional: the windows...` comment is preserved cleanly without double `#`.
    ka = p / "config" / "known_answers.example.yaml"
    ka.write_text(
        "store: disguised\n"
        "expect_nothing: false\n"
        "relationships:\n"
        "  - id: pair-x-y\n"
        "    kind: pair\n"
        "    symbols: [XXX, YYY]\n"
        "windows:\n"
        "  pair: [10, 20]\n"
        "  volatility_persistence: [5, 10]\n",
        encoding="utf-8",
    )
    assert cli.main(["upgrade-instance", "--instance", str(p), "--apply"]) == 0
    ka_text = ka.read_text(encoding="utf-8")
    assert "# Optional: the windows" in ka_text
    assert "# #" not in ka_text
    assert yaml.safe_load(ka_text)["match_threshold"] == 0.5
    assert yaml.safe_load(ka_text)["relationships"][0]["id"] == "pair-x-y"


def test_very_old_instance_missing_roles_and_assignments_dirs_and_rollback(tmp_path, capsys):
    p = init_instance(tmp_path / "very-old", "research")
    shutil.rmtree(p / "roles")
    shutil.rmtree(p / "assignments")

    # First verify rollback removes newly created roles/ and assignments/ if validation fails.
    (p / "config" / "research.yaml").write_text("bad_key: 1\n", encoding="utf-8")
    assert cli.main(["upgrade-instance", "--instance", str(p), "--apply"]) == 2
    capsys.readouterr()
    assert not (p / "roles").exists()
    assert not (p / "assignments").exists()

    # Fix research.yaml and apply cleanly.
    shutil.copyfile(TEMPLATES / "config" / "research.yaml", p / "config" / "research.yaml")
    assert cli.main(["upgrade-instance", "--instance", str(p), "--apply"]) == 0
    out = capsys.readouterr().out
    assert "Copied missing role texts:" in out
    assert "Replaced role texts:" not in out
    assert sorted(f.name for f in (p / "roles").iterdir()) == sorted(
        f.name for f in (TEMPLATES / "roles").iterdir() if f.is_file()
    )
    assert sorted(f.name for f in (p / "assignments").iterdir()) == sorted(
        f.name for f in (TEMPLATES / "assignments").iterdir() if f.is_file()
    )


# ---------- CLI flag validation, env var, edge inputs ----------

def test_cli_flags_and_env_var_and_bad_yaml(tmp_path, monkeypatch, capsys):
    p = init_instance(tmp_path / "inst", "research")

    # Missing instance fails with exit 2.
    monkeypatch.delenv("RESEARCH_INSTANCE", raising=False)
    assert cli.main(["upgrade-instance"]) == 2
    assert "no instance given" in capsys.readouterr().err

    # --roles and --take-new-defaults require --apply.
    assert cli.main(["upgrade-instance", "--instance", str(p), "--roles"]) == 2
    assert "--roles requires --apply" in capsys.readouterr().err
    assert cli.main(["upgrade-instance", "--instance", str(p), "--take-new-defaults"]) == 2
    assert "--take-new-defaults requires --apply" in capsys.readouterr().err

    # Works via RESEARCH_INSTANCE environment variable.
    monkeypatch.setenv("RESEARCH_INSTANCE", str(p))
    assert cli.main(["upgrade-instance"]) == 0
    assert "Up to date" in capsys.readouterr().out

    # Empty YAML file is treated as an empty mapping and populated on --apply.
    (p / "config" / "agents.yaml").write_text("# empty file\n", encoding="utf-8")
    assert cli.main(["upgrade-instance", "--apply"]) == 0
    capsys.readouterr()
    assert yaml.safe_load((p / "config" / "agents.yaml").read_text())["auth"] == "login"

    # Malformed YAML refuses cleanly with exit 2 without touching files.
    (p / "config" / "costs.yaml").write_text("spread_bps: [unclosed\n", encoding="utf-8")
    assert cli.main(["upgrade-instance"]) == 2
    assert "not valid YAML" in capsys.readouterr().err


def test_inline_comments_preserve_following_section_comments_and_custom_files(tmp_path, capsys):
    p = init_instance(tmp_path / "inst", "research")

    # Owner adds inline comments on keys that immediately precede template block comments,
    # while missing another key so the files are rebuilt.
    (p / "config" / "evaluation.yaml").write_text(
        "holdout_last_day:\n"
        "bars_per_year: 252\n"
        "stress:\n"
        "  seed: 0  # deterministic stress seed\n",
        encoding="utf-8",
    )
    (p / "config" / "research.yaml").write_text(
        "max_strategies_per_signal: 5  # cap at five\n",
        encoding="utf-8",
    )
    # Unquoted YAML date matching template's quoted date should not be flagged as differing.
    data_text = (p / "config" / "data.yaml").read_text(encoding="utf-8").replace(
        'history_start: "2016-12-22"', "history_start: 2016-12-22"
    )
    (p / "config" / "data.yaml").write_text(data_text, encoding="utf-8")
    # Extra custom files in config/ and roles/ must not be touched or deleted even with --roles.
    (p / "config" / "known_answers.custom.yaml").write_text("store: curated\nexpect_nothing: true\n", encoding="utf-8")
    (p / "roles" / "owner_notes.md").write_text("private notes\n", encoding="utf-8")
    (p / "roles" / "finder.md").write_text("edited role\n", encoding="utf-8")

    plan = inspect_instance(Instance(p))
    data_rep = next(c for c in plan.configs if c.name == "data.yaml")
    assert not data_rep.owner_choices

    assert cli.main(["upgrade-instance", "--instance", str(p), "--apply", "--roles"]) == 0
    capsys.readouterr()

    ev_out = (p / "config" / "evaluation.yaml").read_text(encoding="utf-8")
    assert "seed: 0  # deterministic stress seed" in ev_out
    assert "# Gate 4. No trial count enters it: the count is reported, and decides nothing." in ev_out
    assert "screen:" in ev_out

    res_out = (p / "config" / "research.yaml").read_text(encoding="utf-8")
    assert "max_strategies_per_signal: 5" in res_out and "# cap at five" in res_out
    assert "# A strategy may hold only the funds named in the outcomes" in res_out
    assert "strategy_funds_from_signals: true" in res_out

    assert (p / "config" / "known_answers.custom.yaml").read_text(encoding="utf-8") == (
        "store: curated\nexpect_nothing: true\n"
    )
    assert (p / "roles" / "owner_notes.md").read_text(encoding="utf-8") == "private notes\n"


# ---------- restoring comments & layout on files that already have all settings ----------

@pytest.mark.parametrize("kind", ["research", "calibration"])
def test_bare_files_with_all_settings_get_template_comments_and_layout_back(tmp_path, capsys, kind):
    p = init_instance(tmp_path / f"bare-{kind}", kind)
    # Rewrite every template config file without comments (and sorted keys), plus keep an owner
    # value and an owner inline comment on one line in costs.yaml.
    original_values: dict[str, object] = {}
    for name, _ in template_config_files(kind):
        f = p / "config" / name
        data = yaml.safe_load(f.read_text(encoding="utf-8"))
        if name == "costs.yaml":
            data["spread_bps"] = 1.25
        original_values[name] = data
        bare = yaml.safe_dump(data, sort_keys=True)
        if name == "costs.yaml":
            bare = bare.replace("spread_bps: 1.25\n", "spread_bps: 1.25  # measured from broker\n")
        f.write_text(bare, encoding="utf-8")

    # Report lists the bare files as differing in comments or layout, with no missing settings.
    assert cli.main(["upgrade-instance", "--instance", str(p)]) == 0
    report = capsys.readouterr().out
    assert "Comments or layout differ from the template" in report
    assert "Missing settings" not in report

    # --apply rebuilds every bare file, restores template comments, keeps all values and owner comment.
    assert cli.main(["upgrade-instance", "--instance", str(p), "--apply"]) == 0
    apply_out = capsys.readouterr().out
    assert "Backup:" in apply_out
    assert "Updated config files:" in apply_out

    for name, expected in original_values.items():
        rebuilt_text = (p / "config" / name).read_text(encoding="utf-8")
        assert "#" in rebuilt_text, f"{name} should have template comments restored"
        assert yaml.safe_load(rebuilt_text) == expected, f"{name} values changed unexpectedly"

    costs_text = (p / "config" / "costs.yaml").read_text(encoding="utf-8")
    assert "# PLACEHOLDER ASSUMPTIONS" in costs_text
    assert "# measured from broker" in costs_text

    # Second report no longer flags layout differences, and second --apply changes nothing.
    assert cli.main(["upgrade-instance", "--instance", str(p)]) == 0
    report2 = capsys.readouterr().out
    assert "Comments or layout differ from the template" not in report2

    snap = _snapshot(p)
    backups_before = list((p / "backups").iterdir())
    assert cli.main(["upgrade-instance", "--instance", str(p), "--apply"]) == 0
    assert "already up to date" in capsys.readouterr().out
    assert _snapshot(p) == snap
    assert list((p / "backups").iterdir()) == backups_before


# ---------- setting found in the wrong section ----------

def test_setting_in_wrong_section_reported_plainly_and_left_where_it_is(tmp_path, capsys):
    p = init_instance(tmp_path / "misplaced", "research")

    # Put quality.intraday_price_tolerance under intraday:, and quality.jump_threshold at top level.
    (p / "config" / "data.yaml").write_text(
        "funds_source: massive\n"
        "history_start: \"2016-12-22\"\n"
        "market_days_start: \"2016-12-22\"\n"
        "jump_threshold: 0.30\n"
        "intraday:\n"
        "  history_start: \"2017-01-01\"\n"
        "  extended_hours: false\n"
        "  intraday_price_tolerance: 0.02\n"
        "cap_date: \"2024-12-31\"\n"
        "cache_limit_mb: 2048\n"
        "massive:\n"
        "  base_url: \"https://api.massive.com\"\n"
        "  max_concurrent_requests: 5\n"
        "yahoo:\n"
        "  base_url: \"https://query2.finance.yahoo.com\"\n"
        "  min_seconds_between_requests: 1.0\n"
        "quality:\n"
        "  intraday_volume_tolerance: 0.01\n"
        "  max_listed_items: 25\n",
        encoding="utf-8",
    )
    # Also put holdout.max_tests_per_family under evidence: in evaluation.yaml.
    eval_data = yaml.safe_load((p / "config" / "evaluation.yaml").read_text(encoding="utf-8"))
    eval_data.pop("holdout")
    eval_data["evidence"]["max_tests_per_family"] = 5
    (p / "config" / "evaluation.yaml").write_text(yaml.safe_dump(eval_data, sort_keys=False), encoding="utf-8")

    assert cli.main(["upgrade-instance", "--instance", str(p)]) == 0
    out = capsys.readouterr().out
    assert "intraday.intraday_price_tolerance is not a setting; the template has quality.intraday_price_tolerance" in out
    assert "jump_threshold is not a setting; the template has quality.jump_threshold" in out
    assert "evidence.max_tests_per_family is not a setting; the template has holdout.max_tests_per_family" in out

    # Restore valid evaluation.yaml and apply to data.yaml: misplaced values stay where the owner
    # put them (never silently moved), while missing template keys take the template defaults.
    shutil.copyfile(TEMPLATES / "config" / "evaluation.yaml", p / "config" / "evaluation.yaml")
    assert cli.main(["upgrade-instance", "--instance", str(p), "--apply"]) == 0
    capsys.readouterr()

    upgraded_data = yaml.safe_load((p / "config" / "data.yaml").read_text(encoding="utf-8"))
    assert upgraded_data["jump_threshold"] == 0.30
    assert upgraded_data["intraday"]["intraday_price_tolerance"] == 0.02
    assert upgraded_data["quality"]["jump_threshold"] == 0.25
    assert upgraded_data["quality"]["intraday_price_tolerance"] == 0.01


# ---------- partial assignment write & OverflowError rollback ----------

def test_failed_assignment_copy_rolls_back_partial_file(tmp_path, monkeypatch):
    p = init_instance(tmp_path / "partial", "research")
    shutil.rmtree(p / "assignments")
    (p / "config" / "agents.yaml").unlink()

    real_copyfile = shutil.copyfile

    def fail_on_assignment(src, dst, *a, **k):
        if Path(dst).parent.name == "assignments":
            Path(dst).write_text("partial", encoding="utf-8")
            raise OSError("simulated disk full")
        return real_copyfile(src, dst, *a, **k)

    monkeypatch.setattr("engine.upgrade.shutil.copyfile", fail_on_assignment)
    with pytest.raises(UpgradeError, match="simulated disk full"):
        apply_upgrade(Instance(p))

    assert not (p / "assignments").exists()
    assert not (p / "config" / "agents.yaml").exists()


def test_overflow_error_during_validation_triggers_rollback(tmp_path, monkeypatch):
    p = init_instance(tmp_path / "overflow", "research")
    (p / "config" / "agents.yaml").unlink()

    def raise_overflow(*a, **k):
        raise OverflowError("cannot convert float infinity to integer")

    monkeypatch.setattr("engine.upgrade.validate_instance_configs", raise_overflow)
    with pytest.raises(UpgradeError, match="restored backup"):
        apply_upgrade(Instance(p))

    assert not (p / "config" / "agents.yaml").exists()


def test_apply_summary_distinguishes_copied_missing_vs_replaced_roles(tmp_path, capsys):
    p = init_instance(tmp_path / "roles-msg", "research")
    (p / "roles" / "evaluator.md").unlink()
    (p / "roles" / "finder.md").write_text("edited finder role\n", encoding="utf-8")

    # Without --roles: only copies missing evaluator.md and reports "Copied missing role texts".
    assert cli.main(["upgrade-instance", "--instance", str(p), "--apply"]) == 0
    out1 = capsys.readouterr().out
    assert "Copied missing role texts: evaluator.md" in out1
    assert "Replaced role texts:" not in out1

    # With --roles: replaces differing finder.md and reports "Replaced role texts".
    assert cli.main(["upgrade-instance", "--instance", str(p), "--apply", "--roles"]) == 0
    out2 = capsys.readouterr().out
    assert "Replaced role texts: finder.md" in out2
    assert "Copied missing role texts:" not in out2


def test_block_scalar_containing_retired_header_is_preserved(tmp_path, capsys):
    p = init_instance(tmp_path / "block-scalar", "research")
    costs = p / "config" / "costs.yaml"
    costs.write_text(
        "commission_per_order: 0.0\n"
        "commission_per_share: 0.0\n"
        "spread_bps: 2.0\n"
        "spread_bps_by_fund: {}\n"
        "slippage_bps: 1.0\n"
        "cash_rate_source: BIL\n"
        "broker_account_note: |\n"
        f"  {RETIRED_HEADER}\n"
        "  # trials: retained for reference\n",
        encoding="utf-8",
    )

    assert cli.main(["upgrade-instance", "--instance", str(p), "--apply"]) == 0
    capsys.readouterr()

    loaded = yaml.safe_load(costs.read_text(encoding="utf-8"))
    assert loaded["cash_rate_flat_annual"] == 0.0
    assert loaded["broker_account_note"] == f"{RETIRED_HEADER}\n# trials: retained for reference\n"


def test_apply_refuses_symlinks_without_modifying_external_targets(tmp_path, capsys):
    p = init_instance(tmp_path / "symlinked", "research")
    external = tmp_path / "external_costs.yaml"
    external.write_text("spread_bps: 1.5\n", encoding="utf-8")
    (p / "config" / "costs.yaml").unlink()
    (p / "config" / "costs.yaml").symlink_to(external)

    rc = cli.main(["upgrade-instance", "--instance", str(p), "--apply"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "symbolic link" in err
    assert external.read_text(encoding="utf-8") == "spread_bps: 1.5\n"
    assert not (p / "backups").exists()

    # Also refuses symlinked role files when --roles is passed.
    (p / "config" / "costs.yaml").unlink()
    shutil.copyfile(TEMPLATES / "config" / "costs.yaml", p / "config" / "costs.yaml")
    ext_role = tmp_path / "external_finder.md"
    ext_role.write_text("external role text\n", encoding="utf-8")
    (p / "roles" / "finder.md").unlink()
    (p / "roles" / "finder.md").symlink_to(ext_role)

    rc = cli.main(["upgrade-instance", "--instance", str(p), "--apply", "--roles"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "symbolic link" in err
    assert ext_role.read_text(encoding="utf-8") == "external role text\n"
    assert not (p / "backups").exists()


def test_pyyaml_constructor_error_triggers_rollback(tmp_path, capsys):
    p = init_instance(tmp_path / "custom-tag", "research")
    (p / "config" / "agents.yaml").unlink()
    costs = p / "config" / "costs.yaml"
    costs.write_text(costs.read_text(encoding="utf-8") + "broker_account_note: !owner tfsa\n", encoding="utf-8")
    before_config = _snapshot(p / "config")

    rc = cli.main(["upgrade-instance", "--instance", str(p), "--apply"])
    captured = capsys.readouterr()
    assert rc == 2
    assert "Backup:" in captured.out
    assert "restored backup" in captured.err
    assert _snapshot(p / "config") == before_config
    assert not (p / "config" / "agents.yaml").exists()



