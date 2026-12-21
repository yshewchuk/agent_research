"""A trial: several agents on the same store, each tested independently.

    research agent trial --store STORE --out DIR [--runs N] [--variants a,b,c] [--answers FILE] ...

Runs that share a ledger are not independent: the second finder reads the first one's
registered signals through `search_ledger`. So each run of a trial gets its own throwaway
instance, a copy of the source instance's configuration, `.env`, secrets and texts that
reads the same data lake but starts with an empty ledger, empty reports and an empty cache.

A trial of a later role needs earlier work to build on: a developer works from registered
signals. `seed_ledger` (`--seed-ledger DIR`) names an instance whose ledger is copied into every
throwaway instance before its agent starts, so each run starts from the same registered work
and still cannot see what the other runs of the trial do.

The trial then runs the agents, a few at a time, copies each run's transcript, summary and
charts into the output folder, scores the runs if an answers file is given, and writes a
combined report. The throwaway instances are kept unless the caller says otherwise, and their
paths are printed.

A throwaway instance shares its lake with the source. It is marked as a copy in its
config/instance.yaml, and `research purge-data` refuses to run on it: delete its directory.
"""
from __future__ import annotations

import json
import os
import secrets
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from ..config import Instance
from ..instance import TEXT_FOLDERS, init_instance
from ..ledger import now_utc
from ..runs import ROLES
from ..workingcopy import STORE_ROOTS
from . import AgentError
from .launcher import resolve_assignment, run_agent
from .scoring import check_output_dir, combine, format_scorecard, load_answers, score_run, write_scorecard
from .settings import check_outside, instance_text, load_agents_config, model_for

COPY_MARK = "trial_copy_of"
MANIFEST, REPORT = "trial.json", "report.txt"


def make_trial_instance(source: Instance, target: Path, seed: Instance | None = None) -> Instance:
    """A throwaway instance beside nothing of the source's but its lake: same configuration,
    `.env`, secrets, role and assignment texts; its own ledger, empty unless `seed` is given
    (then a copy of the seed instance's ledger), and its own empty reports and cache."""
    path = init_instance(target, source.kind if source.kind in ("research", "calibration") else "research")
    if seed is not None:
        shutil.rmtree(path / "ledger")
        shutil.copytree(seed.ledger_dir, path / "ledger", symlinks=True)
    for f in sorted(source.config_dir.glob("*.yaml")):
        shutil.copyfile(f, path / "config" / f.name)

    # a relative lake path means "inside the instance": point the copy at the source's lake
    storage_file = path / "config" / "storage.yaml"
    storage = yaml.safe_load(storage_file.read_text()) or {}
    if storage.get("backend") == "local":
        lake = Path(str((storage.get("local") or {}).get("lake_path") or "lake")).expanduser()
        storage["local"] = dict(storage.get("local") or {}, lake_path=str(lake if lake.is_absolute() else source.path / lake))
        storage_file.write_text(yaml.safe_dump(storage))

    mark = yaml.safe_load((path / "config" / "instance.yaml").read_text()) or {}
    mark[COPY_MARK] = str(source.path)
    (path / "config" / "instance.yaml").write_text(yaml.safe_dump(mark))

    if (source.path / ".env").is_file():
        shutil.copyfile(source.path / ".env", path / ".env")
    os.chmod(path / ".env", 0o600)
    if source.secrets_dir.is_dir():           # the disguise mapping: list_universe needs it to say what is tradeable
        shutil.copytree(source.secrets_dir, path / "secrets", dirs_exist_ok=True)
        os.chmod(path / "secrets", 0o700)
        for f in (path / "secrets").rglob("*"):
            os.chmod(f, 0o700 if f.is_dir() else 0o600)
    for folder in TEXT_FOLDERS:
        if (source.path / folder).is_dir():
            shutil.copytree(source.path / folder, path / folder, dirs_exist_ok=True)
    return Instance(path)


def _write(path: Path, text: str) -> None:
    with open(os.open(path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600), "w", encoding="utf-8") as fh:
        fh.write(text)


def _keep_records(inst: Instance, run_id: str, target: Path, with_ledger: bool) -> None:
    """Copy a run's transcript, summary and charts (and, when the instance is about to be
    deleted, its ledger's files) into the output folder."""
    source = inst.reports_dir / "runs" / run_id
    if source.is_dir():
        shutil.copytree(source, target, dirs_exist_ok=True)
    if with_ledger:
        shutil.copytree(inst.ledger_dir, target / "ledger-copy", dirs_exist_ok=True, ignore=shutil.ignore_patterns(".git"))


def _number(value, fmt: str) -> str:
    return "n/a" if value is None else format(value, fmt)


def _developer_lines(s: dict) -> list[str]:
    lines = [f"  tool calls: {(s.get('tool_calls') or {}).get('total')}; trials: {s.get('trials')}; "
             f"backtests: {s.get('backtests', 0)}; strategies submitted: {len(s.get('strategies_submitted') or [])}; "
             f"declined: {len(s.get('declines') or [])}"]
    for st in s.get("strategies_submitted") or []:
        h = st.get("headline") or {}
        lines.append(f"    {st['strategy_id']}: {st['title']} (signals: {', '.join(st.get('signals') or []) or 'none'})")
        lines.append(f"      development: Sharpe {_number(h.get('sharpe'), '.2f')}, annualised return "
                     f"{_number(h.get('annualised_return'), '.2%')}, max drawdown {_number(h.get('max_drawdown'), '.2%')}, "
                     f"walk-forward Sharpe {_number(h.get('walk_forward_sharpe'), '.2f')}, "
                     f"fixed-mix Sharpe {_number(h.get('fixed_mix_sharpe'), '.2f')}")
    for d in s.get("declines") or []:
        lines.append(f"    {d['decline_id']}: declined {', '.join(d.get('signal_ids') or [])}")
    return lines


def format_report(manifest: dict, scorecard: dict | None) -> str:
    lines = ["Agent trial", "",
             f"Store: {manifest['store']}; role: {manifest['role']}; assignment: {manifest['assignment']}; "
             f"model: {manifest['model']}",
             f"Started {manifest['started']}, finished {manifest['finished']}"]
    if manifest.get("seed_ledger"):
        lines.append(f"Each instance started with a copy of the ledger of {manifest['seed_ledger']}")
    lines.append("")
    for r in manifest["runs"]:
        s = r.get("summary") or {}
        lines.append(f"Run {r['label']}" + (f" (method {r['variant']})" if r.get("variant") else ""))
        lines.append(f"  instance: {r['instance']}" + ("" if r["instance_kept"] else " (deleted)"))
        lines.append(f"  run: {r.get('run') or 'not started'}")
        lines.append(f"  ended: {r['ended']}" + (f" ({r['detail']})" if r.get("detail") else ""))
        if s:
            cost = s.get("cost_usd")
            lines.append(f"  turns: {s.get('turns')}; cost: " + ("n/a" if cost is None else f"${cost:.2f}")
                         + f"; wall time: {s.get('wall_seconds')} s")
            if manifest["role"] == "developer":
                lines += _developer_lines(s)
            else:
                lines.append(f"  tool calls: {(s.get('tool_calls') or {}).get('total')}; trials: {s.get('trials')}; "
                             f"signals registered: {len(s.get('signals_registered') or [])}; report_nothing_found "
                             + ("called" if s.get("nothing_found_reported") else "not called"))
                for sig in s.get("signals_registered") or []:
                    lines.append(f"    {sig['signal_id']} ({sig['status']}): {sig['title']}")
            lines.append(f"  records: {r.get('records')}")
            lines.append("  final report:")
            lines += ["    " + line for line in (s.get("final_text") or "(none)").splitlines()]
        lines.append("")
    if scorecard is not None:
        lines += ["-" * 60, "", format_scorecard(scorecard)]
    return "\n".join(lines).rstrip() + "\n"


def run_trial(source: Instance, out: str | Path, store: str, assignment: str = "finder_open.md", role: str = "finder",
              variants: list[str | None] | None = None, runs: int | None = None, answers_file: str | Path | None = None,
              parallel: int | None = None, model: str | None = None, max_turns: int | None = None,
              instances_dir: str | Path | None = None, keep: bool = True, say=print,
              seed_ledger: str | Path | None = None) -> dict:
    """Run a trial and return its manifest. Everything is written under `out`."""
    if role not in ROLES:
        raise AgentError(f"role must be one of: {', '.join(ROLES)}")
    if store not in STORE_ROOTS:
        raise AgentError(f"store must be one of: {', '.join(STORE_ROOTS)}")
    variants = list(variants) if variants else [None]
    count = int(runs) if runs else len(variants)
    if count < 1:
        raise AgentError("a trial needs at least one run")
    plan = [variants[i % len(variants)] for i in range(count)]

    # everything that can be checked is checked before any instance is made
    out = check_outside(Path(out), source, "the output folder")
    homes = check_outside(Path(instances_dir) if instances_dir else out / "instances", source,
                          "the folder for the throwaway instances")
    answers = load_answers(answers_file) if answers_file else None
    seed = None
    if seed_ledger is not None:
        seed = Instance(Path(seed_ledger).expanduser().resolve())
        if not (seed.ledger_dir / ".git").is_dir():
            raise AgentError(f"{seed.path} holds no ledger to seed the trial with")
        check_outside(out, seed, "the output folder")              # a copy must never contain itself
        check_outside(homes, seed, "the folder for the throwaway instances")
    if answers is not None:
        check_output_dir(out, [source])
        if answers.store != store:
            raise AgentError(f"the answers file is for the {answers.store} store, not the {store} store")
    chosen_model = model_for(source, role, model)
    assignment_file, _text = resolve_assignment(source, assignment)
    for v in {v for v in plan if v}:
        instance_text(source, "assignments", f"{role}_method_{v}.md")
    workers = int(parallel) if parallel else load_agents_config(source).parallel
    if workers < 1:
        raise AgentError("--parallel must be at least 1")
    if (out / MANIFEST).exists():
        raise AgentError(f"{out} already holds a trial; choose another output folder")
    out.mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    homes.mkdir(parents=True, exist_ok=True)
    os.chmod(homes, 0o700)

    entries = []
    for i, variant in enumerate(plan, 1):
        inst = make_trial_instance(source, homes / f"i-{secrets.token_hex(4)}", seed)
        entries.append({"label": f"{i:02d}" + (f"-{variant}" if variant else ""), "variant": variant,
                        "instance": str(inst.path), "instance_kept": True, "run": None, "ended": "not run",
                        "detail": "", "summary": None, "records": None})
        say(f"run {entries[-1]['label']}: instance {inst.path}")
    manifest = {"store": store, "role": role, "assignment": assignment_file.name, "model": chosen_model,
                "max_turns": max_turns, "parallel": workers, "source": str(source.path), "started": now_utc(),
                "finished": None, "answers": answers.as_dict() if answers else None,
                "seed_ledger": str(seed.path) if seed else None, "runs": entries}

    cancel = threading.Event()

    def one(entry: dict) -> None:
        if cancel.is_set():
            return
        try:
            summary = run_agent(Instance(entry["instance"]), role, store, assignment_file, entry["variant"],
                                chosen_model, max_turns, cancel=cancel,
                                say=lambda text, label=entry["label"]: say(f"run {label}: {text}"))
        except Exception as e:  # noqa: BLE001 - one run's failure must not take the others down
            entry.update(ended="error", detail=f"{type(e).__name__}: {e}"[:300])
            return
        entry.update(run=summary.get("run"), ended=summary.get("ended"), detail=summary.get("detail") or "",
                     summary=summary)

    interrupted = None
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        list(pool.map(one, entries))
    except BaseException as e:      # Ctrl-C: tell every running agent to stop, wait for their cleanup
        interrupted = e
        cancel.set()
    finally:
        pool.shutdown(wait=True)

    scorecard = None
    cards = []
    for entry in entries:
        inst = Instance(entry["instance"])
        if entry["run"]:
            records = out / "runs" / entry["label"]
            _keep_records(inst, entry["run"], records, with_ledger=not keep)
            entry["records"] = str(records)
            if answers is not None and interrupted is None:
                try:
                    cards.append(score_run(inst, entry["run"], answers, entry["label"]))
                except Exception as e:  # noqa: BLE001 - reported, and the other runs are still scored
                    entry["scoring_problem"] = f"{type(e).__name__}: {e}"[:300]
        if not keep:
            shutil.rmtree(inst.path, ignore_errors=True)
            entry["instance_kept"] = False
    if cards:
        scorecard = combine(cards, answers)
        write_scorecard(scorecard, out)
    manifest["finished"] = now_utc()
    _write(out / MANIFEST, json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    _write(out / REPORT, format_report(manifest, scorecard))
    if interrupted is not None:
        raise interrupted
    manifest["scorecard"] = scorecard
    return manifest
