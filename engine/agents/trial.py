"""A trial: several agents on the same store, each tested independently.

    research agent trial --store STORE --out DIR [--runs N] [--variants a,b,c] [--answers FILE] ...

Runs that share a ledger are not independent: the second finder reads the first one's
registered signals through `search_ledger`. So each run of a trial gets its own throwaway
instance, a copy of the source instance's configuration, `.env`, disguise mappings and texts that
reads the same data lake but starts with an empty ledger, empty reports and an empty cache.

A trial of a later role needs earlier work to build on: a developer works from registered
signals. `seed_ledger` (`--seed-ledger DIR`) names an instance whose ledger is copied into every
throwaway instance before its agent starts, so each run starts from the same registered work
and still cannot see what the other runs of the trial do. Evaluators start with submissions
from the seed ledger, which defaults to the source instance for that role.

The trial then runs the agents, a few at a time, copies each run's transcript, summary and
charts into the output folder, scores the runs if an answers file is given, and writes a
combined report. The throwaway instances are kept unless the caller says otherwise, and their
paths are printed.

The bench can also have sessions share a record (`rows` of `run_trial`; docs/bench.md, "Sessions that
share a record"): those of a row run one after the other, each in a new instance that starts with the
ledger the one before left. Nothing else is carried over. A session that failed leaves nothing: the
next starts from the ledger before it.

A throwaway instance shares its lake with the source. It is marked as a copy in its
config/instance.yaml, and `research purge-data` refuses to run on it: delete its directory.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path

import yaml

from ..config import Instance
from ..instance import TEXT_FOLDERS, init_instance
from ..ledger import Ledger, now_utc, read_ledger
from ..runner import runner_for
from ..runs import ROLES, store_cap
from ..storage import open_storage
from ..workingcopy import STORE_ROOTS
from . import STORES, AgentError, text_prefix
from .launcher import NEEDS_WEB, resolve_assignment, run_agent
from .review_scoring import combine_reviews, load_review_answers, score_reviews
from .scoring import check_output_dir, combine, format_scorecard, load_answers, score_run, write_scorecard
from .settings import BenchAPI, check_outside, instance_text, load_agents_config, model_for, require_claude, session_effort

COPY_MARK = "trial_copy_of"
_SCORING = threading.Lock()   # trials may run side by side, and the scoring of a run holds its market's tables in memory: one at a time
MANIFEST, REPORT = "trial.json", "report.txt"
FAILED_ENDS = ("error", "gate_failure", "not run")      # any other session is scored on what it did, a limit reached or not
ROWS = "rows.json"            # what a trial of rows has so far, written after every session, to go on from


def _copy_ledger(source: Path, dest: Path) -> Ledger:
    """Copy the files as they stand, including any uncommitted changes, with independent history."""
    with read_ledger(source) as ledger:
        # Maintenance already running can move objects into packs and remove lock files.
        # Let Git transfer the history instead of walking .git, even for a local clone.
        ledger._git("clone", "-q", "--no-local", "--no-checkout", "-o", "origin", ".", str(dest.resolve()))
        copy = Ledger(dest)
        copy._git("remote", "remove", "origin")
        shutil.copytree(source, dest, symlinks=True, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".git"))
        copy._git("reset", "-q")  # build the index without checking out over the copied files
        return copy


@contextmanager
def _snapshot(seed: Instance):
    """Copy one complete ledger under the same lock its writers use."""
    with tempfile.TemporaryDirectory(prefix="research-seed-") as folder:
        yield _copy_ledger(seed.ledger_dir, Path(folder) / "ledger")


def make_trial_instance(source: Instance, target: Path, seed: Instance | Ledger | None = None, *,
                        evaluator_holdout: bool | None = None) -> Instance:
    """A throwaway instance beside nothing of the source's but its lake: same configuration,
    `.env`, disguise mappings, role and assignment texts; its own ledger, empty unless `seed` is given
    (a seed instance or a snapshot of its ledger), and its own empty reports and cache."""
    path = init_instance(target, source.kind if source.kind in ("research", "calibration") else "research")
    if seed is not None:
        shutil.rmtree(path / "ledger")
        ledger_dir = seed.path if isinstance(seed, Ledger) else seed.ledger_dir
        _copy_ledger(ledger_dir, path / "ledger")
    for f in sorted(source.config_dir.glob("*.yaml")):
        shutil.copyfile(f, path / "config" / f.name)
    if evaluator_holdout is not None:
        settings = source.load_config("evaluation")
        settings["agent_may_release_holdout"] = evaluator_holdout
        (path / "config" / "evaluation.yaml").write_text(yaml.safe_dump(settings))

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
        # The answers stay in the original instance. Only the mapping is needed here.
        (path / "secrets").mkdir(mode=0o700, exist_ok=True)
        for store in STORE_ROOTS:
            f = source.secrets_dir / f"{store}_mapping.json"
            if f.is_file():
                copy = path / "secrets" / f.name
                shutil.copyfile(f, copy)
                os.chmod(copy, 0o600)
    for folder in TEXT_FOLDERS:
        if (source.path / folder).is_dir():
            shutil.copytree(source.path / folder, path / folder, dirs_exist_ok=True)
    return Instance(path)


def _drop_key(inst: str | Path) -> None:
    """Take Claude's API key out of a throwaway instance. Its session needs the key, and nothing after it does.
    Where the file cannot be written again, on a full disk, all of it goes."""
    env = Path(inst) / ".env"
    if env.is_file():
        lines = env.read_text().splitlines()
        rest = [line for line in lines if line.partition("=")[0].strip() != "ANTHROPIC_API_KEY"]
        if rest != lines:
            try:
                _replace(env, "\n".join(rest) + "\n")
            except OSError:
                env.unlink()
                env.with_name(f".{env.name}.new").unlink(missing_ok=True)


def remove_keys(out: Path) -> None:
    """Leave no API key of a set-up in a benchmark's output folder, however the benchmark ended."""
    for f in (*(out / "setups").glob("*/*/.env"), *(out / "trials").glob("*/*/instances/*/.env")):
        f.unlink()


def _write(path: Path, text: str) -> None:
    with open(os.open(path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600), "w", encoding="utf-8") as fh:
        fh.write(text)


def _replace(path: Path, text: str) -> None:
    """As `_write`, but never leaves half a file."""
    _write(path.with_name(f".{path.name}.new"), text)
    os.replace(path.with_name(f".{path.name}.new"), path)


def _keep_records(inst: Instance, run_id: str, target: Path, with_ledger: bool) -> None:
    """Copy a run's transcript, summary and charts (and, when the instance is about to be
    deleted, its ledger's files) into the output folder."""
    source = inst.reports_dir / "runs" / run_id
    if source.is_dir():
        shutil.copytree(source, target, dirs_exist_ok=True)
    if with_ledger:
        shutil.copytree(inst.ledger_dir, target / "ledger-copy", dirs_exist_ok=True, ignore=shutil.ignore_patterns(".git"))


def _why_unsound(inst: Instance, entry: dict) -> str | None:
    """Why the ledger a session of a row left must not be built on, or None."""
    summary = entry.get("summary") or {}
    if not entry["run"] or entry["ended"] in FAILED_ENDS:
        return f"the session failed: {entry['detail'] or entry['ended']}"[:300]
    try:
        ledger = Ledger(inst.ledger_dir)
        if ledger.read_run(entry["run"]).get("status") != "closed" or summary.get("ledger_problem"):
            return f"the session's run was not closed: {summary.get('run_end_problem') or summary.get('ledger_problem')}"[:300]
        ledger.trials(entry["run"]), ledger.signals(), ledger.nothing_found()
    except Exception as e:  # noqa: BLE001 - whatever is wrong with it, the next session does without it
        return f"the ledger the session left cannot be read: {type(e).__name__}: {e}"[:300]
    return None


def _refused_as_known(inst: Instance, run_id: str) -> list[str]:
    """The signals of earlier runs under whose name the engine refused one of this run's (check `claim`)."""
    ledger = Ledger(inst.ledger_dir)
    own = {c["signal_id"] for c in ledger.signals() if c.get("run") == run_id}
    refused = [(t.get("rejection") or {}) for t in ledger.trials(run_id) if t["tool"] == "register_signal"]
    named = [m.group() for r in refused if r.get("check") == "claim" and (m := re.search(r"\bsig-\d+", r.get("message") or ""))]
    return [sid for sid in named if sid not in own]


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
             f"model: {manifest['model']}; effort: {manifest.get('effort') or 'not recorded'}",
             f"Started {manifest['started']}, finished {manifest['finished']}"]
    if manifest.get("seed_ledger"):
        lines.append(f"Each instance started with a copy of the ledger of {manifest['seed_ledger']}")
    if manifest.get("shared_record"):
        lines.append("The sessions of a row ran one after the other, each starting with the ledger the one before had left")
    lines.append("")
    for r in manifest["runs"]:
        s = r.get("summary") or {}
        lines.append(f"Run {r['label']}" + (f" (method {r['variant']})" if r.get("variant") else ""))
        lines.append(f"  instance: {r['instance']}" + ("" if r["instance_kept"] else " (deleted)"))
        if "started_from" in r:
            lines.append(f"  assignment: {r['assignment']}; started with "
                         + (f"the ledger left by {r['started_from']}" if r["started_from"] else "an empty ledger"))
        lines.append(f"  run: {r.get('run') or 'not started'}")
        lines.append(f"  ended: {r['ended']}" + (f" ({r['detail']})" if r.get("detail") else ""))
        if s:
            cost = s.get("cost_usd")
            lines.append(f"  turns: {s.get('turns')}; cost: " + ("n/a" if cost is None else f"${cost:.2f}")
                         + (f"; credits of the ChatGPT plan: {_number(s['credits'], '.1f')}" if "credits" in s else "")
                         + f"; wall time: {s.get('wall_seconds')} s")
            if manifest["role"] == "evaluator":
                results = s.get("evaluations", [])
                lines.append(f"  {len(results)} of {len(r['submissions'])} evaluated, assignment "
                             + ("finished" if s.get("assignment_finished") else "unfinished"))
                for result in results:
                    sid = result["strategy_id"]
                    lines.append(f"    {sid}: {s['reviews'][sid]}, "
                                 f"{result['verdict']} ({result['failure_category'] or 'no failure'})")
            elif manifest["role"] == "developer":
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


def review_queue(source: Instance, ledger: Ledger, store: str) -> list[str]:
    """Use the same pending submissions to count and schedule evaluator sessions."""
    from ..evaluation import awaiting

    cap, _ = store_cap(source, open_storage(source), store)
    cap = cap if isinstance(cap, int) else cap.isoformat()
    return [s["strategy_id"] for s in awaiting(ledger, store, cap)]


def run_trial(source: Instance, out: str | Path, store: str, assignment: str | None = None, role: str = "finder",
              variants: list[str | None] | None = None, runs: int | None = None, answers_file: str | Path | None = None,
              parallel: int | None = None, model: str | None = None, max_turns: int | None = None,
              instances_dir: str | Path | None = None, keep: bool = True, say=print,
              seed_ledger: str | Path | None = None, *, each_strategy: bool = False,
              allow_holdout: bool = False, totals_only: bool = False, effort: str | None = None, on_end=None,
              bench_api: BenchAPI | None = None, rows: list[list[tuple]] | None = None, go_on: bool = False,
              enough=None, cancel: threading.Event | None = None, gate=None, on_scored=None) -> dict:
    """Run a trial and return its manifest. Everything is written under `out`. `on_end` is called with
    a run's entry in the manifest as soon as the run has ended, in the thread that ran it.

    `rows` (finders, in place of `assignment`, `variants` and `runs`): rows of sessions that share a
    record, each session as (assignment, method, model). Each is scored before the next of its row starts,
    and `on_scored` is then called with the manifest as it stands. `enough` is asked before each session,
    with the scorecards of the row so far (None for one without), whether to leave out the rest of the row.
    When the caller sets `cancel`, the sessions are stopped and the manifest of what had ended is returned.
    `go_on`: `out` holds such a trial. Its sessions are kept, and what `rows` has beyond them is run; a
    session that was cut off with the trial is run again.

    For trials side by side, each in a thread: `gate` is held while a session runs, so that all of them keep to one
    number of sessions at a time (places.py). Without `rows`, setting `cancel` does what Ctrl-C does to one alone."""
    config = load_agents_config(source)
    if bench_api is None:
        require_claude(config)
    if role not in ROLES:
        raise AgentError(f"role must be one of: {', '.join(ROLES)}")
    if store not in STORES:
        raise AgentError(f"store must be one of: {', '.join(STORES)}")
    prefix = text_prefix(role, store)
    evaluator = role == "evaluator"
    if not evaluator and (each_strategy or allow_holdout):
        raise AgentError("--each-strategy and --allow-holdout are only for an evaluator trial")
    if evaluator and (variants or runs not in (None, 1)):
        raise AgentError("an evaluator trial has one assignment or one per strategy, without variants")
    if rows is not None and (role != "finder" or assignment or variants or runs or seed_ledger or not all(rows) or not rows):
        raise AgentError("rows of sessions on one record are for finders, and say themselves what each session is given")
    default = f"{prefix}_open.md"
    assignment = assignment or ("evaluator_one.md" if each_strategy else default)
    variants = list(variants) if variants else [None]
    count = int(runs) if runs else len(variants)
    if count < 1:
        raise AgentError("a trial needs at least one run")
    plan = [variants[i % len(variants)] for i in range(count)] if rows is None else [v for row in rows for _, v, _ in row]

    # everything that can be checked is checked before any instance is made
    out = check_outside(Path(out), source, "the output folder")
    homes = check_outside(Path(instances_dir) if instances_dir else out / "instances", source,
                          "the folder for the throwaway instances")
    answers = load_answers(answers_file) if answers_file and not evaluator else None
    seed = source if evaluator else None
    if seed_ledger is not None:
        seed = Instance(Path(seed_ledger).expanduser().resolve())
        if not (seed.ledger_dir / ".git").is_dir():
            raise AgentError(f"{seed.path} holds no ledger to seed the trial with")
        check_outside(out, seed, "the output folder")              # a copy must never contain itself
        check_outside(homes, seed, "the folder for the throwaway instances")
    if answers_file:
        check_output_dir(out, [source])
        if answers is not None and answers.store != store:
            raise AgentError(f"the answers file is for the {answers.store} store, not the {store} store")
    chosen_model = model_for(source, role, model)
    chosen_effort = session_effort(bench_api, source, role, effort)
    assignment_file, assignment_text = resolve_assignment(source, assignment)
    given = {a: resolve_assignment(source, a or default)[0] for row in rows or () for a, _, _ in row}
    if evaluator and each_strategy != ("{strategy_id}" in assignment_text):
        raise AgentError("use {strategy_id} in the assignment exactly when using --each-strategy")
    texts = [resolve_assignment(source, a or default)[1] for a in given] if rows else [assignment_text]
    if any(NEEDS_WEB in text for text in texts):
        raise AgentError("this assignment needs web access ({needs_web}), which a trial never has: use `research agent run` on your own store")
    for v in {v for v in plan if v}:
        instance_text(source, "assignments", f"{prefix}_method_{v}.md")
    workers = int(parallel) if parallel else config.parallel
    if workers < 1:
        raise AgentError("--parallel must be at least 1")
    if not go_on and ((out / MANIFEST).exists() or (out / ROWS).exists()):
        raise AgentError(f"{out} already holds a trial; choose another output folder")
    runner_for(source)                   # the sandbox is ready before the first agent starts
    # Discovery, the queue in each copy and the ids given to the scorer must
    # all refer to the same submissions, even if the seed changes meanwhile.
    with _snapshot(seed) if evaluator else nullcontext(seed) as initial:
        review_answers = None
        ids = []
        if evaluator:
            ids = review_queue(source, initial, store)
            if each_strategy:
                plan = [None] * len(ids)
            if answers_file:
                review_answers = load_review_answers(answers_file, store, ids)

        out.mkdir(parents=True, exist_ok=True)
        os.chmod(out, 0o700)
        homes.mkdir(parents=True, exist_ok=True)
        os.chmod(homes, 0o700)

        entries = [{"label": f"r{r}-{place:02d}" + (f"-{variant}" if variant else ""), "variant": variant, "row": r,
                    "place": place, "assignment": given[a].name, "model": own_model or chosen_model, "instance": "",
                    "instance_kept": False, "run": None, "ended": "not run", "detail": "", "summary": None, "records": None}
                   for r, row in enumerate(rows or (), 1) for place, (a, variant, own_model) in enumerate(row, 1)]
        for i, variant in enumerate(plan if rows is None else (), 1):
            inst = make_trial_instance(source, homes / f"i-{secrets.token_hex(4)}", initial,
                                       evaluator_holdout=allow_holdout if evaluator else None)
            entries.append({"label": f"{i:02d}" + (f"-{variant}" if variant else ""), "variant": variant,
                            "instance": str(inst.path), "instance_kept": True, "run": None, "ended": "not run",
                            "detail": "", "summary": None, "records": None})
            if evaluator:
                entries[-1]["submissions"] = [ids[i - 1]] if each_strategy else ids
            say(f"run {entries[-1]['label']}: instance {inst.path}")

    manifest = {"store": store, "role": role, "provider": config.provider,
                "assignment": ", ".join(dict.fromkeys(e["assignment"] for e in entries)) if rows else assignment_file.name,
                "model": chosen_model, "effort": chosen_effort,
                "max_turns": max_turns, "parallel": workers, "source": str(source.path), "started": now_utc(),
                "finished": None, "answers": answers.as_dict() if answers else None,
                "seed_ledger": str(seed.path) if seed else None, "runs": entries}

    if evaluator:
        manifest.update(each_strategy=each_strategy, allow_holdout=allow_holdout)
    if rows is not None:
        manifest["shared_record"] = True
        texts = [given[a] for row in rows for a, _, _ in row]
    cancel, interrupted = cancel or threading.Event(), None
    cards: dict[str, dict] = {}
    if go_on and (out / ROWS).exists():
        before = json.loads((out / ROWS).read_text(encoding="utf-8"))
        cards.update(before["cards"])
        # one that ended well just before the trial was stopped, and was not judged yet, is judged below
        had = {e["label"]: e for e in before["runs"] if e["ended"] not in ("not run", "left out") and not e.get("cut_off")
               and (e.get("carried_on") is not None or e["ended"] not in FAILED_ENDS)}
        entries[:] = [had.pop(e["label"], e) for e in entries]
        if had:
            raise AgentError(f"{out} holds sessions that are not in the plan: {', '.join(had)}")
    writing = threading.Lock()

    def in_its_place(entry: dict) -> None:
        with gate or nullcontext():
            one(entry)

    def one(entry: dict, text: Path = assignment_file) -> None:
        if cancel.is_set():
            return
        if bench_api and bench_api.stopped:
            entry["detail"] = bench_api.stopped
            return
        try:
            summary = run_agent(Instance(entry["instance"]), role, store, text, entry["variant"],
                                entry.get("model") or chosen_model, max_turns, cancel=cancel, effort=chosen_effort, bench_api=bench_api,
                                strategy_id=entry["submissions"][0] if each_strategy else None,
                                say=lambda text, label=entry["label"]: say(f"run {label}: {text}"))
        except Exception as e:  # noqa: BLE001 - one run's failure must not take the others down
            entry.update(ended="error", detail=f"{type(e).__name__}: {e}"[:300])
            return
        finally:
            _drop_key(entry["instance"])
        entry.update(run=summary.get("run"), ended=summary.get("ended"), detail=summary.get("detail") or "",
                     summary=summary)
        if summary.get("lost_to_provider") and entry["ended"] not in FAILED_ENDS:       # its time ran out on a silent provider
            entry.update(ended="error", detail=f"lost to the provider ({entry['ended']}) {entry['detail']}".strip())
        if entry["ended"] in FAILED_ENDS:
            entry["scoring_problem"] = "provider session failed"
        if on_end is not None:
            on_end(entry)

    def keep_and_score(entry: dict) -> None:
        inst = Instance(entry["instance"])
        records = out / "runs" / entry["label"]
        _keep_records(inst, entry["run"], records, with_ledger=not keep)
        entry["records"] = str(records)
        if answers is not None and interrupted is None and not entry.get("scoring_problem"):
            try:
                cards[entry["label"]] = score_run(inst, entry["run"], answers, entry["label"])
            except Exception as e:  # noqa: BLE001 - reported, and the other runs are still scored
                entry["scoring_problem"] = f"{type(e).__name__}: {e}"[:300]

    def scored_so_far() -> dict | None:
        done = [cards[e["label"]] for e in entries if e["label"] in cards]
        return combine(done, answers) if done else None

    def as_it_stands() -> dict:
        return dict(manifest, runs=[e for e in entries if e["ended"] != "left out"], scorecard=scored_so_far())

    def one_after_another(row: list[tuple[dict, Path]]) -> None:
        """The sessions of a row, each on a copy of the ledger that the last sound one left."""
        sound = next((e for e, _ in reversed(row) if e.get("carried_on")), None)
        for at, (entry, text) in enumerate(row):
            if entry.get("carried_on") is not None:         # held before: the trial goes on from it
                continue
            if cancel.is_set() or bench_api and bench_api.stopped:
                break
            left_by = sound["label"] if sound else None
            if entry["ended"] == "not run":
                if enough is not None and enough([cards.get(e["label"]) for e, _ in row[:at]]):
                    say(f"row {entry['row']} ends after {at} session(s) by the stop rule")
                    for later, _ in row[at:]:
                        later["ended"] = "left out"
                    break
                with gate or nullcontext():
                    if cancel.is_set() or bench_api and bench_api.stopped:
                        break
                    try:
                        inst = make_trial_instance(source, homes / f"i-{secrets.token_hex(4)}",
                                                   Instance(sound["instance"]) if sound else None)
                    except Exception as e:  # noqa: BLE001 - the next session of the row is still tried
                        entry.update(ended="error", detail=f"{type(e).__name__}: {e}"[:300], carried_on=False)
                        continue
                    entry.update(instance=str(inst.path), instance_kept=True, started_from=left_by)
                    say(f"run {entry['label']}: instance {inst.path}, "
                        + (f"with the ledger left by {left_by}" if left_by else "with an empty ledger"))
                    one(entry, text)
            elif on_end is not None:
                on_end(entry)
            inst = Instance(entry["instance"])
            problem = _why_unsound(inst, entry)
            if problem is None:
                sound = entry
                entry["refused_as_known"] = _refused_as_known(inst, entry["run"])
            else:
                entry["scoring_problem"] = problem
                entry["cut_off"] = cancel.is_set()
                say(f"run {entry['label']}: {problem}. The row goes on "
                    + (f"from the ledger left by {left_by}" if left_by else "with an empty ledger"))
            if entry["run"]:
                shutil.rmtree(out / "runs" / entry["label"], ignore_errors=True)      # of a try that was cut off
                with _SCORING:
                    keep_and_score(entry)
            entry["carried_on"] = problem is None    # last: other rows save this entry too, and this says that it is judged
            with writing:
                _replace(out / ROWS, json.dumps({"runs": entries, "cards": cards}, ensure_ascii=False) + "\n")
                if on_scored is not None:
                    on_scored(as_it_stands())
        if not keep:              # only now, and never the last sound one: the row may be made longer from it
            for entry, _ in row:
                if entry["instance_kept"] and entry is not sound:
                    shutil.rmtree(entry["instance"], ignore_errors=True)
                    entry["instance_kept"] = False

    pool = ThreadPoolExecutor(max_workers=workers if rows is None or gate is None else len(rows))
    try:
        if rows is None:
            list(pool.map(in_its_place, entries))
        else:
            each = zip(entries, texts)
            list(pool.map(one_after_another, [[next(each) for _ in row] for row in rows]))
    except BaseException as e:      # Ctrl-C: tell every running agent to stop, wait for their cleanup
        interrupted = e
        cancel.set()
    finally:
        pool.shutdown(wait=True)
        for entry in entries:           # those that never started have it still
            if entry["instance"]:
                _drop_key(entry["instance"])

    reviews = []
    for entry in entries if rows is None else ():
        if interrupted is None and cancel.is_set():
            interrupted = KeyboardInterrupt()
        inst = Instance(entry["instance"])
        if entry["run"]:
            with _SCORING:
                keep_and_score(entry)
        if review_answers is not None and interrupted is None:
            failed = not entry["run"] or bool(entry.get("scoring_problem"))
            reviews.extend(score_reviews(Ledger(inst.ledger_dir), entry["run"], entry["submissions"],
                                         review_answers, allow_holdout, failed=failed))
        if not keep:
            shutil.rmtree(inst.path, ignore_errors=True)
            entry["instance_kept"] = False
    if rows is not None:
        with writing:
            _replace(out / ROWS, json.dumps({"runs": entries, "cards": cards}, ensure_ascii=False) + "\n")
        manifest["runs"] = as_it_stands()["runs"]
    scorecard = scored_so_far()
    if review_answers is not None and interrupted is None:
        scorecard = combine_reviews(reviews)
        manifest["scorecard"] = scorecard
    if scorecard is not None and not totals_only:
        write_scorecard(scorecard, out)
    manifest["finished"] = now_utc()
    if not totals_only:  # A reserved bench publishes only the aggregate, never these detailed reports.
        _write(out / MANIFEST, json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        _write(out / REPORT, format_report(manifest, scorecard))
    if interrupted is not None:
        raise interrupted
    manifest["scorecard"] = scorecard
    return manifest
