"""What one run produced and the current release setting for the next evaluator."""
from __future__ import annotations

import json
import shlex

from .config import ConfigError, Instance
from .evaluation import EVALUATION_FILE, _config as _evaluation_config
from .ledger import LedgerError, _check_id, read_ledger
from .owner import MISSING, Page, display, quote_lines

# Lead with the same three measures as search_ledger, then the range and stability.
HEADLINES = ("rank_correlation", "baseline.partial_rank_correlation", "usable_bars",
             "rank_correlation_range_90", "independent_observations",
             "stability.periods_same_sign", "stability.periods_measured")


def _latest(ledger, role):
    runs = [r for r in ledger.runs() if role is None or r["role"] == role]
    if not runs:
        raise LedgerError(f"no runs for {role}" if role else "no runs in the ledger")
    latest = max(r["started"] for r in runs)
    tied = {r["id"]: r for r in runs if r["started"] == latest}
    if len(tied) == 1:
        return next(iter(tied.values()))
    # Run ids end in random characters and start times have only whole seconds.
    paths = {f"runs/{_check_id(i)}.json": r for i, r in tied.items()}
    for path in ledger._git("log", "--diff-filter=A", "--format=", "--name-only", "--", *paths).splitlines():
        if path in paths:
            return paths[path]
    raise LedgerError("cannot tell which run started last")


def _run(page, inst, ledger, run):
    rid = run["id"]
    page.section("The run", f"runs/{rid}.json")
    for key in ("id", "role", "store", "cap"):
        page.field(key.capitalize(), run.get(key))
    if run.get("unseen_through") is not None:
        page.field("unseen_through", run["unseen_through"])
    assignment = run.get("assignment") or {}
    page.field("Assignment", assignment.get("file"))
    page.block(assignment.get("text"))
    for key in ("started", "ended", "status"):
        page.field(key.capitalize(), run.get(key))
    page.field("Assignment closed by", (run.get("assignment_closed") or {}).get("by"))
    counts = ledger.run_totals(rid)
    page.section("Calls and trials", f"trials/{rid}.jsonl", 3)
    page.field("Calls", counts["calls"])
    page.field("Trials counted", counts["trials"])
    if counts["by_tool"]:
        page.line("\n| Tool | Calls | Trials |")
        page.line("|---|---:|---:|")
    for name, by_tool in counts["by_tool"].items():
        page.line(f"| `{name}` | {by_tool['calls']} | {by_tool['trials']} |")

    relative = f"runs/{rid}/agent_summary.json"
    path = inst.reports_dir / relative
    if path.resolve() != path:
        raise ValueError("the run summary cannot be a symbolic link")
    page.section("Agent session", level=3)
    page.line(f"`reports/{relative}`\n")
    # The launcher writes this optional report after it closes the run, outside the ledger lock.
    try:
        summary = json.loads(path.read_text()) if path.is_file() else {}
    except json.JSONDecodeError:
        page.line("The session summary is incomplete or invalid.\n")
        summary = {}
    page.field("Model", summary.get("model"))
    page.field("Turns", summary.get("turns"))
    page.field("Cost (USD)", summary.get("cost_usd"))


def _code(page, ledger, folder):
    path = ledger.path / folder / "code.py"
    page.line(f"\nCode in `ledger/{folder}/code.py`")
    page.block(path.read_text() if path.is_file() and path.resolve() == path else None, "python")


def _measurements(page, card):
    page.section("Finder measurements and held-back bars (unseen)", level=4)
    unseen = dict(card.get("unseen") or {})
    later = unseen.pop("measurements", {})
    if not unseen and not later:
        page.field("Unseen", None)
    for key, value in unseen.items():
        page.field(f"Unseen {key}", value)

    def rows(block, prefix=""):
        for key, value in block.items():
            name = prefix + key
            if isinstance(value, dict) and value:
                yield from rows(value, name + ".")
            else:
                yield name, "null" if value is None else display(value).replace("|", r"\|")

    own = dict(rows(card.get("measurements") or {}))
    held = dict(rows(later or {}))
    if not own:
        page.field("Finder measurements", None)
    if own or held:
        page.line("\n| Measurement | Finder | Unseen |")
        page.line("|---|---|---|")
        available = dict.fromkeys([*own, *held])
        ordered = [key for key in HEADLINES if key in available]
        ordered.extend(key for key in available if key not in HEADLINES)
        for key in ordered:
            page.line(f"| `{key}` | {own.get(key, '—')} | {held.get(key, '—')} |")


def _finder(page, ledger, rid):
    cards = [c for c in ledger.signals() if c.get("run") == rid]
    page.section("Signals")
    if not cards:
        page.line("No signals registered.")
    for card in cards:
        sid = _check_id(card["signal_id"])
        page.section(sid, f"signals/{sid}/card.json", 3)
        for key in ("title", "predicts", "reason", "notes", "outcome", "status"):
            page.field(key.capitalize(), card.get(key))
        page.field("Test", card.get("trial_id"))
        behind = ledger.trials_behind_signal(sid)
        page.field("Trials behind it", behind["trials"] if "ancestry" in card else None)
        page.field("Trial ids", card.get("ancestry"))
        if behind["missing"]:
            page.field("Missing trials", behind["missing"])
        page.field("Most similar", card.get("most_similar", MISSING) or "none")
        page.field("Duplicate", card.get("duplicate_of") or ("no" if card.get("status") else MISSING))
        _code(page, ledger, f"signals/{sid}")
        _measurements(page, card)

    for report in ledger.nothing_found():
        if report.get("run") == rid:
            page.section("report_nothing_found", f"nothing_found/{report['report_id']}.json", 3)
            for key in ("summary", "reasons", "tried"):
                page.field(key.capitalize(), report.get(key))
    for trial in ledger.trials(rid):
        if trial["tool"] == "register_signal" and trial["status"] == "rejected":
            page.section(f"Rejected registration {trial['id']}", f"trials/{rid}.jsonl", 3)
            page.field("Category", (trial.get("rejection") or {}).get("check"))
    return [c["signal_id"] for c in cards if not c.get("duplicate_of") and c.get("status") != "duplicate"]


def _development(page, results):
    page.section("Development results", level=4)
    if not results:
        page.line(MISSING)
        return
    periods = {"Full period": results.get("full_period"),
               "Walk forward": (results.get("walk_forward") or {}).get("chained"),
               **(results.get("benchmarks") or {})}
    page.line("| Period or benchmark | Annualised return | Sharpe | Max drawdown | Orders |")
    page.line("|---|---:|---:|---:|---:|")
    for name, stats in periods.items():
        if stats and "breach" not in stats:
            values = [display(stats.get(k)) for k in ("annualised_return", "sharpe", "max_drawdown", "orders")]
            page.line(f"| {name} | " + " | ".join(values) + " |")
    page.line("\n<details><summary>All development results</summary>")
    page.data(results)
    page.line("</details>")


def _developer(page, ledger, rid):
    specs = [s for s in ledger.strategies() if s.get("run") == rid]
    page.section("Strategies")
    if not specs:
        page.line("No strategies submitted.")
    for spec in specs:
        sid = _check_id(spec["strategy_id"])
        page.section(sid, f"strategies/{sid}/spec.json", 3)
        for key in ("title", "description", "rationale", "signals"):
            page.field(key.capitalize(), spec.get(key))
        page.line("\nParameters")
        page.data(spec.get("params"))
        _code(page, ledger, f"strategies/{sid}")
        results = dict(spec.get("development") or {})
        outlook = results.pop("outlook", None)
        _development(page, results)
        page.section("Outlook", level=4)
        expected = (outlook or {}).get("expected_result")
        page.field("Expected result", (expected.get("result") or expected.get("unavailable"))
                   if isinstance(expected, dict) else expected)
        page.data(outlook)
    for decline in ledger.declines():
        if decline.get("run") == rid:
            page.section("Decline", f"declines/{decline['decline_id']}.json", 3)
            page.field("Signals", decline.get("signal_ids"))
            page.field("Reasons", decline.get("reasons"))
            page.field("Tried", decline.get("tried"))
    page.section("Backtests", f"trials/{rid}.jsonl", 3)
    page.field("Backtests run", sum(t["tool"] == "run_research_backtest" and t["status"] == "ok"
                                   for t in ledger.trials(rid)))
    return [s["strategy_id"] for s in specs]


def _evaluator(page, ledger, run):
    rid = run["id"]
    reviews = run.get("reviews") or {}
    results = {e["strategy_id"]: e for e in ledger.evaluations() if e.get("run") == rid}
    page.section("Reviews and evaluations")
    for sid in dict.fromkeys([*run.get("submissions", []), *reviews, *results]):
        page.section(sid, f"runs/{rid}.json", 3)
        ev = results.get(sid) or {}
        review = ev.get("review") or reviews.get(sid) or {}
        page.field("Finding", review.get("finding"))
        page.field("Category", review.get("category"))
        for piece in review.get("evidence", []):
            page.line(f"\n{piece['source']} lines {quote_lines(piece)}")
            page.block(piece["quote"], "python")
            page.field("Why", piece.get("why"))
        page.field("Notes", review.get("notes"))
        if not ev:
            page.field("Evaluation", None)
            continue
        eid = ev["evaluation_id"]
        page.section(eid, f"evaluations/{eid}.json", 4)
        page.field("Verdict", ev.get("verdict"))
        page.field("Failure category", ev.get("failure_category"))
        page.field("Holdout released", ev.get("holdout_released"))
        page.field("Report", f"`reports/evaluations/{eid}-{sid}.txt`")
        if ev.get("error"):
            page.field("Error", ev["error"])
        gates = (ev.get("report") or {}).get("gates")
        if not gates:
            page.field("Gates", "none run" if gates == [] else None)
        for gate in gates or []:
            state = {True: "pass", False: "fail", None: "not run"}[gate["passed"]]
            page.section(f"Gate {gate['gate']} · {gate['name']} · {state}", level=5)
            if gate.get("numbers"):
                page.data(gate["numbers"])
            for check in gate.get("checks", []):
                passed = {True: "pass", False: "fail", None: "reported"}[check.get("passed")]
                page.field(check["name"], passed)
                if check.get("rule"):
                    page.line("  " + check["rule"])
                if check.get("numbers"):
                    page.data(check["numbers"])
    return [ev["evaluation_id"] for ev in results.values()]


def _release_setting(page, inst):
    path = inst.config_dir / EVALUATION_FILE
    page.line(f"Current setting in `config/{EVALUATION_FILE}`\n")
    try:
        if path.resolve() != path:
            raise ConfigError("the evaluation settings are behind a symbolic link")
        # The evaluator checks this file again when it runs the gates.
        _, _, _, allowed = _evaluation_config(inst)
    except (ConfigError, OSError):
        page.field("agent_may_release_holdout", "unavailable")
        page.line("Check the evaluation settings before starting the evaluator.")
        return
    page.field("agent_may_release_holdout", "true" if allowed else "false")
    if allowed:
        page.line("After a clean review and five passing gates, the evaluator can spend the one-use holdout.")
    else:
        page.line("After a clean review and five passing gates, the evaluator stops with "
                  "`holdout_not_released`. The owner can still release the holdout.")


def _next(page, inst, run, ids):
    page.section("What comes next")
    instance = ["--instance", str(inst.path)]
    agent = ["uv", "run", "research", "agent", "run", *instance, "--store", run["store"]]
    commands = []
    if run["role"] == "finder":
        developer = [*agent, "--role", "developer", "--assignment"]
        commands.extend([*developer, "developer_one.md", "--signal", sid] for sid in ids)
        commands.append([*developer, "developer_open.md"])
    elif run["role"] == "developer":
        _release_setting(page, inst)
        commands.extend([*agent, "--role", "evaluator", "--assignment", "evaluator_one.md",
                         "--strategy", sid] for sid in ids)
    else:
        commands.extend(["uv", "run", "research", "trace", *instance, "--evaluation", eid] for eid in ids)
    if commands:
        page.block("\n".join(shlex.join(c) for c in commands), "sh")
    else:
        page.line("No next command for this run.")


def handoff(inst: Instance, run_id: str | None, role: str | None) -> int:
    with read_ledger(inst.ledger_dir) as ledger:
        run = ledger.read_run(run_id) if run_id is not None else _latest(ledger, role)
        rid = _check_id(run["id"])
        page = Page(f"Handoff for {rid}")
        _run(page, inst, ledger, run)
        if run["role"] == "finder":
            ids = _finder(page, ledger, rid)
        elif run["role"] == "developer":
            ids = _developer(page, ledger, rid)
        else:
            ids = _evaluator(page, ledger, run)
    _next(page, inst, run, ids)
    page.publish(inst, "handoffs", rid)
    return 0
