"""Follow a frozen strategy through the ledger without running any of its code."""
from __future__ import annotations

import hashlib
import json
import re

from .config import Instance
from .evaluation import combined_trials
from .gates.claims import claim_of
from .gates.findings import read
from .gates.tested import read_verdict
from .handoff import _store_cap
from .ledger import Ledger, LedgerError, _check_id, _run_of_trial, read_ledger
from .owner import MISSING, Page, display, quote_lines
from .ranking.for_sessions import since_submitted
from .tools.strategies import code_checksum


def _paths(value, prefix="", gate=None):
    """Dotted paths with gate and check names or zero-based list positions."""
    if isinstance(value, dict) and value:
        if "gate" in value and "name" in value:
            gate = value["name"]
        for key, child in value.items():
            yield from _paths(child, f"{prefix}.{key}" if prefix else key, gate)
    elif isinstance(value, list) and value:
        for i, child in enumerate(value):
            if (prefix.endswith((".gates", ".checks")) and isinstance(child, dict) and child.get("name")):
                yield from _paths(child, f"{prefix}.{child['name']}", gate)
            yield from _paths(child, f"{prefix}.{i}", gate)
    else:
        yield prefix, value, gate


def _public_inputs(ev):
    # The simulator settings use names from the configuration. Even a path
    # listing must stay in the store's own names.
    measured = dict(ev.get("measured_with") or {})
    if ev.get("store") != "curated" and measured.get("simulator"):
        sim = dict(measured["simulator"])
        for key in ("tradeable", "cash_rate_source", "benchmark_fund"):
            if sim.get(key):
                sim[key] = "(private fund names)"
        costs = dict(sim.get("costs") or {})
        if costs.get("spread_bps_by_fund"):
            costs["spread_bps_by_fund"] = list(costs["spread_bps_by_fund"].values())
        measured["simulator"] = dict(sim, costs=costs)
    return measured


def _number(page, ev, spec, ledger, path):
    measured = _public_inputs(ev)
    paths = {key: (value, gate) for key, value, gate in _paths(dict(ev, measured_with=measured))}
    if path not in paths:
        raise ValueError(f"no such path {path!r}. Available paths\n" + "\n".join(paths))
    value, gate = paths[path]
    page.section("The number")
    page.line(f"`{path}` = {json.dumps(value, ensure_ascii=False)}")
    page.field("Gate", gate or "outside the gates")
    page.field("Strategy checksum", ev.get("checksum"))
    page.field("Strategy code SHA-256", spec.get("code_sha256"))
    for sid in ev.get("signals", []):
        try:
            sha = ledger.read_signal(sid).get("code_sha256")
        except LedgerError:
            sha = None
        page.field(f"{sid} code SHA-256", sha)
    page.field("Store", ev.get("store"))
    page.field("Cap", ev.get("seen_through"))
    page.field("Store index SHA-256", measured.get("store_index_sha256"))
    page.line("\nParameters, trial counts and settings")
    page.data({"params": ev.get("params", spec.get("params")), "subject": ev.get("subject"),
               "holdout": ev.get("holdout"), "measured_with": measured,
               "thresholds": ev.get("thresholds", (ev.get("report") or {}).get("settings"))}, exact=True)


class Trace(Page):
    def __init__(self, ledger: Ledger, ident: str):
        super().__init__(f"Trace for {ident}")
        self.ledger = ledger
        self.checked = self.held = 0
        self.logs = {}
        self.runs = {}
        self.sources = {}
        self.checked_hashes = set()
        self.complete = True

    def check(self, text, holds):
        self.checked += 1
        self.held += bool(holds)
        self.line(f"- {text} — **{'holds' if holds else 'BROKEN'}**")

    def evaluation(self, ev):
        eid = _check_id(ev["evaluation_id"])
        path = f"evaluations/{eid}.json"
        self.section("The evaluation", path)
        self.field("Id", eid)
        self.field("Strategy", ev.get("strategy_id"))
        verdict, category = read_verdict(ev)
        self.field("Verdict", verdict)
        self.field("Failure category", category)
        self.field("Weaknesses", ", ".join(read(ev).words) or "none")
        self.field("Recorded", ev.get("recorded"))
        self.field("Engine commit", (ev.get("measured_with") or {}).get("engine_commit"))
        commit = self.ledger.first_commit_id(path)
        original = self.ledger.first_committed(path)
        self.check(f"Ledger commit {display(commit)} and its evaluation", original and json.loads(original) == ev)
        return commit

    def run(self, rid):
        if rid not in self.runs:
            try:
                record = self.ledger.read_run(rid)
            except LedgerError:
                record = None
            self.runs[rid] = record
        return self.runs[rid]

    def show_run(self, rid):
        run = self.run(rid) or {}
        self.check(f"Run `ledger/runs/{display(rid)}.json`", run and run.get("id") == rid)
        if run:
            self.field("Role", run.get("role"))
            self.field("Assignment", (run.get("assignment") or {}).get("file"))
            self.field("Cap", run.get("cap"))
            if run.get("role") == "finder":
                self.field("unseen_through", run.get("unseen_through"))
            self.field("Model", run.get("model"))
            self.field("Effort", run.get("effort") or "not recorded")

    def code(self, path, sha):
        file = self.ledger.path / path
        raw = file.read_bytes() if file.is_file() and file.resolve() == file else None
        matches = raw is not None and hashlib.sha256(raw).hexdigest() == sha
        label = "its filename" if path.startswith("code/") else display(sha)
        self.check(f"Code `ledger/{path}` matches {label}", matches)
        return raw.decode("utf-8", errors="replace") if raw is not None else None

    def blob(self, sha):
        if sha in self.checked_hashes:
            return
        self.checked_hashes.add(sha)
        if re.fullmatch(r"[0-9a-f]{64}", sha or ""):
            self.code(f"code/{sha}.py", sha)
        else:
            self.check(f"Code checksum {display(sha)}", False)

    def trials(self, record):
        total = 0
        ids = record.get("ancestry") or []
        self.line("\nTrials behind it\n")
        if not ids:
            self.line("None listed.")
        source = record.get("backtest_trial_id") or record.get("trial_id")
        if source:
            self.check(f"Source trial {source} is in the ancestry", source in ids)
        for tid in ids:
            rid = _run_of_trial(tid)
            if rid and rid not in self.logs:
                self.logs[rid] = {t["id"]: t for t in self.ledger.trials(rid)}
            trial = self.logs.get(rid, {}).get(tid)
            run = self.run(rid) if rid else None
            found = bool(trial and run and trial.get("run") == rid and run.get("id") == rid)
            self.check(f"Trial {tid} in `ledger/trials/{rid}.jsonl` and its run", found)
            if not found:
                self.complete = False
            if not trial:
                continue
            count = trial.get("trials", 0)
            total += count
            sha = trial.get("code_sha256")
            self.line(f"  - {trial['time']} · {trial['tool']} · {trial['status']} · "
                      f"trials counted {count} · code SHA-256 {display(sha)}")
            if sha is not None:
                self.blob(sha)
            if tid == source:
                self.check(f"{tid} used the frozen code", sha == record.get("code_sha256"))
        return total

    def strategy(self, sid, spec, ev):
        folder = f"strategies/{sid}"
        self.section("The strategy", f"{folder}/spec.json")
        if not spec:
            self.check(f"Strategy {sid} exists", False)
            self.complete = False
            return 0
        self.show_run(spec.get("run"))
        self.field("Claim", claim_of(spec))
        if spec.get("max_risk") is not None:
            self.field("Maximum risk declared", spec["max_risk"])
        self.field("Parameters", spec.get("params"))
        self.field("Signals", spec.get("signals"))
        sha = spec.get("code_sha256")
        code = self.code(f"{folder}/code.py", sha)
        self.sources["strategy"] = code
        self.blob(sha)
        checksum = spec.get("checksum")
        if spec.get("store") == "intraday":
            for key in ("interval", "schedule", "placement_bars"):
                self.field(key, spec.get(key))
        matches = code is not None and code_checksum(code, spec.get("params"), spec.get("signals"), spec) == checksum
        self.check(f"Strategy checksum {display(checksum)}", matches)
        if ev:
            self.check("Evaluation names this frozen strategy", ev.get("checksum") == checksum
                       and all(ev[k] == spec.get(k) for k in ("params", "signals", "store", "seen_through") if k in ev)
                       and claim_of(ev) == claim_of(spec) and ("max_risk" not in ev or ev["max_risk"] == spec.get("max_risk")))
        return self.trials(spec)

    def signal(self, sid):
        self.section(f"Signal {sid}", f"signals/{sid}/card.json")
        try:
            card = self.ledger.read_signal(sid)
        except LedgerError:
            self.check(f"Signal {sid} exists", False)
            self.complete = False
            return 0
        self.show_run(card.get("run"))
        self.field("duplicate_of", card.get("duplicate_of", MISSING) or "none")
        sha = card.get("code_sha256")
        self.sources[sid] = self.code(f"signals/{sid}/code.py", sha)
        self.blob(sha)
        return self.trials(card)

    def review(self, review, spec):
        rid = review.get("run")
        self.section("The review", f"runs/{rid}.json")
        self.show_run(rid)
        self.field("Finding", review.get("finding"))
        self.field("Category", review.get("category"))
        if "checksum" in review:
            self.check("Review covers this strategy", review["checksum"] == spec.get("checksum"))
        for piece in review.get("evidence", []):
            source = piece["source"]
            lines = (self.sources.get(source) or "").splitlines()
            part = piece.get("quote", "").splitlines()
            starts = piece.get("start_lines") or []
            matches = all(type(n) is int and n >= 1 and lines[n - 1:n - 1 + len(part)] == part for n in starts)
            self.check(f"{source} lines {quote_lines(piece)}", starts and part and matches)
            self.block(piece.get("quote"), "python")
            self.field("Why", piece.get("why"))

    def release(self, ev, evaluation_commit):
        checksum = ev.get("checksum")
        try:
            release = self.ledger.holdout_release(checksum)
        except LedgerError:
            release = None
        path = f"holdouts/{checksum}.json"
        self.section("The holdout release", path)
        if not release:
            self.check("Release record exists", False)
            return
        self.data(release, exact=True)
        self.check("Release belongs to the evaluation", release.get("checksum") == checksum
                   and release.get("strategy_id") == ev.get("strategy_id")
                   and (not ev.get("release") or ev["release"] == release))
        commit = self.ledger.first_commit_id(path)
        before = commit and evaluation_commit and self.ledger.precedes(commit, evaluation_commit)
        self.check(f"Release commit {display(commit)} precedes evaluation commit {display(evaluation_commit)}", before)
        # Older releases counted exact ids. New ones record the family at release time.
        family = set(release.get("family_signals", release["signals"]))
        prior = []
        if commit:
            for other in self.ledger.holdout_releases():
                if other["checksum"] == checksum or not family.intersection(other.get("signals", [])):
                    continue
                earlier = self.ledger.first_commit_id(f"holdouts/{other['checksum']}.json")
                if earlier and self.ledger.precedes(earlier, commit):
                    prior.append(other["strategy_id"])
        self.check(f"Earlier holdout runs counted ({len(prior)}): {', '.join(prior) or 'none'}",
                   len(prior) == release.get("prior_holdout_runs"))

    def trial_count(self, developer, signals, ev):
        self.section("The trial count")
        total = combined_trials(developer, signals)
        parts = [f"{developer} (developer)", *(f"{n} ({sid})" for sid, n in signals.items())]
        self.line(" + ".join(parts) + f" = {developer + sum(signals.values())}. It is reported at the screen and "
                  "decides nothing.\n")
        recorded = ((ev.get("subject") or {}).get("trials") or {}).get("total")
        gates = (ev.get("report") or {}).get("gates", [])
        screen = next((g for g in gates if g["name"] == "screen"), None)
        if recorded is None and screen is None:
            self.field("Evaluation trial count", None)
            return
        if recorded is not None:
            self.check(f"Trial count {total} against the evaluation's {recorded}", self.complete and total == recorded)
        if screen is not None:
            count = (screen.get("numbers") or {}).get("trials")
            self.check(f"Trial count {total} against the screen's {display(count)}", self.complete and total == count)


def _collect(inst, ledger, ident, strategy_id, number):
    page = Trace(ledger, ident)
    if strategy_id is None:
        ev = ledger.read_evaluation(ident)
        strategy_id = _check_id(ev["strategy_id"])
    else:
        records = ledger.evaluations(ident)
        ev = records[-1] if records else {}
    try:
        spec = ledger.read_strategy(strategy_id)
    except LedgerError:
        if not ev:
            raise
        spec = {}
    if ev:
        commit = page.evaluation(ev)
        if number is not None:
            _number(page, ev, spec, ledger, number)
    else:
        page.section("The evaluation")
        page.line("No evaluation yet.")
    developer = page.strategy(strategy_id, spec, ev)
    if spec.get("signal_rule"):
        page.section("What allowed its signals", f"strategies/{strategy_id}/spec.json")
        for text in since_submitted(inst, ledger, spec, _store_cap(ledger, spec["store"])):
            page.line(f"- {text}")
    signals = {s: page.signal(s) for s in spec.get("signals", ev.get("signals", []))}
    reviews = [ev["review"]] if ev.get("review") else ev.get("reviews", [])
    if not ev:
        reviews = [r["reviews"][ident] for r in ledger.runs() if ident in r.get("reviews", {})]
    for review in reviews:
        page.review(review, spec)
    if ev.get("holdout_released") or ev.get("release"):
        page.release(ev, commit)
    page.trial_count(developer, signals, ev)
    return page


def trace(inst: Instance, evaluation_id: str | None, strategy_id: str | None, number: str | None) -> int:
    ident = _check_id(evaluation_id if evaluation_id is not None else strategy_id)
    with read_ledger(inst.ledger_dir) as ledger:
        page = _collect(inst, ledger, ident, strategy_id, number)
    page.line(f"\n{page.checked} links checked, {page.held} hold.")
    page.publish(inst, "traces", ident)
    return int(page.checked != page.held)
