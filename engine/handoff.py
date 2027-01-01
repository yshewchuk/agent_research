"""What one run produced and the current release setting for the next evaluator."""
from __future__ import annotations

import json
import shlex

from . import confirmation, intraday, sources
from .agents import features
from .config import ConfigError, Instance
from .evaluation import EVALUATION_FILE, _config as _evaluation_config
from .gates.claims import DESCRIBED, FALLING, LOWER_RISK, STEADY, claim_of, figure_lines
from .gates.findings import read as findings
from .gates.risk import lines as risk_lines
from .gates.tested import labels, read_verdict
from .gates.whole_day import lines as whole_day_lines
from .ledger import SIGNAL_FOLDERS, LedgerError, _check_id, _run_of_trial, read_ledger
from .owner import MISSING, Page, display, quote_lines
from .ranking.for_sessions import signal_rule, since_submitted
from .runs import research_settings
from .tools.common import no_later

WEB_PERIODS = {"holdout_seen": "the part of the holdout that its web source can have seen", "holdout_after": "the rest of the holdout"}
IDEAS_NOTE = ("These come from a developer run, which saw the bars held back from finders. A signal found from one "
              "of them has therefore not been tested on bars nobody saw until the strategy test.")

CLAIMS = {"order": "order: higher values come before higher (or lower) outcomes; judged on the rank correlation",
          "payoff": "payoff: the mean outcome where the signal is high differs from the mean where it is low; judged on "
                    "that difference, high_low.mean_difference"}
BEYOND = f"order: higher values come before higher (or lower) outcomes; judged on what is left beyond the baseline, {confirmation.ADDED}"
# what leads the table for a signal that claims a payoff: the statistic it is judged on
PAYOFF_HEADLINES = ("high_low.mean_difference", "high_low.mean_difference_range_90")
# Lead with the same three measures as search_ledger, then the range and stability.
HEADLINES = ("rank_correlation", "baseline.partial_rank_correlation", "usable_bars",
             "rank_correlation_range_90", "independent_observations",
             "stability.periods_same_sign", "stability.periods_measured")


def _one_line(value, limit: int = 120) -> str:
    if value is None or value == "":
        return MISSING
    text = " ".join(str(value).split())
    if not text:
        return MISSING
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def _expected_result(outlook):
    if not isinstance(outlook, dict):
        return None
    expected = outlook.get("expected_result")
    if isinstance(expected, dict):
        return expected.get("result") or expected.get("unavailable")
    return expected if expected is not None else outlook.get("unavailable")


def _edge_vs_bar(outlook) -> str:
    if not isinstance(outlook, dict):
        return f"edge t {MISSING}"
    if claim_of(outlook) == LOWER_RISK and isinstance(outlook.get("figures"), dict):
        change, gate4 = outlook["figures"]["difference"], outlook.get("screen") or {}
        return (f"downside swings {display(change.get('downside_swings'))} against the fixed mix, "
                f"t {display(change.get('downside_t'))} vs screen {display(gate4.get('level'))}")
    if claim_of(outlook) in (STEADY, FALLING) and isinstance(outlook.get("figures"), dict):
        gate4 = outlook.get("screen") or {}
        n = outlook["figures"].get("steady" if claim_of(outlook) == STEADY else "declines") or {}
        what = (f"12-month stretches beating cash {display(n.get('share_beating_cash'))}" if claim_of(outlook) == STEADY else
                f"declines {display(n.get('declines'))}, beating cash in {display(n.get('declines_beating_cash'))}")
        return f"{what}, t {display(gate4.get('t'))} vs screen {display(gate4.get('level'))}"
    # the screen's level; a spec frozen before the screen holds the trial adjustment's bar
    gate4 = outlook.get("screen") if "screen" in outlook else outlook.get("trial_adjustment")
    ta = gate4 if isinstance(gate4, dict) else {}
    edge = outlook.get("edge") if isinstance(outlook.get("edge"), dict) else {}
    t = ta["t"] if "t" in ta else edge.get("t")
    bar = ta.get("level", ta.get("bar"))
    t_text = ("unavailable" if t is None and (ta.get("t_unavailable") or edge.get("t_unavailable"))
              else display(t))
    if bar is not None:
        return f"edge t {t_text} vs {'screen' if 'level' in ta else 'bar'} {display(bar)}"
    if t is not None:
        bar_text = "unavailable" if ta.get("unavailable") else MISSING
        return f"edge t {t_text}, bar {bar_text}"
    if ta.get("t_unavailable") or edge.get("t_unavailable"):
        return "edge t unavailable"
    return f"edge t {MISSING}"


def _finder_summary(page, run, cards, reports):
    dups = sum(1 for c in cards if c.get("duplicate_of") or c.get("status") == "duplicate")
    registered = len(cards) - dups
    parts = [f"{registered} signal{'s' if registered != 1 else ''} registered" if registered else "nothing registered"]
    if dups:
        parts.append(f"{dups} duplicate{'s' if dups != 1 else ''}")
    page.blank()
    page.line(f"Finder run ({display(run.get('status'))}): {', '.join(parts)}.")
    for card in cards:
        sid = _check_id(card["signal_id"])
        tags = []
        if card.get("title"):
            tags.append(_one_line(card["title"], 80))
        if card.get("duplicate_of"):
            tags.append(f"duplicate of `{card['duplicate_of']}`")
        elif card.get("status") == "duplicate":
            tags.append("duplicate")
        label = f"`{sid}` ({', '.join(tags)})" if tags else f"`{sid}`"
        own_m = card.get("measurements") or {}
        unseen = card.get("unseen") or {}
        unseen_m = unseen.get("measurements") or {}
        key, name = "rank_correlation", "rank correlation"
        if confirmation.claim_of(card) == "payoff":
            key, name = "mean_difference", "claims a payoff, high minus low"
            own_m, unseen_m = (m and (m.get("high_low") or {key: None}) for m in (own_m, unseen_m))
        elif confirmation.judged_beyond(card):
            name, judged = "rank correlation beyond the baseline", confirmation.judged_by(card)
            own_m, unseen_m = ({key: judged[k]} if k in judged else {} for k in ("finder_result", "result"))
            unseen = judged
        own = ("null" if own_m[key] is None else display(own_m[key])) if key in own_m else MISSING
        if key in unseen_m:
            held_rho = "null" if unseen_m[key] is None else display(unseen_m[key])
            held = f"{held_rho} on held-back bars"
        elif unseen.get("unavailable"):
            held = f"held-back unavailable ({_one_line(unseen['unavailable'])})"
        else:
            held = f"held-back {MISSING}"
        status = confirmation.history_text(card)
        page.line(f"- {label}: {name} {own} on finder bars, {held}" + (f"; {status}" if status else ""))
    for report in reports:
        page.line(f"- Nothing found (`{report['report_id']}`): {_one_line(report.get('summary'))}")


def _store_confirmations(page, store, cards):
    """For the store: signals measured on held-back bars, those confirmed, and what chance gives."""
    summary = confirmation.chance_summary(cards)
    measured, unavailable = summary["measured"], summary["unavailable"]
    if not measured and not unavailable:
        return
    page.blank()
    line = (f"Store `{store}`: {measured} signal{'s' if measured != 1 else ''} measured on held-back bars, "
            f"{summary['confirmed']} confirmed.")
    if measured:
        line += (f" If none of them had anything behind it, chance alone would confirm about "
                 f"{summary['expected_by_chance']:.3g} ({summary['chance_share']:.0%} of those measured).")
    if unavailable:
        line += (f" {unavailable} more {'were' if unavailable != 1 else 'was'} registered with no usable "
                 "measurement on held-back bars, and count as unconfirmed.")
    page.line(line)


def _developer_summary(page, run, specs, declines, ideas=0):
    parts = []
    if specs:
        parts.append(f"{len(specs)} strateg{'y' if len(specs) == 1 else 'ies'} submitted")
    if declines:
        parts.append(f"{len(declines)} decline{'s' if len(declines) != 1 else ''}")
    if not parts:
        parts.append("no strategies submitted")
    if ideas:
        parts.append(f"{ideas} idea{'s' if ideas != 1 else ''} handed back to the finders")
    page.blank()
    page.line(f"Developer run ({display(run.get('status'))}): {', '.join(parts)}.")
    for spec in specs:
        sid = _check_id(spec["strategy_id"])
        title = _one_line(spec["title"], 80) if spec.get("title") else None
        label = f"`{sid}` ({title})" if title else f"`{sid}`"
        outlook = (spec.get("development") or {}).get("outlook")
        if run["store"] == intraday.TRACK:
            edge = (outlook or {}).get("edge") or {}
            page.line(f"- {label} · time-of-day edge t {display(edge.get('t'))}")
            continue
        expected = _one_line(_expected_result(outlook))
        page.line(f"- {label}: expected {expected}, {_edge_vs_bar(outlook)}")
    for decline in declines:
        signals = ", ".join(f"`{s}`" for s in (decline.get("signal_ids") or [])) or MISSING
        page.line(f"- Declined {signals} (`{decline['decline_id']}`): {_one_line(decline.get('reasons'))}")


def _evaluator_summary(page, run, results):
    reviews = run.get("reviews") or {}
    sids = list(dict.fromkeys([*run.get("submissions", []), *reviews, *results]))
    page.blank()
    if not sids:
        closed_by = (run.get("assignment_closed") or {}).get("by")
        what = "nothing to evaluate" if closed_by == "nothing_to_evaluate" else "no submissions"
        page.line(f"Evaluator run ({display(run.get('status'))}): {what}.")
        return
    page.line(f"Evaluator run ({display(run.get('status'))}): {len(sids)} strateg{'y' if len(sids) == 1 else 'ies'}.")
    for sid in sids:
        ev = results.get(sid) or {}
        review = ev.get("review") or reviews.get(sid) or {}
        finding = display(review.get("finding"))
        if review.get("category"):
            finding += f" ({review['category']})"
        verdict, category = read_verdict(ev)
        verdict = display(verdict) + (f" ({category})" if category else "")
        released = ev.get("holdout_released")
        holdout = ("holdout released" if released is True else
                   "holdout not released" if released is False else
                   f"holdout release {MISSING}")
        page.line(f"- `{sid}`: review {finding}, verdict {verdict}, {holdout}")


def _latest(ledger, role):
    runs = [r for r in ledger.runs() if role is None or r["role"] == role]
    if not runs:
        raise LedgerError(f"no runs for {role}" if role else "no runs in the ledger")
    return _last_started(ledger, runs)


def _last_started(ledger, runs):
    """Of `runs`, the one that started last; a tie in the start time is settled by the order in
    which the ledger recorded the runs."""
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
    if run.get("store") == intraday.TRACK:
        blocks = run["blocks"]
        page.field("Discovery", " to ".join(blocks["discovery"]))
        page.field("Signal test", " to ".join(blocks["signal_test"]))
        page.field("Strategy test starts", blocks["strategy_test_start"])
    assignment = run.get("assignment") or {}
    page.field("Assignment", assignment.get("file"))
    page.block(assignment.get("text"))
    for key in ("started", "ended", "status"):
        page.field(key.capitalize(), run.get(key))
    closed_by = (run.get("assignment_closed") or {}).get("by")
    if run.get("role") == "evaluator" or closed_by:
        page.field("Assignment closed by", closed_by)
    counts = ledger.run_totals(rid)
    page.section("Calls and trials", f"trials/{rid}.jsonl", 3)
    page.field("Calls", counts["calls"])
    page.field("Trials counted", counts["trials"])
    if counts["by_tool"]:
        page.line("\n| Tool | Calls | Trials |")
        page.line("|---|---:|---:|")
    for name, by_tool in counts["by_tool"].items():
        page.line(f"| `{name}` | {by_tool['calls']} | {by_tool['trials']} |")
    explored = [t for t in ledger.trials(rid) if t.get("tool") == "explore"]
    if explored:
        page.section("Explore calls", f"outputs/{rid}/", 4)
        page.line("Each call's code and, when it ran to the end, the table it returned.\n")
        page.line("| Trial | Status | Code | Output |")
        page.line("|---|---|---|---|")
        for trial in explored:
            code = f"`ledger/code/{trial['code_sha256']}.py`" if trial.get("code_sha256") else MISSING
            output = f"`ledger/{trial['output']}`" if trial.get("output") else "none"
            page.line(f"| `{trial['id']}` | {display(trial.get('status'))} | {code} | {output} |")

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
    page.field("Effort", summary.get("effort") or "not recorded")
    if about := run.get("fresh_eyes"):
        page.field("Earlier work", f"{'seen' if about['sees_record'] else 'not seen'} ({about['chosen']})")
    if about := run.get("web"):
        page.field("Web access", f"{'yes' if about['access'] else 'no'} ({about['chosen']})")
    if about := run.get("features"):
        page.field("Features drawn", ", ".join(f"{name} {'yes' if has else 'no'}" for name, has in features.had(about).items()))
    page.field("Turns", summary.get("turns"))
    page.field("Cost (USD)", summary.get("cost_usd"))
    if sources.has_web(run):
        _on_the_web(page, summary.get("web") or {})


def _on_the_web(page, web):
    """Every search and every page of a session with web access, as its transcript shows them."""
    page.section("Searches and pages", level=4)
    for search in web.get("searches") or []:
        page.line(f"- {search['time']}: searched for {_one_line(search['query'], 300)} ({search['results']} results)")
    for read in web.get("pages") or []:
        page.line(f"- {read['time']}: {'opened' if read['opened'] else 'could not open'} {_one_line(read['url'], 300)}")
    if not web.get("searches") and not web.get("pages"):
        page.line("None.")
    if web.get("closed_results"):
        page.field("Closed addresses that a search showed all the same", ", ".join(_one_line(u, 300) for u in web["closed_results"]))


def _origin(page, record):
    """Where the idea of a signal or a strategy came from, by a session with web access: what it said, what the engine
    found of it, and the pages it had opened, whatever it said."""
    said = record.get("web") or {}
    if "origin" not in said:
        return
    page.field("Idea from", said["origin"].replace("_", " ") + (f": {_one_line(said['known_work'], 300)}" if said.get("known_work") else "")
               + (" (the session said that none of the pages it had opened is about it)" if said.get("no_page_about_it") else ""))
    for source in said.get("sources") or []:
        stated = f"{source['source_years']:g} years of data" if source.get("source_years") else "years of data not stated"
        date = f"dated {source['date']}" if source["dated"] else f"counts as seen up to {source['date']}: {source['undated_because']}"
        page.line(f"- Source: {_one_line(source['title'], 200)}, {_one_line(source['url'], 300)}; {date}; {stated}")
    if record.get("idea"):
        page.field("The idea can have seen data up to", record["idea"]["date"])
    page.field("Pages opened before it", ", ".join(f"{_one_line(p['url'], 300)} ({p['time']})" for p in said.get("pages") or []) or "none")


def _code(page, ledger, folder):
    path = ledger.path / folder / "code.py"
    page.line(f"\nCode in `ledger/{folder}/code.py`")
    page.block(path.read_text() if path.is_file() and path.resolve() == path else None, "python")


def _measurement_table(page, keys, own, held):
    page.line("| Measurement | Finder | Unseen |")
    page.line("|---|---|---|")
    for key in keys:
        page.line(f"| `{key}` | {own.get(key, '—')} | {held.get(key, '—')} |")


def _measurements(page, card):
    page.section("Finder measurements and held-back bars (unseen)", level=4)
    unseen = dict(card.get("unseen") or {})
    later = unseen.pop("measurements", {})
    if not unseen and not later:
        page.field("Unseen", None)
    for key, value in unseen.items():
        page.field(f"Unseen {key}", value)
    for recheck in card.get("rechecks") or []:
        page.field(f"Re-check of {recheck['date'][:10]}", recheck.get("judged"))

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
        available = dict.fromkeys([*own, *held])
        lead = PAYOFF_HEADLINES + HEADLINES if confirmation.claim_of(card) == "payoff" else HEADLINES
        headlines = [key for key in lead if key in available]
        rest = [key for key in available if key not in lead]
        if headlines:
            page.blank()
            _measurement_table(page, headlines, own, held)
        if rest:
            page.line("\n<details><summary>More measurements</summary>\n")
            _measurement_table(page, rest, own, held)
            page.line("\n</details>")


def _trial_entry(ledger, logs, trial_id):
    run_id = _run_of_trial(trial_id)
    if run_id is None:
        return None
    if run_id not in logs:
        logs[run_id] = {t["id"]: t for t in ledger.trials(run_id)}
    return logs[run_id].get(trial_id)


def _ancestry_summary(ledger, logs, ids):
    if ids is None:
        return None
    if not ids:
        return "none"
    items = []
    for tid in ids:
        trial = _trial_entry(ledger, logs, tid)
        if trial is None:
            items.append(f"`{tid}` (missing)")
        else:
            tool = f"`{trial['tool']}`" if trial.get("tool") else MISSING
            count = int(trial.get("trials") or 0)
            items.append(f"`{tid}` ({tool}, {count} trial{'' if count == 1 else 's'})")
    return ", ".join(items)


def _finder(page, ledger, rid, cards, reports):
    page.section("Signals")
    if not cards:
        page.line("No signals registered.")
    logs = {}
    for card in cards:
        sid = _check_id(card["signal_id"])
        folder = f"{SIGNAL_FOLDERS.get(sid[:4], 'signals')}/{sid}"
        page.section(sid, f"{folder}/card.json", 3)
        for key in ("title", "predicts", "reason", "notes", "outcome", "status"):
            page.field(key.capitalize(), card.get(key))
        for correction in card.get("corrections") or []:
            page.field(f"Correction of {correction['date'][:10]}", correction["text"])
        page.field("Claim", BEYOND if confirmation.judged_beyond(card) else CLAIMS[confirmation.claim_of(card)])
        found = confirmation.confirmation(card)
        if found is not None:
            page.field("Confirmation", confirmation.history_text(card))
        _origin(page, card)
        page.field("Test", card.get("trial_id"))
        behind = ledger.trials_behind_signal(sid)
        page.field("Trials behind it", behind["trials"] if card.get("ancestry") is not None else None)
        page.field("Trial ids", _ancestry_summary(ledger, logs, card.get("ancestry")))
        if behind["missing"]:
            page.field("Missing trials", behind["missing"])
        page.field("Most similar", card.get("most_similar", MISSING) or "none")
        page.field("Duplicate", card.get("duplicate_of") or ("no" if card.get("status") else MISSING))
        _code(page, ledger, folder)
        if card.get("when"):                     # of one that ranks single stocks
            page.line("\nThe days that count")
            page.block(card["when"], "python")
        _measurements(page, card)

    for report in reports:
        page.section("report_nothing_found", f"nothing_found/{report['report_id']}.json", 3)
        for key in ("summary", "reasons", "tried"):
            page.field(key.capitalize(), report.get(key))
    for trial in ledger.trials(rid):
        if trial["tool"] == "register_signal" and trial["status"] == "rejected":
            page.section(f"Rejected registration {trial['id']}", f"trials/{rid}.jsonl", 3)
            page.field("Category", (trial.get("rejection") or {}).get("check"))
    # no strategy can be built on one that ranks single stocks yet
    return [c["signal_id"] for c in cards if c["signal_id"].startswith("sig-") and not c.get("duplicate_of") and c.get("status") != "duplicate"]


def _store_cap(ledger, store):
    """The store's cap as the ledger last recorded it: that of the run on the store that started
    last (a finder run that held bars back records it as `unseen_through`), which is the cap a
    developer run starting now would have unless the store's cap changed since. Owner pages read
    no data, so the store itself is not asked. None when no run on the store is recorded."""
    runs = [r for r in ledger.runs() if r.get("store") == store and r.get("started")]
    if not runs:
        return None
    try:
        last = _last_started(ledger, runs)
    except LedgerError:
        return None
    return last.get("unseen_through") if last.get("unseen_through") is not None else last.get("cap")


def _usable(inst, ledger, ids, store):
    """The signals any developer may build on, by the instance's research settings now (of the
    features that are drawn, what every session has) and the store's cap, and the others with
    their confirmation. As in the developer's own tools, a signal whose held-back measurement ends
    after that cap counts as unconfirmed without its measurement being looked at. Third, the rule a
    developer's session starting now would work under, or None where strategies read confirmed
    signals only."""
    try:
        settings = research_settings(inst, features.for_every_session(inst, store))
    except ConfigError:
        return ids, {}, None
    cap, five = _store_cap(ledger, store), store == intraday.TRACK
    cards, rule = {sid: ledger.read_signal(sid) for sid in ids}, signal_rule(inst, ledger, store, cap, settings)
    how = {sid: {"after_cap": cap is not None and confirmation.measured_after(card, cap, no_later), "always": five}
           for sid, card in cards.items()}
    kept = [sid for sid in ids if confirmation.usable(cards[sid], settings, rule=rule, **how[sid])]
    return kept, {sid: confirmation.required(cards[sid], settings, **how[sid]) for sid in ids if sid not in kept}, rule


def _measured_from(found) -> str | None:
    """The first measured day of a backtest or an evaluation, on one line."""
    if not isinstance(found, dict) or found.get("day") is None:
        return None
    text = f"{found['day']} (bar {found.get('bar')}, {found.get('bars')} bars measured)"
    if found.get("last_to_start"):
        text += f"; set by {', '.join(found['last_to_start'])}"
    return text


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


def _developer(page, inst, ledger, rid, specs, declines):
    page.section("Strategies")
    if not specs:
        page.line("No strategies submitted.")
    for spec in specs:
        sid = _check_id(spec["strategy_id"])
        page.section(sid, f"strategies/{sid}/spec.json", 3)
        for key in ("title", "description", "rationale", "signals"):
            page.field(key.capitalize(), spec.get(key))
        page.field("Claim", DESCRIBED.get(claim_of(spec), claim_of(spec)))
        if spec.get("max_risk") is not None:
            page.field("Maximum risk declared", spec["max_risk"])
        _origin(page, spec)
        if spec.get("signal_rule"):
            for text in since_submitted(inst, ledger, spec, _store_cap(ledger, spec["store"])):
                page.line(f"- {text}")
        page.line("\nParameters")
        page.data(spec.get("params"))
        _code(page, ledger, f"strategies/{sid}")
        results = dict(spec.get("development") or {})
        outlook = results.pop("outlook", None)
        if spec.get("stand_ins"):
            page.field("Stand-ins", ", ".join(f"{stand_in} for {s}" for s, stand_in in spec["stand_ins"].items()))
        page.field("Measured from", _measured_from(results.get("measured_from")))
        _development(page, results)
        page.section("Outlook", level=4)
        if spec.get("store") != intraday.TRACK:
            page.field("Expected result", _expected_result(outlook))
        page.data(outlook)
    for decline in declines:
        page.section("Decline", f"declines/{decline['decline_id']}.json", 3)
        page.field("Signals", decline.get("signal_ids"))
        page.field("Reasons", decline.get("reasons"))
        page.field("Tried", decline.get("tried"))
    ideas = ledger.ideas(rid)
    page.section("Ideas handed back to the finders", f"ideas/{rid}.jsonl", 3)
    if not ideas:
        page.line("None.")
    else:
        page.line(IDEAS_NOTE + " Turning one into a finder assignment is the owner's decision.\n")
        for idea in ideas:
            source = idea.get("strategy_id") or idea.get("decline_id") or MISSING
            page.line(f"- With `{source}`: {_one_line(idea.get('idea'), 500)}")
    page.section("Backtests", f"trials/{rid}.jsonl", 3)
    page.field("Backtests run", sum(t["tool"] == "run_research_backtest" and t["status"] == "ok"
                                   for t in ledger.trials(rid)))
    return [s["strategy_id"] for s in specs]


def _evaluator(page, run, results):
    rid = run["id"]
    reviews = run.get("reviews") or {}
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
        verdict, category = read_verdict(ev)
        page.field("Verdict", verdict)
        page.field("Failure category", category)
        reading = findings(ev)
        page.field("Weaknesses", ", ".join(reading.words) or "none")
        if ev.get("claim"):
            page.field("Claim", DESCRIBED.get(ev["claim"], ev["claim"]))
        if ev.get("web_source"):
            page.field("Web source", f"{_one_line(ev['web_source']['from'], 300)}. {ev['web_source']['why']}")
        for period, found in (ev.get("figures") or {}).items():
            page.line(f"\nBeside the fixed mix, {WEB_PERIODS.get(period, period)}\n")
            risk = (ev.get("maximum_risk") or {}).get(period)
            page.block("\n".join(line.strip() for line in (
                *figure_lines(found), *(risk_lines(risk, ev.get("max_risk")) if risk else ()))))
        if beside := whole_day_lines(ev):
            page.line("\nBeside its holding spread over the whole day\n")
            page.block("\n".join(line.strip() for line in beside))
        if "measured_from" in ev:
            missing = "price" if "funds_have_prices" in (ev.get("failure") or {}).get("checks", []) else "value"
            page.field("Measured from", _measured_from(ev["measured_from"]) or "no bar: "
                       + ", ".join(ev.get("without_value") or []) + f" never has a {missing} on the development bars")
            held = (ev.get("holdout") or {}).get("measured_from")
            if held:
                page.field("Holdout measured from", f"{held['day']} (bar {held['bar']})")
        page.field("Holdout released", ev.get("holdout_released"))
        page.field("Report", f"`reports/evaluations/{eid}-{sid}.txt`")
        if ev.get("error"):
            page.field("Error", ev["error"])
        gates = (ev.get("report") or {}).get("gates")
        if not gates:
            page.field("Gates", "none run" if gates == [] else None)
        for gate, label, checks in labels(ev):
            page.section(f"Gate {gate['gate']} · {gate['name']} · {label}", level=5)
            if gate.get("numbers"):
                page.data(gate["numbers"])
            for check, label in checks:
                page.field(check["name"], label)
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
        page.line("After a clean review, and if gates 1 to 5 find neither a fault nor a weakness, the evaluator can spend the one-use holdout.")
    else:
        page.line("After a clean review, and if gates 1 to 5 find no fault, the evaluator stops with "
                  "`holdout_not_released`. The owner can still order the final test.")


def _next(page, inst, run, ids, held=None, rule=None):
    page.section("What comes next")
    refused = ", ".join(f"`{sid}` ({confirmation.status_text(found)}{f', {confirmation.strength_text(rule, sid)}' if rule else ''})"
                        for sid, found in (held or {}).items())
    more = (" A session that draws `strategy_signals` may read others too, for their expected strength."
            if features.may_draw_strength(inst, run["store"]) else "")
    if run["store"] == intraday.TRACK and run["role"] == "finder":
        if rule:
            page.line(f"With `developer_intraday_open.md` a developer may read {confirmation.may_read(rule)}."
                      + (f" Of this run's signals not: {refused}." if refused else ""))
        else:
            page.line("Developers can use confirmed five-minute signals with `developer_intraday_open.md`." + more)
        return
    if held:
        page.line(f"Not offered to a developer, because a strategy may read {confirmation.may_read(rule)}: {refused}.{more}\n")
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
        if run["role"] == "finder":
            cards = [c for c in (*ledger.signals(), *ledger.stock_signals()) if c.get("run") == rid]
            reports = [r for r in ledger.nothing_found() if r.get("run") == rid]
            _finder_summary(page, run, cards, reports)
            _store_confirmations(page, run["store"], [c for c in ledger.signals() if c.get("store") == run["store"]])
            _run(page, inst, ledger, run)
            ids = _finder(page, ledger, rid, cards, reports)
            ids, held, rule = _usable(inst, ledger, ids, run["store"])
        elif run["role"] == "developer":
            specs = [s for s in ledger.strategies() if s.get("run") == rid]
            declines = [d for d in ledger.declines() if d.get("run") == rid]
            _developer_summary(page, run, specs, declines, len(ledger.ideas(rid)))
            _run(page, inst, ledger, run)
            ids = _developer(page, inst, ledger, rid, specs, declines)
        else:
            results = {e["strategy_id"]: e for e in ledger.evaluations() if e.get("run") == rid}
            _evaluator_summary(page, run, results)
            _run(page, inst, ledger, run)
            ids = _evaluator(page, run, results)
    _next(page, inst, run, ids, *((held, rule) if run["role"] == "finder" else ()))
    page.publish(inst, "handoffs", rid)
    return 0
