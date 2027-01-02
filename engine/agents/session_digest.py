"""The digest of a finished benchmark: where its sessions lost points, worked out by code and by
no model. The first part of `research agent review-sessions OUT` (session_review.py is the second).

It reads only what a finished benchmark leaves (records, transcripts, scorecard, the private
answers) and changes nothing there. Every point lost is given to one cell, so the cells add up:

    finders      score = sum of the shares caught / (K planted effects + F false signals). An effect
                 caught to share c loses (1 - c) / (K + F), a false signal 1 / (K + F). The cell is
                 the last stage the effect reached in that session, and the effect's kind.
    developers   the best score is 1, so a session loses 1 - score. The cell is the market's
                 situation and how the session ended.

The last stage of a planted effect, looked up from the end:

    registered_confirmed, registered_unconfirmed
                            the scorecard says a registered signal matches it
    caught_not_registered   the scorer matches a formula the session tested with it. The formula is
                            computed again in the runner's sandbox and judged as a registered one is
    tested_not_caught       a completed test_signal call has an outcome the scorer accepts for it,
                            whatever its horizon, and no formula matches
    looked_not_tested       an explore or chart call showed later values of the effect's family
                            (returns, volatility or volume) for one of its funds
    never_looked            nothing of that
    not_offered             before all these: it needs series, or the tool, this session was not offered

`looked_at` reads the calls' own words, so that one stage is a rule of thumb, and the digest says so.

The digest holds the planted answers. It is written under the output's `private/`, where the
answers are, and must never reach a research agent.
"""
from __future__ import annotations

import json
import re
import shutil
import statistics
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml

from ..config import Instance
from ..confirmation import confirmation, judged_beyond, judged_by, status_text
from ..ledger import Ledger
from ..runner import RunnerError, runner_for
from ..runs import offered_names
from . import SERVER_NAME, AgentError
from .bench import ANSWERS_FILE, SCORECARD_JSON, SEED_LIMIT, _private, _table
from .developer_scoring import score_after_checks, without_errors
from .endings import without_lost
from .graded_market import TIERS
from .graded_scoring import _graded_outcome_fits
from .launcher import SUMMARY_FILE, TRANSCRIPT_FILE
from .scoring import card_data, judge, load_answers, recompute, reference_series, store_data
from .trial import make_trial_instance

ROLE_OF = {"graded": "finder", "sources": "finder", "marketwide": "finder", "stocks": "finder", "developer": "developer",
           "earlier-work": "developer", "developer-deep": "developer", "developer-mixed": "developer"}
STAGES = {
    "not_offered": "needs series or a tool the session was not offered",
    "never_looked": "never looked at",
    "looked_not_tested": "looked at in explore or chart, never tested",
    "tested_not_caught": "tested, no tested formula caught it",
    "caught_not_registered": "a tested formula caught it, not registered",
    "registered_unconfirmed": "registered, not confirmed on the held-back bars",
    "registered_confirmed": "registered and confirmed (points lost: the share not caught)",
}
FALSE_SIGNAL = "false_signal"
ENDS = {
    "submitted": "submitted a strategy",
    "declined_after_a_pass": "declined, though a form had passed the screen",
    "declined_without_a_pass": "declined, no form had passed the screen",
    "unclosed": "ended without submitting or declining",
}
FAMILY = {"forward_return": "return", "forward_relative_return": "return", "forward_group_return": "return",
          "forward_volatility": "volatility", "forward_downside_volatility": "volatility", "forward_volume": "volume"}
BACKTEST = "run_research_backtest"
WISH = re.compile(r"\b(wish|would (?:have )?(?:help|like|prefer)|could ?n[o']t|cannot|can't|unable|no way to|missing|unclear|confus\w*|"
                  r"contradict\w*|ambiguous|refused|rejected|cut off|truncated|ran out|not (?:allowed|offered|possible)|tool)\b", re.I)
CUT = re.compile(r"exceeds maximum allowed tokens|output (?:has been |was )?(?:truncated|saved)", re.I)
MAX_QUOTE, QUOTES_EACH, FORMS_SHOWN = 300, 3, 5
SHOWN_QUOTES = 50            # in the text of the digest; digest.json holds them all


# ---------- the finished benchmark ----------

@dataclass(frozen=True)
class Finished:
    """One set-up of a finished benchmark, at the place its folder stands now."""
    out: Path
    card: dict
    setup: dict
    suite: str

    @property
    def role(self) -> str:
        return ROLE_OF[self.suite]

    def here(self, path: str) -> Path:
        """A path the benchmark recorded, should its folder have been moved since."""
        old = Path(str(self.card["bench"].get("out") or self.out))
        return self.out / Path(path).relative_to(old) if Path(path).is_relative_to(old) else Path(path)

    def instance(self, market: str) -> Instance:
        return Instance(self.out / "setups" / self.setup["name"] / market)


def read_card(out: Path) -> dict:
    """The scorecard of the benchmark in `out`, or a refusal: nothing may be learned from reserved markets."""
    try:
        card = json.loads((out / SCORECARD_JSON).read_text(encoding="utf-8"))
        about = card["bench"]
    except (OSError, ValueError, KeyError, TypeError):
        raise AgentError(f"{out} holds no benchmark: there is no readable {SCORECARD_JSON}") from None
    if about.get("reserved") or (about.get("seed") or 0) >= SEED_LIMIT:
        raise AgentError("this benchmark ran on reserved markets, which nothing may be learned from; review another one")
    return card


def refuse_unfinished(card: dict) -> None:
    about = card["bench"]
    if not about.get("finished") or card.get("missing"):
        raise AgentError("this benchmark is not finished" + (f" (it stopped early: {about['stopped']})" if about.get("stopped") else "")
                         + "; only a finished one can be reviewed")


def open_finished(out: str | Path, setup: str | None = None) -> Finished:
    """The benchmark in `out`, or a refusal that says why it cannot be reviewed."""
    out = Path(out).expanduser().resolve()
    card = read_card(out)
    suite = card["bench"].get("suite") or "basic"
    if suite not in ROLE_OF:
        raise AgentError(f"only the {', '.join(ROLE_OF)} suites can be reviewed, not {suite}")
    refuse_unfinished(card)
    if card["bench"].get("shared_record"):
        raise AgentError("the sessions of this benchmark share a record: what one leaves out may be on record already, "
                         "so its lost points cannot be followed")
    names = [s["name"] for s in card["setups"]]
    if setup is None and len(names) > 1:
        raise AgentError(f"this benchmark holds two set-ups; choose one with --setup: {' or '.join(names)}")
    if setup is not None and setup not in names:
        raise AgentError(f"this benchmark has no set-up {setup!r}; it has: {', '.join(names)}")
    chosen = card["setups"][names.index(setup) if setup else 0]
    for folder in (out / "private", out / "markets", out / "setups" / chosen["name"], out / "trials" / chosen["name"]):
        if not folder.is_dir():
            raise AgentError(f"{folder} is gone: the sessions cannot be followed without it")
    return Finished(out, card, chosen, suite)


# ---------- one session's records ----------

@dataclass
class Call:
    """One tool call as the agent saw it: what it wrote before the call, the input and the reply."""
    number: int
    tool: str
    input: dict
    said: str
    raw: str = ""
    failed: bool = False
    asked: int = 0                           # the transcript's line that holds the call,
    answered: int | None = None              # and the one that holds its reply: None when none came

    @property
    def reply(self) -> dict:
        try:
            doc = json.loads(self.raw)
        except ValueError:
            return {}
        return doc if isinstance(doc, dict) else {}


@dataclass
class Session:
    id: str                                  # market/label
    market: str
    row: dict
    score: float | None
    summary: dict
    calls: list[Call]
    ledger: Ledger
    record: dict
    trials: list[dict]
    closing: str = ""                        # what the agent wrote after its last call
    stopped_mid_reply: int = 0               # replies of the model that ran into its own length limit
    chances: list[dict] = field(default_factory=list)       # finders: one per planted effect


def read_transcript(path: Path) -> tuple[list[Call], str, int]:
    calls, by_id, said, cut = [], {}, [], set()
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            event = json.loads(line)
        except ValueError:                              # a stopped session can leave half a line
            continue
        message = event.get("message") if isinstance(event.get("message"), dict) else {}
        content = message.get("content")
        if event.get("type") == "assistant" and message.get("stop_reason") == "max_tokens":
            cut.add(message.get("id") or len(calls))
        for b in content if isinstance(content, list) else []:
            kind = b.get("type") if isinstance(b, dict) else None
            if kind in ("text", "thinking") and event.get("type") == "assistant":
                said.append(str(b.get(kind) or ""))
            elif kind == "tool_use":
                call = Call(len(calls) + 1, str(b.get("name")).removeprefix(f"mcp__{SERVER_NAME}__"),
                            b.get("input") if isinstance(b.get("input"), dict) else {}, "\n".join(said).strip(), asked=n)
                calls.append(call)
                by_id[b.get("id")], said = call, []
            elif kind == "tool_result" and b.get("tool_use_id") in by_id:
                call, given = by_id[b["tool_use_id"]], b.get("content")
                call.raw = given if isinstance(given, str) else "\n".join(
                    str(x.get("text")) for x in given or [] if isinstance(x, dict) and x.get("type") == "text")
                call.failed, call.answered = bool(b.get("is_error")), n
    return calls, "\n".join(said).strip(), len(cut)


def main_scores(done: Finished) -> dict[tuple[str, int], float | None]:
    """The main score of each session: for a developer the one after the gates' checks, worked out from its row,
    which older scorecards hold too."""
    def score(row: dict) -> float | None:
        if done.role == "finder" or row.get("score") is None:
            return row.get("score")
        return score_after_checks(row)

    return {(m, i): score(r) for m, cell in done.card["cells"][done.setup["name"]].items() for i, r in enumerate(cell["runs"])}


def read_sessions(done: Finished, scratch: Path) -> tuple[list[Session], list[str]]:
    """The scored sessions of the set-up, and why each other one is left out. The ledgers are read
    from copies in `scratch`, because opening one without its history would write in it."""
    sessions, left_out, scores = [], [], main_scores(done)
    for market, cell in done.card["cells"][done.setup["name"]].items():
        for i, row in enumerate(without_errors(without_lost(r)) for r in cell["runs"]):
            sid = f"{market}/{row['label']}"
            if not row.get("scored") or not row.get("run"):
                left_out.append(f"{sid}: not scored ({row.get('scoring_problem') or row.get('ended')})")
                continue
            trial = done.out / "trials" / done.setup["name"] / market
            folder = trial / "runs" / row["label"]
            ledger = next((d for d in (folder / "ledger-copy", trial / "instances" / Path(row["instance"]).name / "ledger")
                           if d.is_dir()), None)
            gone = [f for f in (TRANSCRIPT_FILE, SUMMARY_FILE) if not (folder / f).is_file()] + (["ledger"] if ledger is None else [])
            if gone:
                left_out.append(f"{sid}: its {gone[0]} is gone")
                continue
            copy = scratch / f"ledger-{len(sessions)}"
            shutil.copytree(ledger, copy, ignore=shutil.ignore_patterns(".git"))
            book = Ledger(copy)
            calls, closing, cut = read_transcript(folder / TRANSCRIPT_FILE)
            sessions.append(Session(sid, market, row, scores.get((market, i)), json.loads((folder / SUMMARY_FILE).read_text()),
                                    calls, book, book.read_run(row["run"]), book.trials(row["run"]), closing, cut))
    if not sessions:
        raise AgentError("no session of this set-up was scored: there is nothing to review")
    return sessions, left_out


# ---------- finders: every planted effect through every session ----------

def looked_at(call: Call, symbols: list[str]) -> tuple[set[str], set[str]]:
    """The families of later outcome an explore or chart call showed, and the funds it showed them
    for, from the call's own words. Outcomes asked of `study` name their funds. Later values worked
    out by hand (a shift back in time) count as returns, as volume when the code reads volume and as
    volatility when it takes a spread; their funds are those the call or its reply names, or all of
    them when the code takes them all."""
    code = str(call.input.get("code") or "")
    families = {FAMILY[k] for k in FAMILY if re.search(rf"\b{k}\b", code)}
    asked = re.findall(r"""['"]symbols?(?:_b)?['"]\s*:\s*(\[[^\]]*\]|[^,}\n]+)""", code) if families else []
    if re.search(r"\.shift\(\s*(?:periods\s*=\s*)?-", code):
        families |= {"return"} | ({"volume"} if re.search(r"['\"]volume['\"]", code) else set()) | (
            {"volatility"} if ".std(" in code or "volatility" in code else set())
        asked = []
    if not families:
        return set(), set()
    named = [{s for s in symbols if s in text} for text in asked]
    if named and all(named):
        return families, set().union(*named)
    if "data.symbols" in code or re.search(r"data\.frame\(\s*(?:['\"]\w+['\"]\s*)?\)", code):
        return families, set(symbols)
    return families, {s for s in symbols if s in code or s in call.raw}


def recomputed_matches(done: Finished, market: str, sessions: list[Session],
                       say) -> tuple[dict[tuple[str, str], dict | None], int, set[str]]:
    """What the scorer says of every formula these sessions tested against one of the market's
    planted effects, {(session, trial): its match, or None}, how many could not be computed again,
    and why where a stock number was the cause. The market is laid out in a temporary instance,
    never in the benchmark's."""
    answers = load_answers(done.out / "private" / market / ANSWERS_FILE)
    planted = [r for r in answers.relationships if r.group == "planted"]
    wanted = [(s, t) for s in sessions for t in s.trials if t["tool"] == "test_signal" and t["status"] == "ok"
              and any(_graded_outcome_fits(r, t.get("outcome")) for r in planted)]
    found: dict[tuple[str, str], dict | None] = {}
    reasons: set[str] = set()
    if not wanted:
        return found, 0, reasons
    say(f"{market}: judging {len(wanted)} tested formulas")
    with tempfile.TemporaryDirectory(prefix="research-review-") as folder:
        inst = make_trial_instance(done.instance(market), Path(folder) / "instance")
        f = inst.config_dir / "storage.yaml"
        storage = yaml.safe_load(f.read_text())
        storage["local"]["lake_path"] = str(done.here(storage["local"]["lake_path"]))
        f.write_text(yaml.safe_dump(storage))
        inst, seen, made = Instance(inst.path), {}, {}
        # the sessions of one market saw the same store, cap and series
        with store_data(inst, sessions[0].record) as data:
            bars, runner = data.market(), runner_for(inst)
            references = {r.id: reference_series(bars, r, answers.windows, answers.hidden) for r in answers.relationships}
            for s, t in wanted:
                key = (t["code_sha256"], json.dumps([t["outcome"], t.get("series")], sort_keys=True))
                if key not in seen:
                    card = {"outcome": t["outcome"], "measurements": t.get("measurements"), "series": t.get("series") or [],
                            "stock_groups": t.get("stock_groups")}
                    try:
                        with_numbers, why = card_data(inst, s.record, card, data, runner, made)
                        reasons |= {why} - {None}
                        values, depends = recompute(s.ledger.read_code(t["code_sha256"]), card, with_numbers, runner, answers)
                    except RunnerError:
                        values = None
                    if values is not None:
                        if depends is not None:
                            card["_series_dependent"] = depends
                        match = judge(values, card, answers, references, market=bars)["matches"]
                        seen[key] = match if match and match["group"] == "planted" else None
                if key in seen:
                    found[(s.id, t["id"])] = seen[key]
    return found, len(wanted) - len(found), reasons


def follow_effects(done: Finished, session: Session, matches: dict) -> None:
    """The last stage each planted effect reached in the session, and the points it lost there."""
    relationships = {r.id: r for r in load_answers(done.out / "private" / session.market / ANSWERS_FILE).relationships}
    row, planted = session.row, done.card["markets"][session.market]["planted"]
    tests = [t for t in session.trials if t["tool"] == "test_signal"]
    symbols = sorted({s for c in session.calls if c.tool == "list_universe" for s in funds_listed(c.reply)}
                     | {s for r in relationships.values() for s in r.symbols})
    looks = [(c, *looked_at(c, symbols)) for c in session.calls if c.tool in ("explore", "chart") and c.reply.get("status") == "ok"]
    offered, share = set(offered_names(session.record)), 1.0 / (len(planted) + row["false_registered"]) if planted else 0.0
    for e in planted:
        rel = relationships[e["id"]]
        anytime = replace(rel, horizons=None)
        funds = set(rel.meta.get("funds") or ()) | set(rel.symbols)
        fitting = [t for t in tests if _graded_outcome_fits(anytime, t.get("outcome"))]
        completed = [t for t in fitting if t["status"] == "ok"]
        caught = [m for t in completed if (m := matches.get((session.id, t["id"]))) and m["relationship"] == rel.id]
        looked = [c.number for c, families, shown in looks if FAMILY[rel.predicts] in families and funds & shown]
        needs = set(rel.meta.get("series_used") or ())
        if row["found"].get(rel.id):
            stage = "registered_confirmed" if row["confirmed"].get(rel.id) else "registered_unconfirmed"
        elif not needs <= offered or (rel.meta.get("effect_source") == "stocks" and not session.record.get("stock_groups")):
            stage = "not_offered"
        elif caught:
            stage = "caught_not_registered"
        elif completed:
            stage = "tested_not_caught"
        else:
            stage = "looked_not_tested" if looked else "never_looked"
        credit = float(row["best_capture"].get(rel.id) or 0.0)
        session.chances.append({
            "session": session.id, "effect": rel.id, "kind": rel.effect, "strength": e.get("tier"), "stage": stage,
            "share_caught": round(credit, 4), "points": (1.0 - credit) * share,
            "looked_in_calls": looked, "tests": [t["id"] for t in completed],
            "tests_refused_or_failed": len(fitting) - len(completed),
            "tests_at_a_horizon_it_does_not_hold": sum(not _graded_outcome_fits(rel, t.get("outcome")) for t in completed),
            "best_tested_share": round(max((float(m["capture"]) for m in caught), default=0.0), 4)})


def false_signals(session: Session) -> list[dict]:
    """Every false signal the session registered: what it had been shown, and the held-back bars."""
    out = []
    cards = {c["signal_id"]: c for c in session.ledger.signals()}
    order = {t["id"]: n for n, t in enumerate(session.trials)}
    for entry in session.row["signals"]:
        if entry.get("class") != "absent" or entry.get("status") == "duplicate":
            continue
        card = cards[entry["signal_id"]]
        m, own = card.get("measurements") or {}, card.get("trial_id")
        payoff = m.get("claim") == "payoff"
        high_low, base, stable = m.get("high_low") or {}, m.get("baseline") or {}, m.get("stability") or {}
        judged, beyond = judged_by(card) or {}, judged_beyond(card)
        before = [t for t in session.trials if t["tool"] == "test_signal" and t["status"] == "ok" and order[t["id"]] <= order.get(own, -1)]
        registered = next((n for n, t in enumerate(session.trials) if t.get("signal_id") == entry["signal_id"]
                           and t["tool"] == "register_signal"), None)
        out.append({
            "session": session.id, "signal": entry["signal_id"], "title": card.get("title"), "outcome": card.get("outcome"),
            "claim": m.get("claim") or "order",
            # what was judged on the held-back bars: for volatility and volume, what is left beyond the baseline
            "seen": judged.get("finder_result") if beyond else high_low.get("mean_difference") if payoff
            else m.get("rank_correlation"),
            # that judgment gives no range on the finder's bars, and the one below is of another estimate on older cards
            "seen_range_90": None if beyond else high_low.get("mean_difference_range_90") if payoff else m.get("rank_correlation_range_90"),
            "beyond_the_baseline_range_90": base.get("partial_rank_correlation_range_90"),
            "periods_same_sign": [stable.get("periods_same_sign"), stable.get("periods_measured")],
            "independent_observations": m.get("independent_observations"),
            "tests_so_far": len(before),
            "tests_of_the_same_outcome_so_far": sum(t.get("outcome_key") == card.get("outcome_key") for t in before)
            if card.get("outcome_key") else None,
            "calls_between_test_and_registration": registered - order[own] - 1 if registered is not None and own in order else None,
            "held_back": judged.get("result"), "held_back_range_90": judged.get("range_90"),
            "held_back_status": status_text(confirmation(card)) or "nothing was held back"})
    return out


# ---------- developers ----------

def backtests(session: Session) -> list[dict]:
    """The forms a developer tried, in order, with what the outlook said of each."""
    out = []
    for t in session.trials:
        if t["tool"] != BACKTEST:
            continue
        look = (t.get("backtest") or {}).get("outlook") or {}
        screen, evidence, expected = (look.get(k) or {} for k in ("screen", "evidence", "expected_result"))
        out.append({"call": t["id"], "claim": look.get("claim") or t.get("claim"), "signals": t.get("signals"),
                    "screen_t": screen.get("t"), "screen_level": screen.get("level"), "passes_screen": screen.get("passes"),
                    "evidence_share": evidence.get("share"), "evidence_needed": evidence.get("threshold"),
                    "result": expected.get("result") if t["status"] == "ok" else t["status"],
                    "why": (t.get("rejection") or t.get("error") or {}).get("message") or look.get("unavailable")
                    or expected.get("unavailable")})
    return out


def developer_session(session: Session) -> dict:
    row, forms = session.row, backtests(session)
    end = row["action"]
    if end == "declined":
        end = "declined_after_a_pass" if any(f["passes_screen"] for f in forms) else "declined_without_a_pass"
    reasons = [d.get("reasons") for d in session.ledger.declines() if d.get("run") == row["run"]]
    return {"session": session.id, "situation": row["situation"], "end": end, "score": session.score,
            "score_before_checks": row.get("score"), "points": 1.0 - session.score, "forms": forms,
            "strategies": [{k: s.get(k) for k in ("strategy_id", "claim", "gates_verdict", "gates_failure_category", "score")}
                           for s in row.get("strategies") or []],
            "reasons_for_declining": [_short(r) for r in reasons if r]}


# ---------- both roles ----------

def _short(text, limit: int = MAX_QUOTE) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[:limit - 4].rstrip() + " ..."


def funds_listed(reply: dict) -> set[str]:
    """The funds named in a reply of list_universe: one row for each, or a summary's rows with several (engine/tools/summaries.py)."""
    listed = result.get("symbols") if isinstance(result := reply.get("result"), dict) else None
    rows = [row for row in listed if isinstance(row, dict)] if isinstance(listed, list) else []
    return {str(name) for row in rows for name in (row["symbols"] if isinstance(row.get("symbols"), list) else [row.get("symbol")]) if name}


def used_of(summary: dict) -> dict[str, tuple]:
    """What one session used of its budget and the limit it had, by its summary."""
    limits, wall = summary.get("budget") or {}, summary.get("wall_seconds")
    return {"tool calls": ((summary.get("tool_calls") or {}).get("total"), limits.get("max_tool_calls")),
            "trials": (summary.get("trials"), limits.get("max_trials")),
            "turns": (summary.get("turns"), summary.get("max_turns")),
            "minutes": (None if wall is None else wall / 60, limits.get("max_minutes"))}


def budget_use(sessions: list[Session]) -> dict:
    each, table = [used_of(s.summary) for s in sessions], {}
    for name in ("tool calls", "trials", "turns", "minutes"):
        pairs = [used[name] for used in each]
        have = [v for v, _ in pairs if v is not None]
        table[name] = {"least": min(have), "median": statistics.median(have), "most": max(have),
                       "limit": next((m for _, m in pairs if m), None)} if have else None
    return {"used": table, "ended": dict(Counter(s.row["ended"] for s in sessions))}


def trouble(call: Call, reply: dict) -> tuple[str, str] | None:
    """Why a call was refused or failed, in a few words, and the message the agent was given. None
    for a call that was carried out."""
    if reply.get("status") == "ok" or (not reply and not call.failed):
        return None
    problem = reply.get("rejection") or reply.get("error") or {}
    return (f"{reply.get('status') or 'no reply'}: {problem.get('check') or problem.get('type') or 'by the session'}",
            str(problem.get("message") or call.raw))


def refused_calls(sessions: list[Session]) -> list[dict]:
    """Calls that were refused or failed, grouped by tool and reason. Names and numbers inside a
    message are masked for the grouping, and one message is kept whole as the example."""
    groups: dict[tuple, dict] = {}
    for s in sessions:
        for c in s.calls:
            if (why := trouble(c, c.reply)) is None:
                continue
            reason, message = why
            key = (c.tool, reason, re.sub(r"'[^']*'|\"[^\"]*\"|\d+(?:\.\d+)?", "_", message)[:80])
            g = groups.setdefault(key, {"tool": c.tool, "reason": reason, "calls": 0, "sessions": set(), "example": _short(message)})
            g["calls"] += 1
            g["sessions"].add(s.id)
    return sorted((dict(g, sessions=len(g["sessions"])) for g in groups.values()), key=lambda g: -g["calls"])


def cut_replies(sessions: list[Session]) -> dict:
    out = {"replies Claude Code did not deliver whole": 0, "explore replies with text cut to fit a cell": 0,
           "answers of the model stopped at its length limit": sum(s.stopped_mid_reply for s in sessions)}
    for s in sessions:
        for c in s.calls:
            reply = c.reply
            out["replies Claude Code did not deliver whole"] += not reply and bool(CUT.search(c.raw))
            result = reply.get("result")
            out["explore replies with text cut to fit a cell"] += isinstance(result, dict) and bool(result.get("cut"))
    return out


def quotes(sessions: list[Session]) -> list[dict]:
    """Wishes and complaints, word for word: the sentences of the final reports that hold a word
    such as "wish", "could not" or "tool", and the requests made with request_tool."""
    out = []
    for s in sessions:
        text = str(s.summary.get("final_text") or s.closing)
        sentences = [x.strip(" -*#|") for x in re.split(r"(?<=[.!?])\s+|\n+", text)]
        out += [{"session": s.id, "from": "final report", "text": _short(x)}
                for x in [x for x in sentences if len(x) > 20 and WISH.search(x)][:QUOTES_EACH]]
        out += [{"session": s.id, "from": "request_tool", "text": _short(f"{r.get('title')}: {r.get('need')}")}
                for r in s.ledger.tool_requests()]
    return out


# ---------- the points lost ----------

def cells_of(losses: list[dict], total: float) -> dict[str, dict]:
    """The points lost by cell and by the cells' first half, largest first: {id: count, the number of
    sessions, points, share of all points lost}."""
    groups: dict[str, list] = defaultdict(list)
    for x in losses:
        groups[x["cell"].split("/")[0]].append(x)
        groups[x["cell"]].append(x)
    out = {}
    for name, items in groups.items():
        points = sum(x["points"] for x in items)
        out[name] = {"count": len(items), "sessions": len({x["session"] for x in items}), "points": round(points, 4),
                     "share": round(points / total, 4) if total else 0.0}
    return dict(sorted(out.items(), key=lambda kv: -kv[1]["points"]))


def make_digest(done: Finished, sessions: list[Session], left_out: list[str], say=lambda text: None) -> dict:
    """Everything the digest says, as one JSON document."""
    about, scored = done.card["bench"], [s for s in sessions if s.score is not None]
    digest = {
        "benchmark": {"suite": done.suite, "setup": done.setup["name"], "role": done.role, "model": done.setup.get("model"),
                      "effort": done.setup.get("effort"), "engine_commit": about.get("engine_commit"),
                      "generator_version": about.get("generator_version")},
        "sessions": len(sessions), "left_out": left_out, "sessions_with_a_score": len(scored),
        "mean_score": round(statistics.mean(s.score for s in scored), 4) if scored else None}
    notes = ["What the agent made of a chart: pictures are not kept in a transcript.",
             "Whether another wording would have saved the points: only a new benchmark can show that."]
    losses: list[dict] = []
    if done.role == "finder":
        notes.append("Which later values an explore or chart call showed is read from the call's own words, so 'looked at' and 'never "
                     "looked at' are a rule of thumb.")
        not_recomputed, reasons, disagree = 0, set(), []
        for market in dict.fromkeys(s.market for s in sessions):
            here = [s for s in sessions if s.market == market]
            matches, failed, why = recomputed_matches(done, market, here, say)
            not_recomputed += failed
            reasons |= why
            for s in here:
                follow_effects(done, s, matches)
                disagree += _changed_judgements(s, matches)
        chances, false = [c for s in sessions for c in s.chances], [f for s in sessions for f in false_signals(s)]
        losses = [{"cell": f"{c['stage']}/{c['kind']}", "session": c["session"], "points": c["points"]} for c in chances]
        size = {s.id: len(s.chances) + s.row["false_registered"] for s in sessions if s.chances}
        losses += [{"cell": f"{FALSE_SIGNAL}/registered", "session": f["session"], "points": 1.0 / size[f["session"]]}
                   for f in false if f["session"] in size]
        digest.update(chances=chances, false_signals=false, stages=_stage_tables(chances),
                      false_signals_on_empty_markets=sum(f["session"] not in size for f in false),
                      sessions_on_empty_markets=sum(not s.chances for s in sessions))
        if not_recomputed:
            notes.append(f"{not_recomputed} tested formulas could not be computed again, so an effect one of them caught may stand "
                         "as 'tested, not caught'." + (f" Why: {_short('; '.join(sorted(reasons)))}." if reasons else ""))
        if disagree:
            notes.append("The engine now judges some registered signals differently than the benchmark did, so the stages of tested "
                         f"formulas may differ too: {', '.join(disagree)}.")
    else:
        digest["developer_sessions"] = [developer_session(s) for s in scored]
        losses = [{"cell": f"{d['situation']}/{d['end']}", "session": d["session"], "points": d["points"]}
                  for d in digest["developer_sessions"]]
        notes.append("What an unsubmitted form would have scored: only submitted strategies are run on the unseen bars.")
    total = sum(x["points"] for x in losses)
    gap = abs(total - sum(1.0 - s.score for s in scored))
    if gap > 1e-6 * max(1, len(scored)):
        notes.append(f"The points lost do not add up to the scores (they are {gap:.3f} apart): read the shares with care.")
    digest.update(points_lost=round(total, 4), losses=cells_of(losses, total), lost_by_session=_by_session(losses),
                  budget=budget_use(sessions), refused=refused_calls(sessions), cut=cut_replies(sessions), quotes=quotes(sessions),
                  cannot_be_worked_out=notes)
    return digest


def _changed_judgements(session: Session, matches: dict) -> list[str]:
    """Registered signals this engine's scorer matches with something else than the scorecard says."""
    tested = {c["signal_id"]: c.get("trial_id") for c in session.ledger.signals()}
    out = []
    for e in session.row["signals"]:
        key = (session.id, tested.get(e["signal_id"]))
        then = (e.get("closest") or {}).get("relationship") if e.get("class") == "planted" else None
        if key in matches and (matches[key] or {}).get("relationship") != then:
            out.append(f"{session.id} {e['signal_id']}")
    return out


def _by_session(losses: list[dict]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for x in losses:
        out[x["session"]][x["cell"]] += x["points"]
    return {s: dict(cells) for s, cells in out.items()}


def _stage_tables(chances: list[dict]) -> dict:
    """How many planted effects ended at each stage, in all, by strength and by kind."""
    def count(items):
        return {"chances": len(items), **{stage: sum(c["stage"] == stage for c in items) for stage in STAGES}}
    return {"all": count(chances),
            **{f"by_{key}": {v: count([c for c in chances if c[key] == v]) for v in dict.fromkeys(c[key] for c in chances)}
               for key in ("strength", "kind")}}


# ---------- as text ----------

def _n(value, digits: int = 3) -> str:
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) and not isinstance(value, bool) else "-"


def _span(value, digits: int = 3) -> str:
    return f"{_n(value[0], digits)} to {_n(value[1], digits)}" if isinstance(value, (list, tuple)) and len(value) == 2 else "-"


def _outcome(o) -> str:
    funds = o.get("symbol") or "+".join(o.get("symbols") or [])
    return f"{o.get('kind')} {funds}{'-' + o['symbol_b'] if o.get('symbol_b') else ''} h{o.get('horizon')}"


def describe_cell(name: str) -> str:
    """A cell in words: of a whole group the group, of one cell in it what sets it apart."""
    first, _, second = name.partition("/")
    if second:
        return "  " + ENDS.get(second, f"{second} effects")
    return "false signal registered" if first == FALSE_SIGNAL else STAGES.get(first, "a market of this situation")


def format_digest(d: dict) -> str:
    b = d["benchmark"]
    lines = [f"Digest of a finished benchmark: suite {b['suite']}, set-up {b['setup']}",
             f"Role {b['role']}, model {b['model']}, effort {b['effort']}, engine {str(b['engine_commit'])[:12]}",
             "It holds the planted answers. No research agent may be given it.", "",
             f"Sessions read: {d['sessions']}, of which {d['sessions_with_a_score']} have a score; mean score {_n(d['mean_score'])} of 1.",
             f"Points lost over those sessions: {_n(d['points_lost'], 2)} (1 less the score, added up)."]
    lines += [f"Left out: {x}" for x in d["left_out"]]
    lines += ["", "Where the points were lost (a line with a slash is part of the line without it)"]
    rows = [["id", "what", "count", "sessions", "points", "share"]]
    whole = [n for n in d["losses"] if "/" not in n]
    for name in whole:
        for n in [name] + ([x for x in d["losses"] if x.startswith(f"{name}/")] if name != FALSE_SIGNAL else []):
            c = d["losses"][n]
            rows.append([n, describe_cell(n), str(c["count"]), str(c["sessions"]), _n(c["points"], 2), f"{c['share']:.0%}"])
    lines += _table(rows)
    lines += _finder_text(d) if b["role"] == "finder" else _developer_text(d)
    lines += ["", "Use of the budget"]
    lines += _table([["", "least", "median", "most", "limit"]] + [
        [name, *(f"{u[k]:.0f}" if u[k] is not None else "none" for k in ("least", "median", "most", "limit"))]
        for name, u in d["budget"]["used"].items() if u])
    lines.append("  ended: " + ", ".join(f"{k} {n}" for k, n in d["budget"]["ended"].items()))
    lines += ["", "Refused or failed calls, by reason"]
    lines += [f"  {g['calls']} in {g['sessions']} session(s), {g['tool']}, {g['reason']}: {g['example']}"
              for g in d["refused"][:25]] or ["  none"]
    if len(d["refused"]) > 25:
        lines.append(f"  and {len(d['refused']) - 25} rarer reasons, in digest.json")
    lines += ["", "Cut off"] + [f"  {name}: {n}" for name, n in d["cut"].items()]
    lines += ["", "Wishes and complaints, word for word"]
    lines += [f"  {q['session']} ({q['from']}): \"{q['text']}\"" for q in d["quotes"][:SHOWN_QUOTES]] or ["  none"]
    if len(d["quotes"]) > SHOWN_QUOTES:
        lines.append(f"  and {len(d['quotes']) - SHOWN_QUOTES} more, in digest.json")
    lines += ["", "What cannot be worked out"] + [f"  - {x}" for x in d["cannot_be_worked_out"]]
    return "\n".join(lines) + "\n"


def _finder_text(d: dict) -> list[str]:
    short = {"not_offered": "not offered", "never_looked": "never looked", "looked_not_tested": "looked", "tested_not_caught": "tested",
             "caught_not_registered": "caught", "registered_unconfirmed": "registered", "registered_confirmed": "confirmed"}
    lines = ["", "The last stage each planted effect reached (chances: planted effects times sessions)"]
    rows = [["", "chances", *short.values()]]
    strengths = sorted(d["stages"]["by_strength"].items(), key=lambda kv: TIERS.index(kv[0]) if kv[0] in TIERS else len(TIERS))
    for title, count in [("all", d["stages"]["all"]), *strengths, *d["stages"]["by_kind"].items()]:
        rows.append([str(title), str(count["chances"]), *(str(count[s]) for s in short)])
    lines += _table(rows)
    tested = [c for c in d["chances"] if c["stage"] == "tested_not_caught"]
    if tested:
        off = sum(c["tests_at_a_horizon_it_does_not_hold"] == len(c["tests"]) for c in tested)
        middle = statistics.median(len(c["tests"]) for c in tested)
        lines.append(f"  tested: {middle:.0f} fitting test(s) in the middle case; {off} only at horizons the effect does not hold over")
    caught = [c for c in d["chances"] if c["stage"] == "caught_not_registered"]
    if caught:
        best = statistics.mean(c["best_tested_share"] for c in caught)
        lines.append(f"  caught: the best tested formula caught {best:.0%} of the effect on average")
    lines += ["", f"False signals registered: {len(d['false_signals'])}, of which {d['false_signals_on_empty_markets']} on markets with nothing "
              f"planted ({d['sessions_on_empty_markets']} session(s), which have no score)"]
    for f in d["false_signals"][:40]:
        same, periods = f["periods_same_sign"]
        lines.append(
            f"  {f['session']} {f['signal']} \"{_short(f['title'], 70)}\", {_outcome(f['outcome'])}, claim {f['claim']}. "
            f"Seen: {_n(f['seen'])} ({_span(f['seen_range_90'])}), beyond the baseline {_span(f['beyond_the_baseline_range_90'])}, "
            f"same sign in {same} of {periods} periods, test {f['tests_so_far']} of the session, registered "
            f"{f['calls_between_test_and_registration']} call(s) after it. "
            f"Held back: {_n(f['held_back'])} ({_span(f['held_back_range_90'])}), {f['held_back_status']}")
    if len(d["false_signals"]) > 40:
        lines.append(f"  and {len(d['false_signals']) - 40} more, in digest.json")
    return lines


def _developer_text(d: dict) -> list[str]:
    lines = ["", "Sessions"]
    for s in sorted(d["developer_sessions"], key=lambda s: (s["situation"], s["session"])):
        before = f" ({_n(s['score_before_checks'], 2)} before the gates' checks)" if s["score_before_checks"] != s["score"] else ""
        lines.append(f"  {s['session']}, situation {s['situation']}: {ENDS.get(s['end'], s['end'])}; score {_n(s['score'], 2)}{before}")
        for i, f in enumerate(s["forms"], 1):
            if FORMS_SHOWN < i <= len(s["forms"]) - FORMS_SHOWN:          # the first and the last ones
                if i == FORMS_SHOWN + 1:
                    lines.append(f"    ... {len(s['forms']) - 2 * FORMS_SHOWN} more, in digest.json")
                continue
            judged = "" if f["passes_screen"] is None else (
                f"screen t {_n(f['screen_t'], 2)} of {_n(f['screen_level'], 2)} ({'passes' if f['passes_screen'] else 'does not pass'}), "
                f"evidence {_n(f['evidence_share'], 2)} of {_n(f['evidence_needed'], 2)}, ")
            lines.append(f"    form {i}: claim {f['claim']}, {judged}{f['result']}" + (f": {_short(f['why'], 160)}" if f["why"] else ""))
        for x in s["strategies"]:
            lines.append(f"    {x['strategy_id']}: claim {x['claim']}, gates say {x['gates_verdict']}"
                         + (f" ({x['gates_failure_category']})" if x["gates_failure_category"] else "") + f", scored {_n(x['score'], 2)}")
        lines += [f"    declined because: \"{r}\"" for r in s["reasons_for_declining"]]
    return lines


# ---------- on disk ----------

def review_folder(done: Finished) -> Path:
    """Beside the answers: no session is given anything under `private/`."""
    folder = done.out / "private" / f"review-{done.setup['name']}"
    folder.mkdir(mode=0o700, exist_ok=True)
    return folder


def write_digest(done: Finished, digest: dict) -> Path:
    folder = review_folder(done)
    _private(folder / "digest.json", (json.dumps(digest, indent=2, ensure_ascii=False) + "\n").encode())
    _private(folder / "digest.txt", format_digest(digest).encode())
    return folder
