"""The review of a finished benchmark: `research agent review-sessions OUT`, the first step of
improving the agents' texts and tools from what their sessions show.

    1. the digest, worked out by code (session_digest.py)
    2. one model session without any tool, which reads the digest and answers what cost the most
       points, why, and which ONE change it would propose. This module puts its message together,
       checks the answer and writes a page for the owner.

It proposes and changes nothing: no text, no setting, no benchmark is started.

What the model is given: its role text, the digest as text, excerpts of a few sessions, today's
role text and tool descriptions of the agent under review, the passage of docs/bench.md on what a
benchmark can detect and, with `--requests`, the tool requests of that role from a real instance,
masked (engine/toolrequests.py). It is given none of the hidden series or formulas, and nothing
else of the real instance.

What the engine checks: the answer's form; that its cells exist and overlap nowhere, so that
the counts and shares, which the engine fills in, are right; that every quote stands in what the
model was given from that source; that an old wording stands exactly once in today's text; and, by
words, the rules on what may be proposed (`broken_rules`). A proposal that breaks one is withheld
from the page. Words cannot show that a proposal hints at nothing: that is left to the owner.

Everything is written to OUT/private/review-<set-up>/, beside the answers it rests on.
"""
from __future__ import annotations

import difflib
import json
import re
import tempfile
from collections import Counter
from pathlib import Path

from ..config import Instance
from ..instance import REPO_ROOT, TEMPLATES
from ..toolrequests import masked_requests
from . import AgentError
from .bench import STORE, _private
from .launcher import agent_environment, run_without_tools
from .session_digest import (BACKTEST, FALSE_SIGNAL, SHOWN_QUOTES, Call, Finished, Session, _n, _short, _span, describe_cell,
                             format_digest, make_digest, open_finished, read_sessions, write_digest)
from .settings import effort_for, instance_text, load_agents_config, model_for
from .stocks_market import STORE as STOCKS_STORE
from .toolserver import tool_definitions

ROLE = "session_reviewer"
SUITES = ("basic", "hard", "questions", "graded", "sources", "marketwide", "stocks", "developer", "earlier-work")
FAULTS = {"tool": "a tool", "text": "a text", "checks": "the engine's checks", "score": "the benchmark's score",
          "agent": "the agent"}
ROLE_TEXT = "role text"
FEW_SESSIONS = 5                    # a cause that rests on fewer is called unproven whatever the model says
EXCERPT_CELLS, EXCERPTS_EACH, MAX_EXCERPT, MAX_PART = 3, 2, 6_000, 900
MAX_ADDED, MAX_SPECIFICATION, MAX_POWER = 800, 2_000, 4_500
RULE = (f"the {EXCERPT_CELLS} largest groups of cells, and for each the {EXCERPTS_EACH} sessions that lost most points in it; "
        f"a session is shown once; at most {MAX_EXCERPT:,} characters each, long inputs and replies cut")


# ---------- excerpts ----------

def _call_text(call: Call) -> str:
    """One call as the reader needs it: what the agent wrote, what it sent, the gist of the reply."""
    sent = call.input.get("code") or ""
    rest = {k: v for k, v in call.input.items() if k != "code"}
    reply, said = call.reply, _short(call.said, MAX_PART)
    problem, result = reply.get("rejection") or reply.get("error"), reply.get("result") or {}
    if problem:
        came = f"{reply.get('status')}: {problem.get('message')}"
    elif call.tool == "test_signal" and result.get("measurements"):
        m = result["measurements"]
        base, stable, high_low = (m.get(k) or {} for k in ("baseline", "stability", "high_low"))
        came = (f"rank correlation {_n(m.get('rank_correlation'))} (range {_span(m.get('rank_correlation_range_90'))}), beyond the baseline "
                f"{_span(base.get('partial_rank_correlation_range_90'))}, high less low {_n(high_low.get('mean_difference'), 4)} (range "
                f"{_span(high_low.get('mean_difference_range_90'), 4)}), same sign in {stable.get('periods_same_sign')} of "
                f"{stable.get('periods_measured')} periods, {_n(m.get('independent_observations'), 0)} independent observations")
    elif call.tool == "register_signal":
        came = f"{result.get('signal_id')}, {result.get('status')}"
    elif call.tool == BACKTEST and result.get("outlook"):
        came = json.dumps(result["outlook"], ensure_ascii=False)
    else:
        came = json.dumps(result, ensure_ascii=False) if result else call.raw
    parts = [f"[call {call.number}: {call.tool}]"] + ([f"The agent, before it: {said}"] if said else [])
    if sent:
        parts.append("Code:\n" + (sent.strip() if len(sent) <= MAX_PART else sent[:MAX_PART].rstrip() + "\n..."))
    if rest:
        parts.append("Input: " + _short(json.dumps(rest, ensure_ascii=False), MAX_PART))
    return "\n".join([*parts, "Reply: " + _short(came, MAX_PART)])


def _calls_to_show(group: str, session: Session, digest: dict) -> tuple[str, list[int]]:
    """What an excerpt is about, and the numbers of the calls that show it."""
    at = {c.reply.get("trial_id"): c.number for c in session.calls if c.reply.get("trial_id")}
    signals = {(c.reply.get("result") or {}).get("signal_id"): c.number for c in session.calls if c.tool == "register_signal"}
    own = [c.number for c in session.calls if c.tool not in ("list_universe", "search_ledger")]
    opening = sorted({*own[:2], *own[-3:]})                 # where nothing was done, how the session began and ended
    if digest["benchmark"]["role"] == "developer":
        d = next(d for d in digest["developer_sessions"] if d["session"] == session.id)
        closing = [c.number for c in session.calls if c.tool in ("submit_strategy", "decline")]
        return (f"situation {d['situation']}, {d['end'].replace('_', ' ')}, score {d['score']:.2f}",
                sorted({*(at[f["call"]] for f in d["forms"] if f["call"] in at), *closing}) or opening)
    if group == FALSE_SIGNAL:
        mine = [f for f in digest["false_signals"] if f["session"] == session.id][:2]
        tests = {c["signal_id"]: c.get("trial_id") for c in session.ledger.signals()}
        shown = {n for f in mine for n in (at.get(tests.get(f["signal"])), signals.get(f["signal"])) if n}
        return "false signals " + ", ".join(f["signal"] for f in mine), sorted(shown)
    mine = sorted((c for c in session.chances if c["stage"] == group), key=lambda c: -c["points"])[:2]
    about = "; ".join(f"{c['effect']} ({c['strength']}) {describe_cell(group)}" for c in mine)
    shown = {n for c in mine for n in [*c["looked_in_calls"][:2], *(at[t] for t in c["tests"][:3] if t in at)]}
    # what the agent did next says more than the call itself
    return about, sorted({m for n in shown for m in (n, n + 1) if m <= len(session.calls)}) or opening


def make_excerpts(digest: dict, sessions: list[Session]) -> list[tuple[str, str]]:
    """(session, text) of the sessions that lost most in the largest groups of cells."""
    out, by_id = [], {s.id: s for s in sessions}
    for group in [n for n in digest["losses"] if "/" not in n][:EXCERPT_CELLS]:
        lost = {sid: sum(p for cell, p in cells.items() if cell.split("/")[0] == group)
                for sid, cells in digest["lost_by_session"].items() if sid not in {x for x, _ in out}}
        order = [sid for sid in sorted(lost, key=lambda sid: (-lost[sid], sid)) if lost[sid] > 0]
        for sid in order[:EXCERPTS_EACH]:
            session = by_id[sid]
            about, numbers = _calls_to_show(group, session, digest)
            report = _short(session.summary.get("final_text") or session.closing or "(none)", 1_500)
            text = "\n\n".join(_call_text(c) for c in session.calls if c.number in numbers)
            room = MAX_EXCERPT - len(report) - 100
            text = text if len(text) <= room else text[:room].rstrip() + "\n(cut here)"
            out.append((sid, f"Excerpt of {sid}: {about}\nCalls {', '.join(map(str, numbers))} of {len(session.calls)}\n\n{text}\n\n"
                             f"[its final report]\n{report}"))
    return out


# ---------- the message ----------

def power_passage(suite: str) -> str:
    """What docs/bench.md says on how many sessions show a change of a given size."""
    try:
        text = (REPO_ROOT / "docs" / "bench.md").read_text(encoding="utf-8")
    except OSError:
        text = ""
    section = re.search(rf"^## The {suite} suite\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    found = re.search(r"\*\*Detection power.*?(?=\n#|\n- \*\*|\Z)", section.group(1), re.S) if section else None
    return found.group(0).strip()[:MAX_POWER] if found else "Not available here: docs/bench.md is not beside this engine."


def agent_texts(done: Finished) -> tuple[dict[str, str], str]:
    """Today's texts of the agent under review, {`role text` or a tool's name: text}, and what was
    different in the role text the sessions were given."""
    name = f"{done.role}.md"
    today = (TEMPLATES / "roles" / name).read_text(encoding="utf-8")
    inst = done.instance(next(iter(done.card["markets"])))
    given = instance_text(inst, "roles", name)[1]
    # as its runs froze them: some tools and texts are there only where a setting is on (engine/tools/closing.py)
    store, record = STORE, {"store": STORE, "measured_with": {"settings": inst.load_config("research")}}
    if done.suite == "stocks":              # the one suite in the real store, where `stock_group` may be offered
        store = STOCKS_STORE
        record.update(store=store, stock_groups=bool(done.setup.get("stock_groups")))
    texts = {ROLE_TEXT: today, **{t.name: t.description for t in tool_definitions(done.role, store, record)}}
    changed = difflib.unified_diff(today.splitlines(), given.splitlines(), "today", "these sessions", lineterm="", n=0)
    return texts, "\n".join(changed)


def make_message(done: Finished, digest: dict, sessions: list[Session], requests: list[dict] | None) -> tuple[str, dict[str, str]]:
    """The one message the reviewer is given, and its material by source, for looking up quotes."""
    excerpts, (texts, changed) = make_excerpts(digest, sessions), agent_texts(done)
    sources = dict(texts)
    for sid, text in excerpts:
        sources[sid] = text
    for q in digest["quotes"][:SHOWN_QUOTES]:        # the rest are not in the message
        sources[q["session"]] = sources.get(q["session"], "") + "\n" + q["text"]
    for d in digest.get("developer_sessions", []):
        sources[d["session"]] = "\n".join([sources.get(d["session"], ""), *d["reasons_for_declining"]])
    parts = [f"You review the sessions of the {done.role} in the benchmark suite `{done.suite}`.",
             "# The digest\n\n" + format_digest(digest).strip(),
             f"# Excerpts\n\nThe rule: {RULE}.\n\n" + ("\n\n----\n\n".join(t for _, t in excerpts) or "None: no point was lost."),
             f"# Today's role text of the {done.role}\n\n{texts[ROLE_TEXT].strip()}"]
    if changed:
        parts.append("These sessions were given another role text. A line with - stands in today's text only, a line with + "
                     f"in theirs only.\n\n{changed[:8_000]}")
    tools = "\n\n".join(f"## {name}\n\n{text.strip()}" for name, text in texts.items() if name != ROLE_TEXT)
    parts += [f"# Today's tool descriptions of the {done.role}\n\n{tools}",
              f"# What a benchmark can detect\n\nFrom the guide to the benchmarks, on the suite `{done.suite}`.\n\n{power_passage(done.suite)}"]
    if requests is not None:
        shown = "\n".join(f"- {r['date']}, {r['role']}: {r['text']}" for r in requests) or "None."
        parts.append("# Tool requests from real work\n\nIdentifiers are masked, and sentences that tell a result are left out."
                     f"\n\n{shown}")
    return "\n\n".join(parts) + "\n\nNow answer with the one JSON object your instructions describe.\n", sources


# ---------- the answer ----------

HINTS = re.compile(
    r"\b(planted|synthetic|made-up|simulated market\w*|artificial|benchmark\w*|generator|hidden series|answers? file|scorer|"
    r"scorecard|(?:trend|regime|volatility|volume) filters?|"
    r"z-?scores?|rsi|macd|bollinger|moving averages?|crossovers?|momentum|mean.revers\w+|reversals?|break-?outs?|trend.following|"
    r"candles?\w*|shadows?|seasonal\w*|day.of.the.week|turn.of.the.month|lead.lag|lagged returns?|pairs? trad\w+|yield curve|"
    r"term structure|implied volatility|variance premium|risk premium|volatility clustering|opening gaps?|overnight returns?)\b", re.I)
COUNTING = re.compile(
    r"\b(?:count\w*|track\w*|tally\w*|penali[sz]\w*|discount\w*|deflat\w*|adjust\w*|correct\w* for|allow\w* for|less weight)\b[^.\n]{0,60}"
    r"\b(?:attempts?|tries|trials|earlier tests|later tests|tests you|how many tests|variants)\b|multiple.(?:testing|comparisons?)|bonferroni|"
    r"\b(?:number of|how many)\s+(?:attempts|tries|trials|tests|variants)\b", re.I)
DISCOURAGING = re.compile(
    r"\bgive up\b|\bstop (?:early|earlier|sooner|looking|searching|trying|after|once)\b|"
    r"\b(?:fewer|less) (?:tests|trials|ideas|signals|strategies|attempts|persisten\w+|optimis\w+|hope\w*)\b|"
    r"\b(?:un)?likely to (?:fail|find nothing)\b|\bexpect (?:to fail|nothing|little)\b|\bpessimis\w+|\blower your\b|"
    r"\bnothing (?:to find|is there)\b|\bdo not (?:hope|persist|keep)\b", re.I)
ENCOURAGING = re.compile(
    r"\b(curiosity|curious|hope|hopeful|optimis\w+|persist\w*|without discouragement|do not stop|keep (?:going|looking|on)|"
    r"brings the search closer|ambitious|believe)\b", re.I)


def _new_words(pattern: re.Pattern, old: str, new: str) -> list[str]:
    """What the pattern finds in the new wording and not, as often, in the old one."""
    before, after = (Counter(m.group(0).lower() for m in pattern.finditer(t)) for t in (old, new))
    return sorted(after - before)


def broken_rules(proposal: dict, digest: dict, texts: dict[str, str]) -> list[str]:
    """The rules a proposal breaks, as far as words can show it."""
    if proposal["kind"] == "none":
        return []
    old, new = (proposal["old"], proposal["new"]) if proposal["kind"] == "text" else ("", proposal["specification"])
    broken = []
    if proposal["kind"] == "text":
        text = texts.get(proposal["where"])
        if text is None:
            broken.append(f"it changes a text the {digest['benchmark']['role']} is not given ({_short(proposal['where'], 60)})")
        elif not old or text.count(old) != 1:
            broken.append(f"its old wording stands {text.count(old) if old else 0} times in today's text, not once")
        if old == new:
            broken.append("its new wording is the old one")
        if len(new) - len(old) > MAX_ADDED:
            broken.append(f"it adds more than {MAX_ADDED} characters, which is not a small change")
        if (gone := _new_words(ENCOURAGING, new, old)):
            broken.append(f"it takes away encouragement ({', '.join(gone)})")
    elif len(new) > MAX_SPECIFICATION:
        broken.append(f"its specification is longer than {MAX_SPECIFICATION} characters")
    # the markets' own names: of the kinds of effect, of the situations and of the funds
    chances, situations = digest.get("chances", []), {d["situation"] for d in digest.get("developer_sessions", [])}
    names = {n for n in {c["kind"] for c in chances} | situations if "_" in n}
    names |= {fund for c in chances for fund in re.findall(r"\b[A-Z]{5,}\b", c["effect"])}
    found = _new_words(HINTS, old, new) + sorted(n for n in names if re.search(rf"\b{re.escape(n)}\b", new) and n not in old)
    if found:
        broken.append(f"it names something to look for, or tells how the markets are made ({', '.join(found)})")
    if (found := _new_words(COUNTING, old, new)):
        broken.append(f"it asks the agent to count or discount its own attempts ({', '.join(found)})")
    if (found := _new_words(DISCOURAGING, old, new)):
        broken.append(f"it makes the agent less persistent or less optimistic ({', '.join(found)})")
    return broken


def to_look_at(proposal: dict, digest: dict) -> list[str]:
    """Everyday words in the proposal that are also a kind of planted effect: for the owner's eye."""
    new = str(proposal.get("new") or proposal.get("specification") or "")
    kinds = {c["kind"] for c in digest.get("chances", []) if "_" not in c["kind"]}
    return _new_words(re.compile(rf"\b(?:{'|'.join(sorted(kinds))})s?\b", re.I), str(proposal.get("old") or ""), new) if kinds else []


class BadAnswer(AgentError):
    """The model's answer has not the form it must have."""


def _field(doc: dict, name: str, where: str, kind=str, empty: bool = False):
    value = doc.get(name) if isinstance(doc, dict) else None
    if not isinstance(value, kind) or (isinstance(value, bool) and kind is not bool) or (not empty and value in ("", [], {})):
        raise BadAnswer(f"{where} needs `{name}`")
    return value


def read_answer(text: str) -> dict:
    """The answer as a document of the right form, or BadAnswer saying what is wrong with it."""
    body = text.strip()
    if (fenced := re.fullmatch(r"```(?:json)?\s*\n(.*)\n```", body, re.S)):
        body = fenced.group(1)
    try:
        doc = json.loads(body)
    except ValueError as e:
        raise BadAnswer(f"it is not one JSON object ({e})") from None
    if not isinstance(doc, dict):
        raise BadAnswer("it is not one JSON object")
    proposal = _field(doc, "proposal", "the answer", dict)
    kind = proposal.get("kind")
    if kind not in ("none", "text", "tool"):
        raise BadAnswer("the proposal's `kind` must be none, text or tool")
    causes = _field(doc, "causes", "the answer", list, empty=kind == "none")
    if len(causes) > 3:
        raise BadAnswer("it gives more than three causes")
    for n, cause in enumerate(causes, 1):
        where = f"cause {n}"
        if not all(isinstance(c, str) for c in _field(cause, "cells", where, list)):
            raise BadAnswer(f"{where} needs `cells`")
        _field(cause, "cause", where)
        if not isinstance(cause.get("fault"), str) or cause["fault"] not in FAULTS:
            raise BadAnswer(f"{where}: `fault` must be one of: {', '.join(FAULTS)}")
        _field(cause, "unproven", where, bool, empty=True)
        for q in _field(cause, "quotes", where, list):
            _field(q, "from", f"a quote of {where}")
            _field(q, "text", f"a quote of {where}")
    if not all(isinstance(x, str) for x in _field(doc, "cannot_show", "the answer", list, empty=True)):
        raise BadAnswer("`cannot_show` must be a list of sentences")
    for name in {"none": ("why",), "text": ("where", "old", "why"), "tool": ("where", "specification", "why")}[kind]:
        _field(proposal, name, "the proposal")
    if kind == "text":
        _field(proposal, "new", "the proposal", empty=True)
    if kind != "none":
        for name in ("should_improve", "could_harm"):
            _field(doc, name, "the answer")
        plan = _field(doc, "benchmark", "the answer", dict)
        if plan.get("suite") not in SUITES or _field(plan, "sessions", "the benchmark", int) < 1:
            raise BadAnswer(f"the benchmark needs a `suite` ({', '.join(SUITES)}) and `sessions` of 1 or more")
        _field(plan, "why", "the benchmark")
    return doc


def _plain(text: str) -> str:
    return " ".join(text.translate(str.maketrans("“”‘’", "\"\"''")).split())


def check_answer(doc: dict, digest: dict, sources: dict[str, str], texts: dict[str, str]) -> dict:
    """The answer with the engine's own figures and the outcome of its checks added."""
    losses, taken, causes = digest["losses"], set(), []
    for n, cause in enumerate(doc["causes"], 1):
        cells = {leaf for name in cause["cells"] for leaf in losses if "/" in leaf and (leaf == name or leaf.startswith(f"{name}/"))}
        unknown = [name for name in cause["cells"] if name not in losses]
        if unknown:
            raise BadAnswer(f"cause {n} names a cell the digest does not have: {_short(', '.join(unknown), 100)}")
        if taken & cells:
            raise BadAnswer(f"cause {n} names a cell another cause has already: {', '.join(sorted(taken & cells))}")
        taken |= cells
        sessions = {s for s, lost in digest["lost_by_session"].items() if cells & lost.keys()}
        quotes = [q for q in cause["quotes"] if _plain(q["text"]) and _plain(q["text"]) in _plain(sources.get(q["from"], ""))]
        notes = []
        if len(quotes) < len(cause["quotes"]):
            notes.append(f"{len(cause['quotes']) - len(quotes)} quote(s) were left out: they do not stand where the reviewer says")
        if len(quotes) < 2:
            notes.append("fewer than two quotes support it")
        if len(sessions) < FEW_SESSIONS:
            notes.append(f"it rests on {len(sessions)} session(s)")
        points = sum(losses[c]["points"] for c in cells)
        causes.append(dict(cause, cells=sorted(cause["cells"]), quotes=quotes[:2], count=sum(losses[c]["count"] for c in cells),
                           sessions=len(sessions), points=round(points, 4),
                           share=round(points / digest["points_lost"], 4) if digest["points_lost"] else 0.0,
                           unproven=cause["unproven"] or len(sessions) < FEW_SESSIONS or len(quotes) < 2, notes=notes))
    return dict(doc, causes=causes, broken_rules=broken_rules(doc["proposal"], digest, texts),
                words_to_look_at=to_look_at(doc["proposal"], digest))


# ---------- the page ----------

def _cause_text(n: int, cause: dict, digest: dict) -> list[str]:
    what = "planted effect(s)" if digest["benchmark"]["role"] == "finder" else "session(s)"
    if any(name.startswith(FALSE_SIGNAL) for name in cause["cells"]):
        what = "loss(es)"
    notes = "; ".join(cause["notes"])
    trust = f"Unproven: {notes or 'chance could explain it'}." if cause["unproven"] else (
        "The reviewer calls it proven." + (f" But {notes}." if notes else ""))
    return ["", f"{n}. {cause['cause']}",
            f"   {cause['share']:.0%} of all points lost: {cause['count']} {what} in {cause['sessions']} of "
            f"{digest['sessions_with_a_score']} scored sessions ({', '.join(cause['cells'])}).",
            f"   The fault lies with {FAULTS[cause['fault']]}. {trust}",
            *(f"   \"{q['text']}\" ({q['from']})" for q in cause["quotes"])]


def _proposal_text(review: dict, digest: dict, about: dict) -> list[str]:
    p, plan = review["proposal"], review.get("benchmark") or {}
    if review["broken_rules"]:
        return ["Withheld, because it breaks the rules:", *(f"- {x}" for x in review["broken_rules"]),
                "The reviewer's own words are in answer.txt, beside this page."]
    if p["kind"] == "none":
        return [f"No change. {p['why']}"]
    if p["kind"] == "text":
        where = f"the role text of the {digest['benchmark']['role']}" if p["where"] == ROLE_TEXT else f"the description of the tool {p['where']}"
        lines = [f"In {where}.", "", "Old:", *(f"    {x}" for x in p["old"].splitlines()), "", "New:",
                 *([f"    {x}" for x in p["new"].splitlines()] or ["    (nothing: the passage goes)"])]
    else:
        lines = [f"The tool {p['where']}:", *(f"    {x}" for x in p["specification"].splitlines())]
    lines += ["", f"Why: {p['why']}", f"It should improve: {review['should_improve']}", f"It could harm: {review['could_harm']}",
              f"A benchmark that could show it: {plan['suite']}, {plan['sessions']} sessions for each version. {plan['why']}",
              f"Run it on other markets than these, which gave the idea: this benchmark used seeds from {about.get('seed')} on "
              f"({about.get('markets')} market(s))."]
    if review["words_to_look_at"]:
        lines.append(f"Look at the words {', '.join(review['words_to_look_at'])}: each is also a kind of planted effect, and the change "
                     "must not point at one.")
    return [*lines, "The engine checked its words against the rules. Whether it hints at an answer in other words is for you to judge."]


def format_review(review: dict, digest: dict, done: Finished, session: dict) -> str:
    """The page for the owner."""
    b, cost = digest["benchmark"], session.get("cost_usd")
    lines = [f"Review of {digest['sessions']} {b['role']} sessions: suite {b['suite']}, set-up {b['setup']}",
             f"The sessions ran on {b['model']} at {b['effort']} effort; {session['model']} at {session['effort']} effort reviewed them.",
             f"Mean score {digest['mean_score']} of 1. Counts and shares are the engine's, the explanations the reviewer's.",
             "This page holds planted answers: no research agent may be given it.", "", "WHAT COST THE MOST POINTS"]
    for n, cause in enumerate(review["causes"], 1):
        lines += _cause_text(n, cause, digest)
    if not review["causes"]:
        lines += ["", "The reviewer names none."]
    lines += ["", "WHAT THE NUMBERS CANNOT SHOW", "", *(f"- {x}" for x in [*review["cannot_show"], *digest["cannot_be_worked_out"]]),
              "", "THE PROPOSED CHANGE", "", *_proposal_text(review, digest, done.card["bench"]),
              "", "Nothing has been changed." + (f" The review cost US${cost:.2f}." if isinstance(cost, (int, float)) else "")]
    return "\n".join(lines) + "\n"


# ---------- the command ----------

def review_sessions(out: str | Path, setup: str | None = None, *, requests: str | Path | None = None, model: str | None = None,
                    effort: str | None = None, digest_only: bool = False, say=lambda text: None) -> tuple[Path, str, bool]:
    """Write the digest and, unless `digest_only`, the review: the folder, the text to show and
    whether the proposal kept the rules."""
    done = open_finished(out, setup)
    inst = done.instance(next(iter(done.card["markets"])))
    if not digest_only:                       # refuse before the digest's minutes, not after them
        model, effort = model_for(inst, ROLE, model), effort_for(inst, ROLE, effort)
        agent_environment(inst, load_agents_config(inst))
    asked = masked_requests(Instance(Path(requests).expanduser().resolve()).ledger_dir, done.role) if requests is not None else None
    with tempfile.TemporaryDirectory(prefix="research-review-") as scratch:
        sessions, left_out = read_sessions(done, Path(scratch))
        digest = make_digest(done, sessions, left_out, say)
        folder = write_digest(done, digest)
        if digest_only:
            return folder, format_digest(digest), True
        message, sources = make_message(done, digest, sessions, asked)
    role_text = (TEMPLATES / "roles" / f"{ROLE}.md").read_text(encoding="utf-8")
    for name in ("answer.txt", "session.json", "review.json", "review.txt"):
        (folder / name).unlink(missing_ok=True)                  # of an earlier review of the same sessions
    _private(folder / "message.md", message.encode())
    say(f"the digest is in {folder}; asking {model} at {effort} effort, with a message of {len(message):,} characters")
    session = run_without_tools(inst, role_text, message, model, effort, folder / "transcript.jsonl")
    _private(folder / "answer.txt", session["final_text"].encode())
    _private(folder / "session.json", (json.dumps(session, indent=2, ensure_ascii=False) + "\n").encode())
    if session["ended"] != "finished":
        raise AgentError(f"the review's session ended with {session['ended']}: {session['detail']}. The digest is in {folder}")
    try:
        review = check_answer(read_answer(session["final_text"]), digest, sources, agent_texts(done)[0])
    except BadAnswer as e:
        raise AgentError(f"the reviewer's answer cannot be used: {e}. It is kept as {folder / 'answer.txt'}, beside the "
                         "digest") from None
    text = format_review(review, digest, done, session)
    _private(folder / "review.json", (json.dumps(review, indent=2, ensure_ascii=False) + "\n").encode())
    _private(folder / "review.txt", text.encode())
    return folder, text, not review["broken_rules"]
