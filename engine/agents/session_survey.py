"""A survey of many sessions at once: `research agent survey-sessions`.

`review-sessions` follows one finished benchmark and explains the points it lost. This looks across
runs, at the sessions of a real instance, of finished benchmarks or of both, and ranks what gets in
the agents' way by how many sessions it touches. It is worked out by code, without a model:

    1. a tool, or one way of using it, that fails every time or nearly so (`always_failing`)
    2. calls refused or failed, by tool and reason
    3. the same failure again in a session, after the agent had read the message
    4. what is left unused: budget, and tools never called
    5. how sessions end
    6. what agents asked for with request_tool
    7. for a real instance, the same by day

With `--reasons` one model session without tools then sorts why sessions stopped (session_reasons.py).

Finders and developers stand apart. Real sessions and benchmark sessions stand side by side and are
never added up.

How agents work, never what the market did. The page is for the owner, and still it does not say
which signals were confirmed, which strategies passed or what was measured. Three rules see to that:

- Of a reply only its status, the reason of a refusal or failure and its length are used. Results
  are not read. What agents write on stopping is read for `--reasons` only.
- Every text is blanked (`blanked`): names, ids and numbers go, and so does a sentence that holds a
  word for a result. A message that the agent's own code wrote is not shown at all.
- A way of using a tool is named by the engine's and Python's own words. What an agent called its
  own things shows only as [name], [id] or [n], or not at all.

It reads and changes nothing, except that it writes its page: `survey.txt` and `survey.json`, under
the instance's reports/session-survey/ or in the folder given with --out. No research agent may be
given them: a developer has seen later data than a finder.
"""
from __future__ import annotations

import ast
import builtins
import contextlib
import inspect
import json
import math
import multiprocessing
import os
import re
import statistics
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import date
from functools import cache, lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Instance
from ..instance import TEMPLATES
from ..intraday import TRACK
from ..ledger import now_utc, read_ledger
from ..sandbox import study, ta
from ..sandbox.market import FIELDS, IntradayView
from ..sandbox.strategy import State
from ..toolrequests import IDENTIFIER, RESULT, alike, masked, printable
from . import SERVER_NAME, AgentError
from .bench import _private, _table
from .launcher import SUMMARY_FILE, TRANSCRIPT_FILE
from .session_digest import CUT, Call, _short, read_card, read_transcript, refuse_unfinished, trouble, used_of
from .session_reasons import format_reasons, ready, sort_reasons
from .settings import check_outside, inside
from .toolserver import stock_groups, tool_definitions
from .trial import COPY_MARK

ROLES = ("finder", "developer")
KINDS = ("real", "benchmarks")               # always side by side, never added up
FOLDER = "session-survey"                    # under an instance's reports
PARALLEL = 4
FEW = 40                                     # so few sessions are read in this process
NEARLY = 0.9                                 # "every time or nearly so": the share of a use's calls that fail
FEWEST_CALLS, FEWEST_SESSIONS = 3, 2         # a way of using a tool seen less often is not judged
BY_CHANCE = 0.01                             # how often chance may bring up a use that is not to blame, per tool
USES_EACH = 5                                # ways of using one tool that are named
CUT_SHORT = "no reply: the session ended before one came"
OUT_OF_TURN = ("rejected: budget", "rejected: closed", CUT_SHORT)      # for when the call was made, not for how
SHOWN, SHOWN_DAYS = 25, 5                    # reasons on the page, and those followed by day; survey.json has them all
MAX_MESSAGE = 200
ANY_USE = "whatever it is sent"
LIMITS = ("turn_limit", "time_limit", "budget")
HANDED_IN = {"finder": ("register_signal", "registered a signal"), "developer": ("submit_strategy", "submitted a strategy")}
CLOSED = {"finder": ("report_nothing_found", "reported that nothing was found"), "developer": ("decline", "declined")}
NOTHING = "handed in nothing and did not close"
STOPPING = re.compile(r"\b(?:stop\w*|end(?:ed|ing)?|finish\w*|enough|ran out|run out|used up|left|budget|limit\w*|turns|time|trials|calls|because|"
                      r"nothing|no (?:more|further|other|form|candidate\w*)|could not|cannot|unable|not worth|diminish\w*|decid\w*|exhaust\w*)\b", re.I)
MAX_STOPPING = 500


# ---------- blanking ----------

CAPITALS = re.compile(r"\b(?!(?:I|A|OK|ID|IDS|JSON|NOT|NO|AND|OR|ETF|ETFS|API|CPU|MB|KB)\b)[A-Z][A-Z0-9]*\b")
NUMBER = re.compile(r"[-+$]*\d+(?:[.,:/]\d+)*(?:e[-+]?\d+)?%?")
QUOTED = re.compile(r"(?<!\w)'[^']*'(?!\w)|(?<!\w)\"[^\"]*\"(?!\w)")
PLACE = re.compile(r"(?<![\w\].])~?/(?:[\w.\-]+/)*[\w.\-]*\w")               # a path on the machine
JOINED = re.compile(r"\w*_\w*")
RUN_OF = re.compile(r"(\[(?:name|id|n)\])(?:[\s,.:/()\[-]*(?:and |or )?\[(?:name|id|n)\])+")
TELLS = re.compile(r"\b(?:confirm\w*|surviv\w*|held.(?:up|out|back)|holdout|verdict\w*|(?:pass|fail|reject|accept)\w* (?:the |all |every )?"
                   r"(?:gates?|evaluat\w*|holdout|evidence))\b", re.I)          # for a result, beside those of toolrequests.RESULT


@cache
def engine_words() -> frozenset[str]:
    """The words of the engine's own texts: tool descriptions and their inputs, settings, bar fields."""
    texts = [stock_groups.DESCRIPTION, json.dumps(stock_groups.SCHEMA), *FIELDS]
    for role in ROLES:
        for store in (None, TRACK):
            for tool in tool_definitions(role, store):
                texts += [tool.name, tool.description or "", json.dumps(tool.input_schema)]
    texts += [f.read_text(encoding="utf-8") for f in sorted((TEMPLATES / "config").glob("*.yaml"))]
    return frozenset(re.findall(r"\b[a-z][a-z_]*\b", "\n".join(texts)))


def _tells_a_result(sentence: str) -> bool:
    return bool(RESULT.search(sentence) or TELLS.search(sentence))


def _blank(text: str, symbols: frozenset[str]) -> str:
    text = CAPITALS.sub("[name]", IDENTIFIER.sub("[id]", PLACE.sub("[name]", text)))
    text = JOINED.sub(lambda m: m.group(0) if m.group(0) in engine_words() else "[name]", text)
    text = re.sub(r"\b[a-z]{3,}\b", lambda m: "[name]" if m.group(0).upper() in symbols and m.group(0) not in engine_words()
                  else m.group(0), text)
    return RUN_OF.sub(r"\1", NUMBER.sub("[n]", text))


def blanked(message: str, symbols: frozenset[str] = frozenset()) -> str:
    """A message of a tool as the reason it gives: one text for all that differ only in names, ids
    and numbers. A sentence that holds a word for a result is left out."""
    text = " ".join(printable(message).split())
    if len(text) > 2 and text[0] == text[-1] and text[0] in "'\"" and re.search(r"['\"]", text[1:-1]):
        text = text[1:-1].replace("\\'", "'")               # a KeyError puts its whole message in quotes
    text = re.sub(r"^line \d+: ", "", text.removeprefix("rejected by the static check: "))
    text = _blank(QUOTED.sub("[name]", text), symbols)
    parts = ["[left out]" if _tells_a_result(s) else s for s in re.split(r"(?<=[.!?;])\s+", text)]
    return _short(" ".join(p for i, p in enumerate(parts) if p != "[left out]" or p not in parts[:i]), MAX_MESSAGE)


def blanked_prose(text, symbols: frozenset[str] = frozenset()) -> str:
    """What an agent wrote, without names, ids and numbers, and without the sentences that hold a
    measured figure or a word for a result."""
    kept = [s for s in re.split(r"(?<=[.!?;])\s+", masked(text)) if s and not _tells_a_result(s)]
    return _blank(" ".join(kept), symbols)


def shape(text) -> str | None:
    """A short text in a call as the kind of thing it is: 'close' stays, a ticker is [name], an id
    [id]. None for prose and for a word of the agent's own."""
    return _shape(text) if isinstance(text, str) and 0 < len(text) <= 60 else None


@lru_cache(maxsize=100_000)
def _shape(text: str) -> str | None:
    if re.search(r"\s", text):
        return None
    kind = NUMBER.sub("[n]", CAPITALS.sub("[name]", IDENTIFIER.sub("[id]", text)))
    own = re.findall(r"[^\W\d]+", re.sub(r"\[(?:name|id|n)\]", " ", kind))
    return kind if all(w in engine_words() for w in own) else None


# ---------- the ways a call uses its tool ----------

GIVEN = ("data", "state", "params", "study", "ta", "np", "pd", "math")          # what submitted code finds there
LIBRARIES = ("numpy", "pandas", "scipy", "sklearn", "statsmodels", "matplotlib", "talib", "torch")
LOOKED_AT = {ast.Name, ast.arg, ast.Call, ast.Dict, ast.Constant, ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef}

@cache
def library_words() -> frozenset[str]:
    """The names that Python, numpy, pandas and the engine give to functions, methods and their
    parameters: what else stands there is a name of the agent's own."""
    series, frame = pd.Series([1.0, 2.0]), pd.DataFrame({"a": [1.0, 2.0]})
    values = [x for v in (series, frame) for x in (v, v.rolling(2), v.expanding(), v.ewm(2), v.groupby(v.index))]
    owners = [builtins, math, statistics, np, np.linalg, np.random, pd, ta, study, IntradayView, State, np.ndarray, str, dict, list, set, float, int,
              pd.Series.str, pd.Series.dt, pd.DatetimeIndex, pd.MultiIndex, *map(type, values)]
    words = set()
    for owner in owners:
        for name in dir(owner):
            words.add(name)
            with contextlib.suppress(Exception):          # some of what is written in C tells no parameters
                words |= set(inspect.signature(getattr(owner, name)).parameters)
    return frozenset(words)


def _path(node: ast.AST, local: set[str]) -> str | None:
    """What a call in the code calls: `data.series` for something the engine gives, `.rolling` for a
    method of another value, `sorted` for a function of Python's, None for one of the code's own."""
    names = []
    while isinstance(node, ast.Attribute):
        names.append(node.attr if node.attr in library_words() else "[name]")
        node = node.value
    if isinstance(node, ast.Name) and node.id not in local:
        if node.id in GIVEN:
            return ".".join([node.id, *reversed(names)])
        if not names:
            return node.id if hasattr(builtins, node.id) else "[name]"
    return f".{names[0]}" if names else None


def _nodes(tree: ast.AST) -> list[ast.AST]:
    """Every node of the kinds `_code_uses` looks at. As ast.walk finds them, in half its time: a
    long survey spends most of its time here."""
    found, waiting = [], [tree]
    while waiting:
        node = waiting.pop()
        if type(node) in LOOKED_AT:
            found.append(node)
        for name in node._fields:
            value = getattr(node, name, None)
            if type(value) is list:
                waiting += [v for v in value if isinstance(v, ast.AST)]
            elif isinstance(value, ast.AST) and value._fields:             # what has no fields is an operator or a context
                waiting.append(value)
    return found


def _code_uses(code: str) -> set[str]:
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return {"code that does not parse"}
    nodes, functions = _nodes(tree), (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    given = {a.arg for f in tree.body if isinstance(f, ast.FunctionDef) for a in f.args.args if a.arg in GIVEN}
    local = {n.id for n in nodes if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)}
    local |= {n.name for n in nodes if isinstance(n, functions)} | ({n.arg for n in nodes if isinstance(n, ast.arg)} - given)
    found = set()
    for n in nodes:
        if isinstance(n, ast.Call) and (path := _path(n.func, local)):
            found.add(f"{path}()")
            if n.args and isinstance(n.args[0], ast.Constant) and (kind := shape(n.args[0].value)):
                found.add(f"{path}('{kind}')")
            for k in n.keywords:
                kind = shape(k.value.value) if k.arg and isinstance(k.value, ast.Constant) else None
                if k.arg:
                    name = k.arg if k.arg in library_words() else "[name]"
                    found.add(f"{path}({name}='{kind}')" if kind else f"{path}({name}=)")
        elif isinstance(n, ast.Dict):
            for key, value in zip(n.keys, n.values):
                if isinstance(key, ast.Constant) and (name := shape(key.value)):
                    kind = shape(value.value) if isinstance(value, ast.Constant) else None
                    found.add(f"'{name}': '{kind}'" if kind else f"'{name}':")
        elif isinstance(n, ast.Constant) and (kind := shape(n.value)):
            found.add(f"the text '{kind}'")
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            names = [a.name.split(".")[0] for a in n.names] if isinstance(n, ast.Import) else [(n.module or "").split(".")[0]]
            found |= {f"import {name if name in sys.stdlib_module_names or name in LIBRARIES else '[name]'}" for name in names}
    return {f"code with {x}" for x in found}


def _input_uses(given: dict, at: str = "") -> set[str]:
    found = set()
    for key, value in given.items():
        if (not at and key == "code") or value is None or value == "":
            continue
        name = at + (key if key in engine_words() else "a field the tool does not have")
        found.add(f"{name} given")
        if isinstance(value, bool):
            found.add(f"{name} = {str(value).lower()}")
        for v in value if isinstance(value, list) else [value]:
            if isinstance(v, dict):
                found |= _input_uses(v, f"{name}.")
            elif (kind := shape(v)):
                found.add(f"{name} = '{kind}'")
    return found


def uses_of(call: Call) -> set[str]:
    """Every way this call uses its tool that can be told from its input: the fields it gives and
    the kinds of value in them, and for code what it calls, with which kinds of text."""
    code = call.input.get("code")
    return _input_uses(call.input) | (_code_uses(code) if isinstance(code, str) and code.strip() else set())


# ---------- one session ----------

@dataclass(frozen=True)
class Job:
    """One session to read: where its records are and what is known of it beforehand."""
    kind: str
    source: str
    id: str
    folder: Path
    role: str | None
    day: str | None = None
    ended: str | None = None
    symbols: frozenset[str] = frozenset()
    reasons: bool = False                    # whether what it wrote on stopping is wanted


@dataclass
class Made:
    """One tool call, as far as the survey needs it."""
    tool: str
    reasons: tuple[tuple[str, str], ...]     # (what happened, the message blanked); none for a call carried out
    uses: tuple[str, ...]
    asked: int
    answered: int | None
    length: int

    @property
    def misused(self) -> bool:
        return any(what not in OUT_OF_TURN for what, _ in self.reasons)


@dataclass
class Facts:
    """What the survey keeps of one session. Nothing in it tells a result."""
    kind: str
    source: str
    id: str
    role: str
    day: str | None
    ended: str
    left_out: str | None = None              # why the session is not in the figures
    offered: tuple[str, ...] | None = None
    used: dict = field(default_factory=dict)
    calls: list[Made] = field(default_factory=list)
    requests: list[dict] = field(default_factory=list)
    stopping: str = ""                       # why it stopped, in its own words and blanked, if wanted

    @property
    def end(self) -> str:
        made = {c.tool for c in self.calls if not c.reasons}
        for tool, words in (HANDED_IN[self.role], CLOSED[self.role]):
            if tool in made:
                return words
        return NOTHING


def _reasons(call: Call, reply: dict, symbols: frozenset[str]) -> tuple[tuple[str, str], ...]:
    if call.answered is None:                # nobody knows whether it was carried out, so it counts as not done
        return ((CUT_SHORT, ""),)
    why = trouble(call, reply)
    if not reply and CUT.search(call.raw):
        return (("no reply: not delivered whole", blanked(call.raw, symbols)),)
    if why is None:
        return ()
    what, message = why
    kind, code = what.partition(": ")[2], str(call.input.get("code") or "")
    if re.search(rf"\bclass\s+{re.escape(kind)}\b", code):
        return (("error: one the agent's code defines", ""),)
    if re.search(rf"\braise\s+{re.escape(kind)}\b", code) or (kind == "AssertionError" and "assert" in code):
        return ((what, "[written by the agent's own code]"),)
    several = (reply.get("rejection") or {}).get("problems")
    each = [p.get("message") if isinstance(p, dict) else None for p in several] if isinstance(several, list) else []
    messages = each if each and all(isinstance(m, str) for m in each) else [message]
    return tuple(dict.fromkeys((what, blanked(m, symbols)) for m in messages))


def _offered(summary: dict, transcript: Path) -> tuple[str, ...] | None:
    """The tools the session was given: by its summary, or by the first event of an older one."""
    tools = (summary.get("session") or {}).get("tools")
    if not isinstance(tools, list):
        with open(transcript, encoding="utf-8") as fh:
            for line in fh:
                if '"init"' in line:
                    tools = json.loads(line).get("tools")
                    break
    prefix = f"mcp__{SERVER_NAME}__"
    names = [t.removeprefix(prefix) for t in tools or [] if isinstance(t, str) and t.startswith(prefix)]
    return tuple(names) or None


def _stopping(facts: Facts, calls: list[Call], report: str, symbols: frozenset[str]) -> str:
    """Why a session stopped, in its own words: what it wrote on declining or on finding nothing, or
    else the sentences of its final report with a word on stopping."""
    def prose(texts) -> list[str]:           # line by line: a list or a heading often has no full stop
        return [t for text in texts for line in re.sub(r"[*#`|]+", " ", text).splitlines() if (t := blanked_prose(line.lstrip(" -"), symbols))]

    closing = CLOSED[facts.role][0]
    said = prose(str(call.input.get(k) or "") for call, made in zip(calls, facts.calls) if call.tool == closing and not made.reasons
                 for k in ("summary", "reasons"))
    if not said:
        sentences = [x for line in prose([report]) for x in re.split(r"(?<=[.!?;])\s+", line)]
        said = [x for x in sentences if STOPPING.search(x)] or sentences
    return _short(" ".join(said), MAX_STOPPING)


def read_session(job: Job) -> Facts:
    """The facts of one session, or why it cannot be counted."""
    facts = Facts(job.kind, job.source, job.id, job.role or "", job.day, job.ended or "unknown")
    if job.role and job.role not in ROLES:
        return facts
    try:
        transcript = job.folder / TRANSCRIPT_FILE
        if not transcript.is_file():
            facts.left_out = "it has no transcript"
            return facts
        if not (job.folder / SUMMARY_FILE).is_file():
            facts.left_out = "unfinished: it has no summary, so it still runs or its launcher was stopped"
            return facts
        summary = json.loads((job.folder / SUMMARY_FILE).read_text(encoding="utf-8"))
        facts.role = job.role or str(summary.get("role") or "")
        facts.ended = str(summary.get("ended") or facts.ended)
        if facts.role not in ROLES:
            return facts
        calls, closing, _ = read_transcript(transcript)
        if not calls:
            facts.left_out = f"it made no call (ended: {facts.ended})"
            return facts
        facts.offered, facts.used = _offered(summary, transcript), used_of(summary)
        symbols = set(job.symbols)
        for call in calls:
            reply = call.reply
            if call.tool == "list_universe" and isinstance(reply.get("result"), dict):
                listed = reply["result"].get("symbols")
                symbols |= {str(s.get("symbol")).upper() for s in listed if isinstance(s, dict)} if isinstance(listed, list) else set()
            known = frozenset(symbols)
            facts.calls.append(Made(call.tool, _reasons(call, reply, known), tuple(sorted(uses_of(call))), call.asked,
                                    call.answered, len(call.raw)))
            if call.tool == "request_tool" and reply.get("status") == "ok":
                facts.requests.append({k: blanked_prose(call.input.get(k), known) for k in ("title", "need")})
        if job.reasons:
            facts.stopping = _stopping(facts, calls, str(summary.get("final_text") or closing), frozenset(symbols))
    except Exception as e:  # noqa: BLE001 - one broken record is named, and the other sessions are still read
        facts.left_out, facts.calls = f"it cannot be read ({type(e).__name__})", []
    return facts


# ---------- the sources ----------

def _day_of(run_id: str, record: dict) -> str | None:
    started = str(record.get("started") or "")[:10]
    if re.fullmatch(r"\d{4}-\d\d-\d\d", started):
        return started
    found = re.match(r"run-(\d{4})(\d\d)(\d\d)T", run_id)
    return "-".join(found.groups()) if found else None


def instance_jobs(inst: Instance, since: str | None) -> list[Job]:
    """The sessions of a real instance: every run its ledger knows and every folder of a run."""
    if inst.load_config("instance").get(COPY_MARK):
        raise AgentError(f"{inst.path} is a throwaway copy that a trial or a benchmark made; name the benchmark with --bench")
    with read_ledger(inst.ledger_dir) as ledger:
        records = {r["id"]: r for r in ledger.runs()}
    runs = inst.reports_dir / "runs"
    folders = {f.name for f in runs.iterdir() if f.is_dir()} if runs.is_dir() else set()
    symbols, jobs = frozenset(t.upper() for t in inst.all_tickers), []
    for run in sorted(records.keys() | folders):
        record = records.get(run, {})
        day = _day_of(run, record)
        if since is None or day is None or day >= since:
            jobs.append(Job("real", str(inst.path), run, runs / run, record.get("role"), day, symbols=symbols))
    return jobs


def bench_jobs(out: Path, name: str | None = None) -> list[Job]:
    """The sessions of a finished benchmark of any suite, under each of its set-ups. `name` is what
    they are called by, when the folder's own name is not enough to tell two benchmarks apart."""
    card = read_card(out)
    refuse_unfinished(card)
    role = "developer" if card["bench"].get("suite") == "developer" else "finder"
    return [Job("benchmarks", str(out), f"{name or out.name}/{setup}/{market}/{row['label']}",
                out / "trials" / setup / market / "runs" / row["label"], role, ended=row.get("ended"))
            for setup, markets in card["cells"].items() for market, cell in markets.items() for row in cell["runs"]]


def read_all(jobs: list[Job], parallel: int = PARALLEL) -> list[Facts]:
    if parallel < 2 or len(jobs) <= FEW:
        return [read_session(job) for job in jobs]
    with ProcessPoolExecutor(parallel, multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(read_session, jobs, chunksize=max(1, min(8, len(jobs) // (4 * parallel)))))


# ---------- a use of a tool that fails every time ----------

def _by_chance(failed: int, calls: int, rate: float) -> float:
    """At most how likely so many failures are among so many calls that fail at this rate."""
    share = failed / calls
    if share <= rate:
        return 1.0
    apart = share * math.log(share / rate) + ((1 - share) * math.log((1 - share) / (1 - rate)) if share < 1 else 0.0)
    return math.exp(-calls * apart)


def always_failing(calls: list[tuple[str, Made]], known: tuple[str, ...] = ()) -> list[dict]:
    """The ways of using one tool whose calls fail every time or nearly so: `calls` are (session,
    call), and `known` are uses found elsewhere, whose calls are set aside first.

    Every way a call uses its tool (`uses_of`) is a candidate. It is named when at least NEARLY of
    its calls fail, in two sessions or more, while the tool's other calls fail so much less often
    that chance would hardly give any of the uses tried such a record. The use that explains most
    failures is named, its calls are set aside, and the rest is looked at again. Uses that always
    come together cannot be told apart, so they are named together. When the whole tool fails there
    is no use to single out."""
    at_use: dict[str, set[int]] = defaultdict(set)
    for i, (_, call) in enumerate(calls):
        for use in call.uses:
            at_use[use].add(i)
    bad, left, found = {i for i, (_, c) in enumerate(calls) if c.misused}, set(range(len(calls))), []

    def often(at: set[int]) -> bool:
        return (len(at) >= FEWEST_CALLS and len(at & bad) >= NEARLY * len(at)
                and len({calls[i][0] for i in at & bad}) >= FEWEST_SESSIONS)

    if often(left):
        return [{"use": ANY_USE, "also": []}]
    for use in known:
        if often(at_use.get(use, set())):
            left -= at_use[use]
    while len(found) < USES_EACH:
        here = {use: at & left for use, at in at_use.items()}
        tried = sum(len(at) >= FEWEST_CALLS for at in here.values())
        good = []
        for use, at in here.items():
            if often(at):
                others = left - at
                rate = (len(others & bad) + 1) / (len(others) + 2)
                if _by_chance(len(at & bad), len(at), rate) * tried < BY_CHANCE:
                    good.append((len(at & bad) - NEARLY / (1 - NEARLY) * len(at - bad), "('" in use, -len(use), use))
        if not good:
            break
        best = max(good)[3]
        found.append({"use": best, "also": sorted((u for *_, u in good if u != best and here[u] == here[best]),
                                                  key=lambda u: ("('" not in u, len(u), u))[:3]})
        left -= here[best]
    return found


def _use_figures(calls: list[tuple[str, Made]], use: str) -> dict | None:
    mine = [(s, c) for s, c in calls if use == ANY_USE or use in c.uses]
    if not mine:
        return None
    failed, others = [(s, c) for s, c in mine if c.misused], len(calls) - len(mine)
    told = Counter((what, message) for _, c in failed for what, message in c.reasons if what not in OUT_OF_TURN).most_common(1)
    return {"calls": len(mine), "failed": len(failed), "sessions": len({s for s, _ in failed}),
            "others": others, "others_failed": sum(c.misused for _, c in calls) - len(failed),
            "told": {"what": told[0][0][0], "message": told[0][0][1], "calls": told[0][1]} if told else None,
            "example": {"session": failed[0][0], "line": failed[0][1].asked} if failed else None}


def failing_uses(sessions: dict[str, list[Facts]]) -> list[dict]:
    """The uses that always fail, of every tool, with the figures of both kinds of session."""
    out = []
    calls = {kind: defaultdict(list) for kind in KINDS}
    for kind, facts in sessions.items():
        for f in facts:
            for c in f.calls:
                if not c.reasons or c.misused:                  # refused for when it was made: says nothing of the use
                    calls[kind][c.tool].append((f.id, c))
    for tool in sorted({t for by in calls.values() for t in by}):
        uses: dict[str, list[str]] = {}
        for kind in KINDS:
            for x in always_failing(calls[kind][tool], tuple(uses)):
                uses.setdefault(x["use"], x["also"])
        out += [{"tool": tool, "use": use, "also": also, **{kind: _use_figures(calls[kind][tool], use) for kind in KINDS}}
                for use, also in uses.items()]
    return sorted(out, key=lambda x: (-_reach(x, sessions), x["tool"], x["use"]))


def _reach(row: dict, sessions: dict[str, list[Facts]], what: str = "sessions") -> float:
    """What a list is ranked by: the share of sessions touched, of the kind where it is larger."""
    return max((row[kind][what] / len(sessions[kind]) for kind in KINDS if row.get(kind) and sessions[kind]), default=0.0)


# ---------- the other figures ----------

def failures(sessions: dict[str, list[Facts]]) -> list[dict]:
    """Calls refused or failed, by tool and reason. `again` counts the calls that ran into a reason
    after the session had read it once: two calls sent together are no repeat."""
    rows: dict[tuple, dict] = {}
    totals = {kind: Counter(c.tool for f in sessions[kind] for c in f.calls) for kind in KINDS}
    for kind in KINDS:
        for f in sessions[kind]:
            first: dict[tuple, int | None] = {}
            for c in f.calls:
                for what, message in c.reasons:
                    key = (c.tool, what, message)
                    row = rows.setdefault(key, {"tool": c.tool, "what": what, "message": message, **dict.fromkeys(KINDS)})
                    at = row[kind] = row[kind] or {"calls": 0, "in": set(), "again": 0, "again_in": set(),
                                                   "example": {"session": f.id, "line": c.asked}}
                    at["calls"] += 1
                    at["in"].add(f.id)
                    if key in first and first[key] is not None and c.asked > first[key]:
                        at["again"] += 1
                        at["again_in"].add(f.id)
                    if first.get(key) is None:
                        first[key] = c.answered
    for (tool, _, _), row in rows.items():
        for kind in KINDS:
            if (at := row[kind]):
                row[kind] = {"calls": at["calls"], "share_of_the_tools_calls": round(at["calls"] / totals[kind][tool], 4),
                             "sessions": len(at["in"]), "again": at["again"], "again_sessions": len(at["again_in"]),
                             "example": at["example"]}
    return sorted(rows.values(), key=lambda r: (-_reach(r, sessions), -max(r[k]["calls"] if r[k] else 0 for k in KINDS), r["tool"], r["message"]))


def _middle(values: list) -> float | None:
    have = [v for v in values if v is not None]
    return round(statistics.median(have), 4) if have else None


def _shares(facts: list[Facts], name: str) -> list[float]:
    pairs = [f.used.get(name) or (None, None) for f in facts]
    return [used / limit for used, limit in pairs if used is not None and limit]


def budget(facts: list[Facts]) -> dict:
    """What sessions used of each limit, as shares of it: a limit may differ between sessions."""
    out = {}
    for name in ("tool calls", "trials", "turns", "minutes"):
        if (shares := _shares(facts, name)):
            limits = sorted({f.used[name][1] for f in facts if f.used.get(name) and f.used[name][1]})
            out[name] = {"sessions": len(shares), "used": _middle([(f.used.get(name) or (None,))[0] for f in facts]), "limits": limits,
                         "share": round(statistics.median(shares), 4), "under_a_quarter": sum(s < 0.25 for s in shares),
                         "over_nine_tenths": sum(s >= 0.9 for s in shares)}
    return out


def tools(facts: list[Facts]) -> dict:
    """For each tool: how many sessions were offered it, how many never called it, and when those
    that did called it first, as the number of the call and as a place in the session (0 first, 1 last)."""
    out, known = {}, [f for f in facts if f.offered]
    for name in sorted({t for f in known for t in f.offered} | {c.tool for f in facts for c in f.calls}):
        firsts = [(n, len(f.calls)) for f in facts for n in [next((i for i, c in enumerate(f.calls, 1) if c.tool == name), None)] if n]
        given = [f for f in known if name in f.offered]
        out[name] = {"offered": len(given), "never_called": sum(all(c.tool != name for c in f.calls) for f in given),
                     "called": len(firsts), "first_call": _middle([n for n, _ in firsts]),
                     "first_place": _middle([(n - 1) / (total - 1) if total > 1 else 0.0 for n, total in firsts])}
    return out


def ends(facts: list[Facts], role: str) -> dict:
    count = Counter(f.end for f in facts)
    limited = [f for f in facts if f.ended in LIMITS]
    spent = [f for f in facts if any(what == "rejected: budget" for c in f.calls for what, _ in c.reasons)]
    handed = [sum(c.tool == HANDED_IN[role][0] and not c.reasons for c in f.calls) for f in facts]
    return {"sessions": len(facts), "ends": {words: count[words] for words in (HANDED_IN[role][1], CLOSED[role][1], NOTHING)},
            "handed_in_each": _middle([n for n in handed if n]),
            "cut_off": dict(Counter(f.ended for f in limited)), "cut_off_with_nothing": sum(f.end == NOTHING for f in limited),
            "used_up_calls_or_trials": len(spent), "other_endings": dict(Counter(f.ended for f in facts if f.ended not in (*LIMITS, "finished")))}


def asked_for(sessions: dict[str, list[Facts]]) -> list[dict]:
    """The tools agents asked for, those in nearly the same words together."""
    made = [dict(r, kind=kind, session=f.id) for kind in KINDS for f in sessions[kind] for r in f.requests]
    out = []
    for group in alike(made):
        shown = max(group, key=lambda r: (bool(r["title"]), len(r["need"])))
        out.append({"title": shown["title"] or "[left out]", "need": shown["need"], **{
            kind: {"requests": sum(r["kind"] == kind for r in group), "sessions": len({r["session"] for r in group if r["kind"] == kind})}
            for kind in KINDS}})
    return sorted(out, key=lambda x: (-_reach(x, sessions), x["title"]))


def by_day(facts: list[Facts], role: str, reasons: list[dict]) -> list[dict]:
    """The same figures for each day a real session began (UTC)."""
    out = []
    for day in sorted({f.day or "unknown" for f in facts}):
        here = [f for f in facts if (f.day or "unknown") == day]
        calls = [c for f in here for c in f.calls]
        end, each = ends(here, role), {}
        for tool in sorted({c.tool for c in calls}):
            mine = [c for c in calls if c.tool == tool]
            each[tool] = {"calls": len(mine), "failed": sum(bool(c.reasons) for c in mine), "median_reply": _middle([c.length for c in mine]),
                          "longest_reply": max(c.length for c in mine)}
        touched = [sum(any((c.tool, *why) == (r["tool"], r["what"], r["message"]) for c in f.calls for why in c.reasons) for f in here)
                   for r in reasons[:SHOWN_DAYS]]
        out.append({"day": day, "sessions": len(here), "calls": len(calls), "failed": sum(bool(c.reasons) for c in calls),
                    "calls_a_session": _middle([len(f.calls) for f in here]), "minutes": _middle([(f.used.get("minutes") or (None,))[0] for f in here]),
                    "share_of_calls": _middle(_shares(here, "tool calls")), "ends": end["ends"], "cut_off": sum(end["cut_off"].values()),
                    "tools": each, "touched_by_reason": touched})
    return out


def survey(read: list[Facts], sources: list[dict]) -> dict:
    """Everything the page says, as one JSON document."""
    doc = {"written": now_utc(), "sources": sources, "roles": {},
           "left_out": [{"kind": f.kind, "session": f.id, "why": f.left_out} for f in read if f.left_out],
           "other_roles": dict(Counter(f.role or "unknown" for f in read if not f.left_out and f.role not in ROLES))}
    for role in ROLES:
        sessions = {kind: [f for f in read if f.kind == kind and f.role == role and not f.left_out] for kind in KINDS}
        if not any(sessions.values()):
            continue
        reasons = failures(sessions)
        doc["roles"][role] = {
            "sessions": {kind: len(sessions[kind]) for kind in KINDS},
            "always_failing": failing_uses(sessions), "failures": reasons,
            "budget": {kind: budget(sessions[kind]) for kind in KINDS}, "tools": {kind: tools(sessions[kind]) for kind in KINDS},
            "ends": {kind: ends(sessions[kind], role) for kind in KINDS if sessions[kind]}, "asked_for": asked_for(sessions),
            "followed_by_day": [{k: r[k] for k in ("tool", "what", "message")} for r in reasons[:SHOWN_DAYS]],
            "days": by_day(sessions["real"], role, reasons)}
    return doc


# ---------- the page ----------

def _share(part, whole) -> str:
    return f"{part / whole:.0%}" if whole else "-"


def _f(value, digits: int = 0) -> str:
    return "-" if value is None else f"{value:,.{digits}f}"


def _why(row: dict) -> str:
    return f"{row['what']}. {row['message']}".rstrip(" .") if row["message"] else row["what"]


def _use_text(x: dict, count: dict, kinds: list[str]) -> list[str]:
    lines = ["", f"  {x['tool']}, {x['use']}" + (f" (always together with: {'; '.join(x['also'])})" if x["also"] else "")]
    for kind in kinds:
        if (at := x[kind]) is None:
            lines.append(f"    {kind}: not used")
            continue
        others = f"; {at['others_failed']} of the tool's {at['others']} other calls failed" if at["others"] else ""
        lines.append(f"    {kind}: {at['failed']} of {at['calls']} calls failed, in {at['sessions']} of {count[kind]} sessions{others}")
        if at["told"]:
            lines.append(f"      told in {at['told']['calls']} of them: {_why(at['told'])}")
            lines.append(f"      for example {at['example']['session']}, line {at['example']['line']} of its transcript")
    return lines


def _failure_table(rows: list[dict], count: dict, kinds: list[str], again: bool = False) -> list[str]:
    heads = ["sessions", "met it again", "calls after it"] if again else ["sessions", "calls", "of its calls"]
    table = [[f"{kind}: {h}" if i == 0 else h for kind in kinds for i, h in enumerate(heads)] + ["tool", "why"]]
    for r in rows:
        cells = []
        for kind in kinds:
            at = r[kind]
            if at is None:
                cells += ["0", "-", "-"]
            elif again:
                cells += [str(at["sessions"]), f"{at['again_sessions']} ({_share(at['again_sessions'], at['sessions'])})", str(at["again"])]
            else:
                cells += [f"{at['sessions']} ({_share(at['sessions'], count[kind])})", str(at["calls"]), f"{at['share_of_the_tools_calls']:.0%}"]
        table.append([*cells, r["tool"], _why(r)])
    return _table(table)


def _unused_text(r: dict, kinds: list[str]) -> list[str]:
    lines = ["  Budget, by the median session"]
    rows = [["", *(h for kind in kinds for h in (f"{kind}: used", "limit", "share used", "used under a quarter", "used 90% or more"))]]
    for name in ("tool calls", "trials", "turns", "minutes"):
        cells = []
        for kind in kinds:
            b = r["budget"][kind].get(name)
            cells += [_f(b["used"]), " or ".join(f"{x:g}" for x in b["limits"]), f"{b['share']:.0%}", f"{b['under_a_quarter']} of {b['sessions']}",
                      f"{b['over_nine_tenths']} of {b['sessions']}"] if b else ["-"] * 5
        rows.append([name, *cells])
    lines += _table(rows, "    ")
    lines += ["", "  Tools. First call: its number in the median session that made one, and its place in the session (0% is the first call, 100% the last)"]
    rows = [["", *(h for kind in kinds for h in (f"{kind}: never called it", "first call", "place"))]]
    names = {t: max((x["never_called"] / x["offered"] for kind in kinds if (x := r["tools"][kind].get(t)) and x["offered"]), default=0.0)
             for kind in kinds for t in r["tools"][kind]}
    for name in sorted(names, key=lambda t: (-names[t], t)):
        cells = []
        for kind in kinds:
            t = r["tools"][kind].get(name)
            cells += [f"{t['never_called']} of {t['offered']} offered it" if t["offered"] else "not said what was offered", _f(t["first_call"]),
                      "-" if t["first_place"] is None else f"{t['first_place']:.0%}"] if t else ["-"] * 3
        rows.append([name, *cells])
    return lines + _table(rows, "    ")


def _ends_text(r: dict, kinds: list[str]) -> list[str]:
    shown = [r["ends"].get(kind) for kind in kinds]
    rows = [["", *(f"{kind}" for kind in kinds)]]
    for words in next(e["ends"] for e in shown if e):
        rows.append([words, *(f"{e['ends'][words]} ({_share(e['ends'][words], e['sessions'])})" if e else "-" for e in shown)])
    rows.append(["  handed in, in the median session that did", *(_f(e["handed_in_each"]) if e else "-" for e in shown)])
    for name, words in (("turn_limit", "cut off by the limit of turns"), ("time_limit", "cut off by the limit of time"), ("budget", "cut off by the limit of cost")):
        rows.append([words, *(str(e["cut_off"].get(name, 0)) if e else "-" for e in shown)])
    rows.append(["  cut off with nothing handed in", *(str(e["cut_off_with_nothing"]) if e else "-" for e in shown)])
    rows.append(["refused a call because its calls or trials were used up", *(str(e["used_up_calls_or_trials"]) if e else "-" for e in shown)])
    others = sorted({name for e in shown if e for name in e["other_endings"]})
    rows += [[f"ended with {name}", *(str(e["other_endings"].get(name, 0)) if e else "-" for e in shown)] for name in others]
    return _table(rows)


def _days_text(r: dict) -> list[str]:
    days, words = r["days"], list(r["ends"]["real"]["ends"])
    lines = _table([["day (UTC)", "sessions", "calls a session", "share of the limit", "minutes", "calls failed", *words, "cut off"]] + [
        [d["day"], str(d["sessions"]), _f(d["calls_a_session"]), "-" if d["share_of_calls"] is None else f"{d['share_of_calls']:.0%}", _f(d["minutes"]),
         _share(d["failed"], d["calls"]), *(str(d["ends"][w]) for w in words), str(d["cut_off"])] for d in days])
    names = sorted({t for d in days for t in d["tools"]})
    for title, cell in (("Share of each tool's calls that failed", lambda t: _share(t["failed"], t["calls"])),
                        ("Length of each tool's median reply, in characters", lambda t: _f(t["median_reply"]))):
        lines += ["", f"  {title}"] + _table([["day (UTC)", *names]] + [[d["day"], *(cell(d["tools"][t]) if t in d["tools"] else "-" for t in names)] for d in days])
    if r["followed_by_day"]:
        lines += ["", "  Sessions that met the commonest failures of part 2, by their place there"]
        lines += _table([["day (UTC)", "sessions", *(f"{i}." for i in range(1, len(r["followed_by_day"]) + 1))]] + [
            [d["day"], str(d["sessions"]), *map(str, d["touched_by_reason"])] for d in days])
    return lines


def _role_text(role: str, r: dict) -> list[str]:
    count, kinds = r["sessions"], [k for k in KINDS if r["sessions"][k]]
    lines = ["", "", f"{role.upper()}S: " + ", ".join(f"{count[k]} {'real' if k == 'real' else 'benchmark'} session(s)" for k in kinds), "",
             "1. Fails every time, or nearly so"]
    lines += [line for x in r["always_failing"] for line in _use_text(x, count, kinds)] or ["  nothing"]
    lines += ["", "2. Calls refused or failed, by how many sessions they touch"]
    lines += _failure_table(r["failures"][:SHOWN], count, kinds) if r["failures"] else ["  none"]
    if len(r["failures"]) > SHOWN:
        lines.append(f"  and {len(r['failures']) - SHOWN} rarer reasons, in survey.json")
    again = [x for x in r["failures"] if any(x[k] and x[k]["again_sessions"] for k in kinds)]
    again.sort(key=lambda x: -max(x[k]["again_sessions"] / count[k] for k in kinds if x[k]))
    lines += ["", "3. The same failure again in a session that had read the message"]
    lines += _failure_table(again[:SHOWN], count, kinds, again=True) if again else ["  none"]
    lines += ["", "4. What is left unused"] + _unused_text(r, kinds)
    lines += ["", "5. How sessions end"] + _ends_text(r, kinds)
    lines += ["", "6. Tools asked for, those in nearly the same words together"]
    for x in r["asked_for"][:SHOWN]:
        asked = ", ".join(f"{k}: {x[k]['requests']} in {x[k]['sessions']} session(s)" for k in kinds)
        lines.append(f"  {asked}: {x['title']}" + (f". {_short(x['need'], 240)}" if x["need"] else ""))
    if not r["asked_for"]:
        lines.append("  none")
    if len(r["asked_for"]) > SHOWN:
        lines.append(f"  and {len(r['asked_for']) - SHOWN} more, in survey.json")
    if r["days"]:
        lines += ["", "7. Real sessions by the day they began"] + _days_text(r)
    return lines


def format_survey(doc: dict) -> str:
    lines = ["Survey of sessions", "",
             "How agents work, and not what they found. Names are blanked as [name], ids as [id] and numbers as [n], and a sentence that",
             "may tell a result as [left out]. Real sessions and benchmark sessions stand side by side and are never added up. Lists are",
             "ranked by the share of sessions touched, of the kind of session where it is larger.",
             "No research agent may be given this page.", ""]
    lines += _table([["source", "kind", "finders", "developers", "left out"]] + [
        [s["name"], s["kind"], str(s["finder"]), str(s["developer"]), str(s["left_out"])] for s in doc["sources"]])
    if doc["other_roles"]:
        lines.append("  Not surveyed: " + ", ".join(f"{n} session(s) of the role {role}" for role, n in doc["other_roles"].items()))
    for role, r in doc["roles"].items():
        lines += _role_text(role, r)
    if doc.get("reasons"):
        lines += format_reasons(doc["reasons"])
    if doc["left_out"]:
        lines += ["", "", f"Left out of every figure: {len(doc['left_out'])} session(s)"]
        lines += [f"  {x['session']}: {x['why']}" for x in doc["left_out"]]
    return "\n".join(lines) + "\n"


# ---------- the command ----------

def _folder(inst: Instance | None, benches: list[Path], out: str | Path | None) -> Path:
    if out is None:
        if inst is None:
            raise AgentError("a survey of benchmarks alone needs --out, a folder for its page")
        return inst.reports_dir / FOLDER / now_utc().replace(":", "").replace("-", "")
    folder = check_outside(Path(out), None, "the output folder")
    for closed in [*([inst.ledger_dir, inst.cache_dir, inst.config_dir, inst.reports_dir / "runs"] if inst else []), *benches]:
        if inside(folder, closed):
            raise AgentError(f"the output folder must not be inside {closed}: the survey changes nothing there")
    # an earlier survey is replaced; anything else, such as a session's own transcript, never is
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir()) and not (folder / "survey.json").is_file()):
        raise AgentError(f"{folder} holds something other than a survey; give a new or empty folder")
    return folder


def survey_sessions(instance: str | Path | None = None, benches: list[str | Path] = (), *, since: str | None = None, role: str | None = None,
                    out: str | Path | None = None, parallel: int = PARALLEL, reasons: bool = False, model: str | None = None,
                    effort: str | None = None, say=lambda text: None) -> tuple[Path, str]:
    """Write the survey's page: its folder and its text. With `reasons` a model then sorts why
    sessions stopped; the page without that part is written first, and stays if it fails."""
    if instance is None and not benches:
        raise AgentError("name what to survey: --instance, --bench or both")
    if since is not None:
        if instance is None:
            raise AgentError("--since is for the sessions of --instance; a benchmark is always read whole")
        try:
            since = date.fromisoformat(since).isoformat()
        except ValueError:
            raise AgentError(f"--since needs a date such as 2026-01-31, not {since!r}") from None
    if parallel < 1:
        raise AgentError("--parallel must be at least 1")
    inst = Instance(instance) if instance is not None else None
    paths = list(dict.fromkeys(Path(b).expanduser().resolve() for b in benches))
    folder = _folder(inst, paths, out)
    jobs, sources, shared = [], [], Counter(p.name for p in paths)
    for name, kind, found in [*([(str(inst.path), "real", instance_jobs(inst, since))] if inst else []),
                              *((str(p), "benchmarks", _of(p, str(p) if shared[p.name] > 1 else p.name)) for p in paths)]:
        jobs += [replace(j, reasons=reasons) for j in found if role is None or j.role in (None, role)]
        sources.append({"name": name, "kind": kind})
    if reasons:                              # refuse before the reading, not after it
        host = inst or _setup_instance(paths[0])
        model, effort = ready(host, model, effort)
    say(f"reading {len(jobs)} session(s)")
    read = [f for f in read_all(jobs, parallel) if role is None or f.role in ("", role)]
    for s in sources:
        mine = [f for f in read if f.source == s["name"]]
        s.update({r: sum(f.role == r and not f.left_out for f in mine) for r in ROLES}, left_out=sum(bool(f.left_out) for f in mine))
    doc = dict(survey(read, sources), since=since, role=role)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(folder, 0o700)
    text = _write(folder, doc)
    if reasons:
        text = _write(folder, dict(doc, reasons=sort_reasons(host, read, folder, model, effort, say)))
    return folder, text


def _write(folder: Path, doc: dict) -> str:
    text = format_survey(doc)
    _private(folder / "survey.json", (json.dumps(doc, indent=2, ensure_ascii=False) + "\n").encode())
    _private(folder / "survey.txt", text.encode())
    return text


def _setup_instance(out: Path) -> Instance:
    """The instance of a benchmark's first set-up, whose settings say how a session is started."""
    card = read_card(out)
    return Instance(out / "setups" / card["setups"][0]["name"] / next(iter(card["markets"])))


def _of(out: Path, name: str) -> list[Job]:
    try:
        return bench_jobs(out, name)
    except AgentError as e:
        raise AgentError(f"{out}: {e}") from None
