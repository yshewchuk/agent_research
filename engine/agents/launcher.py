"""The launcher starts one agent with the run's tools and nothing else.
By default it runs headless Claude Code. A benchmark on a generated market can instead
use api_session, which checks the MCP tool list directly before making a model request, or
codex_session, which a run on the owner's data can use too where the instance allows it.

    research agent run --role finder --store STORE --assignment FILE [--variant a|b|c] [--model M] [--effort E] [--max-turns N]

What confines the agent:

- Claude Code is started with every built-in tool switched off (`--tools ""`), one MCP server
  (this run's tool server, `--strict-mcp-config`), permission only for that server's tools
  (`--allowedTools`, `--permission-mode dontAsk`), the role text as the whole system prompt,
  no user settings, no memory, no CLAUDE.md files and no saved session. A session with web access
  (web_access.py) has two built-in tools, WebSearch and WebFetch, each call of which a script allows or refuses, or
  instead of them two more tools of the tool server.
- Its environment is built from nothing: PATH, HOME (the Claude Code login lives under it),
  LANG and two switches that turn memory and CLAUDE.md loading off. With `auth: api_key` it
  also gets ANTHROPIC_API_KEY from the instance's .env. Nothing else of the launcher's
  environment is passed on.
- Its working directory is a new, empty folder with a random name, outside the instance and
  the repository. The MCP configuration and the prompt files live in a separate private
  folder, so the working directory stays empty.
- The gate: the first thing the session reports is what it was given. The launcher requires
  that to be exactly the role's tools (with web access two more), exactly the one tool server and connected, the working
  directory, and the permission mode it asked for. Anything else, and the whole process group
  is killed before the model has taken a turn.

What limits it: the model's turns (`--max-turns`), wall-clock time (the process group is
killed), optionally cost (`--max-budget-usd`), and the tool-call and trial budget that the
tool server enforces.

What is kept, under <instance>/reports/runs/<run>/: `transcript.jsonl`, every event of the
session with picture data replaced by its length and checksum, and `agent_summary.json`.

Whatever happens, the run is ended (its working copy deleted) and the working directory and
the private folder are removed.
"""
from __future__ import annotations

import base64
import contextlib
import fcntl
import hashlib
import json
import os
import queue
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

from ..config import Instance
from ..ledger import Ledger, LedgerError, now_utc
from ..own_work import copied_unseen
from ..runs import ROLES, end_run, start_run
from ..sources import TRANSCRIPT_FILE, WEB_TOOLS, engine_web, has_web
from ..storage import open_storage
from ..tools import reports
from . import SERVER_NAME, SUMMARY_FILE, AgentError, agent_tool_names, session_time, strength_texts, text_prefix, web_access
from .features import had
from .settings import (AgentsConfig, BenchAPI, Budget, check_outside, instance_text, load_agents_config, load_budget,
                       model_for, require_claude, session_effort)

ALLOWED_EXTRA_TOOLS = ("EndConversation",)     # Claude Code may add it and it cannot be switched off
ENDINGS = ("finished", "turn_limit", "time_limit", "budget", "gate_failure", "error")
AFTER_RESULT_SECONDS = 30.0                     # how long the process may linger after its result event
POLL_SECONDS = 0.25
MAX_FINAL_TEXT = 60_000
MAX_STDERR_TAIL = 4_000


# ---------- what the agent process is given ----------

def _base_environment() -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH") or "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(Path.home()),
        "LANG": os.environ.get("LANG") or "C.UTF-8",
    }


def patience(minutes: float) -> dict[str, str]:
    """What has Claude Code keep trying for about this long when it cannot reach the provider; by itself it gives up after 10
    tries, about three minutes. Its waits begin at half a second, double up to 32 seconds and are an eighth longer on average
    (seen with version 2.1.358). More than 15 tries count only with its watchdog on, which would also wait for the plan's
    usage limit to reset: a session ends there at once, as without it (code.claude.com/docs/en/errors, "Tune retry behavior").
    Versions before 2.1.301 do not know that last limit, so the README asks for this one."""
    tries, waited = 0, 0.0
    while waited < minutes * 60:
        waited += 1.125 * min(0.5 * 2 ** tries, 32)
        tries += 1
    return {"CLAUDE_CODE_RETRY_WATCHDOG": "1", "CLAUDE_CODE_MAX_RETRIES": str(tries),
            "CLAUDE_CODE_RETRY_WATCHDOG_MAX_WAIT_MS": str(int(minutes * 60_000)),      # the same for an overloaded provider
            "CLAUDE_CODE_RETRY_WATCHDOG_MAX_USAGE_LIMIT_WAIT_MS": "1"}


def agent_environment(inst: Instance, config: AgentsConfig) -> dict[str, str]:
    """The agent process's whole environment. Built from nothing: of the launcher's own
    variables only PATH, HOME and LANG are carried over."""
    env = {
        **_base_environment(),
        "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
        "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
        **patience(config.provider_patience_minutes),
    }
    if config.auth == "api_key":
        key = inst.env.get("ANTHROPIC_API_KEY")
        if not key:
            raise AgentError(f"auth is api_key in config/agents.yaml but ANTHROPIC_API_KEY is not set in {inst.path / '.env'}")
        env["ANTHROPIC_API_KEY"] = key
    return env


def _executable(config: AgentsConfig, env: dict[str, str]) -> str:
    executable = shutil.which(config.command, path=env["PATH"])
    if executable is None:
        raise AgentError(f"Claude Code was not found ({config.command!r}); install it and log in once, or set "
                         "command in config/agents.yaml")
    return executable


def mcp_configuration(inst: Instance, run_id: str, env: dict[str, str]) -> dict:
    """The one MCP server the session may have: this run's tool server, run by the engine's
    own interpreter with the run and the instance fixed on its command line."""
    return {"mcpServers": {SERVER_NAME: {
        "type": "stdio",
        "command": sys.executable,
        "args": ["-m", "engine.agents.toolserver", "--run", run_id, "--instance", str(inst.path)],
        "env": {k: env[k] for k in ("PATH", "HOME", "LANG")},
    }}}


def agent_command(executable: str, prompt: str | None, mcp_file: Path, role_file: Path, model: str, effort: str,
                  max_turns: int, max_usd: float | None, web: list[str] | None = None) -> list[str]:
    """The command of one session. Without a `prompt` it is a session with no tools at all, which
    reads its prompt from standard input. `web`: for one with web access, what web_access.arguments gave."""
    cmd = [executable, "-p", *([] if prompt is None else [prompt]),
           "--tools", ",".join(WEB_TOOLS) if web else "",
           "--mcp-config", str(mcp_file), "--strict-mcp-config",
           *([] if prompt is None else ["--allowedTools", f"mcp__{SERVER_NAME}__*"]),
           "--permission-mode", "dontAsk",
           "--system-prompt-file", str(role_file),
           "--setting-sources", "project",
           "--model", model,
           "--effort", effort,
           "--max-turns", str(int(max_turns)),
           "--output-format", "stream-json", "--verbose",
           "--no-session-persistence"]
    if max_usd:
        cmd += ["--max-budget-usd", f"{max_usd:g}"]
    return cmd + (web or [])


def check_init(event: dict, role: str | None, work_dir: Path, record: dict | None = None) -> list[str]:
    """The gate. What is wrong with what the session says it was given; empty when it is
    exactly what this run should have. Without a `role` that is no tool and no tool server."""
    problems = []
    expected = set(agent_tool_names(role, record)) if role else set()
    if role and has_web(record or {}) and not engine_web(record):       # the engine's own two are among the role's
        expected |= set(WEB_TOOLS)
    tools = event.get("tools")
    if not isinstance(tools, list) or not all(isinstance(t, str) for t in tools):
        problems.append("the session did not list its tools")
    else:
        extra = sorted(set(tools) - expected - set(ALLOWED_EXTRA_TOOLS))
        missing = sorted(expected - set(tools))
        if extra:
            problems.append("unexpected tool(s): " + ", ".join(extra)[:400])
        if missing:
            problems.append("missing tool(s): " + ", ".join(missing))
    servers = event.get("mcp_servers")
    names = [str(s.get("name")) if isinstance(s, dict) else str(s) for s in servers] if isinstance(servers, list) else None
    if role is None:
        if names != []:
            problems.append(f"the session should have no tool server, and reports {str(names)[:200]}")
    elif names != [SERVER_NAME]:
        problems.append(f"the tool servers are not exactly the one named {SERVER_NAME!r}: {str(names)[:200]}")
    elif servers[0].get("status") != "connected":
        problems.append(f"the tool server is not connected (status {str(servers[0].get('status'))[:40]!r})")
    cwd = event.get("cwd")
    if not isinstance(cwd, str) or os.path.realpath(cwd) != os.path.realpath(work_dir):
        problems.append(f"the working directory is {str(cwd)[:200]!r}, not the one prepared for this run")
    if event.get("permissionMode") != "dontAsk":
        problems.append(f"the permission mode is {str(event.get('permissionMode'))[:40]!r}, not 'dontAsk'")
    return problems


# ---------- the transcript ----------

def without_pictures(obj, counter: list | None = None):
    """A copy of a stream event with base64 picture data replaced by its length and checksum.
    Covers both shapes a picture arrives in: {"type": "image", "data": ...} and
    {"type": "base64", "data": ...} inside an image's source."""
    if isinstance(obj, list):
        return [without_pictures(v, counter) for v in obj]
    if not isinstance(obj, dict):
        return obj
    out = {k: without_pictures(v, counter) for k, v in obj.items()}
    data = obj.get("data")
    if obj.get("type") in ("image", "base64") and isinstance(data, str) and len(data) > 64:
        try:
            raw = base64.b64decode(data, validate=True)
        except ValueError:
            raw = data.encode("utf-8", "replace")
        out["data"] = "[picture data left out]"
        out["data_length"] = len(data)
        out["data_sha256"] = hashlib.sha256(raw).hexdigest()
        if counter is not None:
            counter.append(1)
    return out


class Session:
    """What the stream said, gathered as it arrives."""

    def __init__(self):
        self.init: dict | None = None
        self.result: dict | None = None
        self.events = 0
        self.unparsed = 0
        self.tool_uses: Counter = Counter()
        self.last_text = ""

    def take(self, event: dict) -> None:
        self.events += 1
        kind = event.get("type")
        message = event.get("message") if isinstance(event.get("message"), dict) else {}
        content = message.get("content") if isinstance(message.get("content"), list) else []
        if kind == "assistant":
            texts = [b.get("text") for b in content if isinstance(b, dict) and b.get("type") == "text"
                     and isinstance(b.get("text"), str)]
            if texts:
                self.last_text = "\n".join(texts)
            for b in content:
                if isinstance(b, dict) and b.get("type") == "tool_use":
                    self.tool_uses[str(b.get("name"))] += 1
        elif kind == "result":
            self.result = event

    def final_text(self) -> str:
        text = self.result.get("result") if self.result else None
        return (text if isinstance(text, str) and text.strip() else self.last_text)[:MAX_FINAL_TEXT]


# ---------- the process ----------

def _ended(pid: int, timeout: float) -> bool:
    """Wait up to `timeout` seconds for child `pid` to end, without reaping it. An ended child
    that has not been reaped keeps its pid, so its process group can still be signalled safely."""
    end = time.monotonic() + timeout
    while True:
        if os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None:
            return True
        remaining = end - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(0.05, remaining))


def _kill_group(proc: subprocess.Popen) -> None:
    """Kill the agent's whole process group (Claude Code and the tool server it started), then
    reap the leader. The group is signalled only while the leader is unreaped: until then its
    pid, which is also the group's id, cannot have been given to another process. Nothing in
    this module reaps the leader anywhere else."""
    if proc.returncode is None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def _clear_stale_git_lock(ledger_dir: Path) -> None:
    """A tool server killed in the middle of a ledger write can leave git's index lock behind.
    With the engine's own ledger lock held nobody is writing, so a lock file found then is stale."""
    git = ledger_dir / ".git"
    if not git.is_dir():
        return
    fd = os.open(git / "research-engine.lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        (git / "index.lock").unlink(missing_ok=True)
    finally:
        os.close(fd)


def _for_record(summary: dict) -> dict:
    """What the run's record keeps of the summary, which lies outside the ledger: how the session ended, what it took, and
    the role text it had. `cost_usd` is a list price and `credits` are of a plan; what a provider does not say is None, also
    whether the session was lost to it. Calls and tests are in the record's `totals`."""
    return {**{key: summary.get(key) for key in ("ended", "detail", "lost_to_provider", "provider", "cost_usd", "credits", "turns")},
            "minutes": round(summary["wall_seconds"] / 60, 1), "role_file": summary["role_file"]}


def _end_run(inst: Instance, run_id: str, session: dict) -> str | None:
    """End the run; returns what went wrong, if anything did."""
    for attempt in (1, 2):
        try:
            end_run(inst, run_id, session)
            return None
        except Exception as e:  # noqa: BLE001 - reported in the summary; cleanup goes on
            if attempt == 1:
                with contextlib.suppress(OSError):
                    _clear_stale_git_lock(inst.ledger_dir)
                continue
            return f"{type(e).__name__}: {e}"[:300]
    return None


def _new_work_dir(config: AgentsConfig, inst: Instance) -> Path:
    parent = check_outside(config.work_dir, inst, "the agents' work_dir (config/agents.yaml)")
    parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    work = parent / secrets.token_hex(6)
    work.mkdir(mode=0o700)
    os.chmod(work, 0o700)
    return work


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def signals_registered(summary: dict) -> int:
    """How many signals a session registered, those that rank single stocks included."""
    return len(summary.get("signals_registered") or []) + len(summary.get("stock_signals_registered") or [])


def _ledger_view(inst: Instance, run_id: str, budget: Budget) -> dict:
    """What the run left in the ledger: calls by tool and status, trials, cards, the report."""
    ledger = Ledger(inst.ledger_dir)
    by_tool: dict[str, dict] = {}
    for t in ledger.trials(run_id):
        tool = by_tool.setdefault(t["tool"], {"calls": 0, "ok": 0, "rejected": 0, "error": 0, "trials": 0})
        tool["calls"] += t.get("uses_call", True)          # as in Ledger.run_totals; the statuses count every one
        tool[t["status"]] += 1
        tool["trials"] += int(t.get("trials", 0))
    totals = ledger.run_totals(run_id)
    signals, stock_signals = ([{"signal_id": c["signal_id"], "status": c.get("status"), "title": c.get("title"),
                                "outcome": c.get("outcome"), "trial_id": c.get("trial_id"), "duplicate_of": c.get("duplicate_of")}
                               for c in cards if c.get("run") == run_id] for cards in (ledger.signals(), ledger.stock_signals()))
    reports = [r["report_id"] for r in ledger.nothing_found() if r.get("run") == run_id]
    strategies = []
    for spec in ledger.strategies():
        if spec.get("run") != run_id:
            continue
        dev = spec.get("development") or {}
        full, fixed = dev.get("full_period") or {}, (dev.get("benchmarks") or {}).get("fixed_mix") or {}
        strategies.append({"strategy_id": spec["strategy_id"], "title": spec.get("title"), "signals": spec.get("signals"),
                           "params": spec.get("params"), "headline": {
                               "sharpe": full.get("sharpe"), "annualised_return": full.get("annualised_return"),
                               "max_drawdown": full.get("max_drawdown"),
                               "walk_forward_sharpe": ((dev.get("walk_forward") or {}).get("chained") or {}).get("sharpe"),
                               "fixed_mix_sharpe": fixed.get("sharpe")}})
    declines = [{"decline_id": d["decline_id"], "signal_ids": d.get("signal_ids")}
                for d in ledger.declines() if d.get("run") == run_id]
    record = ledger.read_run(run_id)
    evaluation = {}
    if record["role"] == "evaluator":
        results = [{key: e[key] for key in ("strategy_id", "evaluation_id", "verdict", "failure_category")}
                   for e in ledger.evaluations() if e.get("run") == run_id]
        evaluation = {"submissions": record["submissions"], "evaluations": results,
                      "reviews": {k: v["finding"] for k, v in record["reviews"].items()},
                      "assignment_finished": bool(record["assignment_closed"])}
    return {
        **evaluation,
        "tool_calls": {"total": totals["calls"], "by_tool": by_tool, "by_status": totals["by_status"]},
        "trials": totals["trials"],
        "budget": dict(budget.as_dict(), calls_left=max(0, budget.max_tool_calls - totals["calls"]),
                       trials_left=max(0, budget.max_trials - totals["trials"])),
        "signals_registered": signals,
        **({"stock_signals_registered": stock_signals} if record.get("stock_ranking") else {}),
        "nothing_found_reported": bool(reports),
        "nothing_found_reports": reports,
        "backtests": by_tool.get("run_research_backtest", {}).get("ok", 0),
        "strategies_submitted": strategies,
        "declines": declines,
    }


def _ending(session: Session, exit_code: int | None) -> tuple[str, str]:
    """How a session that was not stopped by the launcher ended, from its result event."""
    result = session.result
    if result is None:
        return "error", f"the session ended without a result (exit status {exit_code})"
    subtype = str(result.get("subtype"))
    if subtype == "success" and not result.get("is_error"):
        return "finished", ""
    if subtype == "error_max_turns":
        return "turn_limit", "the session reached its limit of turns"
    if subtype == "error_max_budget_usd":
        return "budget", "the session reached its cost limit"
    text = result.get("result") if isinstance(result.get("result"), str) else ""
    return "error", f"the session ended with {subtype}" + (f": {text[:300]}" if text else "")


def watch(cmd: list[str], env: dict[str, str], work: Path, private: Path, transcript_file: Path, session: Session, check, *,
          startup_seconds: float, budget: Budget, clock: float, cancel: threading.Event | None = None,
          pictures: list | None = None, stdin=None, timed: bool = False) -> tuple[str, str, int | None]:
    """Run one Claude Code process to its end, writing its events to the transcript and to
    `session`: how it ended, the detail and its exit status. `check` is the gate: it is given what
    the session says it was given and returns what is wrong with it. `timed` notes when each event
    came. Whatever happens, the process group is gone afterwards."""
    ended, detail = "error", ""
    proc: subprocess.Popen | None = None
    try:
        with open(private / "stderr.log", "wb") as errors, \
                open(os.open(transcript_file, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600), "w",
                     encoding="utf-8") as transcript:
            proc = subprocess.Popen(cmd, cwd=str(work), env=env, stdin=stdin or subprocess.DEVNULL, stdout=subprocess.PIPE,
                                    stderr=errors, start_new_session=True)
            lines: queue.Queue = queue.Queue()

            def read() -> None:
                try:
                    for raw in proc.stdout:
                        lines.put(raw)
                finally:
                    lines.put(None)

            reader = threading.Thread(target=read, daemon=True)
            reader.start()
            deadline = clock + budget.session_minutes * 60.0
            startup = clock + startup_seconds
            result_at: float | None = None
            stopped = False
            while True:
                now = time.monotonic()
                if cancel is not None and cancel.is_set():
                    ended, detail, stopped = "error", "the launcher was told to stop", True
                elif session.init is None and now >= min(startup, deadline):
                    ended, stopped = "gate_failure", True
                    detail = (f"the session did not report what it was given within {startup_seconds:g} "
                              "seconds of starting")
                elif now >= deadline:
                    ended, detail, stopped = "time_limit", budget.ran_out(), True
                elif result_at is not None and now >= result_at + AFTER_RESULT_SECONDS:
                    stopped = True                    # it has given its result; nothing more to wait for
                    ended, detail = _ending(session, None)
                if stopped:
                    _kill_group(proc)
                    break
                try:
                    raw = lines.get(timeout=POLL_SECONDS)
                except queue.Empty:
                    continue
                if raw is None:
                    break
                text = raw.decode("utf-8", "replace").strip()
                if not text:
                    continue
                try:
                    event = json.loads(text)
                    if not isinstance(event, dict):
                        raise ValueError
                except ValueError:
                    session.unparsed += 1
                    event = {"type": "unparsed", "text": text[:2000]}
                # the stream repeats a tool's result beside the message; a picture counts once,
                # where the model is sent it
                kept = {k: without_pictures(v, pictures if k == "message" else None) for k, v in event.items()}
                if timed:
                    kept["received"] = now_utc()
                transcript.write(json.dumps(kept, ensure_ascii=False) + "\n")
                transcript.flush()
                kind, subtype = event.get("type"), event.get("subtype")
                if kind == "system" and subtype == "init":
                    problems = check(event)
                    if problems:
                        _kill_group(proc)
                        ended, detail, stopped = "gate_failure", "; ".join(problems), True
                        session.init = session.init or event
                        break
                    session.init = event
                elif session.init is None and kind in ("assistant", "user"):
                    _kill_group(proc)
                    ended, stopped = "gate_failure", True
                    detail = "the session began to work before it reported what it was given"
                    break
                session.take(event)
                if kind == "result" and result_at is None:
                    result_at = time.monotonic()
            if not stopped:
                # the stream has closed: give the process a moment to end by itself, so that
                # its own exit status is the one recorded, then clear out the rest of its group
                _ended(proc.pid, AFTER_RESULT_SECONDS)
                _kill_group(proc)
                ended, detail = _ending(session, proc.returncode)
            exit_code = proc.returncode
            reader.join(timeout=5)
        return ended, detail, exit_code
    finally:
        if proc is not None:
            _kill_group(proc)


def resolve_assignment(inst: Instance, assignment: str | Path) -> tuple[Path, str]:
    """An assignment file: a path, or a name in the instance's (or the templates') assignments folder."""
    given = Path(assignment).expanduser()
    if given.is_file():
        return given, given.read_text(encoding="utf-8")
    if len(given.parts) == 1:
        return instance_text(inst, "assignments", given.name)
    raise AgentError(f"there is no assignment file {given}")


NEEDS_RECORD, NEEDS_WEB = "{needs_record}", "{needs_web}"
# all that a session without earlier work is told of it, after its assignment. It must stay true, and say no more
FRESH_EYES = ("Earlier sessions have worked on this store. You do not see their work, so that you look with fresh eyes: the "
              "tools show you only what you have registered yourself, and finding again what somebody else has found is no fault.")


def without_marks(text: str) -> tuple[str, set[str]]:
    """An assignment without its marks, and those it had. {needs_record}: it asks for something that rests on what earlier
    sessions registered, so its session must see the record (fresh_eyes.py). {needs_web}: its session must have web
    access (web_access.py)."""
    had = {mark for mark in (NEEDS_RECORD, NEEDS_WEB) if mark in text}
    for mark in had:
        text = text.replace(mark + "\n", "").replace(mark, "")
    return text, had


def fill_signal(inst: Instance, role: str, store: str, text: str, signal_id: str | None) -> str:
    """Name the signal in a developer assignment before starting a run."""
    if signal_id is None:
        if "{signal_id}" in text:
            raise AgentError("this assignment needs --signal")
        return text
    if role != "developer" or "{signal_id}" not in text:
        raise AgentError("--signal needs a developer assignment containing {signal_id}")
    try:
        card = Ledger(inst.ledger_dir).read_signal(signal_id)
    except LedgerError:
        raise AgentError(f"no signal {signal_id!r} in the {store} store") from None
    if card.get("store") != store:
        raise AgentError(f"no signal {signal_id!r} in the {store} store")
    if first := copied_unseen(card):
        raise AgentError(f"{signal_id} is a copy of {first}, found again by a session that did not see it: name {first}")
    return text.replace("{signal_id}", signal_id)


def run_agent(inst: Instance, role: str, store: str, assignment: str | Path, variant: str | None = None,
              model: str | None = None, max_turns: int | None = None, cancel: threading.Event | None = None,
              say=None, *, effort: str | None = None, strategy_id: str | None = None,
              signal_id: str | None = None, bench_api: BenchAPI | None = None, fresh_eyes: dict | None = None,
              web: dict | None = None, features: dict | None = None) -> dict:
    """Run one agent for one new run and return its summary (also written beside the
    transcript). Raises AgentError when the run could not be set up at all. A session that
    started and then failed, the gate included, is reported in the summary's `ended`.
    `fresh_eyes`, `web` and `features`: what `choose` in fresh_eyes.py, web_access.py and features.py said of this session.
    Trials and benchmarks never ask them."""
    say = say or (lambda text: print(text, file=sys.stderr, flush=True))
    if role not in ROLES:
        raise AgentError(f"role must be one of: {', '.join(ROLES)}")
    config = load_agents_config(inst)
    if bench_api is None:
        require_claude(config)
    elif bench_api.provider != config.provider and not getattr(bench_api, "own_data", False):
        raise AgentError("benchmark provider changed during setup")
    provider = bench_api.provider if bench_api else config.provider
    on_web = has_web({"web": web})
    if on_web and provider != "claude" and not engine_web({"web": web}):
        raise AgentError("web access works with Claude Code only, unless web_tools is engine in config/agents.yaml")
    from ..assignments import drawn_from         # here, since that module reads this one's marks
    prefix = text_prefix(role, store)
    assignment_source, assignment_text = resolve_assignment(inst, assignment)
    drawn = drawn_from(assignment_source, assignment_text)
    assignment_text, marks = without_marks(assignment_text)
    if NEEDS_WEB in marks and not on_web:
        raise AgentError("this assignment needs web access ({needs_web}), which only `research agent run` on your own store can give: "
                         "a trial or a benchmark never has it")
    assignment_text = fill_signal(inst, role, store, assignment_text, signal_id)
    budget = load_budget(inst)
    model = model_for(inst, role, model)
    effort = session_effort(bench_api, inst, role, effort)
    turns = int(max_turns) if max_turns else budget.max_turns
    if turns < 1:
        raise AgentError("--max-turns must be at least 1")
    env = _base_environment() if bench_api else agent_environment(inst, config)
    executable = None if bench_api else _executable(config, env)
    role_source, role_text = instance_text(inst, "roles", f"{prefix}.md")
    role_text, assignment_text = strength_texts.filled(inst, role, role_text, f"roles/{role_source.name}", assignment_text, features)
    if strategy_id is not None:
        if role != "evaluator" or "{strategy_id}" not in assignment_text:
            raise AgentError("a named strategy needs an evaluator assignment containing {strategy_id}")
        assignment_text = assignment_text.replace("{strategy_id}", strategy_id)
    elif role == "evaluator" and "{strategy_id}" in assignment_text:
        raise AgentError("this assignment needs --strategy or a trial with --each-strategy")
    prompt, method_source = assignment_text.strip() + "\n", None
    if fresh_eyes and not fresh_eyes["sees_record"]:
        prompt += "\n" + FRESH_EYES + "\n"
    if on_web:
        prompt += "\n" + web_access.told(web) + "\n"
    if reports.drawn(inst, role, features):
        prompt += "\n" + reports.TOLD + "\n"
    if not bench_api and prompt.startswith("-"):
        raise AgentError(f"the assignment in {assignment_source.name} begins with '-', which Claude Code would read as "
                         "an option on its command line; begin it with a word")
    if variant:
        method_source, method = instance_text(inst, "assignments", f"{prefix}_method_{variant}.md")
        method, _ = strength_texts.filled(inst, role, method, f"assignments/{method_source.name}", features=features)
        prompt = prompt + "\n" + method.strip() + "\n"

    private = Path(tempfile.mkdtemp(prefix="research-agent-"))
    work: Path | None = None
    run_id: str | None = None
    session, started, clock = Session(), now_utc(), time.monotonic()
    ended, detail, exit_code, interrupted = "error", "", None, None
    pictures: list = []
    out_dir: Path | None = None
    try:
        os.chmod(private, 0o700)
        work = _new_work_dir(config, inst)
        role_file = private / f"{role}.md"
        role_file.write_text(role_text, encoding="utf-8")
        prompt_file = private / (assignment_source.stem + (f"+{variant}" if variant else "") + assignment_source.suffix)
        prompt_file.write_text(prompt, encoding="utf-8")
        record = start_run(inst, open_storage(inst), role, store, prompt_file, strategy_id=strategy_id, max_turns=turns,
                           model=model, effort=effort, signal_id=signal_id, fresh_eyes=fresh_eyes, web=web, drawn=drawn,
                           features=features)
        run_id = record["id"]
        out_dir = inst.reports_dir / "runs" / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(out_dir, 0o700)
        servers = mcp_configuration(inst, run_id, env)
        how = " ".join([*([f"via {provider}"] if bench_api else []), *([f"at {effort} effort"] if effort else []),
                        *([f"{'with' if fresh_eyes['sees_record'] else 'without'} earlier work ({fresh_eyes['chosen']})"] if fresh_eyes else []),
                        *([f"{'with' if on_web else 'without'} web access ({web['chosen']})"] if web else []),
                        *(f"{'with' if has else 'without'} {name} (drawn)" for name, has in had(features or {}).items())])
        say(f"{run_id}: starting the {role} on the {store} store with {model} {how}")
        codex = bench_api is not None and bench_api.provider == "codex"
        if codex:
            from .codex_session import run_session as run_codex
            from .toolserver import tool_definitions
            definitions = tool_definitions(role, store, record)
            bench_api.wait_turn(cancel)
        clock = time.monotonic()             # preparing the run took none of the agent's time
        try:
            session_time.begin(out_dir, clock, budget)             # where the tool server reads it
        except BaseException:
            if codex:
                bench_api.started()                                # so that the next session gets its turn
            raise
        if codex:
            ended, detail, exit_code = run_codex(
                bench_api, model, effort, role_text, prompt, servers["mcpServers"][SERVER_NAME], definitions, work, private,
                out_dir / TRANSCRIPT_FILE, session, pictures, turns, budget, config.startup_seconds, clock, cancel)
        elif bench_api:
            from .api_session import run_session
            ended, detail = run_session(
                bench_api, model, role_text, prompt, servers["mcpServers"][SERVER_NAME], work,
                agent_tool_names(role, record), out_dir / TRANSCRIPT_FILE, session, pictures,
                turns, budget, config.startup_seconds, clock, cancel)
        else:
            mcp_file = private / "mcp.json"
            mcp_file.write_text(json.dumps(servers))
            for f in (role_file, prompt_file, mcp_file):
                os.chmod(f, 0o600)
            cmd = agent_command(executable, prompt, mcp_file, role_file, model, effort, turns, budget.max_usd,
                                web_access.arguments(private, config.blocked_domains) if on_web and not engine_web(record) else None)
            ended, detail, exit_code = watch(
                cmd, env, work, private, out_dir / TRANSCRIPT_FILE, session, lambda event: check_init(event, role, work, record),
                startup_seconds=config.startup_seconds, budget=budget, clock=clock, cancel=cancel, pictures=pictures,
                timed=on_web)
    except BaseException as e:
        interrupted = e
        ended = "error"
        detail = "interrupted" if isinstance(e, KeyboardInterrupt) else f"{type(e).__name__}: {e}"[:300]
    finally:
        summary = _finish(inst, run_id, out_dir, private, work, session, {
            "provider": provider, "run": run_id, "role": role, "store": store, "model": model, "effort": effort, "variant": variant,
            "assignment": {"file": assignment_source.name, "sha256": _sha256(assignment_text),
                           "method_file": method_source.name if method_source else None,
                           "prompt_sha256": _sha256(prompt)},
            "role_file": {"file": role_source.name, "sha256": _sha256(role_text),
                          "from_templates": inst.path not in role_source.parents},
            "ended": ended, "detail": detail, "started": started, "finished": now_utc(),
            "wall_seconds": round(time.monotonic() - clock, 1), "max_turns": turns, "exit_status": exit_code,
            "pictures_seen": len(pictures), **({"fresh_eyes": fresh_eyes} if fresh_eyes else {}),
            **({"web": {**web, **(web_access.log(out_dir / TRANSCRIPT_FILE, config.blocked_domains) if on_web and out_dir else {})}}
               if web else {}), **({"features": features} if features else {}),
        }, budget)
    if interrupted is not None and not isinstance(interrupted, Exception):
        raise interrupted                       # Ctrl-C and the like: cleaned up, now pass it on
    if run_id is None:
        # the whole message: it may say what to do about the sandbox
        raise AgentError("the run could not be started: "
                         + (f"{type(interrupted).__name__}: {interrupted}" if interrupted else detail))
    outcome = (f"{len(summary.get('evaluations', []))} evaluation(s)" if role == "evaluator"
               else f"{signals_registered(summary)} signal(s) registered")
    say(f"{run_id}: {summary['ended']}" + (f" ({summary['detail']})" if summary["detail"] else "")
        + f"; {summary.get('tool_calls', {}).get('total', 0)} tool calls, {summary.get('trials', 0)} trials, "
        + outcome)
    return summary


def run_without_tools(inst: Instance, role_text: str, prompt: str, model: str, effort: str, transcript_file: Path) -> dict:
    """One session with no tools at all: it is given a role text and one message, and answers. It
    belongs to no run and touches no ledger; what confines and limits it is as above. The message
    goes in through standard input, because one argument of a command may hold 128 KB at most."""
    budget, config = load_budget(inst), load_agents_config(inst)
    env = agent_environment(inst, config)
    executable = _executable(config, env)
    private, work = Path(tempfile.mkdtemp(prefix="research-agent-")), None
    session, clock = Session(), time.monotonic()
    try:
        os.chmod(private, 0o700)
        work = _new_work_dir(config, inst)
        role_file, prompt_file, mcp_file = private / "role.md", private / "prompt.md", private / "mcp.json"
        role_file.write_text(role_text, encoding="utf-8")
        prompt_file.write_text(prompt, encoding="utf-8")
        mcp_file.write_text(json.dumps({"mcpServers": {}}))
        cmd = agent_command(executable, None, mcp_file, role_file, model, effort, min(3, budget.max_turns), budget.max_usd)
        with open(prompt_file, "rb") as message:
            ended, detail, exit_code = watch(
                cmd, env, work, private, transcript_file, session, lambda event: check_init(event, None, work),
                startup_seconds=config.startup_seconds, budget=replace(budget, minutes_to_hand_in=0.0), clock=clock, stdin=message)
        errors = (private / "stderr.log").read_bytes()[-MAX_STDERR_TAIL:].decode("utf-8", "replace").strip()
    finally:
        for folder in (work, private):
            if folder is not None:
                shutil.rmtree(folder, ignore_errors=True)
    result = session.result or {}
    return {"ended": ended, "detail": detail, "exit_status": exit_code, "model": model, "effort": effort,
            "turns": result.get("num_turns"), "cost_usd": result.get("total_cost_usd"), "usage": result.get("usage"),
            "wall_seconds": round(time.monotonic() - clock, 1), "stderr_tail": errors or None, "final_text": session.final_text()}


def _finish(inst: Instance, run_id: str | None, out_dir: Path | None, private: Path, work: Path | None,
            session: Session, summary: dict, budget: Budget) -> dict:
    """End the run, remove the two folders, and write the summary. Never raises."""
    result = session.result or {}
    init = session.init or {}
    summary.update({
        "turns": result.get("num_turns"), "cost_usd": result.get("total_cost_usd"), "usage": result.get("usage"),
        "model_usage": result.get("modelUsage"), "result_subtype": result.get("subtype"),
        "permission_denials": result.get("permission_denials"),
        "session": {"model": init.get("model"), "claude_code_version": init.get("claude_code_version"),
                    "tools": init.get("tools"), "mcp_servers": init.get("mcp_servers"),
                    "permission_mode": init.get("permissionMode"), "api_key_source": init.get("apiKeySource"),
                    "agents": init.get("agents"), "skills": init.get("skills"), "plugins": init.get("plugins"),
                    "slash_commands": init.get("slash_commands")},
        "stream": {"events": session.events, "unparsed_lines": session.unparsed,
                   "tool_uses": dict(session.tool_uses)},
        "final_text": session.final_text(),
    })
    with contextlib.suppress(OSError):
        tail = (private / "stderr.log").read_bytes()[-MAX_STDERR_TAIL:].decode("utf-8", "replace").strip()
        summary["stderr_tail"] = tail or None
    for key in ("hosts", "response_model", "lost_to_provider", "credits", "plan_limits"):
        if key in result:
            summary[key] = result[key]
    if work is not None:
        with contextlib.suppress(OSError):
            summary["work_dir_left_behind"] = sorted(p.name for p in work.iterdir())
    if run_id is not None:
        problem = _end_run(inst, run_id, _for_record(summary))
        summary["run_ended"] = problem is None
        if problem:
            summary["run_end_problem"] = problem
        try:
            if given := reports.for_the_owner(inst, run_id):
                summary[reports.SETTING] = given
            summary.update(_ledger_view(inst, run_id, budget))
        except (LedgerError, OSError, ValueError, KeyError) as e:
            summary["ledger_problem"] = f"{type(e).__name__}: {e}"[:300]
    for folder in (work, private):
        if folder is not None:
            shutil.rmtree(folder, ignore_errors=True)
    summary["work_dir_removed"] = work is None or not work.exists()
    if out_dir is not None:
        summary.update(session_time.end(out_dir))
        try:
            target = out_dir / SUMMARY_FILE
            with open(os.open(target, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600), "w", encoding="utf-8") as fh:
                json.dump(summary, fh, indent=2, ensure_ascii=False)
                fh.write("\n")
            summary["summary_file"] = str(target)
            summary["transcript_file"] = str(out_dir / TRANSCRIPT_FILE)
        except OSError as e:
            summary["summary_problem"] = f"{type(e).__name__}: {e}"[:300]
    return summary


@contextlib.contextmanager
def terminate_as_interrupt():
    """Treat SIGTERM like Ctrl-C while an agent runs, so that being stopped from outside also
    ends the run and removes its folders. Only possible in the main thread."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def on_term(signum, frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, on_term)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)
