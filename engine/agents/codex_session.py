"""One benchmark session run by the Codex CLI (codex.py says what it is given, and how that is known).

Two sources tell what happens in it. `codex exec --json` writes an event for every message and tool
call. Codex's own record of the conversation, a file in the session's private home, tells what the
model was given, every reply with its tokens, the plan's limits and why a request failed. From both
comes the transcript that sessions of the other providers leave. Anything in either that is not one of
our tools, a message or reasoning ends the session."""
from __future__ import annotations

import contextlib
import json
import os
import queue
import re
import signal
import subprocess
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from . import SERVER_NAME
from .api_session import STALLED
from .codex import Codex, credits, environment, make_home, unlike, unlike_request
from .launcher import AFTER_RESULT_SECONDS, MAX_STDERR_TAIL, POLL_SECONDS, Session, _ended, _kill_group, without_pictures
from .settings import Budget

PREFIX = f"mcp__{SERVER_NAME}__"
RECORD_SECONDS = 5.0                       # how far Codex's record may be behind its events
TURN_SECONDS = 60.0                        # after this a login that was due for renewal has been renewed, reply or not
# In Codex's record, what the model said, thought, asked for and was answered. Codex shortens a very long conversation itself.
ORDINARY = {"reasoning", "function_call", "function_call_output", "compaction", "context_compaction", "compaction_trigger"}
# Refusals of what was sent. Any other failed request is the provider's.
ABOUT_THE_REQUEST = {"context_window_exceeded", "bad_request", "invalid_prompt", "cyber_policy", "bio_policy",
                     "misalignment_policy_violation"}
BROKEN_OFF = ("stream disconnected", "request timed out", "error sending request", "Failed to refresh token")     # how Codex words a service out of reach


def safe(text) -> str:
    """Text of Codex's own for the records: without anything that could be a key, a token or an address."""
    text = re.sub(r"\S+@\S+", "[left out]", str(text))
    return re.sub(r"[\w+/=~.-]{32,}", "[left out]", text)


def reset_time(limits: dict | None) -> str | None:
    """When a used-up limit of the plan starts anew: the latest one that is used up."""
    windows = [w for w in (limits or {}).values() if isinstance(w, dict) and isinstance(w.get("resets_at"), (int, float))]
    full = [w["resets_at"] for w in windows if (w.get("used_percent") or 0) >= 100]
    return datetime.fromtimestamp(max(full), timezone.utc).strftime("%Y-%m-%d %H:%M UTC") if full else None


class Record:
    """Codex's record of the session, read as it grows. It also names the account, so nothing is
    taken from it but what is named here."""

    def __init__(self, home: Path):
        self.home, self.file, self.rest = home, None, b""
        self.given: list[dict] = []                    # what the model was given before its first reply, until that is `checked`
        self.checked = False
        self.settings: dict | None = None              # model, effort and permissions, as Codex took them
        self.replies = self.asked = self.asked_last = self.shortened = 0
        self.usage: Counter = Counter()
        self.limits: dict | None = None
        self.cause = ""                                # why the last request failed
        self.foreign = ""                              # content that should not be there
        self._asked_before = 0

    def read(self) -> None:
        if self.file is None:
            files = sorted(self.home.glob("sessions/*/*/*/rollout-*.jsonl"))
            if not files:
                return
            if len(files) > 1:
                self.foreign = "a second conversation"
            self.file = open(files[0], "rb")
        *lines, self.rest = (self.rest + self.file.read()).split(b"\n")
        for line in lines:
            try:
                entry = json.loads(line)
                self._take(entry.get("type"), entry.get("payload") or {})
            except (ValueError, AttributeError, TypeError):
                self.foreign = self.foreign or "a line that cannot be read"

    def close(self) -> None:
        if self.file is not None:
            self.file.close()

    def _take(self, kind: str, body: dict) -> None:
        if kind == "response_item":
            what, role = body.get("type"), body.get("role")
            if what == "additional_tools" or what == "message" and role != "assistant":
                item = {k: body.get(k) for k in ("type", "role", "tools", "content")}
                if not self.checked and not self.replies:
                    self.given.append(item)
                elif item not in self.given:           # it may be given again after the conversation was shortened
                    self.foreign = self.foreign or f"a text or tool given to the model later on ({what}, {role})"[:200]
            elif what == "function_call":
                self.asked += 1
            elif what != "message" and what not in ORDINARY:
                self.foreign = self.foreign or str(what)[:80]
        elif kind == "turn_context":
            self.settings = {k: body.get(k) for k in ("model", "effort", "approval_policy", "cwd")}
        elif kind == "token_usage_record":
            u = body["usage"]
            cached, written = u.get("cached_input_tokens") or 0, u.get("cache_write_input_tokens") or 0
            self.usage.update(input_tokens=u["input_tokens"] - cached - written, cache_read_input_tokens=cached,
                              cache_creation_input_tokens=written, output_tokens=u["output_tokens"],
                              reasoning_output_tokens=u.get("reasoning_output_tokens") or 0)      # a part of the output
            self.replies += 1
            self.asked_last, self._asked_before = self.asked - self._asked_before, self.asked
        elif kind == "compacted":
            self.shortened += 1
        elif kind == "event_msg" and body.get("type") == "token_count" and isinstance(body.get("rate_limits"), dict):
            windows = {k: body["rate_limits"].get(k) for k in ("primary", "secondary")}
            if any(windows.values()):
                self.limits = {k: {f: w.get(f) for f in ("used_percent", "window_minutes", "resets_at")}
                               for k, w in windows.items() if isinstance(w, dict)}
        elif kind == "event_msg" and body.get("type") == "task_complete" and isinstance(body.get("error"), dict):
            info = body["error"].get("codex_error_info")
            self.cause = str(next(iter(info), "") if isinstance(info, dict) else info or "")


def _family(root: int) -> set[int]:
    """The processes that `root` and those it started have started. Codex puts the tool server into a
    process group of its own, and the tool server puts each sandbox into a session of its own."""
    above, found = {}, {root}
    for entry in os.scandir("/proc"):
        if entry.name.isdigit():
            with contextlib.suppress(OSError, ValueError, IndexError):
                state, parent, _, session = Path(entry.path, "stat").read_text().rpartition(")")[2].split()[:4]
                if state != "Z":
                    above[int(entry.name)] = int(parent)
                    if int(session) == root:
                        found.add(int(entry.name))
    while more := {pid for pid, parent in above.items() if parent in found and pid not in found}:
        found |= more
    return found & above.keys()


def end_all(proc: subprocess.Popen) -> None:
    """Kill the session's processes. They are halted first, one generation after the other, so that none
    can start another or leave its place in the family meanwhile."""
    if proc.returncode is not None:
        return
    halted: set[int] = set()
    while new := _family(proc.pid) - halted:
        for pid in new:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, signal.SIGSTOP)
        halted |= new
    for pid in halted:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(pid, signal.SIGKILL)
    _kill_group(proc)


def _content(item: dict) -> list[dict]:
    """A tool's reply in the shape the transcripts have."""
    out = []
    for block in (item.get("result") or {}).get("content") or []:
        if block.get("type") == "image":
            out.append({"type": "image", "source": {"type": "base64", "media_type": block.get("mimeType"), "data": block.get("data")}})
        else:
            out.append({"type": "text", "text": str(block.get("text"))})
    if item.get("error"):
        out.append({"type": "text", "text": safe((item["error"] or {}).get("message"))})
    return out


def run_session(api: Codex, model: str, effort: str, role_text: str, prompt: str, server: dict, tools: list, work: Path,
                private: Path, path: Path, session: Session, pictures: list, turns: int, budget: Budget, startup: float,
                clock: float, cancel) -> tuple[str, str, int | None]:
    """How the session ended, the detail and Codex's exit status. `api.wait_turn` was called before."""
    proc, record, waiting_turn = None, None, True
    ended, detail, lost, final, final_at = "error", "", False, None, None
    names = {t.name for t in tools}
    open_calls: set[str] = set()
    answered = 0
    since, failed = time.monotonic(), False              # the wait for the model's reply, and whether a try of it failed

    def turn_over() -> None:
        nonlocal waiting_turn
        if waiting_turn:
            waiting_turn = False
            api.started()

    def emit(event: dict) -> None:
        kept = without_pictures(event, pictures)
        transcript.write(json.dumps(kept, ensure_ascii=False) + "\n")
        transcript.flush()
        session.take(kept)

    def gate(must: bool) -> str | None:
        """Once Codex has recorded what the model is given: None when it is right, else what is wrong."""
        until = time.monotonic() + RECORD_SECONDS
        while not (record.settings and {i["role"] for i in record.given} >= {"developer", "user"}):
            if not must:
                return None
            if time.monotonic() > until:
                return "the session began to work before Codex recorded what it was given"
            time.sleep(0.02)
            record.read()
        problems = unlike(record.given, tools, role_text, prompt)
        want = {"model": model, "effort": effort, "approval_policy": "never", "cwd": str(work)}
        problems += [f"its {k} is {str(v)[:80]!r}" for k, v in record.settings.items() if v != want[k]]
        if problems:
            api.stopped = api.stopped or f"a session was not given exactly our tools and texts: {'; '.join(problems)}"[:1000]
            return "; ".join(problems)[:1000]
        record.checked = True
        session.init = {"type": "system", "subtype": "init", "model": model, "effort": effort, "provider": api.provider,
                        "tools": [PREFIX + t.name for t in tools], "mcp_servers": [{"name": SERVER_NAME, "status": "connected"}],
                        "cwd": str(work)}
        emit(session.init)
        return None

    def take(item: dict, kind: str) -> str | None:
        """Write an item down; what is wrong with it when it may not be there."""
        nonlocal answered
        what = item.get("type")
        if what == "agent_message":
            if kind == "item.completed":
                emit({"type": "assistant", "message": {"id": item.get("id"), "model": model, "content": [{"type": "text", "text": str(item.get("text"))}]}})
        elif what == "reasoning":
            if kind == "item.completed":
                emit({"type": "assistant", "message": {"id": item.get("id"), "model": model, "content": [{"type": "thinking", "thinking": str(item.get("text"))}]}})
        elif what == "error" and item.get("severity") == "warning":
            if kind == "item.completed":
                emit({"type": "system", "subtype": "warning", "text": safe(item.get("message"))[:1000]})
        elif what == "mcp_tool_call" and item.get("server") == SERVER_NAME and item.get("tool") in names:
            used = item.get("id")
            if used not in open_calls:
                open_calls.add(used)
                emit({"type": "assistant", "message": {"id": used, "model": model, "content": [
                    {"type": "tool_use", "id": used, "name": PREFIX + item["tool"], "input": item.get("arguments")}]}})
            if kind == "item.completed":
                open_calls.discard(used)
                answered += 1
                emit({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": used, "content": _content(item),
                                                               "is_error": item.get("status") != "completed"}]}})
        else:
            label = " ".join(str(item[k]) for k in ("type", "server", "tool") if item.get(k))
            return f"{label}: {safe(item.get('message') or '')}".strip(": ")[:300]
        return None

    try:
        transcript = open(os.open(path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600), "w", encoding="utf-8")
    except OSError:
        turn_over()
        raise
    try:
        api.check()
        home = make_home(api, private, model, effort, role_text, server, sorted(names), startup, budget.max_minutes)
        record = Record(home)
        env = environment(home)
        if api.stand_in:                                 # so that even a made-up login is renewed on this machine only
            env["CODEX_REFRESH_TOKEN_URL_OVERRIDE"] = api.stand_in.url + "/oauth/token"
        cmd = [api.command, "exec", "--json", "--skip-git-repo-check", "--strict-config", "--", prompt]
        with open(private / "codex.err", "wb") as errors:
            proc = subprocess.Popen(cmd, cwd=work, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=errors,
                                    start_new_session=True)
        lines: queue.Queue = queue.Queue()

        def listen() -> None:
            try:
                for raw in proc.stdout:
                    lines.put(raw)
            finally:
                lines.put(None)

        threading.Thread(target=listen, daemon=True).start()
        deadline = clock + budget.max_minutes * 60
        stopped, patience, shortened = True, AFTER_RESULT_SECONDS, 0      # stopped by us, unless Codex ends by itself
        while True:
            now = time.monotonic()
            record.read()
            if not session.init and (wrong := gate(must=False)):
                ended, detail = "gate_failure", wrong
                break
            if record.replies or now >= clock + TURN_SECONDS:
                turn_over()
            if record.shortened > shortened:
                shortened = record.shortened
                emit({"type": "system", "subtype": "compact_boundary", "text": "Codex shortened the conversation"})
            if record.foreign:
                ended, detail = "gate_failure", f"the session held something that is not ours: {record.foreign}"
                break
            if cancel is not None and cancel.is_set():
                detail = "the launcher was told to stop"
                break
            if final_at is not None:
                if now >= final_at + AFTER_RESULT_SECONDS:       # it has said how it ended, and lingers
                    stopped, patience = False, 0
                    break
            elif not session.init and now >= min(clock + startup, deadline):
                ended, detail = "gate_failure", f"Codex did not record what the session was given within {startup:g} seconds of starting"
                break
            elif now >= deadline:
                ended, detail = "time_limit", f"the session ran past its limit of {budget.max_minutes:g} minutes and was stopped"
                lost = not open_calls and (failed or now - since >= STALLED)
                break
            elif record.replies >= turns and record.asked_last and not open_calls and answered >= record.asked:
                ended, detail = "turn_limit", "the session reached its limit of turns"
                break
            try:
                raw = lines.get(timeout=POLL_SECONDS if session.init else 0.02)       # the gate: before the first reply comes
            except queue.Empty:
                continue
            if raw is None:
                stopped = False
                break
            try:
                event = json.loads(raw)
                kind = event["type"]
            except (ValueError, KeyError, TypeError):
                session.unparsed += 1
                continue
            if kind.startswith("item."):
                item = event.get("item") or {}
                # a warning of Codex's own can come before the model is given anything
                if not session.init and item.get("type") != "error" and (wrong := gate(must=True)):
                    ended, detail = "gate_failure", wrong
                    break
                if wrong := take(item, kind):
                    if "model rerouted" in wrong:
                        ended, detail, lost = "error", f"the service answered with another model ({wrong})", True
                    else:
                        ended, detail = "gate_failure", f"the session used something that is not one of our tools: {wrong}"
                    break
                since, failed = time.monotonic(), False
            elif kind == "error":                        # a try that failed; Codex says so and tries again
                failed = True
                emit({"type": "system", "subtype": "api_retry", "text": safe(event.get("message"))[:1000]})
            elif kind in ("turn.completed", "turn.failed"):
                final, final_at = event, time.monotonic()
            elif kind not in ("thread.started", "turn.started"):
                ended, detail = "gate_failure", f"an event of an unknown kind: {str(kind)[:80]}"
                break
        if stopped:
            end_all(proc)
        else:
            _ended(proc.pid, patience)
        record.read()                                    # what it recorded until its end counts too
        if ended != "gate_failure" and record.foreign:
            ended, detail = "gate_failure", f"the session held something that is not ours: {record.foreign}"
        elif not stopped:
            if final is None:
                detail = "Codex ended without a result"
            elif final["type"] == "turn.failed":
                said = safe((final.get("error") or {}).get("message"))[:400]
                lost = record.cause not in ABOUT_THE_REQUEST
                if record.cause in ("", "other") and not said.startswith(BROKEN_OFF):
                    lost = None                          # Codex puts a refused request there too, so nobody can tell
                if record.cause == "usage_limit_exceeded":
                    again = reset_time(record.limits)
                    detail = "the plan's usage limit was reached" + (f"; it resets at {again}" if again else "")
                else:
                    detail = f"the request failed ({record.cause or 'no reason given'})"
                detail += ". Codex: " + said
            elif not session.init:
                ended, detail = "gate_failure", "Codex did not record what the session was given"
            elif record.replies > turns:                 # it answered once more before we saw that it was at its limit
                ended, detail = "turn_limit", "the session reached its limit of turns"
            else:
                ended = "finished"
        if ended == "finished" and api.stand_in is not None:
            asked = api.stand_in.requests
            wrong = unlike_request(asked[0], tools, role_text, prompt, model, effort) if asked else ["there was no request"]
            if wrong:
                ended, detail = "gate_failure", "; ".join(wrong)[:1000]
        if lost:
            api.stopped = api.stopped or detail
    finally:
        try:
            if proc is not None:
                end_all(proc)
        finally:
            turn_over()
            if record is not None:
                record.close()
            with contextlib.suppress(OSError):
                tail = (private / "codex.err").read_bytes()[-MAX_STDERR_TAIL:].decode("utf-8", "replace")
                (private / "stderr.log").write_text(safe(tail))
            usage = dict(record.usage) if record is not None else {}
            subtype = {"finished": "success", "turn_limit": "error_max_turns"}.get(ended, "error")
            emit({"type": "result", "subtype": subtype, "is_error": ended != "finished", "num_turns": record.replies if record else 0,
                  "total_cost_usd": None, "credits": credits(model, usage), "usage": usage, "lost_to_provider": lost,
                  "plan_limits": record.limits if record else None, "result": session.final_text()})
            transcript.close()
    return ended, detail, proc.returncode
