"""OpenAI's Codex CLI as a provider of the bench, on the owner's ChatGPT subscription (docs/bench.md).

Codex is a coding agent with a shell, a file editor, web search, skills, plugins, memories and more.
A session here gets none of it: the engine writes its whole configuration into a private folder that is
Codex's home for that one session, and that folder holds a link to the login and nothing else of the
owner's. That this works is not assumed. Before the sessions of a benchmark start, a dry run with the
same configuration, a made-up login and a stand-in for the model on this machine catches the first
request, and it must hold our tools, our role text and our prompt and nothing else (`unlike`). Each
session is then held to the same from Codex's own record of it (codex_session.py).

All of this was read and tried on the versions in TESTED. Another one is refused: a new version
can bring a new tool or a new place that settings come from."""
from __future__ import annotations

import base64
import fcntl
import json
import os
import re
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

from ..config import ConfigError, Instance
from . import SERVER_NAME, AgentError
from .settings import _mapping, check_outside, effort_for, inside, load_agents_config, load_budget, model_for

TESTED = ("0.180.0",)
SYSTEM_SETTINGS = Path("/etc/codex")       # read by every session, whatever its home: settings, requirements, skills
AT_ONCE = 3                                # sessions on one login; docs/bench.md says why no more
# Codex adds these whenever a session has an MCP server, and no setting takes them away. Our server has no resources.
RESOURCE_TOOLS = ("list_mcp_resource_templates", "list_mcp_resources", "read_mcp_resource")
OFF = ("apps", "browser_use", "computer_use", "enable_request_compression", "goals", "hooks", "image_generation", "plugins",
       "remote_plugin", "shell_snapshot", "shell_tool", "sleep_tool", "statsig_gates", "tool_suggest", "unified_exec", "view_image")
# Limits on a value that Codex takes out of a tool's schema before it sends it. The tool server still holds to them.
NOT_SENT = ("default", "exclusiveMinimum", "maxItems", "maxLength", "maximum", "minItems", "minLength", "minimum", "pattern")
REQUEST_KEYS = {"client_metadata", "include", "input", "model", "parallel_tool_calls", "prompt_cache_key", "reasoning", "store",
                "stream", "text", "tool_choice"}
# Credits for a million tokens (fresh input, cached input, output): learn.chatgpt.com/docs/pricing on 2026-12-27.
# Reasoning is output. A plan includes an allowance of these; they are not dollars.
CREDITS = {
    "gpt-6.3-astra": (200, 10, 1000), "gpt-6.2-astra": (200, 10, 1000), "gpt-6-astra": (250, 25, 1250),
    "gpt-6.2-sol": (50, 2.5, 250), "gpt-6.1-sol": (50, 2.5, 250), "gpt-6-sol": (50, 5, 250),
    "gpt-6.1-terra": (25, 1.25, 125), "gpt-6-luna": (2.5, 0.25, 12.5),
    "gpt-5.6-sol": (125, 12.5, 750), "gpt-5.6-terra": (50, 5, 300), "gpt-5.6-luna": (5, 0.5, 30),
}

_logins: dict[Path, int] = {}              # the login folders this process holds, each with its lock
_stops: dict[Path, str] = {}
_starting = threading.Lock()


def credits(model: str, usage: dict) -> float | None:
    """What a session used, at the published rates; None for a model without one."""
    if model not in CREDITS:
        return None
    fresh, cached, output = CREDITS[model]
    return round(((usage.get("input_tokens", 0) + usage.get("cache_creation_input_tokens", 0)) * fresh
                  + usage.get("cache_read_input_tokens", 0) * cached + usage.get("output_tokens", 0) * output) / 1e6, 4)


# ---------- what a session is given ----------

def environment(home: Path) -> dict[str, str]:
    """All of it. Codex finds its settings through CODEX_HOME, and a user's skills through HOME."""
    return {"PATH": os.environ.get("PATH") or "/usr/local/bin:/usr/bin:/bin", "LANG": os.environ.get("LANG") or "C.UTF-8",
            "HOME": str(home), "CODEX_HOME": str(home)}


def _toml(value) -> str:
    if isinstance(value, list):
        return "[" + ", ".join(_toml(v) for v in value) + "]"
    return json.dumps(value, ensure_ascii=False)         # a string, number or true/false reads the same in both


def configuration(home: Path, model: str, effort: str, server: dict, tools: list[str], startup: float, minutes: float,
                  stand_in: str | None = None) -> str:
    """The session's config.toml. `stand_in`: the address of the dry run's model."""
    top = {
        "model": model, "model_reasoning_effort": effort, "model_catalog_json": str(home / "models.json"),
        "model_instructions_file": str(home / "role.md"), "web_search": "disabled",
        "approval_policy": "never", "sandbox_mode": "read-only", "cli_auth_credentials_store": "file",
        "check_for_update_on_startup": False, "project_doc_max_bytes": 0, "project_root_markers": [],
        "include_environment_context": False, "include_apps_instructions": False, "include_permissions_instructions": False,
        **({"openai_base_url": stand_in + "/v1", "chatgpt_base_url": stand_in + "/backend-api"} if stand_in else {})}
    tables = {
        "analytics": {"enabled": False}, "feedback": {"enabled": False}, "history": {"persistence": "none"},
        "otel": {"exporter": "none", "trace_exporter": "none", "metrics_exporter": "none"},
        "features": dict.fromkeys(OFF, False), "agents": {"enabled": False},
        "tools.experimental_request_user_input": {"enabled": False}, "tools.update_plan": {"enabled": False},
        "skills": {"include_instructions": False}, "skills.bundled": {"enabled": False},
        f"mcp_servers.{SERVER_NAME}": {
            "command": server["command"], "args": server["args"], "required": True, "enabled_tools": tools,
            "default_tools_approval_mode": "approve", "startup_timeout_sec": int(startup) + 1,
            "tool_timeout_sec": int(minutes * 60) + 60,             # a tool may take as long as the session has
            "tool_input_schema_max_bytes": 1_000_000},               # a longer schema would lose its descriptions
        f"mcp_servers.{SERVER_NAME}.env": server["env"]}
    lines = [f"{k} = {_toml(v)}" for k, v in top.items()]
    for name, table in tables.items():
        lines += ["", f"[{name}]", *(f"{k} = {_toml(v)}" for k, v in table.items())]
    return "\n".join(lines) + "\n"


def without_its_own(entry: dict) -> dict:
    """A model's entry in Codex's list of models, without the tools and texts Codex gives that model."""
    return dict(entry, shell_type="disabled", apply_patch_tool_type=None, supports_search_tool=False, tool_mode="direct",
                experimental_supported_tools=[], model_messages=None,
                truncation_policy={"mode": "tokens", "limit": 1_000_000})       # our tools keep their replies short themselves


def _private(path: Path, text: str) -> None:
    with open(os.open(path, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600), "w", encoding="utf-8") as fh:
        fh.write(text)


def make_home(provider: Codex, folder: Path, model: str, effort: str, role_text: str, server: dict, tools: list[str],
              startup: float, minutes: float) -> Path:
    home = folder / "codex"
    home.mkdir(mode=0o700)
    _private(home / "models.json", json.dumps({"models": [without_its_own(provider.models[model])]}))
    _private(home / "role.md", role_text)
    _private(home / "config.toml", configuration(home, model, effort, server, tools, startup, minutes,
                                                 provider.stand_in.url if provider.stand_in else None))
    if provider.stand_in:
        _private(home / "auth.json", made_up_login())
    else:
        # Codex renews the login now and then, and writes the new one where the link leads
        os.symlink(provider.home / "auth.json", home / "auth.json")
    return home


# ---------- was it given that and nothing else? ----------

def _plain(schema):
    """A schema without the limits Codex does not send, and without the empty list of fields it adds to an object that names none."""
    if isinstance(schema, dict):
        return {k: _plain(v) if k != "properties" else {n: _plain(p) for n, p in v.items()}
                for k, v in schema.items() if k not in NOT_SENT and (k, v) != ("properties", {})}
    return [_plain(v) for v in schema] if isinstance(schema, list) else schema


def unlike(items: list, tools: list, role_text: str, prompt: str) -> list[str]:
    """How what a session was given (the items of a request, or of Codex's record) differs from the
    role's `tools`, the role text and the prompt. Empty when that is all there is, and all is there."""
    problems, offered, texts = [], {}, {"developer": [], "user": []}
    for item in items:
        kind, role = item.get("type"), item.get("role")
        if kind == "additional_tools":
            for space in item.get("tools") or []:
                name = space.get("name")
                if space.get("type") != "namespace" or name not in ("functions", f"mcp__{SERVER_NAME}"):
                    problems.append(f"unexpected tools: {str(space.get('type'))[:40]} {str(name)[:80]}")
                    continue
                if name != "functions" and space.get("description") != f"Tools in the {name} namespace.":
                    problems.append("a text of its own before the tools")
                for tool in space.get("tools") or []:
                    label = str(tool.get("name")) if name == "functions" else f"{name}__{tool.get('name')}"
                    if label in offered or tool.get("type") != "function":
                        problems.append(f"unexpected tool: {str(tool.get('type'))[:40]} {label[:80]}")
                    offered[label] = tool
        elif kind == "message" and role in texts:
            texts[role] += [c.get("text") if c.get("type") == "input_text" else f"[{c.get('type')}]" for c in item.get("content") or []]
        else:
            problems.append(f"unexpected content: {str(kind)[:40]} {str(role or '')[:40]}".rstrip())
    ours = {f"mcp__{SERVER_NAME}__{t.name}": t for t in tools}
    if extra := sorted(set(offered) - set(ours) - set(RESOURCE_TOOLS)):
        problems.append("unexpected tool(s): " + ", ".join(extra)[:400])
    if missing := sorted((set(ours) | set(RESOURCE_TOOLS)) - set(offered)):
        problems.append("missing tool(s): " + ", ".join(missing))
    for name in sorted(set(ours) & set(offered)):
        if offered[name].get("description") != ours[name].description:
            problems.append(f"{name} has another description")
        if _plain(offered[name].get("parameters")) != _plain(ours[name].input_schema):
            problems.append(f"{name} takes other fields")
    for role, text, what in (("developer", role_text, "role text"), ("user", prompt, "prompt")):
        if [t.strip() for t in texts[role]] != [text.strip()]:
            problems.append(f"the {role} texts are not exactly our {what}")
    return problems


def unlike_request(body: dict, tools: list, role_text: str, prompt: str, model: str, effort: str) -> list[str]:
    problems = unlike(body.get("input") or [], tools, role_text, prompt)
    if extra := sorted(set(body) - REQUEST_KEYS):
        problems.append("unexpected fields in the request: " + ", ".join(extra)[:200])
    if body.get("model") != model or (body.get("reasoning") or {}).get("effort") != effort:
        problems.append("another model or effort than asked for")
    return problems


# ---------- the dry run ----------

def made_up_login() -> str:
    """A login that is nobody's, for the stand-in only."""
    part = [base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=").decode() for d in (
        {"alg": "none"}, {"exp": 4102444800, "email": "nobody@example.invalid", "https://api.openai.com/auth": {
            "chatgpt_plan_type": "plus", "chatgpt_account_id": "made-up", "chatgpt_user_id": "made-up"}})]
    token = ".".join([*part, "made-up"])
    return json.dumps({"auth_mode": "chatgpt", "OPENAI_API_KEY": None, "last_refresh": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       "tokens": {"id_token": token, "access_token": token, "refresh_token": "made-up", "account_id": "made-up"}})


class StandIn:
    """A model on 127.0.0.1 that keeps the requests it gets and answers each with one word."""

    def __enter__(self) -> StandIn:
        self.requests: list[dict] = []
        stand_in = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def send(self, status: int, body: bytes = b"", kind: str = "application/json", headers: dict | None = None) -> None:
                self.send_response(status)
                for name, value in {"Content-Type": kind, "Content-Length": str(len(body)), **(headers or {})}.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self.send(426 if self.path.endswith("/responses") else 404)      # 426: no WebSocket here, send it as HTTP

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if not self.path.endswith("/responses"):
                    return self.send(404)
                try:
                    stand_in.requests.append(json.loads(body))
                except ValueError:
                    return self.send(400)
                self.send(*stand_in.reply(len(stand_in.requests)))

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        threading.Thread(target=self._server.serve_forever, args=(0.05,), daemon=True).start()
        return self

    def __exit__(self, *exc) -> None:
        self._server.shutdown()
        self._server.server_close()

    def reply(self, number: int) -> tuple:
        """The status, body and content type of the reply to a request, counted from 1."""
        return self.said([{"type": "message", "id": "m", "role": "assistant", "content": [{"type": "output_text", "text": "Done."}]}])

    @staticmethod
    def said(items: list[dict], usage: dict | None = None) -> tuple:
        events = [{"type": "response.created", "response": {"id": "r"}},
                  *({"type": "response.output_item.done", "output_index": i, "item": item} for i, item in enumerate(items)),
                  {"type": "response.completed", "response": {
                      "id": "r", "usage": usage or {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}}}]
        return 200, "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode(), "text/event-stream"


# ---------- the provider ----------

def check_login(home: Path) -> None:
    """Refuse a folder that is not a login kept for this alone. The login itself is not opened."""
    where = "codex.home in config/agents.yaml"
    if not home.is_absolute():
        raise ConfigError(f"{where} must be an absolute path")
    if ".codex" in home.resolve().parts or inside(home, Path.home() / ".codex"):
        raise AgentError(f"{where} must not be your own ~/.codex: make a folder for the benchmark and log in to it (docs/bench.md)")
    home = check_outside(home, None, where)
    if any((p / "config" / "instance.yaml").is_file() for p in (home, *home.parents)):
        raise AgentError(f"{where} must be outside every instance: {home}")
    if not home.is_dir():
        raise AgentError(f"{where}: there is no folder {home}; make it with mode 700 and log in to it (docs/bench.md)")
    login = home / "auth.json"
    if login.is_symlink() or not login.is_file():
        raise AgentError(f"{home} holds no login: run CODEX_HOME={home} codex login")
    for path in (home, login):
        about = path.stat()
        if about.st_uid != os.geteuid() or about.st_mode & 0o077:
            raise AgentError(f"others may read {path}: only you may have access to it (chmod {'700' if path == home else '600'})")


@dataclass
class Codex:
    """What stands where settings.BenchAPI does for the other providers. Kept only by the bench and by `for_own_data`."""
    home: Path                                   # holds the login, and is never a session's home
    command: str
    models: dict[str, dict] = field(repr=False)  # Codex's own list: the efforts of each model and what it is sent
    stand_in: StandIn | None = None              # set for a dry run
    own_data: bool = False                       # a run on the owner's data, which the instance allows (`for_own_data`)
    provider: ClassVar[str] = "codex"
    takes_effort: ClassVar[bool] = True

    @property
    def stopped(self) -> str | None:
        """Why no further session may start on this login, whichever set-up it is of."""
        return _stops.get(self.home)

    @stopped.setter
    def stopped(self, why: str) -> None:
        _stops[self.home] = why

    @classmethod
    def load(cls, inst: Instance) -> Codex:
        about = _mapping(inst, "agents").get("codex") or {}
        if not isinstance(about, dict) or not isinstance(about.get("home"), str) or not about["home"].strip():
            raise ConfigError("set codex.home in config/agents.yaml to the folder that holds the login (docs/bench.md)")
        home = Path(about["home"].strip()).expanduser()
        # one login has one name here, whatever links lead to it; a relative path is refused below
        given = cls(home.resolve() if home.is_absolute() else home, str(about.get("command") or "codex").strip(), {})
        given.command = os.path.abspath(given._executable())
        given.check()
        _stops.pop(given.home, None)
        with tempfile.TemporaryDirectory(prefix="research-codex-") as folder:
            listing = given._ask(Path(folder), "debug", "models", "--bundled")
            os.symlink(given.home / "auth.json", Path(folder) / "auth.json")
            said = given._ask(Path(folder), "-c", 'cli_auth_credentials_store="file"', "login", "status")
        # what it says is not repeated: it can name the account or a part of a key
        if "Logged in using ChatGPT" not in said.stderr + said.stdout:
            raise AgentError(f"{given.home} holds no login with a ChatGPT plan: run CODEX_HOME={given.home} codex login")
        try:
            given.models = {m["slug"]: m for m in json.loads(listing.stdout)["models"]}
        except (ValueError, KeyError, TypeError):
            raise AgentError("Codex did not list its models") from None
        return given

    @classmethod
    def for_own_data(cls, inst: Instance, role: str, store: str, assignment: str, model: str | None, effort: str | None, *,
                     signal_id: str | None = None, web: dict | None = None, features: dict | None = None, say=print) -> Codex:
        """For one run on this instance's own data, after the dry run. Raises unless the owner allows it here."""
        from .launcher import fill_signal, resolve_assignment

        about = _mapping(inst, "agents").get("codex")
        if not isinstance(about, dict) or about.get("own_data") is not True:
            raise AgentError("this would send texts, tables and charts made from this instance's data to OpenAI. To allow it, "
                             "set codex.own_data: true in config/agents.yaml (docs/bench.md, \"Codex on your own data\")")
        if role not in ("finder", "developer"):
            raise AgentError("only finders and developers can run on Codex")
        api = replace(cls.load(inst), own_data=True)
        api.check_model(model_for(inst, role, model), effort_for(inst, role, effort))
        source, text = resolve_assignment(inst, assignment)
        with tempfile.TemporaryDirectory(prefix="research-codex-") as folder:
            # the dry run's own ledger is empty, so the signal is looked up here
            filled = Path(folder) / source.name
            filled.write_text(fill_signal(inst, role, store, text, signal_id), encoding="utf-8")
            api.prepare(inst, role, store, filled, [model], effort, folder=Path(folder) / "dry-run", parallel=1, web=web,
                        features=features, say=say)
        return api

    def _executable(self) -> str:
        found = shutil.which(self.command, path=environment(self.home)["PATH"])
        if found is None:
            raise AgentError(f"Codex was not found ({self.command!r}); install version {TESTED[-1]} or set codex.command in config/agents.yaml")
        return found

    def _ask(self, home: Path, *args: str) -> subprocess.CompletedProcess:
        try:
            return subprocess.run([self._executable(), *args], cwd=home, env=environment(home), stdin=subprocess.DEVNULL, capture_output=True,
                                  text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            raise AgentError(f"Codex did not answer ({args[0]})") from None

    def check(self) -> None:
        """Before the dry run, and again before each session: nothing around it has changed."""
        check_login(self.home)
        if SYSTEM_SETTINGS.exists() and any(SYSTEM_SETTINGS.iterdir()):
            raise AgentError(f"{SYSTEM_SETTINGS} holds settings for Codex that every session would read: move them away first")
        with tempfile.TemporaryDirectory(prefix="research-codex-") as folder:
            found = re.search(r"\d+\.\d+\.\d+\S*", self._ask(Path(folder), "--version").stdout)
        if found is None or found[0] not in TESTED:
            raise AgentError(f"Codex {found[0] if found else '(no version)'} was not tested with this engine, which knows "
                             f"{', '.join(TESTED)}: install that one (npm install -g @openai/codex@{TESTED[-1]})")

    def check_model(self, model: str, effort: str | None = None) -> None:
        entry = self.models.get(model)
        if entry is None or not entry.get("use_responses_lite"):       # of the others Codex does not record which tools they got
            known = sorted(m for m, e in self.models.items() if e.get("use_responses_lite") and e.get("visibility") == "list")
            raise AgentError(f"Codex sessions cannot use the model {model!r}; they can use: {', '.join(known)}")
        levels = [level["effort"] for level in entry.get("supported_reasoning_levels") or []]
        if effort is not None and effort not in levels:
            raise AgentError(f"{model} has no effort level {effort!r}; it has: {', '.join(levels)}")

    def hold(self) -> None:
        """Keep the login folder for this process until it ends."""
        home = self.home.resolve()
        if home not in _logins:
            fd = os.open(home, os.O_RDONLY | os.O_DIRECTORY)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                os.close(fd)
                raise AgentError(f"another benchmark or run is using the login in {home}") from None
            _logins[home] = fd

    def prepare(self, source: Instance, role: str, store: str, assignment: str | Path, models: list[str | None], effort: str | None, *,
                folder: Path, parallel: int | None, seed: Instance | None = None, web: dict | None = None,
                features: dict | None = None, say=print) -> None:
        """The dry run of a set-up's sessions, one for each model. Raises AgentError, and then nothing starts. `web` and
        `features`: as the session itself will have them, so that the same tools and texts are checked. The stand-in calls none of them."""
        from .launcher import run_agent
        from .trial import make_trial_instance

        if (parallel or load_agents_config(source).parallel) > AT_ONCE:
            raise AgentError(f"at most {AT_ONCE} sessions at once may share one ChatGPT login: pass --parallel {AT_ONCE} or less")
        if load_budget(source).max_usd is not None:
            raise AgentError("a ChatGPT plan has no dollar limit to hold: leave per_run.max_usd in config/budgets.yaml empty for this set-up")
        self.hold()
        for model in models:
            try:
                with StandIn() as stand_in:
                    summary = run_agent(make_trial_instance(source, folder / secrets.token_hex(4), seed), role, store, assignment,
                                        model=model, effort=effort, say=lambda text: None, bench_api=replace(self, stand_in=stand_in), web=web,
                                        features=features)
            finally:
                shutil.rmtree(folder, ignore_errors=True)
            if summary["ended"] != "finished":
                raise AgentError(f"the dry run of Codex failed, so no session was started: {summary['detail'] or summary['ended']}")
            say(f"Codex dry run for the {role} with {summary['model']}: exactly our tools and texts")

    def wait_turn(self, cancel: threading.Event | None = None) -> None:
        """Sessions start one after another, each once the one before has had its first reply or a minute (`started`).
        A login that is due for renewal is then renewed by one of them, and the others read the new one.
        Started together, they would each send the same renewal, of which only the first is good."""
        while not _starting.acquire(timeout=0.25):
            if cancel is not None and cancel.is_set():
                raise AgentError("the launcher was told to stop")
        if self.stopped:                                 # while this one waited
            self.started()
            raise AgentError(self.stopped)

    @staticmethod
    def started() -> None:
        _starting.release()
