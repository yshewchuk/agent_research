"""What an instance's configuration says about agent runs: the budget (config/budgets.yaml)
and how the agent process is started (config/agents.yaml). Both files are optional, key by
key: an instance made before a key existed gets the default."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar
from urllib.parse import urlsplit

import yaml

from ..config import ConfigError, Instance
from ..confirmation import CONFIRMED, STRENGTH
from ..instance import REPO_ROOT, TEMPLATES
from ..series import MORE
from ..sources import ENGINE
from . import AgentError

PLACEHOLDER = "REPLACE_WITH"
MODEL_KEYS = {"finder": "signal_finder", "developer": "strategy_developer", "evaluator": "strategy_evaluator",
              "session_reviewer": "session_reviewer"}
PROVIDERS = ("claude", "openrouter", "openai-compatible", "codex")
HOST = re.compile(r"[a-z0-9][a-z0-9.-]*(/[a-z0-9][a-z0-9._-]*)?")      # a provider slug of OpenRouter, or one endpoint of it
AUTH_MODES = ("login", "api_key")
WEB_TOOLS_FROM = ("claude", ENGINE)       # whose tools a session with web access gets
# what `developer_features` can name: a line of config/research.yaml, as it reads for a session with it and for one without
FEATURES = {"backtest_details": (True, False), "backtest_time_shift": (True, False), "strategy_signals": (STRENGTH, CONFIRMED),
            "strength_shown": (True, False), MORE: (True, False), "reply_reports": (True, False)}
FINDER_FEATURES = {"held_up_shown": (True, False), MORE: (True, False), "reply_reports": (True, False)}           # and `finder_features`
EFFORTS = ("low", "medium", "high", "xhigh", "max")     # what `claude --effort` takes
DEFAULT_EFFORT = "medium"
DEFAULT_WORK_DIR = "/var/tmp/agent-work"
# Sites where this repository or a copy of it could be found, and those that show the code of others
CODE_SITES = ("github.com", "githubusercontent.com", "github.io", "github.dev", "githack.com", "jsdelivr.net", "deepwiki.com",
              "sourcegraph.com", "gitlab.com", "gitlab.io", "bitbucket.org", "bitbucket.io", "codeberg.org", "codeberg.page",
              "sourceforge.net", "sr.ht", "gitee.com", "softwareheritage.org")
SITE = re.compile(r"(?!-)[a-z0-9-]+(\.[a-z0-9-]+)+")


def _mapping(inst: Instance, name: str) -> dict:
    f = inst.config_dir / f"{name}.yaml"
    if not f.is_file():
        return {}
    data = yaml.safe_load(f.read_text()) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{f} must hold a mapping")
    return data


def _number(section: dict, key: str, default, kind, minimum, where: str):
    value = section.get(key)
    if value is None or value == "":
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < minimum:
        raise ConfigError(f"{where}: {key} must be a number of at least {minimum}")
    return kind(value)


def _shares(section: dict, keys, where: str) -> dict[str, float]:
    """Those of the keys that are set, each a share of the sessions."""
    found = {key: share for key in keys if (share := _number(section, key, None, float, 0, where)) is not None}
    for key, share in found.items():
        if not share <= 1:                       # NaN too
            raise ConfigError(f"{where}: {key} must be a number from 0 to 1")
    return found


@dataclass(frozen=True)
class Budget:
    """Limits for one agent run. The tool server enforces the first two from the ledger's
    counts, and closes its tools for new work after `max_minutes` (session_time.py); the launcher
    enforces the rest on the agent process, which it stops after `session_minutes`."""
    max_tool_calls: int = 400
    max_trials: int = 300
    max_turns: int = 150
    max_minutes: float = 90.0
    max_usd: float | None = None
    minutes_to_hand_in: float = 15.0

    @property
    def session_minutes(self) -> float:
        return self.max_minutes + self.minutes_to_hand_in

    def ran_out(self) -> str:
        more = f" and the {self.minutes_to_hand_in:g} more to hand in" if self.minutes_to_hand_in else ""
        return f"the session ran past its limit of {self.max_minutes:g} minutes{more} and was stopped"

    def as_dict(self) -> dict:
        return {"max_tool_calls": self.max_tool_calls, "max_trials": self.max_trials, "max_turns": self.max_turns,
                "max_minutes": self.max_minutes, "max_usd": self.max_usd, "minutes_to_hand_in": self.minutes_to_hand_in}


def load_budget(inst: Instance) -> Budget:
    per_run = _mapping(inst, "budgets").get("per_run") or {}
    where = "config/budgets.yaml per_run"
    if not isinstance(per_run, dict):
        raise ConfigError(f"{where} must hold a mapping")
    d = Budget()
    return Budget(
        max_tool_calls=_number(per_run, "max_tool_calls", d.max_tool_calls, int, 1, where),
        max_trials=_number(per_run, "max_trials", d.max_trials, int, 1, where),
        max_turns=_number(per_run, "max_turns", d.max_turns, int, 1, where),
        max_minutes=_number(per_run, "max_minutes", d.max_minutes, float, 0.01, where),
        max_usd=_number(per_run, "max_usd", None, float, 0.01, where),
        minutes_to_hand_in=_number(per_run, "minutes_to_hand_in", d.minutes_to_hand_in, float, 0, where),
    )


def model_for(inst: Instance, role: str, override: str | None = None) -> str:
    """The model an agent of this role runs on: `override`, or `models.<key>` in config/budgets.yaml."""
    if override:
        return override
    key = MODEL_KEYS.get(role)
    if key is None:
        raise AgentError(f"no model key is defined for role {role!r}")
    models = _mapping(inst, "budgets").get("models") or {}
    value = str(models.get(key) or "").strip() if isinstance(models, dict) else ""
    if not value or value.startswith(PLACEHOLDER):
        raise AgentError(f"no model is set for the {role}: set models.{key} in "
                         f"{inst.config_dir / 'budgets.yaml'} or pass --model")
    return value


def check_effort(value, where: str) -> str:
    if value not in EFFORTS:
        raise AgentError(f"{where}: effort must be one of: {', '.join(EFFORTS)}, not {value!r}")
    return value


def effort_for(inst: Instance, role: str, override: str | None = None) -> str:
    """The effort level of an agent of this role: `override`, or `efforts.<key>` in
    config/budgets.yaml, or medium where the instance says nothing."""
    if override:
        return check_effort(override, "--effort")
    where = f"{inst.config_dir / 'budgets.yaml'}"
    efforts = _mapping(inst, "budgets").get("efforts") or {}
    if not isinstance(efforts, dict):
        raise ConfigError(f"{where}: efforts must hold a mapping")
    key = MODEL_KEYS[role]
    value = efforts.get(key)
    if value is None or value == "":
        return DEFAULT_EFFORT
    return check_effort(value, f"{where} efforts.{key}")


def session_effort(api, inst: Instance, role: str, override: str | None = None) -> str | None:
    """As `effort_for`, or None with a provider (`api`; None: Claude Code) whose sessions take no effort level."""
    return None if api is not None and not api.takes_effort else effort_for(inst, role, override)


@dataclass(frozen=True)
class AgentsConfig:
    work_dir: Path = Path(DEFAULT_WORK_DIR)      # parent of each run's empty working directory
    auth: str = "login"                          # login: the machine's Claude Code login; api_key: ANTHROPIC_API_KEY from .env
    command: str = "claude"                      # the Claude Code executable
    startup_seconds: float = 120.0               # how long the session may take to report what it was given
    provider_patience_minutes: float = 15.0      # how long a session of Claude Code keeps trying to reach the provider (`patience` in launcher.py)
    parallel: int = 3                            # agents a trial runs at once
    provider: str = "claude"
    fresh_eyes_share: float = 0.0                # share of finder sessions that do not see earlier work (fresh_eyes.py)
    web_access_share: float = 0.0                # share of finder sessions that can read the web (web_access.py)
    web_access_developers: bool | float = False  # whether every developer session can, or the share that can, drawn alike
    developer_features: dict[str, float] = field(default_factory=dict)      # {one of FEATURES: the share of developer sessions with it} (features.py)
    finder_features: dict[str, float] = field(default_factory=dict)         # the same for finder sessions, of FINDER_FEATURES
    web_tools: str = "claude"                    # claude: Claude Code's own two; engine: search_web and read_page (tools/web.py)
    web_searches: int = 20                       # how many searches a session has with the engine's own tools,
    web_pages: int = 30                          # and how many pages
    blocked_domains: tuple[str, ...] = CODE_SITES       # sites that no session can read or find, with all below them


def check_provider(value: str) -> str:
    if value not in PROVIDERS:
        raise AgentError(f"provider must be one of: {', '.join(PROVIDERS)}")
    return value


def require_claude(config: AgentsConfig) -> None:
    if config.provider != "claude":
        raise AgentError("other providers are only allowed on markets made by agent bench")


@dataclass(frozen=True)
class BenchAPI:
    """Kept only by the bench, outside the instances copied for tool servers."""
    provider: str
    base_url: str
    key: str = field(repr=False)
    images: bool = False
    hosts: tuple[str, ...] = ()      # OpenRouter hosts a request may go to, the preferred one first; none named: OpenRouter picks one
    takes_effort: ClassVar[bool] = False
    stopped: ClassVar[None] = None   # a provider that sets this has no further session started, and it says why

    def prepare(self, *args, **options) -> None:
        """Codex has a dry run here (codex.py)."""

    def check_model(self, model: str, effort: str | None = None) -> None:
        if self.provider == "openrouter":
            # Routing aliases, presets and :online can change the model or add tools.
            if (model.startswith("openrouter/")
                    or not re.fullmatch(r"[\w.-]+/[\w.-]+(:free)?", model)):
                raise AgentError("use a fixed OpenRouter model id (author/model or author/model:free)")

    @classmethod
    def load(cls, inst: Instance, provider: str, setup: Path | None) -> BenchAPI:
        from ..config import parse_env_file

        if provider == "codex":
            from .codex import Codex
            return Codex.load(inst)
        api = _mapping(inst, "agents").get("api", {})
        if not isinstance(api, dict):
            raise ConfigError("config/agents.yaml api must be a mapping")
        router = provider == "openrouter"
        url = api.get("base_url") or ("https://openrouter.ai/api/v1" if router else "")
        name = api.get("key_env") or ("OPENROUTER_API_KEY" if router else "OPENAI_API_KEY")
        images, hosts = api.get("images", False), api.get("hosts")
        if not isinstance(images, bool):
            raise ConfigError("api.images must be true or false")
        if hosts is not None:
            if not router:
                raise ConfigError("api.hosts goes with provider openrouter")
            if (not isinstance(hosts, list) or not hosts or not all(isinstance(h, str) and HOST.fullmatch(h) for h in hosts)
                    or len(set(hosts)) < len(hosts)):
                raise ConfigError("api.hosts must be a list of different OpenRouter provider slugs, such as "
                                  "[deepinfra, novita/fp8]; leave it out to name none")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name):
            raise ConfigError("api.key_env must name an environment variable")
        parsed = urlsplit(url if isinstance(url, str) else "")
        local = parsed.scheme == "http" and parsed.hostname in ("localhost", "127.0.0.1", "::1")
        if (not parsed.hostname or parsed.username is not None or parsed.query or parsed.fragment
                or not (local or parsed.scheme == "https")):
            raise ConfigError("set api.base_url to an HTTPS API root (HTTP only on loopback)")
        host = parsed.hostname.rstrip(".")
        if not router and (host == "openrouter.ai" or host.endswith(".openrouter.ai")):
            raise ConfigError("use provider openrouter for OpenRouter")
        key = parse_env_file(setup / ".env").get(name) if setup else None
        if not key:
            raise AgentError(f"set {name} in the set-up's .env and pass --setup DIR")
        return cls(provider, url.rstrip("/"), key, images, tuple(hosts or ()))


def load_agents_config(inst: Instance) -> AgentsConfig:
    m = _mapping(inst, "agents")
    where = "config/agents.yaml"
    d = AgentsConfig()
    work = Path(str(m.get("work_dir") or d.work_dir)).expanduser()
    if not work.is_absolute():
        raise ConfigError(f"{where}: work_dir must be an absolute path")
    auth = str(m.get("auth") or d.auth)
    if auth not in AUTH_MODES:
        raise ConfigError(f"{where}: auth must be one of: {', '.join(AUTH_MODES)}")
    command = str(m.get("command") or d.command).strip()
    shares = _shares(m, ("fresh_eyes_share", "web_access_share"), where)
    drawn = {}
    for block, known in (("developer_features", FEATURES), ("finder_features", FINDER_FEATURES)):
        given = {} if m.get(block) is None else m[block]
        if not isinstance(given, dict) or set(given) - set(known):
            raise ConfigError(f"{where}: {block} must hold `name: share` lines with these names: {', '.join(known)}")
        drawn[block] = _shares(given, known, f"{where} {block}")
    developers = d.web_access_developers if m.get("web_access_developers") is None else m["web_access_developers"]
    if not isinstance(developers, (bool, int, float)) or not 0 <= developers <= 1:
        raise ConfigError(f"{where}: web_access_developers must be true, false or a number from 0 to 1")
    web_tools = d.web_tools if m.get("web_tools") is None else m["web_tools"]
    if web_tools not in WEB_TOOLS_FROM:
        raise ConfigError(f"{where}: web_tools must be one of: {', '.join(WEB_TOOLS_FROM)}")
    blocked = d.blocked_domains if m.get("blocked_domains") is None else m["blocked_domains"]
    if not isinstance(blocked, (list, tuple)) or not all(isinstance(s, str) and SITE.fullmatch(s) for s in blocked):
        raise ConfigError(f"{where}: blocked_domains must be a list of site names in small letters, such as [github.com, gitlab.com]; "
                          "every address below them is closed too")
    return AgentsConfig(provider=check_provider(m.get("provider", d.provider)), work_dir=work, auth=auth, command=command,
                        startup_seconds=_number(m, "startup_seconds", d.startup_seconds, float, 1, where),
                        provider_patience_minutes=_number(m, "provider_patience_minutes", d.provider_patience_minutes, float, 1, where),
                        parallel=_number(m, "parallel", d.parallel, int, 1, where), web_tools=web_tools,
                        web_access_developers=developers if isinstance(developers, bool) else float(developers),
                        web_searches=_number(m, "web_searches", d.web_searches, int, 1, where),
                        web_pages=_number(m, "web_pages", d.web_pages, int, 1, where),
                        blocked_domains=tuple(dict.fromkeys(blocked)), **drawn, **shares)


def inside(path: Path, parent: Path) -> bool:
    path, parent = path.resolve(), parent.resolve()
    return path == parent or parent in path.parents


def check_outside(path: Path, inst: Instance | None, what: str) -> Path:
    """`path`, resolved, after checking it lies neither in the repository nor in the instance."""
    path = path.expanduser().resolve()
    if inside(path, REPO_ROOT):
        raise AgentError(f"{what} must be outside the repository: {path}")
    if inst is not None and inside(path, inst.path):
        raise AgentError(f"{what} must be outside the instance directory: {path}")
    return path


def instance_text(inst: Instance, folder: str, name: str) -> tuple[Path, str]:
    """A role or assignment text: the instance's own copy, or the template when the instance
    was made before these texts existed. Returns the file it came from and its text."""
    for f in (inst.path / folder / name, TEMPLATES / folder / name):
        if f.is_file():
            return f, f.read_text(encoding="utf-8")
    raise AgentError(f"there is no {folder}/{name} in the instance or in the templates")
