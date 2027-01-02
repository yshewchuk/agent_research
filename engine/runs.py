"""Runs: one assignment for one role, with one capped working copy that lives as long as the run.

`start_run` writes the run record and materialises the working copy (bars, splits and
dividends, with the cap applied; for the real store, only the funds of the instance's own
universe). The cap is not chosen by the caller: for the real store it is `cap_date` in
config/data.yaml, and for a disguised or noise store it is `cap_day` in the store's own
`store.json`. `end_run` deletes the working copy and closes the record.

A run is measured with what was there when it started. `start_run` checks config/research.yaml
(an unknown key or a value of the wrong kind stops it before the working copy is made) and
writes into the run record, under `measured_with`: the engine's git commit, the SHA-256 of the
store's index document and of the instance's config files, the versions of Python, numpy,
pandas and pyarrow, and the research settings themselves. Every tool call of the run then
takes the settings from the record, so editing config/research.yaml while a run is open
changes nothing for that run.

A finder run can be held back from the end of the development data (`finder_unseen_bars` in
config/research.yaml; 0, the default, turns this off). Its cap is then the store's cap moved back
by that many bars of the store's own calendar, so its working copy and every finder tool stop
there; the record keeps the store's cap as `unseen_through`. When the finder registers a signal,
the engine measures it on the bars in between (engine/tools/signals.py), which the finder never
sees. A developer run always sees through the store's cap.

A run is also given the series it may read (engine/series.py): those the instance asks for in
config/universe.yaml that the store holds and that cover the signal-test block. `start_run`
decides this once, from the store's catalogue, and writes it into the record under `series`,
with the reason for each one left out. Only the offered series are in the working copy.

With `strategy_signals: strength` in config/research.yaml a developer run works out each signal's expected
strength when it starts (engine/ranking/for_sessions.py) and keeps the strengths in its record, under
`signal_rule`. The whole session uses those.

The five-minute track is started as the store `intraday` (engine/intraday.py). Its blocks are
dates, not a count of bars: a finder run's cap is the day before `signal_test_start`, its bars
begin at `discovery_start`, and `unseen_through` is the day before `strategy_test_start`, whatever
`finder_unseen_bars` says. Developers receive both blocks, through the end of the signal test.
"""
from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import math
import os
import platform
import secrets
import shutil
import subprocess
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from . import __version__, confirmation, intraday, looked, measure, runtimes, stock_groups, stock_ranking
from .cache import Cache
from .config import ConfigError, Instance
from .curated import schema_for
from .ingest.market_days import MANIFEST_KEY as MARKET_DAYS_KEY
from .ledger import Ledger, now_utc
from .lookahead import DEFAULT_BANDS, DEFAULT_REGISTRATION_BANDS
from .outcomes import DEFAULT_MAX_HORIZON
from .own_work import OwnWork, sees_record
from .runner import JobData, Runner, RunnerConfig, runner_for
from .sandbox.fills import DEFAULT_PLACEMENT_BARS
from .sandbox.market import MarketData, day_keys
from .sources import has_web, real_store
from .storage import Storage, Unreachable, open_storage
from .util import parse_date
from . import series as series_rules
from .curated import load_index
from .workingcopy import DEFAULT_DATASETS, SERIES_DATASET, STORE_ROOTS, build_working_copy, parse_cap

ROLES = ("finder", "developer", "evaluator")
MAX_ASSIGNMENT_BYTES = 100_000
REGISTERED_DIR = "_registered"     # inside the working copy: recomputed values of registered signals
UNSEEN_DIR = "_unseen"             # inside a finder's working copy: the store through its cap, for the engine only
MAX_LOOKAHEAD_BANDS = 200          # each band is one more run of the submitted code


class RunError(Exception):
    pass


class UnseenUnavailable(Exception):
    """The bars a finder run holds back could not be measured, for a reason that is not the
    signal's fault. The message is a plain reason, free of paths."""


DEFAULT_SETTINGS = {
    "max_horizon": DEFAULT_MAX_HORIZON,
    "duplicate_threshold": 0.9,
    "bootstrap_samples": measure.BOOTSTRAP_SAMPLES,
    "bootstrap_seed": measure.BOOTSTRAP_SEED,
    "lookahead_bands": DEFAULT_BANDS,
    "lookahead_bands_at_registration": DEFAULT_REGISTRATION_BANDS,
    "walk_forward_train_bars": 756,     # a developer's backtest: bars of the first training window (it then expands)
    "walk_forward_test_bars": 252,      # bars in each test block
    "walk_forward_gap": 5,              # bars left out between the end of training and the start of a test
    "max_strategies_per_signal": None,  # strategies that may be submitted on one signal; none: no limit
    "finder_unseen_bars": 0,            # bars at the end of the development data a finder never sees; 0: none
    # a strategy may hold only the funds its signals' cards name, their inverse funds and cash
    # (engine/sim/funds.py). On in the template, and on when the line is absent.
    "strategy_funds_from_signals": True,
    # the fewest independent windows a signal needs in the finder's own data to be registered
    # (engine/tools/signals.py); 0: no floor. 30 in the template.
    "min_independent_windows": 0,
    "stock_groups": False,
    "stock_group_minimum": 20,
}
# which signals a strategy may read, and the least expected strength, in t a year (docs/ranking.md, "Choosing signals by
# strength"). They are among a run's settings only where strategy_signals is not CONFIRMED, its default
SIGNAL_RULES = (confirmation.CONFIRMED, confirmation.STRENGTH)
LEAST_STRENGTH = 0.25
SIGNAL_RULE_SETTINGS = ("strategy_signals", "least_strength")
# off unless the line says true, and only then among a run's settings, so that nothing changes without the line
# backtest_details: a developer's backtest also says what the strategy did (engine/tools/what_it_did.py)
# backtest_time_shift: a developer may ask a backtest how much of the edge is left with its signals late (engine/tools/time_shift.py)
# strength_shown: a developer is shown what to expect of a strategy from here on, in a backtest and on record (engine/tools/how_strong.py)
# held_up_shown: a finder is shown beside a test how many earlier signals like it held up (the same)
# more_series: a run is also offered the series under `more_series` in config/universe.yaml, and its charts can give each series a panel
# reply_reports: a long reply is a summary, and read_report opens the whole (engine/tools/reports.py)
OFF_UNLESS_SET = ("backtest_details", "backtest_time_shift", "strength_shown", "held_up_shown", series_rules.MORE, "reply_reports")
# on or off, or who takes part where single stocks are put in order: engine/stock_ranking.py, RULES. Among a run's settings only
# where it is on; the record of a run that may use it has the rules a second time (`start_run`)
STOCK_RANKING = "stock_ranking"
# the settings that are whole numbers, with the range each may take (None: no upper end)
WHOLE_NUMBER_SETTINGS = {
    "max_horizon": (1, None),
    "bootstrap_samples": (1, None),
    "bootstrap_seed": (0, 2**63 - 1),
    "lookahead_bands": (1, MAX_LOOKAHEAD_BANDS),
    "lookahead_bands_at_registration": (1, MAX_LOOKAHEAD_BANDS),
    "walk_forward_train_bars": (2, None),
    "walk_forward_test_bars": (1, None),
    "walk_forward_gap": (0, None),
    "max_strategies_per_signal": (1, None),     # or null
    "finder_unseen_bars": (0, None),
    "min_independent_windows": (0, None),
    "stock_group_minimum": (2, None),
}
OPTIONAL_SETTINGS = ("max_strategies_per_signal",)     # null means none
BOOLEAN_SETTINGS = ("strategy_funds_from_signals", "stock_groups")    # true or false
# the instance config files a run depends on; those that exist are hashed into the run record
CONFIG_FILES = ("research", "runner", "universe", "costs", "constraints", "budgets")


def check_settings(given, where: str) -> dict:
    """The research settings in `given` over the defaults. Every problem is named in one
    ConfigError: a key that is not a setting, a value of the wrong kind (a whole-number setting
    takes a whole number and nothing else: not 5.0, not "5", not true), a value out of range."""
    if given is None:
        given = {}
    if not isinstance(given, dict):
        raise ConfigError(f"{where} must hold settings as `name: value` lines")
    problems = []
    known = (*DEFAULT_SETTINGS, *SIGNAL_RULE_SETTINGS, *OFF_UNLESS_SET, STOCK_RANKING)
    unknown = sorted(str(k) for k in given if k not in known)
    if unknown:
        problems.append(f"unknown setting{'s' if len(unknown) > 1 else ''} {', '.join(unknown)} "
                        f"(the settings are: {', '.join(known)})")
    out = dict(DEFAULT_SETTINGS)
    for key, (low, high) in WHOLE_NUMBER_SETTINGS.items():
        if key not in given:
            continue
        value = given[key]
        if value is None and key in OPTIONAL_SETTINGS:
            out[key] = None
            continue
        allowed = f"{low} or more" if high is None else f"from {low} to {high}"
        if isinstance(value, bool) or not isinstance(value, int):
            problems.append(f"{key} must be a whole number, {allowed}, not {value!r}")
        elif value < low or (high is not None and value > high):
            problems.append(f"{key} must be {allowed}, not {value}")
        else:
            out[key] = value
    for key in (*BOOLEAN_SETTINGS, *OFF_UNLESS_SET):
        if key in given:
            if isinstance(given[key], bool):
                if given[key] or key in BOOLEAN_SETTINGS:
                    out[key] = given[key]
            else:
                problems.append(f"{key} must be true or false, not {given[key]!r}")
    if STOCK_RANKING in given:
        try:
            if rules := stock_ranking.check_rules(given[STOCK_RANKING]):
                out[STOCK_RANKING] = rules
        except ValueError as e:
            problems.append(str(e))
    if "duplicate_threshold" in given:
        value = given["duplicate_threshold"]
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                or not 0 < value <= 1):
            problems.append(f"duplicate_threshold must be a number above 0 and at most 1, not {value!r}")
        else:
            out["duplicate_threshold"] = float(value)
    rule, least = given.get("strategy_signals", confirmation.CONFIRMED), given.get("least_strength", LEAST_STRENGTH)
    if rule not in SIGNAL_RULES:
        problems.append(f"strategy_signals must be {' or '.join(SIGNAL_RULES)}, not {rule!r}")
    if isinstance(least, bool) or not isinstance(least, (int, float)) or not math.isfinite(least) or least < 0:
        problems.append(f"least_strength must be a number, 0 or more, not {least!r}")
    elif rule == confirmation.STRENGTH:
        out.update(strategy_signals=rule, least_strength=float(least))
    if not problems and out["walk_forward_gap"] >= out["walk_forward_train_bars"]:
        problems.append("walk_forward_gap must be smaller than walk_forward_train_bars")
    if problems:
        raise ConfigError(f"{where}: " + "; ".join(problems))
    return out


def _research_file(inst: Instance, features: dict | None = None) -> tuple[dict, bytes | None]:
    """The checked settings of config/research.yaml, and the bytes they were read from (None
    when there is no such file: it is optional, and the defaults apply). `features`: as in `research_settings`."""
    f = inst.config_dir / "research.yaml"
    given = raw = None
    if f.is_file():
        try:
            raw = f.read_bytes()
            given = yaml.safe_load(raw)
        except OSError as e:
            raise ConfigError(f"cannot read {f}: {e.strerror or e}") from None
        except (yaml.YAMLError, UnicodeDecodeError) as e:
            raise ConfigError(f"{f} is not valid YAML: {' '.join(str(e).split())[:200]}") from None
    if features and (given is None or isinstance(given, dict)):
        given = {**(given or {}), **{name: about["setting"] for name, about in features.items()}}
    return check_settings(given, str(f)), raw


def research_settings(inst: Instance, features: dict | None = None) -> dict:
    """config/research.yaml over the defaults, checked (the file is optional). An open run does
    not use this: it uses the settings stored in its record when it started. `features`: what a session drew
    (engine/agents/features.py), whose settings take the place of the file's lines."""
    return _research_file(inst, features)[0]


def engine_commit() -> tuple[str | None, bool | None]:
    """The git commit of the engine's own checkout, and whether tracked engine files differ
    from it. (None, None) when the engine is not a git checkout, or git cannot say."""
    root = Path(__file__).resolve().parent.parent
    if not (root / ".git").exists():
        return None, None
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}

    def git(*args: str) -> str | None:
        try:
            r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, env=env, timeout=20)
        except (OSError, subprocess.SubprocessError):
            return None
        return r.stdout if r.returncode == 0 else None

    head = (git("rev-parse", "--verify", "HEAD") or "").strip()
    if not head:
        return None, None
    changed = git("status", "--porcelain", "--untracked-files=no", "--", "engine")
    return head, None if changed is None else bool(changed.strip())


def measured_with(inst: Instance, features: dict | None = None) -> dict:
    """What a run starting now is measured with, apart from the store (see the module text). `features`: as in `research_settings`.
    Raises ConfigError when config/research.yaml does not pass its check."""
    settings, research = _research_file(inst, features)
    hashes = {}
    for name in CONFIG_FILES:
        f = inst.config_dir / f"{name}.yaml"
        if name == "research":
            raw = research                      # the very bytes the settings were read from
        else:
            try:
                raw = f.read_bytes() if f.is_file() else None
            except OSError as e:
                raise ConfigError(f"cannot read {f}: {e.strerror or e}") from None
        if raw is not None:
            hashes[name] = hashlib.sha256(raw).hexdigest()
    commit, modified = engine_commit()
    return {
        "engine_commit": commit, "engine_modified": modified,
        "store_index_sha256": None,             # filled in once the working copy has read the index
        "config_sha256": hashes,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "pyarrow": pa.__version__},
        "settings": settings,
    }


def store_cap(inst: Instance, storage: Storage, store: str) -> tuple[date | int, list[int] | None]:
    """The cap for a store, and the store's own range of day numbers when its days are numbers."""
    if store not in STORE_ROOTS:
        raise RunError(f"store must be one of: {', '.join((*STORE_ROOTS, intraday.TRACK))}")
    if store == "curated":
        raw = inst.data_settings.get("cap_date")
        if not raw:
            raise ConfigError("cap_date is not set in config/data.yaml")
        return parse_date(raw), None
    key = f"{STORE_ROOTS[store]}/store.json"
    if not storage.exists(key):
        raise RunError(f"the {store} store has no store.json; build it with `research build-calibration --mode {store}`")
    meta = json.loads(storage.get(key))
    try:
        cap, first, last = int(meta["cap_day"]), int(meta["first_day"]), int(meta["last_day"])
    except (KeyError, TypeError, ValueError):
        raise RunError(f"{key} must hold whole numbers cap_day, first_day and last_day") from None
    if not first <= cap <= last:
        raise RunError(f"{key}: cap_day must lie between first_day and last_day")
    return cap, [first, last]


def _cap_text(cap) -> str | int:
    return cap.isoformat() if isinstance(cap, date) else int(cap)


def _trading_days(storage: Storage) -> list[date]:
    """The market-days calendar of the raw zone, read the way engine.evaluation.holdout_span
    reads it: the days whose download is complete, in order."""
    if not storage.exists(MARKET_DAYS_KEY):
        raise RunError("finder_unseen_bars is counted in trading days of the market-days calendar, and the lake has "
                       "none; run `research ingest market-days` first, or set finder_unseen_bars to 0")
    days = json.loads(storage.get(MARKET_DAYS_KEY)).get("days", {})
    return sorted(date.fromisoformat(d) for d, v in days.items() if (v or {}).get("status") == "ok")


def matches_calendar(calendar: list[date], bars: list[date], through: date) -> bool:
    """Whether the bars match the market-days calendar day for day, from the later of their first
    day and the calendar's first day, through `through`. Fund history may begin long before the
    market-days download does (Yahoo's history goes back to each fund's launch; the Massive plan
    ten years): bars before the calendar's first day are not compared with it. Nothing is counted
    there, and the days that are counted (after the seen-through day, or before the cap) must lie
    in the span that is compared. An empty calendar, or one that begins after `through`, does not
    match."""
    if not calendar or not bars:
        return False
    first = max(bars[0], calendar[0])
    if first > through:
        return False
    return [d for d in calendar if first <= d <= through] == [d for d in bars if d >= first]


def _too_few(held: int, left: int) -> RunError:
    return RunError(f"finder_unseen_bars is {held}, which would leave the finder {left} bar(s), fewer than it holds "
                    "back; lower it in config/research.yaml, or set it to 0")


def finder_cap(storage: Storage, store: str, cap, day_range, held: int):
    """The cap of a finder run that holds back the last `held` bars before the store's `cap`,
    counted in the store's own calendar: day numbers for a disguised or noise store (one per
    trading day), the market-days calendar for the real store. Raises RunError when they cannot
    be counted, or when fewer bars than are held back would be left before it."""
    if store != "curated":
        first = int(day_range[0])
        if cap - held - first + 1 < held:
            raise _too_few(held, max(cap - held - first + 1, 0))
        return cap - held
    calendar = _trading_days(storage)
    if not calendar or calendar[-1] < cap:
        raise RunError(f"the market-days calendar does not reach the cap {cap}, so the bars finder_unseen_bars holds "
                       "back cannot be counted; complete the market-days download, or set finder_unseen_bars to 0")
    upto = [d for d in calendar if d <= cap]
    if len(upto) <= held:
        raise _too_few(held, max(len(upto) - held, 0))
    return upto[-held - 1]


def _check_held_back(storage: Storage, store: str, cap, held: int, market: MarketData) -> None:
    """The finder's own bars, as built, against the calendar the held-back bars were counted in:
    they must match it day for day (as holdout_span requires of development bars), or the count
    is not trusted. And at least as many bars must be left to the finder as are held back."""
    keys = market.keys
    if store == "curated":
        bars = [date(1970, 1, 1) + timedelta(days=int(k)) for k in keys]
        if not matches_calendar(_trading_days(storage), bars, cap):
            raise RunError("the market-days calendar does not match the finder's bars day for day, so it cannot be "
                           "trusted to count the bars finder_unseen_bars holds back; complete the market-days "
                           "download, or set finder_unseen_bars to 0")
    elif int(keys[-1]) != cap or not np.array_equal(keys, np.arange(int(keys[0]), cap + 1)):
        raise RunError(f"the {store} store's day numbers are not one per bar up to the finder's cap {cap}, so the bars "
                       "finder_unseen_bars holds back cannot be counted from them")
    if len(keys) < held:
        raise _too_few(held, len(keys))


def offered_series(inst: Instance, storage: Storage, store: str, cap, block, more: bool = False) -> dict:
    """The series a run in this store is offered, and those it is not with the reason
    (engine/series.py). cap: the run's own last day. block: (the finder's last day, the last day
    of the signal-test block), or None when no bars are held back. The real store offers what
    config/universe.yaml asks for; any other store, whatever it holds. `more`: the run has the setting `more_series`. One
    without it is told nothing of the series on that list, and holds them, as `for_signals`, for the code of
    registered signals that read them."""
    found = series_rules.catalogue(load_index(storage, STORE_ROOTS[store]))
    asked = every = None
    if store == "curated":
        asked, every = series_rules.wanted(inst), series_rules.all_wanted(inst)
    chosen = series_rules.select(found, every if more else asked, inst.all_tickers, cap, block)
    names = [e["name"] for e in chosen["offered"]]
    if asked != every and not more:
        held = series_rules.select(found, every, inst.all_tickers, cap, block)["offered"]
        if beside := [e["name"] for e in held if e["name"] not in names]:
            chosen["for_signals"] = beside
            names += beside
    clash = sorted(set(names) & set(inst.all_tickers))
    if clash:
        raise RunError(f"the series {clash[0]} has the name of a fund of the universe; one of them must go")
    return chosen


def offered_names(record: dict) -> list[str]:
    """The series a run was offered, from its record; none in a record from before series."""
    offered = (record.get("series") or {}).get("offered") or []
    return [e["name"] for e in offered if isinstance(e, dict) and isinstance(e.get("name"), str)]


def held_names(record: dict) -> list[str]:
    """The series in a run's working copy: those it was offered, and those it holds for registered signals alone."""
    return [*offered_names(record), *((record.get("series") or {}).get("for_signals") or [])]


def with_series(datasets: tuple[str, ...], names: list[str]) -> tuple[str, ...]:
    """The datasets of a working copy: those given, and `series_daily` for a run that has series."""
    return (*datasets, SERIES_DATASET) if names else tuple(datasets)


def new_run_id() -> str:
    return f"run-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{secrets.token_hex(3)}"


def _read_assignment(assignment_file) -> dict | None:
    if assignment_file is None:
        return None
    f = Path(assignment_file)
    try:
        if not f.is_file() or f.stat().st_size > MAX_ASSIGNMENT_BYTES:
            raise RunError(f"assignment file {f} is missing or larger than {MAX_ASSIGNMENT_BYTES} bytes")
        text = f.read_text(encoding="utf-8")
    except OSError as e:
        raise RunError(f"cannot read the assignment file {f}: {e.strerror or e}") from None
    except UnicodeDecodeError:
        raise RunError(f"cannot read the assignment file {f}: it is not UTF-8 text") from None
    return {"file": f.name, "sha256": hashlib.sha256(text.encode()).hexdigest(), "text": text}


def _held_up(inst: Instance, store: str, through, settings: dict) -> dict:
    """What a finder's record keeps of how earlier signals held up, counted once as it starts (engine/ranking/for_finders.py). `through`: the
    last of the days held back from it. Nothing without the setting, or where the store holds nothing back."""
    if not settings.get("held_up_shown") or through is None:
        return {}
    from .ranking.for_finders import table
    return {"held_up": table(inst, store, through)}


def _finder_settings(inst: Instance) -> dict:
    """What a finder's run freezes besides the research settings: the trading costs shown beside
    the size of a move (engine/sizes.py)."""
    from .simconfig import trading_costs
    return {"costs": trading_costs(inst)}


def _signal_rule(inst: Instance, store: str, cap, settings: dict, signal_id: str | None) -> dict:
    """What a developer's record says about the signals its strategies may read: nothing where that is the confirmed ones
    only. Raises RunError when the assignment names a signal (`signal_id`) they may not."""
    if not confirmation.by_strength(settings):
        return {}
    from .ranking.for_sessions import signal_rule
    from .tools.common import no_later
    ledger = Ledger(inst.ledger_dir)
    rule = signal_rule(inst, ledger, store, cap, settings)
    if signal_id is not None:
        card, five = ledger.read_signal(signal_id), store == intraday.TRACK
        after = confirmation.measured_after(card, cap, no_later)
        if not confirmation.usable(card, settings, after_cap=after, always=five, rule=rule):
            found = confirmation.required(card, settings, after_cap=after, always=five)
            raise RunError(f"the assignment names a signal no strategy may read: {confirmation.refusal(signal_id, found, rule)}")
    return {"signal_rule": rule}


def _submissions(ledger: Ledger, store: str, cap: str, strategy_id: str | None) -> list[str]:
    """The strategies an evaluator's run is to judge: all that await a verdict, or the one that is named."""
    from .evaluation import awaiting
    targets = [s["strategy_id"] for s in awaiting(ledger, store, cap)]
    if strategy_id is None:
        return targets
    if strategy_id not in targets:
        raise RunError("that strategy is not awaiting a verdict in this store at this cap")
    return [strategy_id]


def _start_intraday(inst: Instance, storage: Storage, role: str, assignment_file, max_turns: int | None = None,
                    model: str | None = None, effort: str | None = None, signal_id: str | None = None,
                    fresh_eyes: dict | None = None, web: dict | None = None, strategy_id: str | None = None,
                    drawn: dict | None = None, features: dict | None = None) -> dict:
    """Physically cut both ends of the visible blocks before opening a run. An evaluator sees what a developer does."""
    b = intraday.blocks(inst)
    frozen = measured_with(inst, features)
    cap, known, judged = b["finder_cap"], {}, {}
    if role in ("developer", "evaluator"):
        from .simconfig import simulator_settings
        frozen["simulator"] = simulator_settings(inst)
        frozen["intraday"] = intraday.developer_settings(inst)
        cap = b["signal_test_end"]
    if role == "evaluator":
        judged = {"submissions": _submissions(Ledger(inst.ledger_dir), intraday.TRACK, cap.isoformat(), strategy_id),
                  "reviews": {}, "evaluations_started": []}
    elif role == "developer":
        known = _signal_rule(inst, intraday.TRACK, cap.isoformat(), frozen["settings"], signal_id)
    else:
        frozen.update(_finder_settings(inst), intraday={k: v for k, v in intraday.developer_settings(inst).items()
                                                        if k == "placement_bars"})
        known = _held_up(inst, intraday.TRACK, b["signal_test_end"].isoformat(), frozen["settings"])
    assignment = _read_assignment(assignment_file)
    tickers = inst.all_tickers
    chosen = offered_series(inst, storage, "curated", cap.isoformat(),
                            (b["finder_cap"].isoformat(), b["signal_test_end"].isoformat()), series_rules.MORE in frozen["settings"])
    chosen_names = held_names({"series": chosen})
    sandbox = runner_for(inst).config        # prepared, or checked, before anything starts
    wc = build_working_copy(storage, Cache(inst), cap, "curated",
                            with_series(intraday.DATASETS, chosen_names), tickers, start=b["discovery_start"],
                            series=chosen_names)
    record: dict = {}
    try:
        if wc.rows.get("bars_5m", 0) == 0:
            raise RunError(f"the curated zone holds no five-minute bars from {b['discovery_start']} to {cap}")
        frozen["store_index_sha256"] = wc.index_sha256
        record = {
            "id": new_run_id(), "role": role, "store": intraday.TRACK, "store_kind": "real", "interval": "5m",
            "cap": cap.isoformat(), "unseen_through": b["signal_test_end"].isoformat() if role == "finder" else None,
            "blocks": intraday.blocks_text(b), "tickers": tickers, "day_range": None,
            "status": "open", "started": now_utc(),
            "ended": None, "assignment": assignment, "assignment_closed": None, "working_copy": wc.path.name,
            "rows": wc.rows, "engine_version": __version__, "measured_with": frozen, "series": chosen, **known, **judged,
        }
        if max_turns:
            record["max_turns"] = max_turns
        if model:
            record["model"] = model
        if effort:
            record["effort"] = effort
        if fresh_eyes:
            record["fresh_eyes"] = fresh_eyes
        if web:
            record["web"] = web
        if features:
            record["features"] = features
        if drawn:
            record["round"] = drawn
        runtimes.keep_for(record, inst, sandbox)
        Ledger(inst.ledger_dir).write_run(record, f"run {record['id']}: started ({role}, {intraday.TRACK})")
    except BaseException:
        Cache.remove(wc.path)
        runtimes.ended(record)
        raise
    return record


def start_run(inst: Instance, storage: Storage, role: str, store: str, assignment_file: str | Path | None = None,
              *, strategy_id: str | None = None, max_turns: int | None = None,
              model: str | None = None, effort: str | None = None, signal_id: str | None = None,
              fresh_eyes: dict | None = None, web: dict | None = None, drawn: dict | None = None,
              features: dict | None = None) -> dict:
    """`max_turns`: how many turns the launcher gives the agent, for list_universe to say.
    `model` and `effort`: what the launcher starts the agent with; a run started by hand has neither.
    `signal_id`: the signal a developer's assignment names; where signals are chosen by strength, one that no
    strategy may read is refused here.
    `fresh_eyes`: whether a finder sees earlier work, and how that was decided (engine/agents/fresh_eyes.py). Without
    it the run sees the record, and its own record says nothing of it.
    `web`: whether the session can search and read the web, and how that was decided (engine/agents/web_access.py).
    `drawn`: the choices behind an assignment that comes from a drawn round, from a caller whose `assignment_file` is not
    the drawn text itself. Without it they are looked up beside the file (`drawn_from` in engine/assignments.py). For the
    owner, under `round` in the record: no tool shows it to an agent.
    `features`: what a finder's or a developer's session drew (engine/agents/features.py). Its settings are frozen in the
    place of the lines of config/research.yaml, and the record says under `features` that they were drawn."""
    if role not in ROLES:
        raise RunError(f"role must be one of: {', '.join(ROLES)}")
    if fresh_eyes and role != "finder":
        raise RunError("only a finder may be started without earlier work")
    if has_web({"web": web}) and (role == "evaluator" or not real_store(inst, store)):
        raise RunError("web access is for finders and developers on the owner's own store")
    if features and (role == "evaluator" or not real_store(inst, store)):
        raise RunError("features are drawn for finders and developers on the owner's own store")
    if drawn is None and (assignment := _read_assignment(assignment_file)):
        from .assignments import drawn_from          # here, since that module reads this one's rules
        drawn = drawn_from(Path(assignment_file), assignment["text"])
    if store == intraday.TRACK:
        if strategy_id is not None and role != "evaluator":
            raise RunError("a strategy assignment is only for the evaluator")
        return _start_intraday(inst, storage, role, assignment_file, max_turns, model, effort, signal_id, fresh_eyes, web,
                               strategy_id, drawn, features)
    cap, day_range = store_cap(inst, storage, store)
    frozen = measured_with(inst, features)   # checks config/research.yaml before anything is built
    held = frozen["settings"]["finder_unseen_bars"] if role == "finder" else 0
    unseen_through = None
    block = None                             # the signal-test block: (a finder's last day, its last day)
    if held:
        unseen_through, cap = cap, finder_cap(storage, store, cap, day_range, held)
        block = (_cap_text(cap), _cap_text(unseen_through))
    elif frozen["settings"]["finder_unseen_bars"]:
        # a developer or an evaluator is offered what a finder of this store is: the block is the
        # finder's. Where it cannot be counted, nothing is held to it.
        try:
            block = (_cap_text(finder_cap(storage, store, cap, day_range, frozen["settings"]["finder_unseen_bars"])),
                     _cap_text(cap))
        except RunError:
            block = None
    if role in ("developer", "evaluator"):
        from .simconfig import simulator_settings
        frozen["simulator"] = simulator_settings(inst)      # the account a developer's strategies are run in
    else:
        frozen.update(_finder_settings(inst))
    assignment = _read_assignment(assignment_file)
    known = (_signal_rule(inst, store, _cap_text(cap), frozen["settings"], signal_id) if role == "developer" else
             _held_up(inst, store, None if unseen_through is None else _cap_text(unseen_through), frozen["settings"]) if role == "finder" else {})
    ledger = Ledger(inst.ledger_dir)
    if strategy_id is not None and role != "evaluator":
        raise RunError("a strategy assignment is only for the evaluator")
    if role == "evaluator":
        targets = _submissions(ledger, store, _cap_text(cap), strategy_id)
    # the real store may hold more funds than this instance works with (those downloaded for the
    # calibration stores); a run sees the instance's own universe. A disguised store was built
    # from its instance's universe already, under made-up names.
    tickers = inst.all_tickers if store == "curated" else None
    chosen = offered_series(inst, storage, store, _cap_text(cap), block, series_rules.MORE in frozen["settings"])
    chosen_names = held_names({"series": chosen})
    sandbox = runner_for(inst).config        # prepared, or checked, before anything starts
    wc = build_working_copy(storage, Cache(inst), cap, store, with_series(DEFAULT_DATASETS, chosen_names), tickers,
                            series=chosen_names)
    record: dict = {}
    try:
        if wc.rows.get("bars_daily", 0) == 0:
            raise RunError(f"the {store} store holds no bars up to its cap")
        if held:
            market = JobData.from_frames(wc.table("bars_daily"), wc.table("splits"), wc.table("dividends"),
                                         "real" if store == "curated" else "disguised").market()
            _check_held_back(storage, store, cap, held, market)
        frozen["store_index_sha256"] = wc.index_sha256
        record = {
            "id": new_run_id(), "role": role, "store": store,
            "store_kind": "real" if store == "curated" else "disguised",
            "cap": _cap_text(cap), "unseen_through": None if unseen_through is None else _cap_text(unseen_through),
            "day_range": day_range, "status": "open", "started": now_utc(), "ended": None,
            "assignment": assignment, "assignment_closed": None, "working_copy": wc.path.name,
            "rows": wc.rows, "engine_version": __version__, "measured_with": frozen, "series": chosen, **known,
        }
        if max_turns:
            record["max_turns"] = max_turns
        if model:
            record["model"] = model
        if effort:
            record["effort"] = effort
        if fresh_eyes:
            record["fresh_eyes"] = fresh_eyes
        if web:
            record["web"] = web
        if features:
            record["features"] = features
        if drawn:
            record["round"] = drawn
        if (role == "finder" and store == "curated" and frozen["settings"]["stock_groups"]
                and stock_groups.available(load_index(storage), record["cap"])):
            record["stock_groups"] = True
        # only for a session whose assignment is about single stocks
        if (role == "finder" and store == "curated" and STOCK_RANKING in frozen["settings"]
                and stock_ranking.BLOCK in ((drawn or {}).get("factors") or {}).values()
                and stock_ranking.available(storage, load_index(storage), record["cap"])):
            record[STOCK_RANKING] = dict(frozen["settings"][STOCK_RANKING])
        if role == "evaluator":
            record.update(submissions=targets, reviews={}, evaluations_started=[])
        runtimes.keep_for(record, inst, sandbox)
        ledger.write_run(record, f"run {record['id']}: started ({role}, {store})")
    except BaseException:
        Cache.remove(wc.path)
        runtimes.ended(record)
        raise
    return record


def _working_copy_path(inst: Instance, record: dict) -> Path:
    name = str(record.get("working_copy") or "")
    path = (inst.cache_dir / name).resolve()
    if not name.startswith("workingcopy-") or path.parent != inst.cache_dir.resolve():
        raise RunError("the run record does not point at a working copy inside the instance's cache")
    return path


def end_run(inst: Instance, run_id: str, session: dict | None = None) -> dict:
    """Delete the run's working copy and any job directory left behind, and close the record. `session`: how the agent's
    session ended and what it took (`_for_record` in engine/agents/launcher.py), kept in the record for the owner."""
    ledger = Ledger(inst.ledger_dir)
    try:
        record = ledger.read_run(run_id)
    except Exception as e:
        raise RunError(str(e)) from None
    Cache.remove(_working_copy_path(inst, record))
    for jobs in runtimes.jobs_of(record, RunnerConfig.from_instance(inst)):
        if jobs.is_dir():
            for left in jobs.glob(f"job-{run_id}-*"):
                shutil.rmtree(left, ignore_errors=True)
            if jobs.parent == inst.cache_dir and not any(jobs.iterdir()):
                jobs.rmdir()
    changes = {"session": session} if session else {}
    if record["status"] != "closed":
        changes.update(status="closed", ended=now_utc(), totals=ledger.run_totals(run_id))
    if changes:
        record = ledger.update_run(run_id, f"run {run_id}: ended", **changes)
    runtimes.ended(record)
    return record


def list_runs(inst: Instance) -> list[dict]:
    return Ledger(inst.ledger_dir).runs()


def _run_settings(inst: Instance, record: dict) -> dict:
    """The research settings a run was started with, from its record: the file is not read
    again, so editing it cannot change an open run's measurements. Only a record written before
    settings were stored (it has no `measured_with`) falls back to the file."""
    frozen = record.get("measured_with")
    if frozen is None:
        return research_settings(inst)
    if not isinstance(frozen, dict) or not isinstance(frozen.get("settings"), dict):
        raise RunError(f"the record of run {record.get('id')} holds no usable research settings; start a new run")
    try:
        return check_settings(frozen["settings"], f"the record of run {record.get('id')}")
    except ConfigError as e:
        raise RunError(f"{e}; start a new run") from None


class SubmittedRunner:
    """The runner, as the tools use it for the code submitted in the current call. It notes on
    the run context that such code has run on data. From that moment the call counts a trial
    whatever happens to it afterwards, because an error message or a rejection can carry
    information about the data out just as a result can."""

    def __init__(self, ctx: "RunContext"):
        self._ctx = ctx

    def run(self, entry: str, code: str, data: JobData, tag: str = "", limits=None, group=None, also=()):
        result = self._ctx.runner.run(entry, code, data, tag=tag, limits=limits, group=group, also=also)
        # the runner returns only once the child has locked itself down and begun the code;
        # if the sandbox did not start it raises RunnerError, and nothing is noted
        self._ctx.code_ran = True
        looked.add(self._ctx.cache, result.looked)
        return result

    def stock_group(self, *args):
        result = self._ctx.runner.stock_group(*args)
        self._ctx.code_ran = True
        return result


class RunContext:
    """An open run, as the tools see it: its record, its capped data and the runner. One is
    made for each tool call."""

    def __init__(self, inst: Instance, record: dict, ledger: Ledger):
        self.inst, self.record = inst, record
        self.run_id: str = record["id"]
        # `ledger` is what the tools show from. `whole_ledger` is for the engine's own comparisons, never for a reply
        self.whole_ledger = ledger
        self.sees_record = sees_record(record)
        self.ledger = ledger if self.sees_record else OwnWork(ledger, self.run_id)
        self.role: str = record["role"]
        self.store: str = record["store"]
        self.store_kind: str = record["store_kind"]
        self.cap = record["cap"]                      # 'YYYY-MM-DD' or a day number
        self.unseen_through = record.get("unseen_through")   # a finder's held-back bars end here; or None
        self.day_range = tuple(record["day_range"]) if record.get("day_range") else None
        self.interval: str = record.get("interval") or "1d"     # "5m" on the five-minute track
        self.settings = _run_settings(inst, record)
        self.code_ran = False                         # whether such code has run on data in this call
        self.workdir = _working_copy_path(inst, record)
        self._data: JobData | None = None
        self._whole: JobData | None = None
        self.cache: dict = {}                         # what tools of this call work out once (the account, signals)
        # the series this run may read, as decided when it started: {"offered", "not_offered"}
        self.series: dict = record.get("series") or {"offered": [], "not_offered": []}
        self.series_names: list[str] = offered_names(record)

    @property
    def submitted(self) -> SubmittedRunner:
        """For code submitted in this call. Made anew at each use: kept on the context it would hold it in a
        circle, and the call's tables would outlive the call until Python next looks for such circles."""
        return SubmittedRunner(self)

    @functools.cached_property
    def runner(self) -> Runner:
        """Opened at the call's first use of it: with the runtime the run started with."""
        return runner_for(self.inst, self.record)

    @property
    def intraday_settings(self) -> dict:
        return self.record["measured_with"]["intraday"]

    @property
    def placement_bars(self) -> int:
        """Five-minute bars: how long an order takes to place (engine/sandbox/fills.py), as this
        run froze it. A finder's run started before it was frozen has the default."""
        frozen = (self.record.get("measured_with") or {}).get("intraday") or {}
        return frozen.get("placement_bars", DEFAULT_PLACEMENT_BARS)

    @property
    def costs(self) -> dict | None:
        """The trading costs this run was started with, or None when it has none."""
        frozen = self.record.get("measured_with") or {}
        return (frozen.get("simulator") or {}).get("costs") or frozen.get("costs")

    @property
    def simulator(self) -> dict:
        """The account settings a developer's run started with (see engine/simconfig.py)."""
        frozen = (self.record.get("measured_with") or {}).get("simulator")
        if not isinstance(frozen, dict):
            raise RunError(f"run {self.run_id} was not started with the settings of a strategy simulation; "
                           "start a developer run")
        return frozen

    def table(self, dataset: str) -> pd.DataFrame:
        return self._table(dataset)

    def _table(self, dataset: str) -> pd.DataFrame:
        files = sorted((self.workdir / dataset).glob("*.parquet"))
        if not files:
            return schema_for(dataset, self.day_range is not None).empty_table().to_pandas()
        return pd.concat([pq.read_table(f).to_pandas() for f in files], ignore_index=True)

    @property
    def data(self) -> JobData:
        """The run's capped tables, in the form jobs are given."""
        if self._data is None:
            whole = self.whole_data
            if whole.series_names != self.series_names:
                whole.market()                        # worked out once, for both
            self._data = whole.reading(self.series_names)
        return self._data

    @property
    def whole_data(self) -> JobData:
        """`data` with the series the run holds and is not offered. For the stored code of registered signals alone: code
        submitted in this run gets `data`, and a series it may not read is as unknown there as one that does not exist."""
        if self._whole is None:
            names = held_names(self.record)
            series = self._table(SERIES_DATASET) if names else None
            if self.interval == "5m":
                self._whole = intraday.job_data(intraday.read_bars(self.workdir), self._table("splits"),
                                                self._table("dividends"), self.store_kind, parse_cap(self.cap),
                                                series, names, self.placement_bars)
            else:
                self._whole = JobData.from_frames(self._table("bars_daily"), self._table("splits"),
                                                  self._table("dividends"), self.store_kind, series, names)
        return self._whole

    @property
    def market(self) -> MarketData:
        return self.data.market()

    @property
    def charts_dir(self) -> Path:
        return self.inst.reports_dir / "runs" / self.run_id / "charts"

    @property
    def registered_dir(self) -> Path:
        return self.workdir / REGISTERED_DIR

    @property
    def closed(self) -> bool:
        return bool(self.record.get("assignment_closed"))

    def signal_data(self, card: dict, data: JobData | None = None, fresh: bool = False) -> JobData:
        """The data with the stock series frozen on a trial or card, at this history's own cap: worked out again, or as
        kept from exactly the same table, days and code unless `fresh`. Nothing else on a card changes the data:
        if something ever does, it must be in the names of tools/kept_values.py too."""
        data = self.data if data is None else data
        definitions = card.get("stock_groups")
        if not definitions:
            return data
        from .tools.kept_values import KeptGroups          # here: the tools import this module

        index = self.record["measured_with"]["store_index_sha256"]
        return stock_groups.with_groups(data, definitions, open_storage(self.inst), index, self.runner,
                                        self.run_id, self.settings["lookahead_bands"],
                                        None if fresh else KeptGroups(self, data.market().keys))[0]

    def unseen_data(self) -> JobData:
        """For the engine, never for a tool's reply: the store's tables through `unseen_through`,
        built by the same builder and with the same universe as the run's own working copy, and
        limited to the funds the run's own data holds (so the longer history differs from the
        run's only by its later bars, all of which it must hold). Built at the first call and
        kept inside the run's working copy, so `end_run` deletes it with that. Raises
        UnseenUnavailable with a plain reason."""
        if self.unseen_through is None:
            raise UnseenUnavailable("this run holds no bars back")
        if self.interval == "5m":
            return _intraday_unseen(self)
        path = self.workdir / UNSEEN_DIR
        if not path.is_dir():
            # the real store's universe as the run was started with it: its own funds
            tickers = list(self.market.symbols) if self.store == "curated" else None
            try:
                wc = build_working_copy(open_storage(self.inst), Cache(self.inst), parse_cap(self.unseen_through),
                                        self.store, with_series(DEFAULT_DATASETS, self.series_names), tickers,
                                        series=self.series_names)
            except Unreachable:
                raise
            except Exception:  # noqa: BLE001 - the reason is recorded in plain words, without paths
                raise UnseenUnavailable("the store's data after this run's cap could not be read") from None
            try:
                if wc.index_sha256 != (self.record.get("measured_with") or {}).get("store_index_sha256"):
                    raise UnseenUnavailable("the store has been rebuilt since this run started")
                os.replace(wc.path, path)             # whole, or not at all
            except OSError:
                if not path.is_dir():                 # not another call of this run that got there first
                    raise UnseenUnavailable("the longer history could not be kept beside the run's data") from None
            finally:
                Cache.remove(wc.path)
        tables = {}
        for ds in DEFAULT_DATASETS:
            files = sorted((path / ds).glob("*.parquet"))
            table = (pd.concat([pq.read_table(f).to_pandas() for f in files], ignore_index=True) if files
                     else schema_for(ds, self.day_range is not None).empty_table().to_pandas())
            tables[ds] = table[table["ticker"].isin(self.market.symbols)].reset_index(drop=True)
        data = JobData.from_frames(tables["bars_daily"], tables["splits"], tables["dividends"], self.store_kind,
                                   _unseen_series(path, self.series_names, self.day_range is not None),
                                   self.series_names)
        longer, n, held = data.market(), len(self.market), self.settings["finder_unseen_bars"]
        through = day_keys([parse_cap(self.unseen_through)])[0][0]
        if longer.symbols != self.market.symbols or not np.array_equal(longer.keys[:n], self.market.keys):
            raise UnseenUnavailable("the longer history does not consist of this run's own bars followed by later ones")
        if len(longer) - n != held or not self.market.keys[-1] < longer.keys[-1] <= through:
            raise UnseenUnavailable(f"the store does not hold the {held} bars after this run's cap that were counted "
                                    "when the run started")
        return data


def _unseen_series(path: Path, names: list[str], day_numbers: bool):
    """The offered series of the longer copy, or None when the run has none."""
    if not names:
        return None
    files = sorted((path / SERIES_DATASET).glob("*.parquet"))
    if not files:
        return schema_for(SERIES_DATASET, day_numbers).empty_table().to_pandas()
    return pd.concat([pq.read_table(f).to_pandas() for f in files], ignore_index=True)


def _intraday_unseen(self: RunContext) -> JobData:
    """unseen_data on the five-minute track: the discovery block and the signal-test block, from
    a second copy built the same way through `unseen_through`. Its schedule must begin with this
    run's own bars, and every later bar must lie after this run's cap and no later than
    `unseen_through`: the strategy-test block is never copied."""
    path = self.workdir / UNSEEN_DIR
    blocks = self.record.get("blocks") or {}
    try:
        start = date.fromisoformat(blocks["discovery"][0])
    except (KeyError, TypeError, IndexError, ValueError):
        raise UnseenUnavailable("the run record does not say where its discovery block begins") from None
    if not path.is_dir():
        try:
            wc = build_working_copy(open_storage(self.inst), Cache(self.inst), parse_cap(self.unseen_through),
                                    "curated", with_series(intraday.DATASETS, self.series_names),
                                    list(self.market.symbols),
                                    start=start, series=self.series_names)
        except Unreachable:
            raise
        except Exception:  # noqa: BLE001 - the reason is recorded in plain words, without paths
            raise UnseenUnavailable("the store's data after this run's cap could not be read") from None
        try:
            if wc.index_sha256 != (self.record.get("measured_with") or {}).get("store_index_sha256"):
                raise UnseenUnavailable("the store has been rebuilt since this run started")
            os.replace(wc.path, path)
        except OSError:
            if not path.is_dir():
                raise UnseenUnavailable("the longer history could not be kept beside the run's data") from None
        finally:
            Cache.remove(wc.path)
    tables = {}
    for ds in ("splits", "dividends"):
        files = sorted((path / ds).glob("*.parquet"))
        table = (pd.concat([pq.read_table(f).to_pandas() for f in files], ignore_index=True) if files
                 else schema_for(ds).empty_table().to_pandas())
        tables[ds] = table[table["ticker"].isin(self.market.symbols)].reset_index(drop=True)
    through = parse_cap(self.unseen_through)
    data = intraday.job_data(intraday.read_bars(path, self.market.symbols), tables["splits"], tables["dividends"],
                             self.store_kind, through,
                             _unseen_series(path, self.series_names, False), self.series_names, self.placement_bars)
    longer, n = data.market(), len(self.market)
    if longer.symbols != self.market.symbols or not np.array_equal(longer.keys[:n], self.market.keys):
        raise UnseenUnavailable("the longer history does not consist of this run's own bars followed by later ones")
    cap_end = intraday.day_minutes(parse_cap(self.cap) + timedelta(days=1))
    through_end = intraday.day_minutes(through + timedelta(days=1))
    if len(longer) == n or not cap_end <= longer.keys[n] or not longer.keys[-1] <= through_end:
        raise UnseenUnavailable("the store holds no bars of the signal-test block, or holds bars outside it")
    # the whole block or nothing, as on daily bars: its first and its last session must each hold a bar
    sessions = longer.clock["session"][n:]
    traded = np.zeros(len(sessions), dtype=bool)
    for symbol in longer.symbols:
        traded |= np.isfinite(longer.column(symbol, "close")[n:])
    if not (traded[sessions == sessions[0]].any() and traded[sessions == sessions[-1]].any()):
        raise UnseenUnavailable("the store's five-minute bars do not cover the whole signal-test block")
    return data



def _copy_of(inst: Instance, record: dict) -> tuple[tuple, dict]:
    """What a run's working copy is built with, but for the store and the cache."""
    five = record.get("interval") == "5m"
    names = held_names(record)
    store = "curated" if five else record["store"]
    return ((parse_cap(record["cap"]), store, with_series(intraday.DATASETS if five else DEFAULT_DATASETS, names),
             record.get("tickers") or (inst.all_tickers if store == "curated" else None)),
            {"start": date.fromisoformat(record["blocks"]["discovery"][0]) if five else None, "series": names})


def same_data(inst: Instance, record: dict) -> str:
    """The same text for runs whose rebuilt data, and what is worked out beside them, are the same: one copy can serve
    them all (`one_copy`)."""
    frozen = record.get("measured_with") or {}
    return repr((_copy_of(inst, record), record.get("interval"), record["store"], record["store_kind"], record.get("day_range"),
                 frozen.get("intraday"), (frozen.get("settings") or {}).get("lookahead_bands")))


@contextlib.contextmanager
def one_copy(inst: Instance, record: dict, ledger: Ledger):
    """For the owner, never for a tool: a new working copy, built from the store as it is now through the run's own cap,
    and deleted at the end. Gives a function: (the record of any run with the `same_data`, a context already on the
    copy or None) -> that run's context on it, with its own settings. The runs' records are not touched."""
    given, more = _copy_of(inst, record)
    runner = runner_for(inst)                # the owner's work, on today's sandbox: the run's own may be gone
    wc = build_working_copy(open_storage(inst), Cache(inst), *given, **more)

    def context(record: dict, other: RunContext | None = None) -> RunContext:
        frozen = record.get("measured_with") or {"settings": research_settings(inst)}
        ctx = RunContext(inst, dict(record, working_copy=wc.path.name,
                                    measured_with=dict(frozen, store_index_sha256=wc.index_sha256)), ledger)
        ctx.runner = runner
        if other is not None:
            ctx._whole = other.whole_data    # held in memory once
        return ctx

    try:
        yield context
    finally:
        Cache.remove(wc.path)


@contextlib.contextmanager
def rebuilt(inst: Instance, record: dict, ledger: Ledger):
    """For the owner's re-check, never for a tool: a finder run's context on a new working copy (`one_copy`)."""
    with one_copy(inst, record, ledger) as context:
        yield context(record)


def open_run(inst: Instance, run_id: str) -> RunContext:
    ledger = Ledger(inst.ledger_dir)
    try:
        record = ledger.read_run(run_id)
    except Exception as e:
        raise RunError(str(e)) from None
    if record.get("status") != "open":
        raise RunError(f"run {run_id} has ended")
    ctx = RunContext(inst, record, ledger)
    if not ctx.workdir.is_dir():
        raise RunError(f"run {run_id} has no working copy any more; start a new run")
    return ctx
