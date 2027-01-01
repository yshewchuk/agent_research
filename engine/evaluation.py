"""The evaluator's trusted side: a submitted strategy evaluated from the ledger, and the
evaluator calibrated on an instance's own data. The owner's command and a clean code
review use the same gates and the same one-time holdout release.

Evaluating a strategy (`evaluate_strategy`):

1. The frozen spec and its code are read from the ledger and the checksum over code,
   parameters and signals is recomputed. Any mismatch stops the evaluation before anything runs.
   So does a holdout release already recorded for that checksum.
2. The development inputs are the store's bars up to the spec's seen-through day, built with
   the instance's simulator settings by the same code as the developer's backtest
   (`engine.tools.strategies.build_account`). Nothing after that day is read.
3. The strategy runs in the sandbox, one bar at a time. Its registered signals are recomputed
   from their stored code on exactly the bars of the market it is run on.
4. The holdout's length is counted from the store's calendar (day numbers for a disguised
   store, the market-days calendar for the real one) without loading any prices.
5. `engine.gates.evaluate` works out gates 1 to 5. What they find is a fault, which rejects the strategy, or a
   weakness, which is recorded (engine/gates/findings.py). Only for a strategy without a fault does it call the release
   function, and for one with a weakness only when the owner ordered the final test (`final_test`). That function
   exists only inside this evaluation: it first commits a holdout record keyed
   by the spec's checksum to the ledger (refused if one exists), and only then loads the bars
   up to the holdout's last day. If the process dies after that commit, the holdout still
   counts as used. The signals are then recomputed on the longer history and on histories cut
   inside the holdout. If withholding later bars changes an earlier value the strategy is rejected
   (failure category `signal_used_later_data`), with the holdout counted as used.
   A test without a fault gives the verdict `tested`, whatever its figures (engine/gates/tested.py).
6. The result goes to `evaluations/ev-NNNN.json` in the ledger and a readable report under the
   instance's reports/evaluations/. A developer sees only the verdict and failure category, and no
   agent learns how a final test went.

Two rules on what a strategy builds on are checked here again, by the instance's settings at
the time of the evaluation (docs/evaluation.md, "What a strategy may build on"). A strategy that
reads an unconfirmed signal in a store that holds bars back from finders is rejected before any
gate runs, with the failure category `unconfirmed_signal`. With `strategy_funds_from_signals` on,
every simulation the gates run, the holdout run included, may hold only the funds its signals'
cards name, their inverse funds and cash; a strategy that holds any other is rejected with the
failure category `fund_outside_signals`.

A strategy is measured from its first measured bar (engine/sim/measured.py): the first bar by
which every signal it reads, or the signal's stand-in (`STAND_INS` in its code), has had a
value and every fund it may hold has had a price. The signals' part is worked out here, from
the signals as recomputed on the development bars; the gates add the funds' part and start every
simulation, and every benchmark, on that bar. The record keeps it as `measured_from` (day and
bar), and the holdout's own first bar under `holdout`. A strategy with a signal that never has
a value on the development bars, and no stand-in that does, has no bar to be measured from: it
is rejected before any gate runs, with the failure category `no_measured_bar`.

A strategy of the five-minute track (engine/intraday.py) goes the same way, on the real store's
five-minute bars. Its holdout is counted in sessions of the exchange's calendar and ends by a
setting of its own. Its signals are also recomputed on histories cut inside its development bars, by the
audit gate. Registration did that too; this is a second draw of the cuts, up to the last development day.
"""
from __future__ import annotations

import hashlib
import json
import math
import secrets
import shutil
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from functools import partial

import numpy as np
import pandas as pd
import yaml

from . import confirmation, intraday, stock_groups
from .cache import Cache
from .config import ConfigError, Instance
from .gates import (CLAIMS, FUNDS_CHECK, GATES, NO_TESTS_LEFT, NOT_RELEASED, RISK_CHECK, TOO_FEW_DECLINES, CannotJudge, HoldoutRejected,
                    Subject, Timing, claim_of, evaluate, in_store, read, read_verdict, render, resolve_settings)
from .gates.calibration import run_calibration
from .gates.claims import DESCRIBED, RETURN, figure_lines
from .gates.core import FIVE_MINUTE_CLAIM, apart, days_of
from .gates.plain_rule import plain_lines
from .gates.report import chance_line
from .gates.risk import checked, lines as risk_lines
from .gates.settings import SESSIONS
from .gates.tested import ERROR
from .gates.whole_day import lines as whole_day_lines
from .groups import by_fund, table
from .ingest.market_days import MANIFEST_KEY as MARKET_DAYS_KEY
from .ledger import Ledger, LedgerError
from .lookahead import DEFAULT_BANDS, MAX_PARALLEL, choose_cutoffs, registration_bands, same_bars, session_cutoffs
from .outcomes import group_of
from .runner import JobData, Runner, runner_for
from .runs import matches_calendar, measured_with, store_cap, with_series
from .series import names_in_store as series_in_store
from .sessions import sessions_between
from .sim.declared import DeclarationError, read_declarations, read_stand_ins
from .sim.decisions import close_source
from .sim.funds import OUTSIDE_FUNDS, allowed_funds, inverse_in_store
from .sim.measured import NO_MEASURED_BAR, described, may_hold, measured_start, signals_from, without_value
from .sim.processes import Processes, Work
from .sim.sandboxed import sandbox_factory
from .sim.schedule import ScheduleError, read_schedule
from .simconfig import simulator_settings
from .sources import discount, discount_factor, idea_behind
from .stops import NotFinished, Stopped, is_limit, last_try, stopped, twice, unless_stopped
from .storage import Storage, Unreachable, open_storage
from .tools.common import no_later
from .tools.strategies import build_account, code_checksum
from .tools.universe import names_in_store
from .util import parse_date
from .workingcopy import DEFAULT_DATASETS, SERIES_DATASET, STORE_ROOTS, build_working_copy, parse_cap

EVALUATION_FILE = "evaluation.yaml"
SIGNAL_CHANGED = "signal_used_later_data"      # the failure category of a signal that read later data
NO_TESTS = "no_tests_left"                     # insufficient evidence: the strategy's family used its tests
FEW_DECLINES = "too_few_declines"              # insufficient evidence: the market fell too seldom to judge the claim
OVER_DECLARED = "over_declared_risk"           # the strategy passed the maximum risk it declared


class EvaluationError(Exception):
    """The evaluation was refused or could not be prepared; nothing was released."""


class EvaluationNotFinished(EvaluationError):
    """The machine stopped a run of gates 1 to 5 twice. Nothing was recorded or released, so it can be run again."""


# ---------- settings ----------

def evaluation_config(inst: Instance, store: str | None = None) -> tuple[dict, object, bytes]:
    """(the thresholds in force, holdout_last_day or None, the file's bytes) from the
    instance's config/evaluation.yaml. The file is required: the thresholds are frozen there."""
    settings, last, raw, _ = _config(inst, store)
    return settings, last, raw


def _config(inst: Instance, store: str | None = None) -> tuple[dict, object, bytes, bool]:
    """evaluation_config, with agent_may_release_holdout. The five-minute track has a holdout_last_day of its own."""
    f = inst.config_dir / EVALUATION_FILE
    if not f.is_file():
        raise ConfigError(f"{f} is missing: the evaluator reads its thresholds and holdout_last_day from it. Copy "
                          "templates/config/evaluation.yaml from the repository to that path and review it")
    raw = f.read_bytes()
    try:
        given = yaml.safe_load(raw)
    except yaml.YAMLError as e:
        raise ConfigError(f"{f} is not valid YAML: {' '.join(str(e).split())[:200]}") from None
    if given is None:
        given = {}                                   # an empty file: the defaults
    if not isinstance(given, dict):
        raise ConfigError(f"{f} must hold settings as `name: value` lines")
    given = dict(given)
    last = given.pop("holdout_last_day", None)
    allowed = given.pop("agent_may_release_holdout", False)
    if not isinstance(allowed, bool):
        raise ConfigError(f"{f}: agent_may_release_holdout must be true or false")
    if isinstance(given.get(SESSIONS), dict):
        given[SESSIONS] = dict(given[SESSIONS])
        own = given[SESSIONS].pop("holdout_last_day", None)
        last = own if store == intraday.TRACK else last
    elif store == intraday.TRACK:
        last = None
    try:
        settings = resolve_settings(given)
    except ValueError as e:
        raise ConfigError(f"{f}: {e}") from None
    return settings, last, raw, allowed


# ---------- data ----------

@dataclass
class _Loaded:
    """A store's tables up to a cap, read once into memory (the working copy is deleted)."""
    tables: dict[str, pd.DataFrame]
    data: JobData
    index_sha256: str | None

    def table(self, dataset: str) -> pd.DataFrame:
        return self.tables[dataset]

    @property
    def market(self):
        return self.data.market()


def _store_kind(store: str) -> str:
    return "real" if store in ("curated", intraday.TRACK) else "disguised"


def _load_sessions(inst: Instance, storage: Storage, cap, symbols: list[str] | None = None) -> _Loaded:
    """_load for the five-minute track: from the first day of its discovery block, as its runs have them."""
    names = series_in_store(inst, storage, "curated")
    wc = build_working_copy(storage, Cache(inst), parse_date(cap), "curated", with_series(intraday.DATASETS, names or []),
                            inst.all_tickers, start=intraday.blocks(inst)["discovery_start"], series=names)
    try:
        if not wc.rows.get("bars_5m"):
            raise EvaluationError(f"the real store holds no five-minute bars up to {cap}")
        tables = {ds: wc.table(ds) for ds in ("splits", "dividends")}
        data = intraday.job_data(intraday.read_bars(wc.path, symbols), tables["splits"], tables["dividends"], "real",
                                 through=parse_date(cap), series=wc.table(SERIES_DATASET) if names else None,
                                 series_names=names, placement_bars=intraday.developer_settings(inst)["placement_bars"])
    finally:
        Cache.remove(wc.path)
    return _Loaded(tables, data, wc.index_sha256)


def _load(inst: Instance, storage: Storage, store: str, cap, symbols: list[str] | None = None) -> _Loaded:
    """Bars, splits and dividends known by `cap`, built the way a run's working copy is (the real
    store limited to the instance's universe). With `symbols`, only those symbols are kept, so a
    longer history has exactly the funds of the shorter one."""
    if store == intraday.TRACK:
        return _load_sessions(inst, storage, cap, symbols)
    tickers = inst.all_tickers if store == "curated" else None
    # the series a signal of this store may have read: every one a run could have been offered,
    # whatever block it had, cut at the same cap as the bars (engine/series.py)
    names = series_in_store(inst, storage, store)
    wc = build_working_copy(storage, Cache(inst), parse_cap(cap), store, with_series(DEFAULT_DATASETS, names or []),
                            tickers, series=names)
    try:
        tables = {ds: wc.table(ds) for ds in DEFAULT_DATASETS}
        series = wc.table(SERIES_DATASET) if names else None
    finally:
        Cache.remove(wc.path)
    if symbols is not None:
        tables = {ds: t[t["ticker"].isin(symbols)].reset_index(drop=True) for ds, t in tables.items()}
    if len(tables["bars_daily"]) == 0:
        raise EvaluationError(f"the {store} store holds no bars up to {cap}")
    data = JobData.from_frames(tables["bars_daily"], tables["splits"], tables["dividends"], _store_kind(store),
                               series, names)
    return _Loaded(tables, data, wc.index_sha256)


def _account(inst: Instance, store: str, loaded: _Loaded, sim: dict):
    names = names_in_store(inst, store, loaded.market.symbols)
    try:
        return build_account(sim, names, loaded.table, loaded.market, _store_kind(store))
    except RuntimeError as e:
        raise EvaluationError(str(e)) from None


def _market_days(storage: Storage) -> list[date]:
    """The trading days of the raw zone's market-days calendar."""
    days = json.loads(storage.get(MARKET_DAYS_KEY)).get("days", {})
    return sorted(date.fromisoformat(d) for d, v in days.items() if (v or {}).get("status") == "ok")


def web_discount(inst: Instance, storage: Storage, idea: dict | None, seen_through, last_day, holdout_bars: int,
                 store: str = "curated") -> dict | None:
    """What a web source behind a strategy takes off its holdout result (engine/sources.py), with `seen_bars`, the bars of the
    holdout on or before its date, counted from the calendar as holdout_span does. None without such a source; only
    signals and strategies of the real store can have one."""
    if idea is None:
        return None
    seen, last = parse_date(seen_through), min(parse_date(last_day), parse_date(idea["date"]))
    days = sessions_between(seen, last) if store == intraday.TRACK else _market_days(storage)
    bars = sum(seen < day <= last for day in days)
    return {**discount(idea, bars, holdout_bars, discount_factor(inst)), "seen_bars": bars}


def _sessions_span(storage: Storage, seen_through, last_setting) -> tuple[str, int]:
    """holdout_span for the five-minute track: from the exchange's calendar and the store's index, so that
    no price is read."""
    seen = parse_date(seen_through)
    index = json.loads(storage.get(f"{STORE_ROOTS['curated']}/index.json"))
    ends = [parse_date(e["date_max"]) for e in index["files"] if e["dataset"] == "bars_5m"]
    if not ends:
        raise EvaluationError("the real store's index lists no five-minute bars")
    try:
        last = max(ends) if last_setting is None else parse_date(last_setting)
    except (TypeError, ValueError):
        raise ConfigError(f"{SESSIONS}.holdout_last_day in config/evaluation.yaml must be a date (YYYY-MM-DD)") from None
    if last > max(ends):
        raise EvaluationError(f"the five-minute bars end on {max(ends)}, before the holdout's last day {last}")
    if last <= seen:
        raise EvaluationError(f"the holdout's last day {last} is not after the seen-through day {seen}")
    return last.isoformat(), len(sessions_between(seen + timedelta(days=1), last))


def holdout_span(inst: Instance, storage: Storage, store: str, seen_through, last_setting, dev_market) -> tuple:
    """(the holdout's last day, its number of bars): the bars from the day after seen-through to
    the last day, which is `last_setting` or else the store's last day. Read from the store's
    calendar, never from its prices: day numbers for a disguised or noise store (one per
    trading day), the market-days calendar of the raw zone for the real store. The calendar must
    match the development bars exactly over the span it covers (engine.runs.matches_calendar), or
    the count is not trusted. On the five-minute track it is a number of sessions, and the development
    bars are laid on the same calendar when they are read."""
    if store == intraday.TRACK:
        return _sessions_span(storage, seen_through, last_setting)
    keys = dev_market.keys
    if store == "curated":
        seen = parse_date(seen_through)
        if last_setting is None:
            index = json.loads(storage.get(f"{STORE_ROOTS[store]}/index.json"))
            ends = [e["date_max"] for e in index["files"] if e["dataset"] == "bars_daily"]
            if not ends:
                raise EvaluationError("the real store's index lists no bars")
            last = parse_date(max(ends))
        else:
            try:
                last = parse_date(last_setting)
            except (TypeError, ValueError):
                raise ConfigError("holdout_last_day in config/evaluation.yaml must be a date (YYYY-MM-DD) for the "
                                  "real store") from None
        if not storage.exists(MARKET_DAYS_KEY):
            raise EvaluationError("the holdout's length is counted from the market-days calendar, and the lake has "
                                  "none; run `research ingest market-days` first")
        calendar = _market_days(storage)
        dev_days = [date(1970, 1, 1) + timedelta(days=int(k)) for k in keys]
        if not matches_calendar(calendar, dev_days, seen):
            raise EvaluationError("the market-days calendar does not match the development bars day for day, so it "
                                  "cannot be trusted to count the holdout; complete the market-days download")
        if not calendar or calendar[-1] < last:
            raise EvaluationError(f"the market-days calendar does not reach the holdout's last day {last}")
        if last <= seen:
            raise EvaluationError(f"the holdout's last day {last} is not after the seen-through day {seen}")
        return last.isoformat(), sum(1 for d in calendar if seen < d <= last)
    meta = json.loads(storage.get(f"{STORE_ROOTS[store]}/store.json"))
    seen, final = int(seen_through), int(meta["last_day"])
    last = final if last_setting is None else last_setting
    if isinstance(last, bool) or not isinstance(last, int):
        raise ConfigError(f"holdout_last_day in config/evaluation.yaml must be a day number for the {store} store")
    if not seen < last <= final:
        raise EvaluationError(f"the holdout's last day must lie after the seen-through day {seen} and at or before "
                              f"the store's last day {final}, not {last}")
    if int(keys[-1]) != seen or not np.array_equal(keys, np.arange(int(keys[0]), seen + 1)):
        raise EvaluationError(f"the {store} store's day numbers are not one per bar up to the seen-through day, so "
                              "the holdout cannot be counted from them")
    return last, last - seen


# ---------- the strategy ----------

def awaiting(ledger: Ledger, store: str, cap) -> list[dict]:
    """Submissions in reach of this run that an evaluator still has something to do for, oldest first: no evaluation came
    to its end, or none that found nothing against the strategy could open its final test. One with a fault or a
    weakness is done, since only the owner may order its test."""
    decided = {e["strategy_id"] for e in ledger.evaluations() if not (found := read(e)).stopped and (
        read_verdict(e)[0] != NOT_RELEASED or found.weaknesses)}
    used = {h["checksum"] for h in ledger.holdout_releases()}
    pending = [s for s in ledger.strategies() if s.get("status") == "submitted"
               and s.get("store") == store and no_later(s.get("seen_through"), cap)
               and s["strategy_id"] not in decided and s["checksum"] not in used]
    return sorted(pending, key=lambda s: (s["submitted"], int(s["strategy_id"].split("-")[1])))


def checked_spec(ledger: Ledger, strategy_id: str) -> tuple[dict, str]:
    """The frozen spec and its code, after checking the checksum over code, parameters and
    signals, the code's hash and its declarations. Raises EvaluationError on any mismatch."""
    try:
        spec = ledger.read_strategy(strategy_id)
        code = ledger.read_strategy_code(strategy_id)
    except LedgerError as e:
        raise EvaluationError(str(e)) from None
    problems = []
    params, signals = spec.get("params"), spec.get("signals")
    if not isinstance(params, dict) or not isinstance(signals, list):
        raise EvaluationError(f"{strategy_id}'s spec holds no parameters or signals list")
    try:
        if code_checksum(code, params, signals, spec) != spec.get("checksum"):
            problems.append("the checksum does not match the stored code, parameters and signals")
    except (TypeError, ValueError):
        problems.append("the parameters cannot be checksummed")
    if hashlib.sha256(code.encode("utf-8")).hexdigest() != spec.get("code_sha256"):
        problems.append("the stored code does not match the spec's code hash")
    try:
        declared, ids = read_declarations(code)
        if declared != params or ids != signals:
            problems.append("the code's declarations differ from the spec's parameters or signals")
        # a spec frozen before stand-ins existed records none, and its code declares none
        if read_stand_ins(code) != (spec.get("stand_ins") or {}):
            problems.append("the code's stand-ins differ from the spec's")
        if spec.get("store") == intraday.TRACK and read_schedule(code).as_dict() != spec.get("schedule"):
            problems.append("the code's decision times differ from the spec's")
    except (DeclarationError, ScheduleError) as e:
        problems.append(f"the code's declarations cannot be read: {e}")
    # every field of the spec (the trial counts and ancestry too, which the checksum does not
    # cover) and the code must be exactly as committed when the strategy was frozen
    for name in ("spec.json", "code.py"):
        frozen = ledger.first_committed(f"strategies/{strategy_id}/{name}")
        current = (ledger.path / "strategies" / strategy_id / name).read_text()
        if frozen != current:
            problems.append(f"{name} differs from the version committed when the strategy was frozen"
                            if frozen is not None else f"{name} was never committed to the ledger")
    if claim_of(spec) not in CLAIMS:
        problems.append(f"the claim {spec['claim']!r} is not one this engine knows")
    if spec.get("store") == intraday.TRACK and (claim_of(spec) != RETURN or spec.get("max_risk") is not None):
        problems.append(FIVE_MINUTE_CLAIM)
    try:
        checked(spec.get("max_risk"))
    except ValueError as e:
        problems.append(str(e))
    if problems:
        raise EvaluationError(f"{strategy_id} fails its integrity check and was not evaluated: " + "; ".join(problems))
    return spec, code


def signal_codes(ledger: Ledger, spec: dict) -> dict[str, str]:
    codes = {}
    for sid in spec["signals"]:
        try:
            card = ledger.read_signal(sid)
        except LedgerError as e:
            raise EvaluationError(str(e)) from None
        if card.get("store") != spec.get("store") or not no_later(card.get("seen_through"), spec.get("seen_through")):
            raise EvaluationError(f"{sid} was not registered on the strategy's own store and data")
        code = ledger.read_code(card["code_sha256"])
        if hashlib.sha256(code.encode("utf-8")).hexdigest() != card["code_sha256"]:
            raise EvaluationError(f"{sid}'s stored code does not match its hash; it was not run")
        codes[sid] = code
    return codes


def signal_data(ledger, codes, loaded, storage, runner, tag):
    """Prepare frozen daily references once, before any signal jobs or holdout cuts."""
    definitions = {}
    for sid in codes:
        definitions.update(ledger.read_signal(sid).get("stock_groups") or {})
    return stock_groups.with_groups(loaded.data, definitions, storage, loaded.index_sha256, runner, tag)


def _signal_values(runner: Runner, codes: dict[str, str], data: JobData, tag: str, groups: dict | None = None) -> dict:
    """Each signal recomputed from its stored code on exactly these bars. `groups` names the
    funds of those that rank a group; their values are {fund: values}. Raises ValueError naming
    a signal that does not run."""
    out = {}
    for sid, code in codes.items():
        group = (groups or {}).get(sid)
        result = runner.run("signal", code, data, tag=tag, group=group)
        if not result.ok:
            raise SignalFailed(f"{sid} could not be recomputed: {(result.error or {}).get('message', '')}"[:300], result.error)
        out[sid] = by_fund(np.asarray(result.arrays["signal"], dtype=np.float64), group)
    return out


class SignalFailed(ValueError):
    """A signal's job did not give its values. `stopped` says so where it was the machine (engine/stops.py)."""

    def __init__(self, message: str, error: dict | None = None):
        super().__init__(message)
        self.stopped = message if is_limit(error) else None


def changed_signals(before: dict, after: dict, market) -> dict[str, dict]:
    """The signals whose values on `market`'s bars are not the same in `after`, which was
    computed on a longer history; for one that ranks a group, in any of its funds."""
    changed = {}
    for sid, values in after.items():
        same = same_bars(table(before[sid]), table(values)[:len(market)])
        if not same.all():
            differing = np.flatnonzero(~same)
            changed[sid] = {"bars_differing": int(len(differing)), "first_day_differing": market.label(int(differing[0]))}
    return changed


def _holdout_changes(runner: Runner, codes: dict, data: JobData, tag: str, groups: dict,
                     signals: dict, cutoffs: list[int], again: bool = False) -> dict[str, dict]:
    """Compare fresh runs ending inside the holdout with the already computed full run.
    Keep all earlier bars for warm-up. Count each changed bar once across cuts and funds.
    With `again`, a cut whose jobs the machine stopped is tried once more after the others, alone."""
    market = data.market()
    reference = {sid: table(values) for sid, values in signals.items()}
    differing = {sid: np.zeros(len(market), dtype=bool) for sid in codes}

    def shortened(cut):
        return _signal_values(runner, codes, data.truncated(int(market.keys[cut])), tag, groups)

    def compare(cut, values):
        kept = slice(None, cut + 1)
        for sid, short in values.items():
            differing[sid][kept] |= ~same_bars(reference[sid][kept], table(short))

    left = []
    with ThreadPoolExecutor(max_workers=min(len(cutoffs), MAX_PARALLEL)) as pool:
        for cut, values in zip(cutoffs, pool.map(partial(unless_stopped, shortened) if again else shortened, cutoffs)):
            if isinstance(values, Stopped):
                left.append(cut)
            else:
                compare(cut, values)
    for cut in left:
        compare(cut, last_try(shortened, cut))

    changed = {}
    for sid, mask in differing.items():
        days = [market.label(int(i)) for i in np.flatnonzero(mask)]
        if days:
            changed[sid] = {"bars_differing": len(days), "first_day_differing": days[0], "days_differing": days}
    return changed


def _cutoffs(market, first: int) -> list[int]:
    """Where histories are cut to look for later data: the draw of the registration check over the bars from
    `first` on. On five-minute bars half of them end inside a session and half at a session's close."""
    cuts = [first + cut for cut in choose_cutoffs(len(market) - first, secrets.randbits(63), registration_bands(DEFAULT_BANDS))]
    if market.clock is None:
        return cuts
    return [cut for cut in session_cutoffs(cuts, market.clock["since_open"], market.clock["to_close"]) if cut >= first]


def _development_check(runner: Runner, codes: dict, data: JobData, tag: str, groups: dict, signals: dict, noted: dict) -> list[dict]:
    """The audit gate's check on five-minute bars that no signal reads later data on the development bars. Where
    it cut goes to `noted`, for the record, and not into the check."""
    if not codes:
        return []
    started, cutoffs = time.perf_counter(), _cutoffs(data.market(), 0)
    try:
        changed = _holdout_changes(runner, codes, data, tag, groups, signals, cutoffs, again=True)
    except ValueError as e:
        return [{"name": "development_signals_recomputed", "passed": False, "rule": "every signal can be recomputed on "
                 "histories cut inside development", "numbers": {"error": str(e)}}]
    finally:
        noted.update(signal_cutoffs=cutoffs, signal_check_seconds=time.perf_counter() - started)
    return [{"name": "development_signals_unchanged", "passed": not changed, "rule": "withholding later development bars leaves "
             "every earlier signal value unchanged", "numbers": {"changed": changed} if changed else {}}]


def _in_processes(work: Work):
    """`side_by_side` for `engine.gates.evaluate`: each replay in an engine process of its own with its own sandbox, as many at
    once as the instance allows a backtest (`parallel_simulations`). A five-minute replay takes seconds, and there are
    about forty. None where the instance allows one at a time."""
    parallel = work.runner.config.parallel
    if parallel == 1:
        return None

    def side_by_side(replay, items):
        sent = replay.sent()
        with Processes(work, lambda: None) as processes, ThreadPoolExecutor(parallel) as pool:
            def one(item):
                # a process that ended early says nothing about the strategy: `evaluate` tries it again
                found = unless_stopped(processes, apart, sent, item)
                return (found, None, None) if isinstance(found, Stopped) else found
            return list(pool.map(one, items))
    return side_by_side


def trials_behind(ledger: Ledger, spec: dict) -> dict:
    """The developer run's trial count at submission plus the trials behind each signal used.

    The run's count is taken from the trial log, as the sum over the trials the spec descends
    from (every trial of the run up to its submission), and from the spec; the larger is used,
    since the spec's own figure is not covered by its checksum."""
    stated = int(((spec.get("trials") or {}).get("run") or {}).get("trials") or 0)
    ancestry = set(spec.get("ancestry") or [])
    logged = sum(int(t.get("trials", 0)) for t in ledger.trials(spec["run"]) if t.get("id") in ancestry) \
        if spec.get("run") else 0
    run = max(stated, logged)
    signals = signal_trials(ledger, spec["signals"])
    return {"run": run, "run_stated": stated, "run_logged": logged, "signals": signals,
            "total": combined_trials(run, signals)}


def signal_trials(ledger: Ledger, signal_ids: list[str]) -> dict[str, int]:
    """The trials behind each signal, through its ancestry. Raises EvaluationError when an
    ancestry names trials the ledger does not hold."""
    signals = {}
    for sid in signal_ids:
        behind = ledger.trials_behind_signal(sid)
        if behind["missing"]:
            raise EvaluationError(f"{sid}'s ancestry names trials the ledger does not hold ({len(behind['missing'])}); "
                                  "its trial count cannot be trusted")
        signals[sid] = behind["trials"]
    return signals


def combined_trials(run: int, signals: dict[str, int]) -> int:
    """The trial count gate 4 is given: the developer run's trials plus those behind each
    signal, and at least 1. The developer's backtest outlook combines them here too."""
    return max(1, run + sum(signals.values()))


def prior_holdout_runs(ledger: Ledger, spec: dict) -> int:
    """Holdout releases for other strategies in any of this one's signal families."""
    return ledger.prior_holdout_runs(spec)


class _ClosingSource:
    """A sandboxed source that stops its child once it has answered for the market's last bar,
    since the gates run each simulation to the end and never close a source themselves."""

    def __init__(self, source, last_bar: int):
        self.source, self.last_bar = source, last_bar

    def decide(self, bar, holdings):
        decision = self.source.decide(bar, holdings)
        if bar == self.last_bar:
            self.source.close()
        return decision

    def close(self) -> None:
        self.source.close()


class _Sources:
    """make_source for the gates: a sandboxed source on one of the markets this evaluation
    prepared (development, then the released history), with the signals of that market."""

    def __init__(self, runner: Runner, code: str, tag: str):
        self.runner, self.code, self.tag = runner, code, tag
        self.factories: list = []
        self.made: list = []

    def prepare(self, market, signals: dict[str, np.ndarray]) -> None:
        make, _ = sandbox_factory(self.runner, self.code, market, signals, tag=self.tag)
        self.factories.append((market, make))

    def __call__(self, params, market):
        for prepared, make in self.factories:
            if prepared is market:
                source = _ClosingSource(make(dict(params)), len(market) - 1)
                self.made.append(source)
                return source
        raise ValueError("the strategy was asked to run on a market this evaluation did not prepare")

    def close(self) -> None:
        for source in self.made:
            close_source(source)
        self.made.clear()


# ---------- evaluating ----------

def failure_category(failure: dict | None) -> str | None:
    if not failure:
        return None
    if {"signals_unchanged", "holdout_signals_unchanged", "development_signals_unchanged"}.intersection(failure["checks"]):
        return SIGNAL_CHANGED
    if FUNDS_CHECK in failure["checks"]:
        return OUTSIDE_FUNDS
    if failure["gate"] == "holdout" and NO_TESTS_LEFT in failure["checks"]:
        return NO_TESTS
    if RISK_CHECK in failure["checks"]:
        return OVER_DECLARED
    if TOO_FEW_DECLINES in failure["checks"]:
        return FEW_DECLINES
    return failure["gate"]


def _earlier_reviews(ledger: Ledger, strategy_id: str) -> list[dict]:
    """Every review recorded for the strategy, for an evaluation the owner starts without one:
    the owner sees each review, even if its run ended before calling evaluate."""
    return [r["reviews"][strategy_id] for r in ledger.runs() if strategy_id in r.get("reviews", {})]


def unconfirmed_signals(ledger: Ledger, spec: dict, settings: dict) -> dict[str, dict]:
    """{signal id: its confirmation} for each signal the strategy reads that it may not read,
    by the research settings `settings` (none where the store holds nothing back). A held-back
    measurement that ends after the strategy's seen-through day is not looked at, as in the
    developer's tools: such a signal counts as unconfirmed for this strategy. A strategy whose run chose
    signals by strength is judged by the strengths and statuses frozen with it."""
    found = {}
    for sid in spec["signals"]:
        try:
            card = ledger.read_signal(sid)
        except LedgerError as e:
            raise EvaluationError(str(e)) from None
        how = {"after_cap": confirmation.measured_after(card, spec.get("seen_through"), no_later), "rule": spec.get("signal_rule"),
               "always": spec.get("store") == intraday.TRACK}
        if not confirmation.usable(card, settings, **how):
            found[sid] = confirmation.required(card, settings, **how)
    return found


def _reported_start(spec: dict) -> dict | None:
    """The first measured day the developer's backtest recorded, as {"day", "bar"}; None for a
    strategy submitted before the day was recorded (its backtest ran from bar 0)."""
    found = (spec.get("development") or {}).get("measured_from")
    if not isinstance(found, dict):
        return None
    return {"day": found.get("day"), "bar": found.get("bar")}


def _remove_jobs(runner: Runner, tag: str) -> None:
    jobs = runner.config.jobs_dir
    if jobs.is_dir():
        for left in jobs.glob(f"job-{tag}-*"):
            shutil.rmtree(left, ignore_errors=True)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def evaluate_strategy(inst: Instance, strategy_id: str, *, release: bool = True, storage: Storage | None = None,
                      runner: Runner | None = None, review: dict | None = None, side_by_side=None,
                      for_report: bool = True, final_test: bool = False, say: Callable[[str], None] | None = None) -> dict:
    """Evaluate a submitted strategy and record the result. Returns the evaluation record
    (with `report_path`). With release=False, gates 1 to 5 run and nothing is released. With release=True the
    holdout is released for a strategy with neither a fault nor a weakness, and with `final_test`, the owner's order
    for this strategy, for one with weaknesses too. `say` is told what the test can show before it is opened.
    `side_by_side` and `for_report` are those of `engine.gates.evaluate`: the bench scores with them.

    Raises EvaluationError, writing nothing, when the spec fails its integrity check, its
    holdout was released before, the evaluation cannot be prepared, or the machine stopped a run of gates 1 to 5 twice."""
    if final_test and (review is not None or not release):
        raise ValueError("only the owner orders a final test, and it needs a release")
    started, clock = _now(), time.perf_counter()
    ledger = Ledger(inst.ledger_dir)
    # a release recorded under the checksum the spec states refuses at once, before any check
    def refuse(earlier: dict, checksum: str):
        raise EvaluationError(f"the holdout of {strategy_id} (checksum {checksum[:12]}...) was released already, "
                              f"for {earlier.get('strategy_id')} at {earlier.get('time')}; a strategy whose holdout "
                              "was released cannot be evaluated again")

    try:
        stated = ledger.read_strategy(strategy_id).get("checksum")
        earlier = ledger.holdout_release(stated)
    except LedgerError:
        earlier = None
    if earlier is not None:
        refuse(earlier, stated)
    spec, code = checked_spec(ledger, strategy_id)
    checksum = spec["checksum"]
    earlier = ledger.holdout_release(checksum)
    if earlier is not None:
        refuse(earlier, checksum)
    if review is not None and (review["strategy_id"] != strategy_id or review["checksum"] != checksum):
        raise EvaluationError("the review does not cover this frozen strategy")
    # One reading of the research settings, and one of the evaluation settings, both for what is
    # enforced and for the record of what the evaluation was measured with.
    frozen = measured_with(inst)
    research = frozen["settings"]
    settings, last_setting, raw, allowed = _config(inst, spec.get("store"))
    frozen["config_sha256"]["evaluation"] = hashlib.sha256(raw).hexdigest()
    unconfirmed = unconfirmed_signals(ledger, spec, research)
    if unconfirmed:
        record = {
            "strategy_id": strategy_id, "checksum": checksum, "title": spec["title"], "store": spec["store"],
            "seen_through": spec["seen_through"], "signals": spec["signals"], "started": started, "finished": _now(),
            "verdict": "rejected", "failure_category": confirmation.UNCONFIRMED_SIGNAL,
            "failure": {"gate": "signal_confirmation", "checks": ["confirmed"]}, "unconfirmed": unconfirmed,
            "claim": claim_of(spec), "holdout_requested": False, "holdout_released": False,
            "release": None, "report": {"gates": []},
            "measured_with": frozen,
        }
        if spec.get("signal_rule"):
            record["signal_rule"] = spec["signal_rule"]
        if review is not None:
            record.update(review=review, run=review["run"])
        else:
            record["reviews"] = _earlier_reviews(ledger, strategy_id)
        return _write(inst, ledger, record, None)
    if review is not None:
        if review["finding"] == "reject":
            return _write(inst, ledger, {
                "strategy_id": strategy_id, "checksum": checksum, "title": spec["title"], "store": spec["store"],
                "seen_through": spec["seen_through"], "signals": spec["signals"], "review": review,
                "run": review["run"], "started": started, "finished": _now(), "verdict": "rejected",
                "failure_category": "code_review", "claim": claim_of(spec),
                "holdout_requested": False, "holdout_released": False,
                "release": None, "report": {"gates": []},
            }, None)
        if review["finding"] != "clean":
            raise EvaluationError("a clean review is required before the gates can run")
    if review is not None:
        release = release and allowed
    store, seen_through = spec["store"], spec["seen_through"]
    if store not in STORE_ROOTS and store != intraday.TRACK:
        raise EvaluationError(f"{strategy_id} names an unknown store {store!r}")
    storage = storage or open_storage(inst)
    runner = runner or runner_for(inst)
    sim = simulator_settings(inst)
    frozen["simulator"] = sim
    codes = signal_codes(ledger, spec)
    groups = {sid: group for sid in codes if (group := group_of(ledger.read_signal(sid).get("outcome")))}
    ranked = {"groups": groups} if groups else {}
    trials = trials_behind(ledger, spec)
    prior = prior_holdout_runs(ledger, spec)

    dev = _load(inst, storage, store, seen_through)
    frozen["store_index_sha256"] = dev.index_sha256
    development, local = _account(inst, store, dev, sim)
    n_dev, dev_days = len(development.market), days_of(development.market)
    last_day, holdout_bars = holdout_span(inst, storage, store, seen_through, last_setting, development.market)
    if holdout_bars < 2:
        raise EvaluationError(f"the holdout after {seen_through} has {holdout_bars} bar(s); at least 2 are needed")
    idea = idea_behind(spec, [ledger.read_signal(sid) for sid in codes])
    taken = web_discount(inst, storage, idea, seen_through, last_day, holdout_bars, store)

    tag = f"evaluate-{strategy_id}-{secrets.token_hex(4)}"     # this evaluation's own jobs, and no other's
    try:
        dev_data, _ = twice(signal_data, ledger, codes, dev, storage, runner, tag)
        dev_signals = {}
        for sid in codes:
            dev_signals.update(twice(partial(_signal_values, runner, {sid: codes[sid]}, dev_data, tag, **ranked)))
    except NotFinished as e:
        raise EvaluationNotFinished(str(e)) from None
    except ValueError as e:
        raise EvaluationError(f"{e}; the strategy cannot be run on its development data") from None
    stand_ins = read_stand_ins(code)
    allowed = None
    if research["strategy_funds_from_signals"]:
        inverse = inverse_in_store(sim.get("inverse_of") or {}, names_in_store(inst, store, dev.market.symbols))
        allowed = allowed_funds([ledger.read_signal(sid) for sid in spec["signals"]], inverse)
    funds = may_hold(development.tradeable, allowed)
    if measured_start(development.market, dev_signals, stand_ins, funds) is None:
        # no bar on which every signal, or its stand-in, has a value: nothing can be measured
        missing = without_value(dev_signals, stand_ins)
        _remove_jobs(runner, tag)
        record = {
            "strategy_id": strategy_id, "checksum": checksum, "title": spec["title"], "store": store,
            "seen_through": seen_through, "signals": spec["signals"], "stand_ins": stand_ins, "started": started,
            "finished": _now(), "verdict": "rejected", "failure_category": NO_MEASURED_BAR,
            "failure": {"gate": "measured_period",
                        "checks": ["signals_have_values" if missing else "funds_have_prices"]},
            "without_value": missing or funds, "measured_from": None,
            "claim": claim_of(spec), "holdout_requested": False, "holdout_released": False,
            "release": None, "report": {"gates": []},
            "measured_with": frozen,
        }
        if review is not None:
            record.update(review=review, run=review["run"])
        else:
            record["reviews"] = _earlier_reviews(ledger, strategy_id)
        return _write(inst, ledger, record, None)
    sources = _Sources(runner, code, tag)
    sources.prepare(development.market, dev_signals)

    full_period = (spec.get("development") or {}).get("full_period") or {}
    total_return, cash = full_period.get("total_return"), (spec.get("simulator") or {}).get("starting_cash")
    # The backtest reports no final equity. It follows from the total return and the starting cash
    # the developer's run had: a simulation's first bar earns no interest and fills nothing, so the
    # first equity is the starting cash. The final-equity comparison therefore checks the starting
    # cash as well as the total return.
    final_equity = None
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in (total_return, cash)):
        final_equity = float(cash) * (1 + float(total_return))
    reported = {"total_return": total_return, "orders": full_period.get("orders"), "final_equity": final_equity}
    five, noted = {}, {}
    if store == intraday.TRACK:
        five = {"timing": Timing(read_schedule(code), spec["placement_bars"]),
                "audit_checks": lambda: _development_check(runner, codes, dev_data, tag, groups, dev_signals, noted)}
    replays = _in_processes(Work(development, code, dev_signals, runner, tag)) if five else None
    subject = Subject(make_source=sources, declared=dict(spec["params"]), code=code, reported=reported,
                      trials=trials["total"], prior_holdout_runs=prior, allowed_funds=allowed,
                      signals_from=signals_from(dev_signals, stand_ins), claim=claim_of(spec),
                      max_risk=spec.get("max_risk"), **five, **({"discount": taken["d"], "seen_bars": taken["seen_bars"]} if taken else {}))

    def each_closed(function, items):
        # a replay in a process of its own closes the strategies it started there itself
        def replay(item):
            try:
                return function(item)
            finally:
                sources.close()
        return side_by_side(replay, items)

    state: dict = {"released": None, "holdout": None, "label": None}

    def release_holdout():
        # Reached only from inside evaluate, after gates 1 to 5 passed, and at most once.
        if state["released"] is not None:
            raise RuntimeError("the holdout was released already in this evaluation")
        state["released"] = ledger.record_holdout_release({
            "checksum": checksum, "strategy_id": strategy_id, "signals": list(spec["signals"]),
            "store": store, "seen_through": seen_through, "holdout_last_day": last_day,
            "holdout_bars": holdout_bars, "prior_holdout_runs": prior, "claim": claim_of(spec)})
        # From here on the holdout counts as used, whatever happens.
        full = _load(inst, storage, store, last_day, symbols=list(dev.market.symbols))
        state["holdout"] = {"store_index_sha256": full.index_sha256, "bars_loaded": len(full.market)}
        if days_of(full.market) != dev_days + holdout_bars:
            raise ValueError("the loaded holdout length does not match the calendar")
        state["label"] = full.market.label
        inputs, _ = _account(inst, store, full, sim)
        try:
            full_data, _ = signal_data(ledger, codes, full, storage, runner, tag)
            full_signals = _signal_values(runner, codes, full_data, tag, **ranked)
        except ValueError as e:
            if stopped(e) is not None:           # by the machine: `evaluate` records the test as not finished
                raise
            raise HoldoutRejected({"name": "signals_recomputed", "rule": "every signal can be recomputed on the "
                                   "history up to the holdout's last day", "numbers": {"error": str(e)}}) from None
        changed = changed_signals(dev_signals, full_signals, development.market)
        if changed:
            raise HoldoutRejected({"name": "signals_unchanged", "rule": "each signal's values on the development bars "
                                   "are the same when it is recomputed on the longer history",
                                   "numbers": {"changed": changed}})
        if codes:
            started_check = time.perf_counter()
            # Use the registration draw on the new bars alone, with one batch of sandbox jobs.
            cutoffs = _cutoffs(full.market, n_dev)
            try:
                changed = _holdout_changes(runner, codes, full_data, tag, groups, full_signals, cutoffs)
            except ValueError as e:
                if stopped(e) is not None:
                    raise
                raise HoldoutRejected({"name": "signals_recomputed", "rule": "every signal can be recomputed "
                                       "on histories cut inside the holdout", "numbers": {"error": str(e)}}) from None
            finally:
                state["holdout"].update(signal_cutoffs=cutoffs, signal_check_seconds=time.perf_counter() - started_check)
            if changed:
                raise HoldoutRejected({"name": "holdout_signals_unchanged", "rule": "withholding later holdout bars "
                                       "leaves every earlier signal value unchanged", "numbers": {"changed": changed}})
        sources.prepare(inputs.market, full_signals)
        return inputs

    record = {
        "strategy_id": strategy_id, "checksum": checksum, "title": spec.get("title"), "store": store,
        "store_kind": spec.get("store_kind"), "seen_through": seen_through, "signals": spec["signals"],
        "stand_ins": stand_ins, "params": spec["params"], "claim": claim_of(spec), "holdout_requested": release,
        "holdout": {"last_day": last_day, "bars": holdout_bars},
        "subject": {"trials": trials, "prior_holdout_runs": prior, "reported": reported},
        "funds": {"rule": allowed is not None, "allowed": None if allowed is None else sorted(allowed)},
        "max_risk": spec.get("max_risk"),
        "simulator_same_as_submission": spec.get("simulator") == sim, "measured_with": frozen,
        "started": started,
        **({"web_source": {**taken, "from": idea["from"]}} if taken else {}),
        # what is counted in bars above and in the report is sessions there
        **({**{k: spec[k] for k in ("interval", "schedule", "placement_bars")}, "counted_in": "sessions"} if five else {}),
    }
    if review is not None:
        record.update(review=review, run=review["run"])
    else:
        record["reviews"] = _earlier_reviews(ledger, strategy_id)
    try:
        evaluation = evaluate(subject, development, release_holdout=release_holdout if release else None,
                              settings=in_store(settings, names_in_store(inst, store, dev.market.symbols)),
                              constraints=local["constraints"],
                              starting_cash=local["starting_cash"], holdout_bars=holdout_bars,
                              benchmark_fund=local["benchmark_fund"], side_by_side=side_by_side and each_closed or replays,
                              for_report=for_report, despite_weaknesses=final_test,
                              before_release=say and (lambda gates: say(chance_line(gates, settings, claim_of(spec)))))
    except Exception as exc:
        if isinstance(exc, CannotJudge) and state["released"] is None:
            raise EvaluationError(f"the claim {claim_of(spec)} of {strategy_id} cannot be judged: {exc}") from None
        if state["released"] is None and (isinstance(exc, NotFinished) or stopped(exc) is not None):
            raise EvaluationNotFinished(str(exc if isinstance(exc, NotFinished) else NotFinished(stopped(exc)))) from None
        if state["released"] is not None:
            # the holdout is spent: what happened is recorded, then the error goes on
            record.update(verdict=ERROR, failure_category=ERROR, failure=None, report=None, thresholds=settings,
                          holdout_released=True, release=state["released"], error=f"{type(exc).__name__}: {exc}"[:500],
                          stopped=str(exc) if isinstance(exc, Unreachable) else stopped(exc),
                          finished=_now(), seconds=time.perf_counter() - clock)
            record["holdout"].update(state["holdout"] or {})
            _write(inst, ledger, record, None)
        raise
    finally:
        sources.close()
        _remove_jobs(runner, tag)
    report = evaluation.as_dict()
    if noted:
        record["development_check"] = noted
    if evaluation.sizes:
        record["sizes_by_time_of_day"] = evaluation.sizes
    if evaluation.whole_day:
        record["whole_day"] = evaluation.whole_day
    if evaluation.plain_rule:
        record["plain_rule"] = evaluation.plain_rule
    first = evaluation.measured_from
    record.update(verdict=evaluation.verdict, failure_category=failure_category(evaluation.failure),
                  failure=evaluation.failure, weaknesses=evaluation.weaknesses, report=report, figures=evaluation.figures, thresholds=evaluation.settings,
                  maximum_risk=_risk_days(evaluation.maximum_risk, development.market.label, state["label"]),
                  holdout_released=evaluation.holdout_released, release=state["released"],
                  measured_from={**described(development.market, first, dev_signals, stand_ins, funds),
                                 "development_bars": n_dev, "reported": _reported_start(spec)},
                  finished=_now(), seconds=time.perf_counter() - clock)
    record["holdout"].update(state["holdout"] or {})
    holdout_first = next((g["numbers"].get("first_bar") for g in report["gates"] if g["name"] == "holdout"), None)
    if holdout_first is not None and state["label"] is not None:
        # the holdout run's own first bar: the holdout's first, or later by the same rule
        record["holdout"]["measured_from"] = {"day": state["label"](holdout_first), "bar": holdout_first}
    return _write(inst, ledger, record, evaluation)


def _risk_days(found: dict, development, full) -> dict:
    """Maximum risk for each period, with the day of the highest as the store labels it."""
    return {period: {**risk, "highest_day": (full if period == "holdout" else development)(risk["highest_bar"])}
            for period, risk in found.items()}


def _write(inst: Instance, ledger: Ledger, record: dict, evaluation) -> dict:
    record = ledger.write_evaluation(record)
    folder = inst.reports_dir / "evaluations"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{record['evaluation_id']}-{record['strategy_id']}.txt"
    path.write_text(report_text(record, evaluation))
    return dict(record, report_path=str(path))


def report_text(record: dict, evaluation=None) -> str:
    """The owner's full report: what was evaluated, on what, and every gate's numbers."""
    reviews = [record["review"]] if record.get("review") else record.get("reviews", [])
    review_lines = ["Code review " + json.dumps(r, ensure_ascii=False) for r in reviews]
    if record.get("failure_category") == "code_review":
        return "\n".join([f"Evaluation {record['evaluation_id']} of {record['strategy_id']}",
                          *review_lines, "Verdict: rejected at code review. No gates ran. No holdout released."]) + "\n"
    if record.get("failure_category") == confirmation.UNCONFIRMED_SIGNAL:
        rule = record.get("signal_rule")
        lines = [f"  {sid}: {c['status']} ({c.get('reason')})" + (f", {confirmation.strength_text(rule, sid)}" if rule else "")
                 for sid, c in (record.get("unconfirmed") or {}).items()]
        why = ("the strategy reads a signal that is not confirmed on the bars its finder never saw." if not rule else
               f"the strategy reads a signal it may not. It was submitted under the rule: {confirmation.may_read(rule)}.")
        return "\n".join([f"Evaluation {record['evaluation_id']} of {record['strategy_id']}", *review_lines,
                          f"Verdict: rejected: {why}", *lines, "No gates ran. No holdout released."]) + "\n"
    if record.get("failure_category") == NO_MEASURED_BAR:
        return "\n".join([f"Evaluation {record['evaluation_id']} of {record['strategy_id']}", *review_lines,
                          "Verdict: rejected: no bar to measure the strategy from. A strategy is measured from the "
                          "first bar on which every signal it reads, or the signal's stand-in, has a value and every "
                          "fund it may hold has a price.",
                          f"  never has one on the development bars: {', '.join(record.get('without_value') or [])}",
                          f"  stand-ins declared: {json.dumps(record.get('stand_ins') or {}, sort_keys=True)}",
                          "No gates ran. No holdout released."]) + "\n"
    t = record["subject"]["trials"]
    lines = [
        f"Evaluation {record.get('evaluation_id')} of {record['strategy_id']}: {record.get('title')}",
        f"Checksum: {record['checksum']}",
        *review_lines,
        f"Store: {record['store']}, seen through {record['seen_through']}; signals: "
        f"{', '.join(record['signals']) or 'none'}; parameters: {json.dumps(record['params'], sort_keys=True)}",
        f"Claim: {DESCRIBED[claim_of(record)]}",
        *_measured_lines(record),
        *_timing_lines(record),
        f"Holdout: {record['holdout']['bars']} {record.get('counted_in', 'bars')} to {record['holdout']['last_day']}"
        f"{'' if record['holdout_requested'] else ' (not requested: --no-holdout)'}",
        *_source_lines(record),
        f"Trials behind it: {t['total']} (developer run {t['run']}, signals "
        f"{json.dumps(t['signals'], sort_keys=True)}; reported, deciding nothing); earlier holdout runs in its "
        f"signal families: {record['subject']['prior_holdout_runs']}",
        f"Simulator settings the same as at submission: {'yes' if record['simulator_same_as_submission'] else 'NO'}",
        f"Failure category: {record.get('failure_category') or '-'}",
        f"Engine commit: {record['measured_with'].get('engine_commit')}"
        f"{' (modified)' if record['measured_with'].get('engine_modified') else ''}",
        f"Started {record['started']}, finished {record.get('finished')}, {record.get('seconds', 0):.1f} s",
        "",
    ]
    if "signal_check_seconds" in record["holdout"]:
        lines.append(f"Checking signals inside the holdout took {record['holdout']['signal_check_seconds']:.2f} s.")
    if record.get("verdict") == ERROR:
        lines += [f"Verdict: error after the holdout was released: {record.get('error')}",
                  "The holdout counts as used."]
    else:
        lines += _figures_lines(record)
        if beside := whole_day_lines(record):
            lines += [*beside, ""]
        lines += plain_lines(record.get("plain_rule", {}))
        lines.append(render(evaluation if evaluation is not None else record["report"]))
    return "\n".join(lines) + "\n"


def _timing_lines(record: dict) -> list[str]:
    """When a five-minute strategy decides, and what its figures count."""
    if record.get("interval") != "5m":
        return []
    times = record["schedule"]
    asked = "at every bar" if times["decisions"] == "every" else "at " + ", ".join(times["decisions"])
    return [f"Five-minute bars: decides {asked}; an order then takes {record['placement_bars']} bar(s) to place"
            f"{'; ends every session without holdings' if times['flat'] else ''}. The gates count sessions: where a figure below "
            "says bars or daily, one session is one. The fixed mix holds the strategy's average sizes by time of day and pays no costs."]


def _source_lines(record: dict) -> list[str]:
    """What the web source behind the strategy, or behind a signal it reads, took off the holdout's result."""
    found = record.get("web_source")
    if not found:
        return []
    return [f"Web source: {found['from']}. {found['why']} The bar of the strategy test is raised by that much.",
            f"  d = {found['factor']:g} x s / sqrt(L x n) with s = {found['seen_years']:.2f} years seen of n = {found['years']:.2f}, and L = "
            f"{found['source_years']:.1f} years of data behind the source ({'stated' if found['source_years_stated'] else 'not stated'})"]


def _figures_lines(record: dict) -> list[str]:
    """Every claim's figures side by side and the maximum risk, for each period the evaluation reached."""
    names = {"development": "On development bars", "holdout": "In the holdout",
             "holdout_seen": "In the part of the holdout that its web source can have seen", "holdout_after": "In the rest of the holdout"}
    return [line for period, found in (record.get("figures") or {}).items()
            for line in (f"{names[period]}, beside the fixed mix:", *figure_lines(found),
                         *(risk_lines(record["maximum_risk"][period], record.get("max_risk"))
                           if period in (record.get("maximum_risk") or {}) else ()), "")]


def _measured_lines(record: dict) -> list[str]:
    """The lines of the report that say where the measurement starts."""
    lines = []
    if record.get("stand_ins"):
        lines.append("Stand-ins: " + ", ".join(f"{other} for {sid}" for sid, other in record["stand_ins"].items()))
    found = record.get("measured_from")
    if found:
        text = (f"Measured from: {found['day']} (bar {found['bar']}; {found['bars']} of {found['development_bars']} "
                "development bars), the first day on which every signal it reads has a value and every fund it "
                "may hold has a price. Every gate's simulations and benchmarks start there.")
        reported = found.get("reported")
        if reported is not None and reported.get("bar") != found["bar"]:
            text += f" The developer's backtest was measured from {reported.get('day')} (bar {reported.get('bar')})."
        elif reported is None and found["bar"] > 0:
            text += (" The developer's backtest recorded no first measured day: it was made before the rule, from "
                     "the first bar, so its figures can differ from those here.")
        lines.append(text)
    held = (record.get("holdout") or {}).get("measured_from")
    if held:
        lines.append(f"Holdout measured from: {held['day']} (bar {held['bar']})")
    return lines


# ---------- calibration on an instance's own data ----------

def calibrate_evaluator(inst: Instance, store: str, *, n: int = 200, seed: int = 0, workers: int | None = None,
                        holdout_share: float = 0.2, storage: Storage | None = None) -> dict:
    """run_calibration on the development part of a store: its bars up to its cap, with the
    instance's simulator settings and thresholds. The calibration's own holdout is the last
    `holdout_share` of those development bars, so no bar after the cap is ever read and no
    strategy's holdout is touched. The known-good strategy runs on its made-up planted market.
    Writes a JSON and a text report under reports/calibration/ and returns the JSON's content."""
    from .ranking.strategies import figure_of, settings_of       # here, since the ranking reads evaluations

    if store not in STORE_ROOTS:
        raise ConfigError(f"store must be one of: {', '.join(STORE_ROOTS)}")
    if not 0 < holdout_share < 1:
        raise ValueError("holdout_share must lie between 0 and 1")
    settings, _last, raw = evaluation_config(inst)
    storage = storage or open_storage(inst)
    cap, _ = store_cap(inst, storage, store)
    sim = simulator_settings(inst)
    frozen = measured_with(inst)
    frozen["config_sha256"]["evaluation"] = hashlib.sha256(raw).hexdigest()
    frozen["simulator"] = sim
    dev = _load(inst, storage, store, cap)
    frozen["store_index_sha256"] = dev.index_sha256
    inputs, local = _account(inst, store, dev, sim)
    bars = len(inputs.market)
    inner_cap = bars - int(round(bars * holdout_share))
    if inner_cap < 2 or bars - inner_cap < 2:
        raise EvaluationError(f"the store has {bars} development bars, too few to calibrate on")
    started = _now()
    result = run_calibration(inputs, inner_cap, n=n, seed=seed, settings=settings, constraints=local["constraints"],
                             starting_cash=local["starting_cash"], benchmark_fund=local["benchmark_fund"],
                             holdout_diagnostic=True, workers=workers, ranked=partial(figure_of, settings_of(inst)))
    report = {
        "store": store, "store_cap": cap if isinstance(cap, int) else cap.isoformat(), "n": n, "seed": seed,
        "development_bars": bars, "calibration_cap_bar": inner_cap, "calibration_holdout_bars": bars - inner_cap,
        "first_day": inputs.market.label(0), "calibration_holdout_first_day": inputs.market.label(inner_cap),
        "last_day": inputs.market.label(bars - 1), "benchmark_fund": local["benchmark_fund"],
        "summary": result["summary"], "rows": result["rows"], "seconds": result["seconds"],
        "thresholds": result["settings"], "measured_with": frozen, "started": started, "finished": _now(),
    }
    folder = inst.reports_dir / "calibration"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = folder / f"evaluator-{store}-{stamp}-seed{seed}"
    base.with_suffix(".json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False, default=str)
                                         + "\n")
    base.with_suffix(".txt").write_text(calibration_text(report))
    return dict(report, report_paths=[str(base.with_suffix(".json")), str(base.with_suffix(".txt"))])


def _share(x) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def _points(x) -> str:
    return "-" if x is None else f"{100 * x:+.1f}"


def calibration_text(report: dict) -> str:
    s = report["summary"]
    r = s["random"]
    lines = [
        f"Evaluator calibration on the {report['store']} store's development data "
        f"({report['first_day']} to {report['last_day']}, {report['development_bars']} bars)",
        f"Calibration holdout: the last {report['calibration_holdout_bars']} of those bars, from "
        f"{report['calibration_holdout_first_day']}; nothing after the store's cap {report['store_cap']} was read.",
        f"Random strategies: {r['n']}, seed {report['seed']}; {report['seconds']:.0f} s",
        "",
        "The random strategies have no edge. Share of them by the first gate that found a weakness or a fault; nothing stops there.",
        "At the holdout this counts those whose result does not clear the bar. Only a strategy without a weakness is run on it here.",
    ]
    lines += [f"  {gate}: {_share(share)}" for gate, share in r["stopped_at"].items()]
    passed = r.get("passed_gate")
    if passed:
        lines += ["", f"Random strategies with nothing against them up to and including each gate, of {passed['n']}:"]
        lines += [f"  {gate}: {passed[gate]}" for gate in GATES]
        lines.append(f"  whole chain: {passed['whole_chain']}")
    lines += ["", "Share of random strategies by verdict:"]
    lines += [f"  {verdict}: {_share(share)}" for verdict, share in r["verdicts"].items()]
    if r["failed_checks"]:
        lines += ["", "Weaknesses and faults at that first gate (a strategy can have several): "
                  + ", ".join(f"{k} {v}" for k, v in sorted(r["failed_checks"].items()))]
    fp = s["false_pass"]
    lines += ["", "Measured rates next to their targets (95% Wilson interval):"]

    def rate(name, item):
        low, high = item["interval_95"]
        target = "none" if item["target_at_most"] is None else _share(item["target_at_most"])
        lines.append(f"  {name}: {item['count']} of {item['n']} ({_share(item['share'])}), interval "
                     f"{_share(low)} to {_share(high)}; target at most {target}"
                     + ("" if item["consistent"] is None else f"; consistent: {'yes' if item['consistent'] else 'NO'}"))

    rate("without a weakness or a fault in gates 1 to 5", fp["reach_holdout"])
    rate("clearing the holdout's bar", fp["pass_overall"])
    if "family_bound" in fp:
        fb = fp["family_bound"]
        lines.append(f"  a family with no edge, over its {fb['tests']} tests, clears the bar of some test at most "
                     f"{_share(fb['at_most'])} of the time (alpha_holdout {fb['alpha_holdout']:g})")
    for name, item in fp["diagnostics"].items():
        rate(name.replace("_", " "), item)
    if rank := s.get("ranked"):
        clean, good = rank["spotless"], rank["known_good"]
        lines += ["", "Where `research strategies rank` would put them, by its figure in percentage points a year, from development alone:",
                  f"  random strategies (no edge), {rank['n']}: half are below {_points(rank['median'])}, the best tenth starts at "
                  f"{_points(rank['best_tenth_from'])}, the highest has {_points(rank['highest'])}; {rank['above_zero']} are above zero",
                  f"  those of them without a weakness, {clean['n']}: {', '.join(map(_points, clean['figures'])) or '-'}",
                  f"  the known-good strategy: {_points(good)}; {rank['above_known_good'] if good is not None else '-'} random ones stand above it",
                  "  planted flaws: " + ", ".join(f"{name} {_points(x)}" for name, x in rank["flaws"].items())]
    lines += ["", "Planted flaws:"]
    for name, f in s["flaws"].items():
        lines.append(f"  {name}: {f['verdict']}, first caught by {f['stopped_at']} ({', '.join(f['failed_checks']) or 'its result'}; expected "
                     f"{f['expected_gate']}); caught where expected: {'yes' if f['caught_where_expected'] else 'NO'}")
    kg = s["known_good"]
    if kg:
        lines += ["", f"Known-good strategy (made-up planted market): {kg['verdict']}"
                      f"{'' if kg['stopped_at'] is None else ', first caught by ' + kg['stopped_at']}, development t "
                      f"{kg['development_t']}, evidence share {kg['evidence_share']}"]
    return "\n".join(lines) + "\n"


__all__ = ["EvaluationError", "NO_TESTS", "SIGNAL_CHANGED", "unconfirmed_signals", "calibrate_evaluator", "checked_spec", "combined_trials",
           "evaluate_strategy", "evaluation_config", "holdout_span", "prior_holdout_runs", "report_text",
           "signal_trials", "trials_behind"]
