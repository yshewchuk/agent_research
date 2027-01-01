"""Command-line entry point: `research`.

Every command except init, check-repo, install-hook, setup-runner and luck-trial takes the instance from
--instance PATH or the RESEARCH_INSTANCE environment variable. There is no default.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import shlex
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

from .agents import AgentError
from .agents.cli import add_parsers as add_agent_parsers
from .assignments import (STORES, draw, draw_for, for_instance, left_out, load_sets, on_store, report as round_report, report_whole,
                          write_round, write_sessions)
from . import downloads
from .cache import Cache, CacheLimitExceeded
from .calibration import build_calibration_store
from .config import ENV_VAR, ConfigError, Instance, resolve_instance
from .curated import FUNDS_SOURCES, build_curated, load_index, read_dataset
from .evaluation import EvaluationError, calibrate_evaluator, calibration_text, evaluate_strategy
from .gates.findings import NO_TESTS_LEFT, NOT_RELEASED
from .ingest import auctions, cboe, orats, prices, stress, treasury
from .ingest.daily_files import PublicFiles, SourceError
from .ingest.eodhd import BASE_URL as EODHD_BASE_URL, KEEP_CALLS, EodhdClient, EodhdError
from .ingest.eodhd_intraday import ingest_eodhd_intraday
from .ingest.eodhd_sample import ingest_eodhd_sample, sample_settings
from .ingest.funds import ingest_funds
from .ingest.intraday import ingest_intraday
from .ingest.market_days import ingest_market_days
from .ingest.massive import MassiveClient, MassiveError
from .ingest.yahoo import BASE_URL as YAHOO_BASE_URL, YahooClient, YahooError, ingest_yahoo_funds
from .instance import InitError, init_instance
from .ledger import REQUEST_MARKS, Ledger, LedgerError
from .ledger_copies import add_parsers as add_copies_parsers
from .paper_page import add_parsers as add_paper_parsers
from .purge import purge_data
from .quality import check_intraday, check_series, run_checks, write_report
from .repocheck import RepoCheckError, check_repo, install_hook
from .runner import RunnerError, runner_for
from .runner_setup import DEFAULT_DIR, DEFAULT_PYTHON, DEFAULT_USER, SetupError, setup_runner
from .runnercheck import check_runner, format_report
from .registered import add_parsers as add_registered_parsers
from .runs import ROLES, RunError, end_run, list_runs, start_run
from .series import SeriesError, catalogue as series_catalogue, series_settings
from .sessions import EXCHANGE_TZ, last_completed
from .storage import OutsideLakeError, StorageError, open_storage
from .tools import SOME_RUNS_ONLY, TOOL_NAMES, ToolError, call_tool
from .upgrade import UpgradeError, apply_upgrade, format_report as format_upgrade_report, inspect_instance
from .util import parse_date
from .workingcopy import DEFAULT_DATASETS, STORE_ROOTS, parse_cap, working_copy


def make_client(inst: Instance) -> MassiveClient:
    s = inst.data_settings.get("massive") or {}
    if int(s.get("max_concurrent_requests", 5)) < 1:
        raise ConfigError("massive.max_concurrent_requests must be at least 1 in config/data.yaml")
    return MassiveClient(
        inst.secret("MASSIVE_API_KEY"),
        base_url=s.get("base_url", "https://api.massive.com"),
        max_concurrent=min(int(s.get("max_concurrent_requests", 5)), 5),
    )


def funds_source(inst: Instance) -> str:
    """Where fund data comes from: `funds_source` in config/data.yaml, Massive when absent."""
    value = inst.data_settings.get("funds_source") or "massive"
    if value not in FUNDS_SOURCES:
        raise ConfigError(f"funds_source in config/data.yaml must be one of {', '.join(FUNDS_SOURCES)}, not {value!r}")
    return value


def make_yahoo_client(inst: Instance) -> YahooClient:
    s = inst.data_settings.get("yahoo") or {}
    interval = s.get("min_seconds_between_requests", 1.0)
    if isinstance(interval, bool) or not isinstance(interval, (int, float)) or interval < 0.5:
        raise ConfigError("yahoo.min_seconds_between_requests in config/data.yaml must be a number of at least 0.5")
    return YahooClient(base_url=s.get("base_url", YAHOO_BASE_URL), min_interval=float(interval))


def make_cboe_client(inst: Instance) -> cboe.CboeClient:
    return cboe.CboeClient(base_url=series_settings(inst)["cboe"].get("base_url") or cboe.BASE_URL)


def make_treasury_client(inst: Instance) -> treasury.TreasuryClient:
    return treasury.TreasuryClient(base_url=series_settings(inst)["treasury"].get("base_url") or treasury.BASE_URL)


def make_orats_client(inst: Instance) -> orats.OratsClient:
    """The ORATS client, once the owner has said the history may be downloaded."""
    s = series_settings(inst)["orats"]
    if s.get("download") is not True:
        raise ConfigError("ORATS history is not downloaded until series.orats.download is true in config/data.yaml. "
                          "Read ORATS's terms first: docs/series.md has the clauses on storage, keeping the data "
                          "after cancelling, and sharing")
    return orats.OratsClient(inst.secret("ORATS_API_KEY"), base_url=s.get("base_url") or orats.BASE_URL)


def make_files_client(inst: Instance) -> PublicFiles:
    return PublicFiles()


DAILY_SOURCES = {m.SOURCE: m for m in (prices, auctions, stress)}


def ingest_daily_source(inst: Instance, source: str, storage, cache: Cache, through: date, today: date) -> dict:
    """Bring one of DAILY_SOURCES up to the session `through` (engine/ingest/daily_files.py)."""
    settings = series_settings(inst)[source]
    if source == auctions.SOURCE:
        return auctions.ingest_auctions(make_files_client(inst), storage, cache, settings, through, today)
    if source == stress.SOURCE:
        return stress.ingest_stress(make_files_client(inst), storage, cache, settings, through, today)
    if settings.get("download") is not True:
        raise ConfigError("prices are not downloaded from EODHD until series.prices.download is true in config/data.yaml")
    return prices.ingest_prices(_eodhd(inst)[0], storage, cache, prices.codes_of(settings), through, today)


def market_days_start(inst: Instance) -> date:
    """The first day of the market-days download: `market_days_start` in config/data.yaml (the
    first day of the Massive plan), or history_start if that is later or the setting is absent.
    Fund history from Yahoo may begin long before the Massive plan does."""
    data = inst.data_settings
    start = parse_date(data["history_start"])
    if data.get("market_days_start"):
        start = max(start, parse_date(data["market_days_start"]))
    return start


def _yesterday() -> date:
    return (datetime.now(timezone.utc) - timedelta(days=1)).date()


def _add_instance(p: argparse.ArgumentParser) -> None:
    p.add_argument("--instance", metavar="PATH", help="instance directory (default: $RESEARCH_INSTANCE)")


def build_parser() -> argparse.ArgumentParser:
    from .daily import cmd_daily

    ap = argparse.ArgumentParser(prog="research", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init", help="create an instance directory from the templates")
    p.add_argument("path")
    p.add_argument("--kind", choices=["research", "calibration"], default="research")
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("upgrade-instance",
                       help="report what differs from the current templates, and optionally update the instance")
    _add_instance(p)
    p.add_argument("--apply", action="store_true", help="write the update (after backing up config/ and roles/)")
    p.add_argument("--roles", action="store_true",
                   help="with --apply, replace differing role texts in roles/ with the templates")
    p.add_argument("--take-new-defaults", action="store_true",
                   help="with --apply, update settings that still hold a recorded old template default")
    p.set_defaults(func=cmd_upgrade_instance)

    p = sub.add_parser("daily", help="bring data and paper trading up to date")
    _add_instance(p)
    p.add_argument("--dry-run", action="store_true", help="show the plan without downloading or writing anything")
    p.set_defaults(func=cmd_daily)

    p = sub.add_parser("ingest", help="download vendor data into the raw zone")
    isub = p.add_subparsers(dest="what", required=True)
    f = isub.add_parser("funds", help="daily bars, splits and dividends for the universe")
    _add_instance(f)
    f.add_argument("--universe", metavar="FILE", help="use this universe file instead of config/universe.yaml")
    f.add_argument("--to", metavar="DATE", help="last bar date (default: yesterday, UTC)")
    f.add_argument("--refresh-reference", action="store_true",
                   help="fetch splits and dividends again as a new dated file (Yahoo: the whole history again)")
    f.set_defaults(func=cmd_ingest_funds)
    i = isub.add_parser("intraday", help="unadjusted five-minute bars for the universe")
    _add_instance(i)
    i.add_argument("--to", metavar="DATE", help="last completed trade date (default: yesterday, New York)")
    i.set_defaults(func=cmd_ingest_intraday)
    m = isub.add_parser("market-days", help="whole-market daily bars, one raw file per weekday")
    _add_instance(m)
    m.add_argument("--from", dest="start", metavar="DATE",
                   help="first day (default: the later of history_start and market_days_start in config/data.yaml)")
    m.add_argument("--to", metavar="DATE", help="last day (default: yesterday, UTC)")
    m.add_argument("--retry-empty", action="store_true", help="ask again for days recorded as holidays")
    m.set_defaults(func=cmd_ingest_market)
    c = isub.add_parser("cboe", help="Cboe's volatility indices, the whole history of each (series: read, never held)")
    _add_instance(c)
    c.add_argument("--index", action="append", metavar="NAME",
                   help="one index (repeatable; default: series.cboe.indices in config/data.yaml, or all the engine knows)")
    c.add_argument("--refresh", action="store_true", help="download again even if already checked today")
    c.set_defaults(func=cmd_ingest_cboe)
    t = isub.add_parser("treasury", help="daily US Treasury rates, nominal and real, a file a year (series: read, never held)")
    _add_instance(t)
    t.add_argument("--refresh", action="store_true", help="download every year again, not only those that can have changed")
    t.set_defaults(func=cmd_ingest_treasury)
    o = isub.add_parser("orats", help="per-fund implied volatility from ORATS: one request for each fund's history")
    _add_instance(o)
    o.add_argument("--ticker", action="append", metavar="T", help="one fund (repeatable; default: the universe)")
    o.add_argument("--to", metavar="DATE", help="last trade date wanted (default: yesterday, UTC)")
    o.add_argument("--refresh", action="store_true", help="ask again for every fund, as a new dated file")
    o.set_defaults(func=cmd_ingest_orats)
    for name, about in (("prices", "currencies, gold and oil from EODHD, one call for each code"),
                        ("auctions", "announced auctions of US Treasury notes and bonds"),
                        ("stress", "the OFR Financial Stress Index and its parts")):
        d = isub.add_parser(name, help=f"{about} (series: read, never held)")
        _add_instance(d)
        d.set_defaults(func=cmd_ingest_daily_source)
    e = isub.add_parser("eodhd-sample", help="a yearly sample of US stocks from EODHD, failed companies included")
    _add_instance(e)
    e.add_argument("--refetch-before", metavar="DATE",
                   help="download again the members' histories and split lists fetched before this day")
    e.add_argument("--rechoose", nargs="*", type=int, metavar="YEAR",
                   help="choose already-chosen years again from stored files without re-downloading (all if none given)")
    e.set_defaults(func=cmd_ingest_eodhd_sample)
    e = isub.add_parser("eodhd-intraday", help="one-minute bars for the universe from EODHD")
    _add_instance(e)
    e.add_argument("--ticker", action="append", metavar="T", help="one fund (repeatable; default: the universe)")
    e.add_argument("--to", metavar="DATE", help="last day, UTC (default: three days ago)")
    e.set_defaults(func=cmd_ingest_eodhd_intraday)

    p = sub.add_parser("compare-sources", help="compare Massive's and Yahoo's fund data over a common span")
    _add_instance(p)
    p.add_argument("--from", dest="start", required=True, metavar="DATE", help="first day of the span")
    p.add_argument("--to", required=True, metavar="DATE", help="last day of the span")
    p.add_argument("--universe", metavar="FILE", help="use this universe file instead of config/universe.yaml")
    p.add_argument("--ticker", action="append", metavar="T", help="repeatable: only these funds")
    p.set_defaults(func=cmd_compare_sources)

    p = sub.add_parser("build-curated", help="build the curated zone and its index from the raw zone")
    _add_instance(p)
    p.add_argument("--full", action="store_true", help="rebuild everything even if inputs are unchanged")
    p.set_defaults(func=cmd_build_curated)

    p = sub.add_parser("working-copy", help="pull a capped working copy into cache/ (deleted afterwards)")
    _add_instance(p)
    p.add_argument("--cap", required=True, help="latest known_date to include: YYYY-MM-DD, or a day number for disguised stores")
    p.add_argument("--store", choices=sorted(STORE_ROOTS), default="curated")
    p.add_argument("--dataset", action="append", choices=["bars_daily", "splits", "dividends", "market_daily"],
                   help="repeatable; default: bars_daily, splits, dividends")
    p.add_argument("--keep", action="store_true", help="keep the folder for inspection")
    p.set_defaults(func=cmd_working_copy)

    p = sub.add_parser("build-calibration", help="build a disguised or pure-noise store in a calibration instance")
    _add_instance(p)
    p.add_argument("--source", required=True, metavar="PATH", help="research instance whose curated data is the source")
    p.add_argument("--mode", required=True, choices=["disguised", "noise"])
    p.add_argument("--seed", required=True, type=int)
    p.set_defaults(func=cmd_build_calibration)

    p = sub.add_parser("check-data", help="write a data quality report to reports/")
    _add_instance(p)
    p.add_argument("--store", choices=sorted(STORE_ROOTS), default="curated")
    p.set_defaults(func=cmd_check_data)

    p = sub.add_parser("purge-data", help="empty the lake folder and the cache, nothing else; the copies of the ledger stay")
    _add_instance(p)
    p.add_argument("--yes", action="store_true", help="confirm")
    p.add_argument("--ledger-copies", action="store_true",
                   help="remove this instance's copies of its ledger too; those of other instances always stay")
    p.set_defaults(func=cmd_purge)

    p = sub.add_parser("check-repo", help="fail if the repository tracks or stages credentials, data or results")
    p.add_argument("--repo", default=".", metavar="PATH")
    p.add_argument("--instance", metavar="PATH",
                   help="optional (default: $RESEARCH_INSTANCE if set): also refuse this instance's own bucket, role and account id")
    p.set_defaults(func=cmd_check_repo)

    p = sub.add_parser("install-hook", help="install check-repo as a git pre-commit hook")
    p.add_argument("--repo", default=".", metavar="PATH")
    p.set_defaults(func=cmd_install_hook)

    p = sub.add_parser("setup-runner", help="build the runtime and the system user that submitted code runs as (as root)")
    p.add_argument("--dir", default=DEFAULT_DIR, metavar="PATH", help=f"where to build the runtime (default: {DEFAULT_DIR})")
    p.add_argument("--user", default=DEFAULT_USER, metavar="NAME", help=f"system user to run as (default: {DEFAULT_USER})")
    p.add_argument("--python", default=DEFAULT_PYTHON, metavar="PATH",
                   help=f"world-readable interpreter to build from (default: {DEFAULT_PYTHON})")
    p.add_argument("--copy-from-engine", action="store_true",
                   help="copy numpy and pandas from the engine's environment instead of downloading them")
    p.set_defaults(func=cmd_setup_runner)

    p = sub.add_parser("check-runner", help="report the runner's isolation layers and prove them with hostile probes")
    _add_instance(p)
    p.set_defaults(func=cmd_check_runner)

    p = sub.add_parser("run", help="start, end and list research runs")
    rsub = p.add_subparsers(dest="what", required=True)
    r = rsub.add_parser("start", help="create a run with one capped working copy; prints the run id")
    _add_instance(r)
    r.add_argument("--role", required=True, choices=list(ROLES))
    r.add_argument("--store", required=True, choices=["curated", "disguised", "noise", "intraday"],
                   help="intraday: five-minute bars for finders and developers")
    r.add_argument("--assignment", metavar="FILE", help="text of the assignment, recorded with the run")
    r.set_defaults(func=cmd_run_start)
    r = rsub.add_parser("end", help="delete the run's working copy and close its record")
    _add_instance(r)
    r.add_argument("run")
    r.set_defaults(func=cmd_run_end)
    r = rsub.add_parser("list", help="list runs")
    _add_instance(r)
    r.set_defaults(func=cmd_run_list)
    r = rsub.add_parser("looked", help="which funds, fields and outcomes a run's calls looked at, for the owner")
    _add_instance(r)
    r.add_argument("run")
    r.set_defaults(func=cmd_run_looked)

    p = sub.add_parser("draw-assignments", help="put a round of assignments together from building blocks, so that the "
                                                "sessions spread out")
    _add_instance(p)
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--role", choices=ROLES, help="a round for this role from daily and five-minute sets, in the shares that `rounds` "
                                                     "in config/assignment_sets.yaml gives them")
    which.add_argument("--set", dest="set_name", metavar="NAME", help="a round from this one set of config/assignment_sets.yaml")
    p.add_argument("--sessions", required=True, type=int, metavar="N", help="how many assignments to draw")
    p.add_argument("--store", choices=STORES, help="another store than the set's own: `disguised` for a made-up market, which "
                                                  "has no kinds of funds and daily bars only")
    p.add_argument("--seed", type=int, metavar="S", help="the same seed and settings give the same round (default: chosen, and shown)")
    p.add_argument("--dry-run", action="store_true", help="show the round and its first text without writing anything")
    p.set_defaults(func=cmd_draw_assignments)

    p = sub.add_parser("tool", help="call one of a run's tools; prints one JSON document")
    _add_instance(p)
    p.add_argument("name", choices=[*TOOL_NAMES, *SOME_RUNS_ONLY])
    p.add_argument("--run", required=True, metavar="RUN")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--json", dest="json_text", metavar="TEXT", help="the tool's input as a JSON object")
    g.add_argument("--input", metavar="FILE", help="file holding the tool's input as a JSON object ('-' for standard input)")
    p.set_defaults(func=cmd_tool)

    p = sub.add_parser("handoff", help="write and print the owner's page for one run")
    _add_instance(p)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", metavar="RUN_ID")
    g.add_argument("--latest", action="store_true", help="the run that started most recently")
    p.add_argument("--role", choices=ROLES, help="limit --latest to one role")
    p.set_defaults(func=cmd_handoff)

    p = sub.add_parser("tool-requests", help="what agents asked for to work better: list it, and record your answers")
    rsub = p.add_subparsers(dest="what", required=True)
    r = rsub.add_parser("list", help="requests that ask for much the same together, open ones first")
    _add_instance(r)
    r.add_argument("--open", action="store_true", help="only groups with a request you have not answered")
    r.set_defaults(func=cmd_tool_requests_list)
    r = rsub.add_parser("mark", help="record your answer beside one or several requests; no agent is told")
    _add_instance(r)
    r.add_argument("request", nargs="+", metavar="ID", help="a request's id, such as req-0001")
    r.add_argument("--as", dest="status", required=True, choices=list(REQUEST_MARKS),
                   help="open takes back an earlier mark")
    r.add_argument("--note", required=True, metavar="TEXT", help="what you decided, for your own record")
    r.set_defaults(func=cmd_tool_requests_mark)

    for kind in ("strategies", "signals"):
        p = sub.add_parser(kind, help=f"compare {kind} on development data")
        of_kind = p.add_subparsers(required=True)
        r = of_kind.add_parser("similar", help="group similar submissions for the owner")
        _add_instance(r)
        r.add_argument("--store", choices=[*STORE_ROOTS, "intraday"], help="one store only")
        if kind == "signals":
            r.add_argument("--since", required=True, type=date.fromisoformat, metavar="YYYY-MM-DD",
                           help="signals registered on or after this UTC date")
        r.set_defaults(func=cmd_similar, kind=kind)
        if kind == "strategies":
            r = of_kind.add_parser("rank", help="list strategies by what is expected of them from here, for the owner")
            _add_instance(r)
            r.add_argument("--store", default="curated", choices=[*STORE_ROOTS, "intraday"], help="default: curated")
            r.add_argument("--cards-only", action="store_true",
                           help="read the records and run nothing: near-copies and worst days are then not known")
            r.add_argument("--parallel", type=int, default=3, metavar="N", help="signals recomputed, or strategies run, at a time (default: 3)")
            r.add_argument("--check", type=Path, metavar="FOLDER",
                           help="instead of the list, test its order on a finished developer benchmark, where what came later is known")
            r.set_defaults(func=cmd_rank_strategies)
            r = of_kind.add_parser("shift", help="run a strategy again with its signals late, together and one by one: how much of the edge is left? For the owner")
            _add_instance(r)
            r.add_argument("--strategy", required=True, metavar="ID")
            r.set_defaults(func=cmd_shift_strategy)
        if kind == "signals":
            r = of_kind.add_parser("rank", help="list signals by the strength expected of them, with the chance that each is real, for the owner")
            _add_instance(r)
            r.add_argument("--store", required=True, choices=[*STORE_ROOTS, "intraday"])
            r.add_argument("--top", type=int, metavar="N", help="show only the first N (default: all)")
            r.add_argument("--kind", choices=["return", "relative return", "group return", "volatility", "downside volatility", "volume"],
                           help="show only signals on this kind of outcome, each at its place among all")
            r.add_argument("--cards-only", action="store_true",
                           help="read the cards and no data: near-copies and what a signal adds are then mostly unknown")
            r.add_argument("--parallel", type=int, default=3, metavar="N", help="signals recomputed at a time (default: 3)")
            r.set_defaults(func=cmd_rank_signals)
            r = of_kind.add_parser("new-days", help="measure every registered daily signal on days after it was registered and "
                                                    "after new_days_from in config/data.yaml, for the owner")
            _add_instance(r)
            r.add_argument("--parallel", type=int, default=3, metavar="N", help="signals recomputed at a time (default: 3)")
            r.set_defaults(func=cmd_new_days)

    p = sub.add_parser("recheck-signals", help="judge registered signals again by the confirmation rule in force; "
                                               "prints what would change")
    _add_instance(p)
    p.add_argument("--store", required=True, choices=["curated", "disguised", "noise", "intraday"])
    p.add_argument("--signal", action="append", metavar="ID", help="only this signal (may be repeated)")
    p.add_argument("--record", action="store_true",
                   help="also record the outcomes beside the cards: they then decide what a strategy may read")
    p.set_defaults(func=cmd_recheck_signals)

    from .luck.checks import CHECKS

    p = sub.add_parser("luck-trial", help="try checks on made-up signals and strategies whose truth is known; needs no instance")
    p.add_argument("--part", choices=["checks", "sets"], help="only this part (default: both)")
    p.add_argument("--check", action="append", choices=list(CHECKS), metavar="NAME", help="only this check (may be repeated)")
    p.add_argument("--cases", type=int, default=600, metavar="N", help="lucky signals to find (default: 600)")
    p.add_argument("--real", type=int, default=150, metavar="N", help="real ones of each kind (default: 150)")
    p.add_argument("--sets", type=int, default=400, metavar="N", help="funds with several signals (default: 400)")
    p.add_argument("--finder-bar", type=float, default=2.0, metavar="T", help="the t a finder registers from (default: 2)")
    p.add_argument("--no-unseen", action="store_true", help="also keep signals the unseen years did not confirm")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--processes", type=int, default=4)
    p.set_defaults(func=cmd_luck_trial)

    p = sub.add_parser("trace", help="trace a strategy or evaluation and check its links in the ledger")
    _add_instance(p)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--evaluation", metavar="EV_ID")
    g.add_argument("--strategy", metavar="STRATEGY_ID", help="use the latest evaluation if there is one")
    p.add_argument("--number", metavar="PATH",
                   help="a dotted path such as report.gates.stress.checks.late_fills.numbers.t "
                        "(gate and check names or zero-based positions)")
    p.set_defaults(func=cmd_trace)

    p = sub.add_parser("evaluate", help="evaluate a submitted strategy from the ledger and record the result")
    _add_instance(p)
    p.add_argument("--strategy", required=True, metavar="ID", help="the strategy's id, such as str-0001")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--no-holdout", action="store_true",
                   help="work out gates 1 to 5 and report, without releasing the holdout")
    g.add_argument("--final-test", action="store_true",
                   help="open the final test even if gates 1 to 5 found weaknesses; a fault still keeps it closed. It can be run once, "
                        "and a signal family has three")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("calibrate-evaluator",
                       help="run the evaluator's calibration set on a store's development data; writes a report")
    _add_instance(p)
    p.add_argument("--store", required=True, choices=sorted(STORE_ROOTS))
    p.add_argument("--n", type=int, default=200, help="random strategies (default: 200)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=None, help="processes (default: one per processor)")
    p.set_defaults(func=cmd_calibrate_evaluator)

    add_agent_parsers(sub, _add_instance)      # tool-server, agent run, agent score, agent trial
    add_paper_parsers(sub, _add_instance)      # paper update, paper show
    add_copies_parsers(sub, _add_instance)     # ledger-copies make, list, unpack
    add_registered_parsers(sub, _add_instance)     # score-registered
    return ap


def cmd_init(args) -> int:
    target = init_instance(args.path, args.kind)
    print(f"Created {args.kind} instance at {target}")
    print("Next: fill in .env, then edit config/storage.yaml, config/universe.yaml and config/data.yaml.")
    return 0


def cmd_upgrade_instance(args) -> int:
    if args.roles and not args.apply:
        raise ValueError("--roles requires --apply")
    if args.take_new_defaults and not args.apply:
        raise ValueError("--take-new-defaults requires --apply")
    inst = resolve_instance(args.instance)
    if not args.apply:
        print(format_upgrade_report(inspect_instance(inst)), end="")
        return 0
    result = apply_upgrade(
        inst,
        update_roles=args.roles,
        take_new_defaults=args.take_new_defaults,
        on_backup=lambda p: print(f"Backup: {p}"),
    )
    if not result.changed:
        print("Instance is already up to date; no files changed.")
        return 0
    if result.copied_configs:
        print(f"Copied missing config files: {', '.join(result.copied_configs)}")
    if result.updated_configs:
        print(f"Updated config files: {', '.join(result.updated_configs)}")
    if result.copied_roles:
        print(f"Copied missing role texts: {', '.join(result.copied_roles)}")
    if result.updated_roles:
        print(f"Replaced role texts: {', '.join(result.updated_roles)}")
    if result.copied_assignments:
        print(f"Copied missing assignments: {', '.join(result.copied_assignments)}")
    print("Validation passed.")
    return 0


def _tickers(inst: Instance, universe: str | None) -> list[str]:
    if universe:
        u = yaml.safe_load(Path(universe).read_text()) or {}
        tickers = sorted(set(u.get("tradeable") or []) | set(u.get("non_traded") or []))
    else:
        tickers = inst.all_tickers
    if not tickers:
        raise ConfigError("the universe is empty")
    return tickers


def cmd_ingest_funds(args) -> int:
    inst = resolve_instance(args.instance)
    source = funds_source(inst)
    storage = open_storage(inst)
    tickers = _tickers(inst, args.universe)
    start = parse_date(inst.data_settings["history_start"])
    end = parse_date(args.to) if args.to else _yesterday()
    if source == "yahoo":
        s = ingest_yahoo_funds(make_yahoo_client(inst), storage, Cache(inst), tickers, start, end,
                               refresh=args.refresh_reference)
    else:
        s = ingest_funds(make_client(inst), storage, Cache(inst), tickers, start, end,
                         refresh_reference=args.refresh_reference)
    print(f"Funds from {source}: {len(tickers)} tickers up to {end}; {s['downloaded_files']} raw files downloaded.")
    return 0


def cmd_compare_sources(args) -> int:
    from .ingest.compare import compare_fund, format_result, massive_frames, tolerance_text, yahoo_frames

    inst = resolve_instance(args.instance)
    start, end = parse_date(args.start), parse_date(args.to)
    if end < start:
        raise ValueError("--to is before --from")
    tickers = sorted(set(args.ticker)) if args.ticker else _tickers(inst, args.universe)
    massive, yahoo = make_client(inst), make_yahoo_client(inst)
    today = datetime.now(timezone.utc).date()
    failed, warned = [], []
    for t in tickers:
        r = compare_fund(t, massive_frames(massive, t, start, end), yahoo_frames(yahoo, t, start, end, today),
                         start, end)
        print(format_result(r))
        if not r["ok"]:
            failed.append(t)
        elif r["warnings"]:
            warned.append(t)
    print(tolerance_text())
    if warned:
        print(f"Agree, with warnings listed above: {', '.join(warned)}")
    if failed:
        print(f"{len(failed)} of {len(tickers)} funds differ beyond the tolerances: {', '.join(failed)}", file=sys.stderr)
        return 1
    print(f"All {len(tickers)} funds agree within the tolerances, {start} to {end}.")
    return 0


def _intraday_settings(inst: Instance) -> dict:
    settings = inst.data_settings.get("intraday", {})
    if not isinstance(settings, dict):
        raise ConfigError("intraday must be a mapping in config/data.yaml")
    if not isinstance(settings.get("extended_hours", False), bool):
        raise ConfigError("intraday.extended_hours must be true or false in config/data.yaml")
    return settings


def cmd_ingest_intraday(args) -> int:
    inst = resolve_instance(args.instance)
    tickers = inst.all_tickers
    if not tickers:
        raise ConfigError("the universe is empty")
    settings = _intraday_settings(inst)
    start = parse_date(settings.get("history_start", "2017-01-01"))
    today = datetime.now(ZoneInfo(EXCHANGE_TZ)).date()
    end = parse_date(args.to) if args.to else today - timedelta(days=1)
    if end >= today:
        raise ValueError("choose a completed date before today in New York")
    s = ingest_intraday(make_client(inst), open_storage(inst), Cache(inst), tickers, start, end)
    print(f"Five-minute bars: {len(tickers)} tickers up to {end}, {s['downloaded_files']} raw files downloaded.")
    return 0


def cmd_ingest_market(args) -> int:
    inst = resolve_instance(args.instance)
    storage = open_storage(inst)
    start = parse_date(args.start) if args.start else market_days_start(inst)
    end = parse_date(args.to) if args.to else _yesterday()
    s = ingest_market_days(make_client(inst), storage, Cache(inst), start, end, retry_empty=args.retry_empty)
    print(f"Market days {start} to {end}: {s['downloaded']} downloaded, {s['holidays']} holidays recorded, "
          f"{s['already_done']} already done, {s['pending_recent']} too recent to call.")
    return 0


def cboe_indices(inst: Instance, requested=None) -> list[str]:
    names = requested or series_settings(inst)["cboe"].get("indices") or list(cboe.DEFAULT_INDICES)
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ConfigError("config/data.yaml: series.cboe.indices must be a list of index names, e.g. [VIX, VVIX]")
    return list(dict.fromkeys(names))


def cmd_ingest_cboe(args) -> int:
    inst = resolve_instance(args.instance)
    names = cboe_indices(inst, args.index)
    s = cboe.ingest_cboe(make_cboe_client(inst), open_storage(inst), Cache(inst), names,
                         refresh=args.refresh)
    print(f"Cboe indices: {len(names)} asked for; {s['downloaded_files']} raw files downloaded, "
          f"{s['unchanged']} unchanged, {s['up_to_date']} already checked today.")
    return 0


def cmd_ingest_treasury(args) -> int:
    inst = resolve_instance(args.instance)
    s = treasury.ingest_treasury(make_treasury_client(inst), open_storage(inst), Cache(inst), refresh=args.refresh)
    print(f"Treasury rates: {s['downloaded_files']} raw files downloaded, {s['unchanged']} unchanged, "
          f"{s['up_to_date']} up to date.")
    return 0


def cmd_ingest_daily_source(args) -> int:
    inst, now = resolve_instance(args.instance), datetime.now(timezone.utc)
    through = last_completed(now)
    try:
        with inst.alone():                       # the daily update holds the instance itself and calls `ingest_daily_source`
            s = ingest_daily_source(inst, args.what, open_storage(inst), Cache(inst), through, now.date())
    except BlockingIOError:
        raise SourceError("a daily update, a ledger copy or another ingest is at work for this instance; nothing was asked for. "
                          "Run this again when it is done") from None
    print(f"{args.what.capitalize()} up to the session of {through}: {s['downloaded_files']} raw files stored, {s['unchanged']} parts "
          f"unchanged, {s['up_to_date']} up to date.")
    if s["behind"]:
        print(f"Not there yet, ask again later: {', '.join(s['behind'])}")
    return 0


def cmd_ingest_orats(args) -> int:
    inst = resolve_instance(args.instance)
    client = make_orats_client(inst)
    tickers = sorted(set(args.ticker)) if args.ticker else inst.all_tickers
    if not tickers:
        raise ConfigError("the universe is empty")
    end = parse_date(args.to) if args.to else _yesterday()
    s = orats.ingest_orats(client, open_storage(inst), Cache(inst), tickers, end, refresh=args.refresh)
    print(f"ORATS implied volatility: {len(tickers)} funds up to {end}; {s['requests']} requests made, "
          f"{s['downloaded_files']} raw files downloaded, {s['unchanged']} unchanged, {s['up_to_date']} up to date.")
    if s["no_history"]:
        print(f"ORATS has no history for: {', '.join(s['no_history'])}")
    return 0


def _eodhd(inst: Instance) -> tuple[EodhdClient, dict]:
    s = inst.data_settings.get("eodhd") or {}
    keep = s.get("keep_calls", KEEP_CALLS)
    if type(keep) is not int or keep < 0:
        raise ConfigError("eodhd.keep_calls in config/data.yaml must be a whole number of at least 0")
    return EodhdClient(inst.secret("EODHD_API_KEY"), base_url=s.get("base_url", EODHD_BASE_URL), keep_calls=keep), s


def _eodhd_result(s: dict) -> int:
    print(f"{s['calls']} EODHD calls used, {s['downloaded_files']} raw files downloaded.")
    if s["stopped"]:
        print(f"Not finished: {s['stopped']}. Run the same command again after midnight UTC to go on.")
    return 1 if s["stopped"] or s.get("refused") or s.get("failed_ranges") else 0


def _codes(codes: list[str]) -> str:
    return f"{len(codes)} ({', '.join(codes[:20])}{', ...' if len(codes) > 20 else ''})"


def cmd_ingest_eodhd_sample(args) -> int:
    inst = resolve_instance(args.instance)
    client, settings = _eodhd(inst)
    rechoose = True if args.rechoose == [] else (args.rechoose or False)
    s = ingest_eodhd_sample(client, open_storage(inst), Cache(inst), sample_settings(settings.get("sample")),
                            parse_date(args.refetch_before) if args.refetch_before else None,
                            rechoose=rechoose, reports_dir=inst.reports_dir)
    print(f"EODHD sample: members chosen for {len(s['years'])} years, {len(s['new_years'])} of them now.")
    if s["rechosen_years"]:
        changed = ", ".join(s["changed_years"]) if s["changed_years"] else "none"
        print(f"Re-chosen: {', '.join(s['rechosen_years'])}; changed: {changed}.")
    if s["volume_check_calls"]:
        print(f"Split-basis history checks: {s['volume_check_calls']} EODHD calls.")
    if s["foreign_calls"]:
        print(f"Comparison with other exchanges: {s['foreign_calls']} EODHD calls.")
    if s["lists_unread"]:
        print(f"What could not be read of other exchanges: {_codes(s['lists_unread'])}")
    if s["report_path"]:
        print(f"Report: {s['report_path']}")
    for year, reasons in s["left_out"].items():
        for reason, codes in reasons.items():
            print(f"{year}: left out of the ranking, {reason}: {_codes(codes)}")
    for year, reason in s["refused"].items():
        print(f"{year}: no member chosen, {reason}. The next run tries again.")
    for year in s["not_ready"]:
        print(f"{year}: not chosen yet, the last days of December {year - 1} may not be published")
    for kind, codes in s["failed"].items():
        if codes:
            print(f"Requests for {kind} that kept failing: {_codes(sorted(codes))}")
    if s["no_history"]:
        print(f"Members without a history: {_codes(s['no_history'])}")
    return _eodhd_result(s)


def cmd_ingest_eodhd_intraday(args) -> int:
    inst = resolve_instance(args.instance)
    client, settings = _eodhd(inst)
    tickers = args.ticker or inst.all_tickers
    if not tickers:
        raise ConfigError("the universe is empty")
    start = parse_date(settings.get("intraday_start", "2004-01-01"))
    end = parse_date(args.to) if args.to else client.today() - timedelta(days=3)
    s = ingest_eodhd_intraday(client, open_storage(inst), Cache(inst), tickers, start, end)
    print(f"EODHD one-minute bars: {len(set(tickers))} tickers from {start} to {end}.")
    if s["no_bars"]:
        print(f"No bars for: {_codes(s['no_bars'])}")
    for error in s["failed_ranges"]:
        print(f"Failed, and asked for again by the next run: {error}")
    return _eodhd_result(s)


def build_store(inst, storage, full=False):
    extended = _intraday_settings(inst).get("extended_hours", False)
    settings = series_settings(inst)
    return build_curated(storage, full=full, funds_source=funds_source(inst), extended_hours=extended,
                         events=settings["events"], foreign_holidays=settings["foreign_holidays"])


def cmd_build_curated(args) -> int:
    inst = resolve_instance(args.instance)
    storage = open_storage(inst)
    report = build_store(inst, storage, args.full)
    idx = load_index(storage)
    print(f"Curated zone built: {len(idx['files'])} files in the index. Rebuilt: {report}")
    return 0


def cmd_working_copy(args) -> int:
    inst = resolve_instance(args.instance)
    datasets = tuple(args.dataset) if args.dataset else DEFAULT_DATASETS
    with working_copy(inst, open_storage(inst), parse_cap(args.cap), store=args.store,
                      datasets=datasets, keep=args.keep) as wc:
        print(f"Working copy with cap {args.cap} at {wc.path}")
        for ds, n in wc.rows.items():
            print(f"  {ds}: {n} rows")
    print("Kept for inspection; delete it when done." if args.keep else "Deleted.")
    return 0


def cmd_build_calibration(args) -> int:
    cal = resolve_instance(args.instance)
    source = Instance(args.source)
    info = build_calibration_store(cal, source, open_storage(source), open_storage(cal), args.mode, args.seed)
    print(f"Built the {args.mode} store: {info['funds']} funds, rows {info['rows']}.")
    if info["missing_in_source"]:
        print(f"Not in the source's curated zone (download them first): {', '.join(info['missing_in_source'])}")
    print(f"The mapping was written to {cal.secrets_dir} (not shown).")
    return 0


def check_data(inst, storage, store):
    root = STORE_ROOTS[store]
    idx = load_index(storage, root)
    dn = store != "curated"
    q = inst.data_settings.get("quality") or {}
    daily = read_dataset(storage, "bars_daily", root, idx, dn)
    r = run_checks(daily, read_dataset(storage, "splits", root, idx, dn),
                   read_dataset(storage, "dividends", root, idx, dn), float(q.get("jump_threshold", 0.25)))
    if not dn:
        check_intraday(r, storage, idx, daily, float(q.get("intraday_price_tolerance", 0.01)),
                       float(q.get("intraday_volume_tolerance", 0.01)))
    if series_catalogue(idx) or any(e["dataset"] == "series_daily" for e in idx["files"]):
        check_series(r, read_dataset(storage, "series_daily", root, idx, dn), series_catalogue(idx),
                     int(q.get("series_max_gap_days", 7)))
    path = write_report(r, inst.reports_dir, store, int(q.get("max_listed_items", 25)))
    return r, path, daily


def cmd_check_data(args) -> int:
    inst = resolve_instance(args.instance)
    r, path, _ = check_data(inst, open_storage(inst), args.store)
    print(f"Report: {path}")
    for k, items in r.findings.items():
        print(f"  {k}: {len(items)}")
    if r.hard_errors:
        print(f"{r.hard_errors} hard error(s).", file=sys.stderr)
        return 1
    return 0


def cmd_purge(args) -> int:
    inst = resolve_instance(args.instance)
    if not args.yes:
        print("This empties the instance's lake folder and cache" + (", and removes its copies of the ledger" if
              args.ledger_copies else "; the copies of the ledger stay") + ". Run again with --yes to confirm.", file=sys.stderr)
        return 2
    n = purge_data(inst, open_storage(inst), args.ledger_copies)
    print(f"Removed {n['lake_objects']} lake objects and {n['cache_entries']} cache entries.")
    if args.ledger_copies:
        print(f"Copies of this instance's ledger removed: {n['copies_removed']}.")
    if n["copies_kept"]:
        print(f"Copies of other instances' ledgers kept: {n['copies_kept']}." if args.ledger_copies else
              f"Copies of the ledger kept: {n['copies_kept']}. They hold measurements, not market data; "
              "--ledger-copies removes this instance's too.")
    return 0


def cmd_check_repo(args) -> int:
    problems = check_repo(args.repo, args.instance or os.environ.get(ENV_VAR))
    if problems:
        print("Repository check failed:", file=sys.stderr)
        for p in problems:
            print(f"  {p}", file=sys.stderr)
        return 1
    print("Repository check passed: no credentials, data, ledger or result files tracked or staged.")
    return 0


def cmd_install_hook(args) -> int:
    print(f"Installed {install_hook(args.repo)}")
    return 0


def cmd_setup_runner(args) -> int:
    setup_runner(args.dir, args.user, python=args.python, copy_from_engine=args.copy_from_engine)
    return 0


def cmd_check_runner(args) -> int:
    runner = runner_for(resolve_instance(args.instance))
    report = check_runner(runner)
    print(format_report(runner, report))
    return 0 if report["ok"] else 1


def cmd_run_start(args) -> int:
    inst = resolve_instance(args.instance)
    record = start_run(inst, open_storage(inst), args.role, args.store, args.assignment)
    print(record["id"])
    print(f"Run started: role {record['role']}, store {record['store']}, cap {record['cap']}, "
          f"{record['rows'].get('bars_daily', record['rows'].get('bars_5m', 0))} bars in the working copy.",
          file=sys.stderr)
    return 0


def cmd_run_end(args) -> int:
    record = end_run(resolve_instance(args.instance), args.run)
    totals = record.get("totals") or {}
    print(f"Run {record['id']} ended: {totals.get('calls', 0)} tool calls, {totals.get('trials', 0)} trials counted. "
          "Its working copy was deleted.")
    return 0


def cmd_run_list(args) -> int:
    runs = list_runs(resolve_instance(args.instance))
    if not runs:
        print("No runs.")
    for r in runs:
        print(f"{r['id']}  {r['status']:<6}  {r['role']}  {r['store']}  cap {r['cap']}  started {r['started']}"
              + (f"  ended {r['ended']}" if r.get("ended") else ""))
    return 0


def cmd_run_looked(args) -> int:
    from .looked import report

    for line in report(Ledger(resolve_instance(args.instance).ledger_dir), args.run):
        print(line)
    return 0


def cmd_draw_assignments(args) -> int:
    inst = resolve_instance(args.instance)
    seed = secrets.randbelow(1_000_000) if args.seed is None else args.seed
    if seed < 0:
        raise ValueError("--seed must be at least 0")
    if args.role:
        whole = draw_for(inst, args.role, args.sessions, seed, args.store)
        listed = None if args.dry_run else write_sessions(inst, whole.name, whole.order, seed)
        lines, notes, (chosen, blocks) = report_whole(whole, args.role, seed), whole.notes, whole.order[0]
    else:
        sets = load_sets(inst)
        if args.set_name not in sets:
            raise ConfigError(f"there is no set {args.set_name!r}; the sets are {', '.join(sets)}")
        chosen = sets[args.set_name]
        chosen, without = for_instance(inst, on_store(chosen, args.store or chosen.store))
        drawn = draw(chosen, args.sessions, seed)
        listed = None if args.dry_run else write_round(inst, chosen, drawn, seed)
        lines, notes, blocks = round_report(chosen, drawn, seed), [left_out(chosen, without)] if without else [], drawn.rows[0]
    for line in lines:
        print(line)
    for line in notes:
        print(line)
    if listed:
        print(f"Written to {listed.parent}: the texts, and the list {listed.name}")
    else:
        print(f"The first text:\n\n{chosen.text(blocks)}\nNothing was written. To write this round, run the command again "
              f"with --seed {seed} and without --dry-run.")
    return 0


def cmd_handoff(args) -> int:
    from .handoff import handoff

    if args.role and not args.latest:
        raise ValueError("--role needs --latest")
    return handoff(resolve_instance(args.instance), args.run, args.role)


def cmd_tool_requests_list(args) -> int:
    from .toolrequests import listing

    for line in listing(resolve_instance(args.instance).ledger_dir, args.open):
        print(line)
    return 0


def cmd_tool_requests_mark(args) -> int:
    ids = list(dict.fromkeys(args.request))
    Ledger(resolve_instance(args.instance).ledger_dir).mark_tool_requests(ids, args.status, args.note)
    print(f"Marked {args.status}: {', '.join(ids)}")
    return 0


def cmd_similar(args) -> int:
    from .similar import listing
    for line in listing(resolve_instance(args.instance), args.kind, args.store, getattr(args, "since", None)):
        print(line)
    return 0


def cmd_rank_signals(args) -> int:
    from .ranking.listing import NAMES, ranking, report

    if args.parallel < 1 or (args.top is not None and args.top < 1):
        raise ValueError("--parallel and --top must be at least 1")
    found = ranking(resolve_instance(args.instance), args.store, args.cards_only, args.parallel)
    for line in report(found, args.top, next((k for k, name in NAMES.items() if name == args.kind), None)):
        print(line)
    return 0


def cmd_rank_strategies(args) -> int:
    from .ranking.strategies import report, settings_of, strategy_list
    from .ranking.strategy_check import NotReadable, check, check_text

    if args.parallel < 1:
        raise ValueError("--parallel must be at least 1")
    inst = resolve_instance(args.instance)
    if args.check:
        try:
            lines = check_text(check(args.check, settings_of(inst)))
        except NotReadable as e:
            print(f"Not checked: {e}.")
            return 1
    else:
        lines = report(strategy_list(inst, args.store, args.cards_only, args.parallel))
    for line in lines:
        print(line)
    return 0


def cmd_shift_strategy(args) -> int:
    from .ranking.strategy_shift import Refused, report, shift

    try:
        found = shift(resolve_instance(args.instance), args.strategy)
    except Refused as e:
        print(f"Not measured: {e}.")
        return 1
    for line in report(found):
        print(line)
    return 0


def cmd_new_days(args) -> int:
    from .ranking.new_days import Refused, new_days, report

    if args.parallel < 1:
        raise ValueError("--parallel must be at least 1")
    inst = resolve_instance(args.instance)
    try:
        found = new_days(inst, date.today(), args.parallel)
    except Refused as e:
        print(f"Not run: {e}.")
        return 1
    for line in report(found, {c["signal_id"]: c for c in Ledger(inst.ledger_dir).signals()}):
        print(line)
    return 0


def cmd_recheck_signals(args) -> int:
    from .recheck import recheck, report

    rows = recheck(resolve_instance(args.instance), args.store, args.signal, args.record)
    for line in report(rows, args.store, args.record):
        print(line, flush=True)
    return 0


def cmd_luck_trial(args) -> int:
    from .luck.checks import CHECKS
    from .luck.markets import FINDER, Bars
    from .luck.trial import report, run, run_sets

    if min(args.cases, args.real, args.sets, args.processes) < 1 or args.finder_bar < 0 or args.seed < 0:
        raise ValueError("--cases, --real, --sets and --processes must be at least 1, --finder-bar and --seed at least 0")
    if args.finder_bar >= FINDER ** 0.5:
        raise ValueError(f"--finder-bar must be below {FINDER ** 0.5:.1f}: no signal can reach more on {FINDER} days")
    started, bars = time.monotonic(), Bars(args.finder_bar, not args.no_unseen)

    def done(n, of):
        if n == of or n % 10 == 0:
            print(f"  {n} of {of} tasks, {time.monotonic() - started:.0f} s", file=sys.stderr, flush=True)

    if args.part != "sets":
        rows = run(args.cases, args.real, bars, args.seed, tuple(args.check or CHECKS), args.processes, done)
        print("\n".join(report(rows, bars)), flush=True)
    if args.part != "checks" and not (args.check and not args.part):
        print("\n".join(["", *run_sets(args.sets, bars, args.seed, args.processes, done)]))
    print(f"\nTook {time.monotonic() - started:.0f} s on {args.processes} processes.")
    return 0


def cmd_trace(args) -> int:
    from .trace import trace

    if args.number is not None and args.evaluation is None:
        raise ValueError("--number needs --evaluation")
    return trace(resolve_instance(args.instance), args.evaluation, args.strategy, args.number)


def cmd_evaluate(args) -> int:
    inst = resolve_instance(args.instance)
    record = evaluate_strategy(inst, args.strategy, release=not args.no_holdout, final_test=args.final_test,
                               say=lambda chance: print(f"Opening the final test of {args.strategy}. {chance}", flush=True))
    print(open(record["report_path"]).read(), end="")
    print(f"Recorded as {record['evaluation_id']} in the ledger; report: {record['report_path']}")
    weak = [w["check"] for w in record.get("weaknesses") or []]
    if record["verdict"] == NOT_RELEASED and weak and not args.no_holdout and NO_TESTS_LEFT not in weak:
        print("The final test was not opened, because of the weaknesses. To open it all the same: research evaluate "
              f"--instance {shlex.quote(str(inst.path))} --strategy {args.strategy} --final-test")
    return 0


def cmd_calibrate_evaluator(args) -> int:
    if args.n < 1 or (args.workers is not None and args.workers < 1):
        raise ValueError("--n and --workers must be at least 1")
    inst = resolve_instance(args.instance)
    report = calibrate_evaluator(inst, args.store, n=args.n, seed=args.seed, workers=args.workers)
    print(calibration_text(report), end="")
    print("Reports: " + ", ".join(report["report_paths"]))
    return 0


def read_tool_input(args):
    """The tool's input from --json, --input FILE or standard input, parsed. Anything that keeps
    it from being read is a ToolError: one line on stderr and exit status 2, never a traceback."""
    if args.input == "-":
        where = "standard input"
        try:
            text = sys.stdin.read()
        except (OSError, UnicodeDecodeError) as e:
            raise ToolError(f"cannot read the tool's input from standard input: {e}") from None
    elif args.input:
        where = f"the input file {args.input}"
        try:
            text = Path(args.input).read_text(encoding="utf-8")
        except OSError as e:
            raise ToolError(f"cannot read the input file {args.input}: {e.strerror or e}") from None
        except UnicodeDecodeError:
            raise ToolError(f"cannot read the input file {args.input}: it is not UTF-8 text") from None
    else:
        where, text = "--json", args.json_text if args.json_text is not None else "{}"
    try:
        return json.loads(text)
    except (ValueError, RecursionError) as e:
        raise ToolError(f"the tool's input in {where} is not valid JSON: {e}"[:300]) from None


def cmd_tool(args) -> int:
    inst = resolve_instance(args.instance)
    doc = call_tool(inst, args.run, args.name, read_tool_input(args))
    print(json.dumps(doc, indent=2))
    return 0 if doc["status"] == "ok" else 1


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    downloads.of_command(args.command)
    try:
        return int(args.func(args) or 0)
    except (ConfigError, InitError, RepoCheckError, StorageError, MassiveError, CacheLimitExceeded, RunnerError,
            RunError, LedgerError, ToolError, SetupError, AgentError, EvaluationError, YahooError, UpgradeError,
            cboe.CboeError, orats.OratsError, treasury.TreasuryError, EodhdError, SeriesError, SourceError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
