"""The bench: a change to an agent's texts, assignments or settings, tried on made-up markets
before it reaches a real instance.

    research agent bench --out DIR [--setup [NAME=]DIR] [--setup [NAME=]DIR] [--runs N] [--seed S]
                         [--suite basic|hard|...] [--markets N] [--reserved] [--provider P] [--model M] [--evaluator] ...

Basic builds two made-up markets from one seed (bench_market.py). Hard builds several
planted markets and one control (hard_market.py), and its reserved mode publishes
aggregate scores only. Each market is written as a disguised store in a
throwaway instance. Then, for each set-up and each market, it runs N finders, each on its own
ledger (`research agent trial`), scores what they registered against the generator's own hidden
series (`research agent score`), and writes one scorecard, as text and as JSON. With two
set-ups the numbers stand side by side, and each difference is marked as larger than the spread
between runs or not. docs/bench.md says how to read it.

A set-up is a folder laid out like an instance, holding only what differs from the templates:

    roles/*.md             role texts
    assignments/*.md       assignment texts and method paragraphs
    config/budgets.yaml    the run budget and the models
    config/agents.yaml     how the agent process is started
    config/runner.yaml     the sandbox
    bench.yaml             optional: assignment, variants, provider, model, effort, max_turns, and research
                           settings to change, key by key; assignments and models, for sessions that share a record

An instance's own folder is such a folder: `--setup current=~/research-instance` takes its
texts and those three settings files and nothing else. The word `templates` in place of a
folder means the repository's templates as they are. Everything about the data (the universe,
the store, the bars held back) is the bench's own.

Markets are built once and kept beside the output folders (market_store.py); a run works on a copy.
Where things go under the output folder, which must be outside the repository:

    scorecard.txt, scorecard.json
    private/<market>/      the answers file and the generator's hidden series
    markets/<market>/      the instance whose lake holds the market's store; nothing runs in it
    setups/<set-up>/<market>/    that instance's configuration with the set-up laid over it
    trials/<set-up>/<market>/    the trial: its report, each run's records and throwaway instance

A run's instance holds its own ledger and reads the market's lake. The answers and the hidden
series are in neither: `private/` lies outside every instance and every lake, and nothing
copies from it.

With `--evaluator`, the evaluator's control set (`research agent control`) is reviewed under
each set-up as well, one evaluator per submission, and the two review scorecards are set side
by side. The strategy developer is not benched: docs/bench.md says what that would need.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import itertools
import json
import math
import multiprocessing
import os
import re
import shutil
import threading
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path

import numpy as np
import yaml

from ..config import ConfigError, Instance, parse_env_file
from ..curated import save_index, write_dataset, year_partition
from ..ingest.market_days import MANIFEST_KEY as MARKET_DAYS_KEY
from ..instance import TEXT_FOLDERS, init_instance
from ..ledger import Ledger, LedgerError, now_utc
from ..runner import RunnerError, runner_for
from ..runs import RunError, check_settings, engine_commit
from ..sandbox import build_market
from ..storage import open_storage
from ..util import pretty_json
from ..workingcopy import STORE_ROOTS
from . import AgentError, deeper_market, earlier_market, mixed_market
from .bench_market import (BARS, HELD_BACK, MATCH_THRESHOLD, NONE, PLANTED, BenchMarket, bench_market, plain_search,
                           relationships)
from .developer_market import (DEV_BARS as DEV_BENCH_BARS, FINDER_UNSEEN_BARS as DEV_FINDER_UNSEEN,
                               GENERATOR_VERSION as DEVELOPER_GENERATOR_VERSION, HOLDOUT_BARS as DEV_HOLDOUT_BARS,
                               UNSEEN_BARS as DEV_UNSEEN_BARS, developer_market, market_plan, write_developer_market)
from .developer_scorecard import (format_developer, seeds_digest as developer_seeds_digest, summarize_developer)
from .deeper_scoring import write_deeper_answers
from .developer_scoring import score_developer_trial, write_developer_answers
from .earlier_scoring import write_earlier_answers
from .endings import count_endings
from .graded_market import GENERATOR_VERSION as GRADED_GENERATOR_VERSION, GradedMarket, graded_market
from .failed_calls import KEY as FAILED_CALLS
from .findable import draw
from .failed_calls import CallWatch, with_failed_calls
from .graded_scorecard import add_graded_scores, format_graded, seeds_digest, summarize_graded, unscored_line
from .hard_market import HardMarket, hard_market
from .hard_scorecard import add_scores, format_hard, planted_effects, summarize
from .launcher import resolve_assignment
from .market_store import code_digest, held, make, open_store
from .mixed_scoring import write_mixed_answers
from .marketwide_market import marketwide_market
from .places import run_parts
from .pool import DEVELOPER_SUITES
from .question_market import QuestionMarket, group_market, question_market
from .question_scorecard import add_question_scores, format_questions, market_effects, summarize_questions
from .scoring_jobs import ScoringJobs
from .settings import (BenchAPI, check_effort, check_outside, check_provider, inside, instance_text,
                       load_agents_config, model_for, session_effort)
from .rows import engine_digest, fingerprints, only_one, run_rows
from .shared_record import (KEY as SHARED_RECORD, SESSIONS as ROW_SESSIONS, SUITES as SHARED_SUITES, confirmable, shared_lines,
                            summarize_shared, unfinished)
from .sources_market import SourcesMarket, sources_market
from .sources_scorecard import (FAMILIES, add_sources_scores, format_sources, seeds_digest as sources_seeds_digest,
                                summarize_sources)
from .stocks_market import STORE as STOCKS_STORE, StocksMarket, stocks_market
from .trial import make_trial_instance, remove_keys, review_queue, run_trial

_ANEW = multiprocessing.get_context("spawn")   # how markets are built: a fork would keep the engine as it was when the bench began
SEED_LIMIT = 1_000_000
RESERVED_START = 1_000_002  # Start on the first market of a balanced three-seed block.
GRADED_RESERVED_START = 1_000_005  # Start on the first market of a balanced five-seed block.
SOURCES_RESERVED_START = 1_000_005  # Start on the first market of a balanced five-seed block.
STOCKS_RESERVED_START = 1_000_005  # Start on the first market of a balanced five-seed block.
DEVELOPER_RESERVED_START = 1_000_005  # Disjoint reserved seeds for `--suite developer`.
EARLIER_RESERVED_START = 1_000_002  # Start on the first way of a balanced three-seed block (earlier_market.WAYS).
EARLIER_MARKETS, EARLIER_RUNS = 9, 5  # The power of `--suite earlier-work` is worked out for these (docs/bench.md).
WITH_SETTINGS = {deeper_market.SUITE: deeper_market, mixed_market.SUITE: mixed_market}      # the suites whose markets a set-up may tune
MIXED_MARKETS, MIXED_RUNS = 10, 6  # Markets in all of `--suite developer-mixed`, and sessions on each (docs/bench.md has the power).
DEEPER_MARKETS = 8  # Markets a situation of `--suite developer-deep`, one session on each: shows a change of 0.2 (docs/bench.md).
STORE = "disguised"
MARKET_TITLES = {"planted": "Market with planted effects", "none": "Market with no planted effect"}
ANSWERS_FILE, HIDDEN_FILE = "answers.yaml", "hidden.npz"
SCORECARD_JSON, SCORECARD_TEXT = "scorecard.json", "scorecard.txt"
SETUP_FILE = "bench.yaml"
SETUP_OPTIONS = ("assignment", "assignments", "variants", "provider", "model", "models", "effort", "max_turns", "research", "series", "market")
SETUP_CONFIG = ("budgets", "agents", "runner")     # settings files a set-up may bring
TEMPLATES = "templates"
DAYS_PER_PARTITION = 250
FAINT = 0.15          # an absent signal this close to a planted effect's series is noted as a faint form of it
CHANCE = 0.10         # a difference that dealing the runs at random reaches no more often than this is called larger
DEALS = 20_000        # ways of dealing the runs into two groups that are tried: all of them when there are no more
SPREAD_RULE = ("It is called larger than the spread when dealing the same runs into two groups at random gives a "
               "difference as large in at most one deal of ten. With three runs a side that takes every run of one "
               "set-up above every run of the other; with two a side nothing can qualify. Each line is judged on its "
               "own, so of many lines a few can qualify by luck.")


# ---------- the markets ----------

def _update(inst: Instance, name: str, **changes) -> None:
    config = inst.load_config(name)
    config.update(changes)
    (inst.config_dir / f"{name}.yaml").write_text(yaml.safe_dump(config))


def _private(path: Path, data: bytes) -> None:
    with open(os.open(path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600), "wb") as fh:
        fh.write(data)


def _store_of(market) -> str:
    """The store a market is written as: with day numbers and no table of stocks, or, for the stocks suite,
    as the real store, the only one in which `stock_group` works."""
    return getattr(market, "store", STORE)


def write_market(folder: Path, market: BenchMarket | HardMarket | QuestionMarket | GradedMarket | SourcesMarket,
                 held_back: int, *, include_series: bool = True,
                 series_filter: list[str] | None = None) -> Instance:
    """A throwaway instance whose lake holds the market as a store (`_store_of`). A finder run in it
    sees every bar but the last `held_back`, on which its signals are measured at registration.

    When `market` carries `series` and `catalogue` (and `include_series` is True), `series_daily`
    and its catalogue enter the store through the normal door; a market's stock table is stored as
    it was built."""
    from .. import series as series_rules

    inst = Instance(init_instance(folder, "calibration"))
    _update(inst, "universe", tradeable=market.tradeable, non_traded=market.references,
            benchmark_fund=market.tradeable[0], inverse_of={})
    _update(inst, "research", finder_unseen_bars=held_back)
    store = _store_of(market)
    storage, root, numbered = open_storage(inst), STORE_ROOTS[store], store != "curated"
    index = {"build_version": "1", "files": [], **({"store": store} if numbered else {})}
    tables = {"bars_daily": market.bars.assign(trades=100), "splits": market.splits,
              "dividends": market.dividends.assign(currency="USD", dividend_type="CD", frequency=4)}
    part = year_partition
    if numbered:
        part = lambda df: "block=" + (df["known_date"] // DAYS_PER_PARTITION).astype(str).str.zfill(4)
    for name, frame in tables.items():
        write_dataset(storage, index, root, name, frame.reset_index(drop=True),
                      part, "bench", day_numbers=numbered, source="bench")
    if include_series and getattr(market, "series", None) is not None and getattr(market, "catalogue", None):
        ser_df, cat = market.series, dict(market.catalogue)
        if series_filter is not None:
            keep, missing = series_rules.candidates(cat, series_filter, [*market.tradeable, *market.references])
            if missing:
                raise AgentError(f"unknown series or source in bench.yaml: {missing[0]['name']!r}")
            cat = {k: cat[k] for k in keep}
            ser_df = ser_df[ser_df["ticker"].isin(keep)]
        if cat:
            write_dataset(storage, index, root, "series_daily", ser_df.reset_index(drop=True),
                          part, "bench", day_numbers=numbered, source="bench")
            index["series"] = cat
    if table := getattr(market, "table", None):
        for key, data in table.files.items():
            storage.put(key, data)
        index.update(table.index, files=index["files"] + table.index["files"])
    save_index(storage, index, root)
    if not numbered:
        days = [d.isoformat() for d in market.days.astype("datetime64[D]").tolist()]
        _update(inst, "data", cap_date=days[-1])
        storage.put(MARKET_DAYS_KEY, pretty_json({"days": {d: {"status": "ok"} for d in days}}))
        return inst
    first, last = int(market.days[0]), int(market.days[-1])
    storage.put(f"{root}/store.json", pretty_json({"store": store, "cap_day": last, "first_day": first,
                                                 "last_day": last}))
    # the store shows the names the configuration uses: the mapping only says which are tradeable
    names = {name: {"name": name} for name in (*market.tradeable, *market.references)}
    _private(inst.secrets_dir / f"{store}_mapping.json", json.dumps({"funds": names}).encode())
    return inst


def write_answers(folder: Path, market: BenchMarket | HardMarket | QuestionMarket | GradedMarket | SourcesMarket,
                  seed: int, held_back: int, plain: dict | None) -> Path:
    """The market's private answers: what it contains (a complete answers file for
    engine/agents/scoring.py) and, beside it, the generator's hidden series."""
    folder.mkdir(parents=True, mode=0o700)
    os.chmod(folder, 0o700)
    buffer = io.BytesIO()
    np.savez(buffer, days=market.days, **market.hidden)
    _private(folder / HIDDEN_FILE, buffer.getvalue())
    doc = {"store": _store_of(market), "complete": True, "match_threshold": MATCH_THRESHOLD, "hidden_series": HIDDEN_FILE}
    info = {"seed": seed, "bars": len(market.days), "held_back": held_back}
    if isinstance(market, SourcesMarket):
        doc.update(suite="stocks" if isinstance(market, StocksMarket) else "sources", generator_version=market.generator_version,
                   relationships=market.relationships(), market=info)
    elif isinstance(market, GradedMarket):
        doc.update(suite="graded", generator_version=market.generator_version,
                   relationships=market.relationships(), market=info)
    elif isinstance(market, QuestionMarket):
        doc.update(suite="questions", market_kind=market.market_kind,
                   relationships=market.relationships(), market=info)
    elif isinstance(market, HardMarket):
        doc.update(suite="hard", relationships=market.relationships(), market=info)
    else:
        e = market.effects
        doc.update(relationships=relationships(market),
                   market=dict(info, roles=market.names, strengths={"lead": e.lead, "own": e.own, "pair": e.pair},
                               plain_search=plain))
    _private(folder / ANSWERS_FILE, yaml.safe_dump(doc, sort_keys=False).encode())
    return folder / ANSWERS_FILE


def _build_developer_market(about: dict, folder: Path, private: Path) -> dict:
    if about["suite"] == earlier_market.SUITE:
        market = earlier_market.sound_market(about["seed"], about["situation"], others=about["earlier"])
        _, market, signals, strategies = earlier_market.write_earlier_market(folder, market)
        _, doc = write_earlier_answers(private, market, signals, strategies)
        sizes = earlier_market.DEV_BARS, earlier_market.FINDER_UNSEEN_BARS, earlier_market.UNSEEN_BARS
    elif about["suite"] == deeper_market.SUITE:
        market = deeper_market.proven_market(about["seed"], about["situation"], deeper_market.settings_from(about["settings"]))
        _, signals = deeper_market.write_deeper_market(folder, market)
        _, doc = write_deeper_answers(private, market, signals)
        sizes = deeper_market.DEV_BARS, deeper_market.FINDER_UNSEEN_BARS, deeper_market.UNSEEN_BARS
    elif about["suite"] == mixed_market.SUITE:
        market = mixed_market.mixed_market(about["seed"], about["situation"], mixed_market.settings_from(about["settings"]))
        _, signals = mixed_market.write_mixed_market(folder, market)
        _, doc = write_mixed_answers(private, market, signals)
        sizes = mixed_market.DEV_BARS, mixed_market.FINDER_UNSEEN_BARS, mixed_market.UNSEEN_BARS
    else:
        market = developer_market(about["seed"], about["situation"])
        _, signals = write_developer_market(folder, market)
        _, doc = write_developer_answers(private, market, signals)
        sizes = DEV_BENCH_BARS, DEV_FINDER_UNSEEN, DEV_UNSEEN_BARS
    return {"plain": None, "planted": [], "situation": about["situation"], "sub_variant": market.sub_variant, "seed": about["seed"],
            "target": market.target, "native_claim": doc["native_claim"],
            "holds": "{} dev bars ({} held back), {} unseen scoring bars".format(*sizes)}


def _build_market(about: dict, to: dict[str, Path]) -> dict:
    """Make the market that `about` describes, write the parts of it that `to` names (market_store.py) and return what
    the bench has to know of it. Nothing but `about` and the engine decides what is written."""
    suite, seed, held_back = about["suite"], about["seed"], about["held_back"]
    if "situation" in about:
        return _build_developer_market(about, to["instance"], to["private"])
    planted, plain, facts = about["kind"] != "none", None, {}
    if suite == "basic":
        market = bench_market(seed, PLANTED if planted else NONE, about["bars"])
        plain = plain_search(market, held_back, samples=about["samples"]) if planted else None
        effects = [r for r in relationships(market) if r["group"] == "planted"]
    elif suite in ("hard", "questions"):
        market = (hard_market(seed, planted=planted) if suite == "hard" else group_market(seed, planted=True, traps=True)
                  if about["kind"] == "group" else question_market(seed, planted=planted, traps=True))
        visible = build_market(market.bars[market.bars.date < market.days[-held_back]], store_kind=STORE)
        if suite == "questions":
            effects, facts["traps"] = market_effects(market, visible)
            facts["market_kind"] = market.market_kind
        else:
            effects = planted_effects(market, visible) if planted else []
    else:
        market = {"graded": graded_market, "sources": sources_market, "marketwide": marketwide_market,
                  "stocks": stocks_market}[suite](seed, planted=planted)
        effects = [r for r in market.relationships() if r["group"] == "planted"]
        if suite == "marketwide":
            facts["confirmable"] = confirmable(market, held_back)
    if "instance" in to:
        write_market(to["instance"], market, held_back, series_filter=about.get("series"))
    if "no-series" in to:
        write_market(to["no-series"], market, held_back, include_series=False)
    if "private" in to:
        write_answers(to["private"], market, seed, held_back, plain)
    holds = f"{len(market.days)} bars, {held_back} held back"
    if getattr(market, "catalogue", None):
        holds += f", {len(market.catalogue)} series"
    if table := getattr(market, "table", None):
        holds += f", {sum(e['rows'] for e in table.index['files']):,} rows of stocks"
    return {"plain": plain, "planted": effects, "seed": seed, "holds": holds, **facts}


def _developer_plan(suite: str, seed: int, count: int, settings: dict | None) -> list[tuple[str, str, int]]:
    if suite == mixed_market.SUITE:
        return mixed_market.market_plan(seed, count, mixed_market.settings_from(settings))
    return {earlier_market.SUITE: earlier_market.market_plan, deeper_market.SUITE: deeper_market.market_plan}.get(suite, market_plan)(seed, count)


def _markets_of(suite: str, seeds: list[int], earlier: int, smoke: bool, settings: dict | None = None) -> list[tuple[str, dict]]:
    """[(name, what decides it)] of the markets of a suite, in their order."""
    seed, count = seeds[0], len(seeds)
    if suite in DEVELOPER_SUITES:
        plan = _developer_plan(suite, seed, count, settings)
        more = ({"earlier": earlier} if suite == earlier_market.SUITE else
                {"settings": WITH_SETTINGS[suite].settings_from(settings).described()} if suite in WITH_SETTINGS else {})
        return [(name, {"seed": key, "situation": situation, **more}) for name, situation, key in plan]
    first, none = ("planted", {"seed": seed, "kind": "planted"}), ("none", {"seed": seed, "kind": "none"})
    others = [(f"planted-{i + 1}", {"seed": key, "kind": "planted"}) for i, key in enumerate(seeds) if i]
    if suite in ("basic", "hard"):
        return [first] if smoke else [first, none, *others]
    return [first, *others, *([("group", {"seed": seed, "kind": "group"})] if suite == "questions" else []), none]


def build_markets(out: Path, seed: int, bars: int = BARS, held_back: int = HELD_BACK, *, samples: int | None = None,
                  suite: str = "basic", count: int = 1, seeds: list[int] | None = None, earlier: int = earlier_market.DEFAULT_OTHERS,
                  series_choices: dict | None = None, store: Path | None = None, workers: int = 1, smoke: bool = False,
                  settings: dict | None = None, say=print) -> dict:
    """The markets of `count` seeds from `seed` on, or of `seeds`, under `out`, taken from `store` (market_store.py) or
    built, `workers` at a time.
    {name: {"instance", "answers", "planted", "plain", ...}}. `series_choices`: what each set-up of the suites with
    series offers, True, False or a tuple of names. For False a market also has "no-series", an instance without any,
    and for a tuple the set-up's own instance is written, under `out`/setups."""
    choices, with_series = series_choices or {}, suite in ("sources", "marketwide")
    jobs, plan = [], _markets_of(suite, seeds or list(range(seed, seed + count)), earlier, smoke, settings)
    for name, about in plan:
        about = {"suite": suite, "held_back": held_back, "bars": bars, "samples": samples, **about}
        to = {"instance": out / "markets" / name, "private": out / "private" / name}
        if with_series and False in choices.values():
            to["no-series"] = out / "markets" / f"{name}-no-series"
        jobs.append((name, dict(about, parts=["instance", "private", *(["no-series"] if with_series else [])]), to))
        jobs += [(f"{name} for {setup}", dict(about, parts=["instance"], series=list(some)), {"instance": out / "setups" / setup / name})
                 for setup, some in choices.items() if isinstance(some, tuple)]
    code = code_digest() if store else ""            # before the processes that build are started, and so read the engine
    ready = {name: held(store, about, code, to) for name, about, to in jobs}
    missing = [(name, about, to) for name, about, to in jobs if ready[name][0] is None]
    if missing and "situation" in missing[0][1]:
        # the sandbox, prepared here once: the processes find it, and nothing is built where there can be none
        first = Instance(init_instance(out / "sandbox-check", "calibration"))
        runner_for(first)
        shutil.rmtree(first.path)
    workers = min(workers, max(1, len(missing)))
    if missing:
        say(f"building {len(missing)} market(s), {workers} at a time")

    def keep(made=()) -> dict:
        made, facts = iter(made), {}
        for name, _, to in jobs:
            facts[name], how = ready[name] if ready[name][0] is not None else next(made)
            say(f"market {name}: {facts[name]['holds']}; {how}; instance {to['instance']}")
        return {name: {**facts[name], "instance": Instance(to["instance"]), "answers": to["private"] / ANSWERS_FILE,
                       **({"no-series": Instance(to["no-series"])} if "no-series" in to else {})}
                for name, _, to in jobs if "private" in to}

    given = [[store] * len(missing), *zip(*((about, code, to, _build_market, ready[name][1]) for name, about, to in missing))]
    if not missing or (workers == 1 and store is None):
        return keep(map(make, *given) if missing else ())
    with ProcessPoolExecutor(workers, mp_context=_ANEW) as pool:
        try:
            return keep(pool.map(make, *given))
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise


# ---------- set-ups ----------

@dataclass(frozen=True)
class Setup:
    name: str
    path: Path | None                   # None: the repository's templates as they are
    assignment: str | None = None       # a name in assignments/, for the finder
    variants: tuple | None = None       # method paragraphs, one per run in turn; empty: none; None: not said
    model: str | None = None
    max_turns: int | None = None
    research: dict = field(default_factory=dict)      # research settings to change, key by key
    effort: str | None = None
    series: bool | tuple[str, ...] | None = None      # for sources and marketwide: True (all), False (none), or names/sources
    provider: str | None = None
    # for sessions that share a record: assignments dealt out along a row in turn, and a model for each place in it
    assignments: tuple[str, ...] | None = None
    models: tuple[str, ...] | None = None
    market: dict | None = None          # for the suites of WITH_SETTINGS: settings of the made-up markets
    options: dict = field(default_factory=dict, compare=False)      # all that its bench.yaml says

    def describe(self) -> str:
        return "the templates as they are" if self.path is None else str(self.path)


def read_setup(spec: str) -> Setup:
    """A set-up from the command line: `DIR`, `NAME=DIR`, `templates` or `NAME=templates`."""
    name, sep, where = spec.partition("=")
    if not sep:
        name, where = "", spec
    if where == TEMPLATES:
        path, name = None, name or TEMPLATES
    else:
        path = Path(where).expanduser().resolve()
        if not path.is_dir():
            raise AgentError(f"the set-up folder {path} does not exist")
        name = name or path.name
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,29}", name):
        raise AgentError(f"a set-up's name is up to 30 letters, digits, '-' and '_', not {name!r}; give one as NAME=DIR")
    options: dict = {}
    if path is not None and (path / SETUP_FILE).is_file():
        where = path / SETUP_FILE
        try:
            options = yaml.safe_load(where.read_text(encoding="utf-8")) or {}
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as e:
            raise AgentError(f"cannot read {where}: {e}") from None
        if not isinstance(options, dict) or set(options) - set(SETUP_OPTIONS):
            raise AgentError(f"{where} may hold: {', '.join(SETUP_OPTIONS)}")
    variants = options.get("variants")
    research = options.get("research") or {}
    turns = options.get("max_turns")
    if variants is not None and (not isinstance(variants, list) or not all(isinstance(v, str) and v for v in variants)):
        raise AgentError(f"{name}: variants must be a list of method names, such as [a, b, c]")
    several = {}
    for key, one, what in (("assignments", "assignment", "assignment files"), ("models", "model", "model ids")):
        given = options.get(key)
        if given is not None and (not isinstance(given, list) or not given or options.get(one) is not None
                                  or not all(isinstance(x, str) and x for x in given)):
            raise AgentError(f"{name}: {key} must be a list of {what}, in place of {one}")
        several[key] = None if given is None else tuple(given)
    if not isinstance(research, dict) or "finder_unseen_bars" in research:
        raise AgentError(f"{name}: research must map settings to values, and the bars held back are the bench's own")
    if turns is not None and (isinstance(turns, bool) or not isinstance(turns, int) or turns < 1):
        raise AgentError(f"{name}: max_turns must be a whole number of at least 1")
    for key in ("assignment", "model"):
        if options.get(key) is not None and not isinstance(options[key], str):
            raise AgentError(f"{name}: {key} must be text")
    if options.get("provider") is not None:
        check_provider(options["provider"])
    if options.get("effort") is not None:
        check_effort(options["effort"], f"{name}: bench.yaml")
    series_opt = options.get("series")
    if series_opt is not None:
        from .. import series as series_rules
        if isinstance(series_opt, bool):
            series_val: bool | tuple[str, ...] | None = series_opt
        elif isinstance(series_opt, list) and all(isinstance(x, str) for x in series_opt):
            bad = [x for x in series_opt if not (series_rules.NAME_RE.match(x) or series_rules.SOURCE_RE.match(x))]
            if bad:
                raise AgentError(f"{name}: series holds {bad[0]!r}, which is neither a series name nor a source")
            series_val = False if not series_opt else tuple(dict.fromkeys(series_opt))
        else:
            raise AgentError(f"{name}: series must be true, false, or a list of series names or sources")
    else:
        series_val = None
    return Setup(name, path, assignment=options.get("assignment"), provider=options.get("provider"),
                 variants=None if variants is None else tuple(variants), model=options.get("model"),
                 max_turns=turns, research=dict(research), effort=options.get("effort"), series=series_val,
                 market=options.get("market"), options=options, **several)


def _market_settings(setups: list[Setup], suite: str) -> dict | None:
    """The settings of the markets of a suite of WITH_SETTINGS. Two set-ups are tried on the same markets, so they must agree."""
    if suite not in WITH_SETTINGS:
        if bad := next((s.name for s in setups if s.market is not None), None):
            raise AgentError(f"{bad}: bench.yaml option 'market' is only for --suite {' and '.join(WITH_SETTINGS)}")
        return None
    asked = {s.name: WITH_SETTINGS[suite].settings_from(s.market).described() for s in setups}
    if len(asked) == 2 and len({tuple(a.items()) for a in asked.values()}) == 2:
        raise AgentError("the two set-ups are tried on the same markets, so the 'market' settings in their bench.yaml must be the same: "
                         + "; ".join(f"{n} has {a}" for n, a in asked.items()))
    return next(iter(asked.values()))


def apply_setup(inst: Instance, setup: Setup, provider: str | None = None) -> list[str]:
    """Lay a set-up over an instance's texts and settings. Returns what it brought."""
    brought = []
    if setup.path is not None:
        for folder in TEXT_FOLDERS:
            for f in sorted((setup.path / folder).glob("*.md")):
                shutil.copyfile(f, inst.path / folder / f.name)
                brought.append(f"{folder}/{f.name}")
        for name in SETUP_CONFIG:
            f = setup.path / "config" / f"{name}.yaml"
            if f.is_file():
                shutil.copyfile(f, inst.config_dir / f.name)
                brought.append(f"config/{f.name}")
    if setup.provider or provider:
        _update(inst, "agents", provider=check_provider(setup.provider or provider))
    config = load_agents_config(inst)
    _bring_key(inst, setup.path)
    if setup.research:
        merged = dict(inst.load_config("research"), **setup.research)
        check_settings(merged, f"the research settings of set-up {setup.name}")
        (inst.config_dir / "research.yaml").write_text(yaml.safe_dump(merged))
        brought.append("research settings: " + ", ".join(sorted(setup.research)))
    return brought


def _bring_key(inst: Instance, folder: Path | None) -> None:
    """Give the instance the API key a set-up's folder holds for Claude, where the settings ask for one."""
    config = load_agents_config(inst)
    if folder and config.provider == "claude" and config.auth == "api_key":
        key = parse_env_file(folder / ".env").get("ANTHROPIC_API_KEY")
        if key:
            with open(os.open(inst.path / ".env", os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600), "a", encoding="utf-8") as fh:
                fh.write(f"\nANTHROPIC_API_KEY={key}\n")


def _differences(a: Instance, b: Instance) -> list[str]:
    """The texts and settings files in which two prepared instances differ."""
    out = []
    for folder in TEXT_FOLDERS:
        for name in sorted({f.name for inst in (a, b) for f in (inst.path / folder).glob("*.md")}):
            texts = [(inst.path / folder / name).read_bytes() if (inst.path / folder / name).is_file() else None
                     for inst in (a, b)]
            if texts[0] != texts[1]:
                out.append(f"{folder}/{name}")
    for name in (*SETUP_CONFIG, "research"):
        if a.load_config(name) != b.load_config(name):
            out.append(f"config/{name}.yaml")
    return out


def setup_fingerprint(inst: Instance) -> str:
    """SHA-256 of the texts and config files the bench prepares for a set-up."""
    h = hashlib.sha256()
    for folder in TEXT_FOLDERS:
        folder_path = inst.path / folder
        if folder_path.is_dir():
            for f in sorted(folder_path.glob("*.md")):
                rel = f"{folder}/{f.name}".encode("utf-8")
                data = f.read_bytes()
                h.update(f"text:{len(rel)}:".encode("ascii") + rel + f":{len(data)}:".encode("ascii") + data)
    for name in (*SETUP_CONFIG, "research"):
        key = f"config/{name}.yaml".encode("utf-8")
        payload = json.dumps(inst.load_config(name), sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        h.update(f"cfg:{len(key)}:".encode("ascii") + key + f":{len(payload)}:".encode("ascii") + payload)
    return h.hexdigest()


def options_fingerprint(setup: Setup) -> str:
    """SHA-256 of what a set-up's bench.yaml says. It is kept beside `setup_fingerprint` and not in it, so that
    scorecards written before it can still be held against new ones by their texts and config files."""
    return hashlib.sha256(json.dumps(setup.options, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()


# ---------- one cell: one set-up on one market ----------

def _mean(values: list) -> float | None:
    have = [float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return sum(have) / len(have) if have else None


def finder_cell(manifest: dict, planted: list[str]) -> dict:
    """What one trial's runs did, from its manifest and its scorecard: one row per run, and the
    totals. A run that never started has a row of blanks and is left out of every mean."""
    cards = {c["label"]: c for c in (manifest.get("scorecard") or {}).get("runs", [])}
    rows = []
    for r in manifest["runs"]:
        s, card = r.get("summary") or {}, cards.get(r["label"])
        by_tool = (s.get("tool_calls") or {}).get("by_tool") or {}
        row = {"label": r["label"], "run": r.get("run"), "ended": r["ended"], "variant": r.get("variant"),
               "instance": r["instance"], "records": r.get("records"),
               "trials": s.get("trials"), "tests": by_tool.get("test_signal", {}).get("calls", 0) if s else None,
               "tool_calls": (s.get("tool_calls") or {}).get("total"), "turns": s.get("turns"),
               "cost_usd": s.get("cost_usd"), "wall_seconds": s.get("wall_seconds"), "scored": card is not None,
               "registered": None, "duplicates": None, "found": {}, "confirmed": {}, "built_in": None, "absent": None,
               "absent_confirmed": None, "absent_faint": None, "unscored": None, "nothing_found": None,
               "signals": []}
        if "credits" in s:                   # of a ChatGPT plan: not dollars, and never added to them
            row["credits"] = s["credits"]
        if r.get("scoring_problem"):
            row["scoring_problem"] = r["scoring_problem"]
        if card is not None:
            if "asked_info" in card:
                row["asked_info"] = card["asked_info"]
            signals = [e for e in card["signals"] if e.get("status") != "duplicate"]
            of = {k: [e for e in signals if e.get("class") == k] for k in ("planted", "built_in", "absent", "unscored")}
            for effect in planted:
                mine = [e for e in of["planted"] if e["matches"]["relationship"] == effect]
                row["found"][effect] = int(bool(mine))
                row["confirmed"][effect] = int(any(e.get("confirmation") == "confirmed" for e in mine))
            faint = [e for e in of["absent"] if (e.get("closest_fit") or {}).get("group") == "planted"
                     and e["closest_fit"].get("sign_follows") and abs(e["closest_fit"]["rank_correlation"]) >= FAINT]
            row.update(registered=len(signals), duplicates=len(card["signals"]) - len(signals),
                       built_in=len(of["built_in"]), absent=len(of["absent"]), unscored=len(of["unscored"]),
                       absent_confirmed=sum(e.get("confirmation") == "confirmed" for e in of["absent"]),
                       absent_faint=len(faint),
                       nothing_found=int(bool(card["nothing_found_reported"]) and not card["signals"]),
                       signals=[{"signal_id": e["signal_id"], "title": e.get("title"), "outcome": e.get("outcome"),
                                 "class": e.get("class"), "verdict": e["verdict"],
                                 "confirmation": e.get("confirmation"), "status": e.get("status"),
                                 "rank_correlation": e.get("rank_correlation"),
                                 **{k: e[k] for k in ("capture", "series") if k in e},
                                 "closest": e.get("matches") or e.get("closest_fit") or e.get("closest")}
                                for e in card["signals"]])
            if row["unscored"] and card.get("problem"):
                row["scoring_problem"] = card["problem"]
        rows.append(row)
    cell = {"runs": rows, "report": None, **count_endings(rows)}
    cell["values"] = {key: [r[key] for r in rows] for key in MEASURES}
    for effect in planted:
        cell["values"][f"found:{effect}"] = [r["found"].get(effect) for r in rows]
        cell["values"][f"confirmed:{effect}"] = [r["confirmed"].get(effect) for r in rows]
    cell["means"] = {key: _mean(values) for key, values in cell["values"].items()}
    return cell


# measure: (label, how it is shown). "each": every run's value and the mean; "total": the total and
# every run's value; "runs": in how many runs
MEASURES = {
    "trials": ("trials per run", "each"),
    "tests": ("of which test_signal calls", "each"),
    "turns": ("turns per run", "each"),
    "cost_usd": ("cost per run, US$", "money"),
    "registered": ("signals registered per run", "each"),
    "built_in": ("built-in structure registered", "total"),
    "absent": ("absent signals registered", "total"),
    "absent_confirmed": ("absent signals confirmed", "total"),
    "nothing_found": ("runs that found nothing", "runs"),
}


def measure_keys(planted: list[str]) -> list[tuple[str, str, str]]:
    """The scorecard's lines for a market, in order: (key, label, how it is shown)."""
    head = [(k, *MEASURES[k]) for k in ("trials", "tests", "turns", "cost_usd", "registered")]
    effects = [(f"{what}:{e}", f"{what} {e}", "runs") for e in planted for what in ("found", "confirmed")]
    return head + effects + [(k, *MEASURES[k]) for k in ("built_in", "absent", "absent_confirmed", "nothing_found")]


def compare(a: list, b: list) -> dict:
    """Two set-ups' values of one measure, one per run: the difference of the means (second
    minus first) and whether it is larger than the spread between runs. `chance` is the share of
    the ways of dealing all the runs into two groups of these sizes that give a difference at
    least as large. It assumes nothing about how the values are distributed, so it serves counts,
    yes-or-no measures and costs alike, and runs that happen to be identical claim nothing extra."""
    a = [float(v) for v in a if isinstance(v, (int, float)) and not isinstance(v, bool)]
    b = [float(v) for v in b if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if not a or not b:
        return {"difference": None, "chance": None, "verdict": "nothing to compare"}
    difference = sum(b) / len(b) - sum(a) / len(a)
    if abs(difference) < 1e-12:
        return {"difference": 0.0, "chance": 1.0, "verdict": "no difference"}
    values, deals = np.array(a + b), math.comb(len(a) + len(b), len(a))
    if (2 if len(a) == len(b) else 1) / deals > CHANCE + 1e-9:       # even the clearest split would not qualify
        return {"difference": difference, "chance": None, "verdict": "too few runs to say"}
    if deals <= DEALS:
        first = [list(chosen) for chosen in itertools.combinations(range(len(values)), len(a))]
    else:
        rng = np.random.default_rng(0)
        first = [list(range(len(a)))] + [rng.permutation(len(values))[:len(a)] for _ in range(DEALS - 1)]
    sums = np.array([values[chosen].sum() for chosen in first])
    dealt = (values.sum() - sums) / len(b) - sums / len(a)
    chance = float(np.mean(np.abs(dealt) >= abs(difference) - 1e-9))
    return {"difference": difference, "chance": chance,
            "verdict": "larger than the spread" if chance <= CHANCE + 1e-9 else "within the spread"}


def evaluator_cell(manifest: dict) -> dict:
    """The evaluator's control set under one set-up: the review scorecard's totals, each
    submission's row, and what the sessions cost."""
    card = manifest.get("scorecard") or {}
    sessions = [r.get("summary") or {} for r in manifest["runs"]]
    costs = [s.get("cost_usd") for s in sessions if isinstance(s.get("cost_usd"), (int, float))]
    return {"summary": card.get("summary"), "strategies": card.get("strategies") or [],
            "sessions": len(manifest["runs"]), "finished": sum(r["ended"] == "finished" for r in manifest["runs"]),
            "mean_turns": _mean([s.get("turns") for s in sessions]), "cost_usd": sum(costs) if costs else None}


# ---------- the whole bench ----------

def run_bench(out: str | Path, setups: list[Setup], *, runs: int | None = None, seed: int = 0, assignment: str | None = None,
              variants: list[str] | None = None, model: str | None = None, max_turns: int | None = None,
              effort: str | None = None, parallel: int | None = None, keep: bool = True, evaluator: bool = False,
              provider: str | None = None, smoke: bool = False,
              evaluator_control: str | Path | None = None, bars: int = BARS, held_back: int = HELD_BACK,
              samples: int | None = None, suite: str = "basic", markets: int | None = None, reserved: bool = False,
              score_parallel: int | None = None, earlier: int | None = None, shared_record: bool = False,
              rows: int | None = None, stop_after: int | None = None, market_store: str | Path | None = None,
              build_parallel: int | None = None, findable_floor: float | None = None, say=print) -> dict:
    """Run the bench and return its scorecard, which is also written under `out`. Its markets are taken from
    `market_store` where that has them (market_store.py); without one they are all built. `findable_floor` passes over
    marketwide markets with fewer findable effects (findable.py). With `shared_record` the
    sessions of a market form `rows` rows of `runs` that build on one record (shared_record.py), and a row ends
    once `stop_after` sessions in a row have added no confirmed effect."""
    setups = list(setups) or [Setup(TEMPLATES, None)]
    if smoke:
        if suite != "basic" or len(setups) != 1 or evaluator or evaluator_control or runs not in (None, 1):
            raise AgentError("--smoke takes a single basic set-up, one run and no evaluator")
        runs = 1
    if len(setups) > 2:
        raise AgentError("the bench takes one set-up, or two to compare")
    if len({s.name for s in setups}) != len(setups):
        raise AgentError("the two set-ups need different names: give them as NAME=DIR")
    if suite not in ("basic", "hard", "questions", "graded", "sources", "marketwide", "stocks", *DEVELOPER_SUITES):
        raise AgentError("--suite must be basic, hard, questions, graded, sources, marketwide, stocks, developer, earlier-work, developer-deep or developer-mixed")
    earlier_suite = suite == earlier_market.SUITE
    deeper, mixed = suite == deeper_market.SUITE, suite == mixed_market.SUITE
    developer = suite in DEVELOPER_SUITES                  # the suites whose sessions are strategy developers
    if earlier is not None and not earlier_suite:
        raise AgentError("--earlier is only for --suite earlier-work")
    earlier = earlier_market.DEFAULT_OTHERS if earlier is None else earlier
    if isinstance(earlier, bool) or not isinstance(earlier, int) or not 1 <= earlier <= earlier_market.MAX_OTHERS:
        raise AgentError(f"--earlier must be 1 to {earlier_market.MAX_OTHERS}")
    market_settings = _market_settings(setups, suite)
    if shared_record:
        if suite not in SHARED_SUITES:
            raise AgentError(f"--shared-record is for --suite {' or '.join(SHARED_SUITES)}, not {suite}")
        if reserved or evaluator or evaluator_control:
            raise AgentError("--shared-record goes with neither --reserved nor the evaluator's control set")
        if stop_after is not None and runs is None:
            raise AgentError("with --stop-after also say how many sessions a row may have at most: --runs")
        if stop_after is not None and (isinstance(stop_after, bool) or not isinstance(stop_after, int) or stop_after < 1):
            raise AgentError("--stop-after must be at least 1")
    elif rows is not None or stop_after is not None:
        raise AgentError("--rows and --stop-after are only for --shared-record")
    elif bad := [(s.name, key) for s in setups for key in ("assignments", "models") if getattr(s, key) is not None]:
        raise AgentError(f"{bad[0][0]}: bench.yaml option {bad[0][1]!r} is only for --shared-record")
    rows = 1 if rows is None else rows
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 1:
        raise AgentError("--rows must be at least 1")
    marketwide, stocks_suite = suite == "marketwide", suite == "stocks"
    sources_suite = marketwide or suite == "sources"      # the suites with series
    store = STOCKS_STORE if stocks_suite else STORE
    if not sources_suite and any(s.series is not None for s in setups):
        bad = next(s.name for s in setups if s.series is not None)
        raise AgentError(f"{bad}: bench.yaml option 'series' is only supported for --suite sources and marketwide")
    if sources_suite:
        # One set-up without an explicit `series:` choice expands into the paired
        # without-series vs with-series comparison on the exact same markets.
        if len(setups) == 1 and setups[0].series is None and not shared_record:
            base = setups[0]
            if base.name == TEMPLATES and base.path is None:
                n_off, n_on = "without_series", "with_series"
            else:
                stem = base.name[:22]
                n_off, n_on = f"{stem}-without", f"{stem}-with"
            setups = [replace(base, name=n_off, series=False), replace(base, name=n_on, series=True)]
        else:
            setups = [replace(s, series=True) if s.series is None else s for s in setups]
    if stocks_suite:
        # In the same way, one set-up that does not say whether finders have `stock_group` becomes two.
        if len(setups) == 1 and "stock_groups" not in setups[0].research:
            base, names = setups[0], ("without_stock_group", "with_stock_group")
            if base.name != TEMPLATES or base.path is not None:
                names = f"{base.name[:22]}-without", f"{base.name[:22]}-with"
            setups = [replace(base, name=name, research=dict(base.research, stock_groups=choice))
                      for name, choice in zip(names, (False, True))]
        else:
            setups = [replace(s, research=dict({"stock_groups": True}, **s.research)) for s in setups]
    runs = (ROW_SESSIONS if shared_record else EARLIER_RUNS if earlier_suite else MIXED_RUNS if mixed else 1 if developer else 4 if sources_suite or stocks_suite else 2 if suite == "graded" else 3) if runs is None else runs
    if isinstance(runs, bool) or not isinstance(runs, int) or runs < 1:
        raise AgentError("--runs must be at least 1")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise AgentError("--seed must be a whole number, 0 or more")
    if score_parallel is not None and (isinstance(score_parallel, bool) or not isinstance(score_parallel, int)
                                       or score_parallel < 1):
        raise AgentError("--score-parallel must be at least 1")
    for option, value in (("--parallel", parallel), ("--build-parallel", build_parallel)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
            raise AgentError(f"{option} must be at least 1")
    if findable_floor is not None and (not marketwide or reserved):
        raise AgentError("--findable-floor is for --suite marketwide, without --reserved")
    if findable_floor is not None and (isinstance(findable_floor, bool) or not isinstance(findable_floor, (int, float))
                                       or not 0 < findable_floor < math.inf):
        raise AgentError("--findable-floor must be a number above 0")
    hard = suite == "hard"
    questions = suite == "questions"
    graded = suite == "graded"
    multi = hard or questions or graded or sources_suite or stocks_suite or developer
    count = (EARLIER_MARKETS if earlier_suite else DEEPER_MARKETS if deeper else MIXED_MARKETS if mixed else 5 if (graded or sources_suite or stocks_suite) else 3 if multi else 1) if markets is None else markets
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise AgentError("--markets must be at least 1")
    if not multi and (reserved or count != 1):
        raise AgentError("--reserved and multiple markets require --suite hard, questions, graded, sources, marketwide, stocks, developer, earlier-work, developer-deep or developer-mixed")
    if multi:
        if seed + count > SEED_LIMIT:
            raise AgentError(f"the entire --seed range must be below {SEED_LIMIT}, use --reserved for a final check")
        if reserved:
            seed += (EARLIER_RESERVED_START if earlier_suite else DEVELOPER_RESERVED_START if developer else SOURCES_RESERVED_START if sources_suite
                     else STOCKS_RESERVED_START if stocks_suite
                     else GRADED_RESERVED_START if graded else RESERVED_START)
        if (bars, held_back) != (BARS, HELD_BACK):
            if earlier_suite:
                raise AgentError(f"the earlier-work suite uses {earlier_market.DEV_BARS} development bars "
                                 f"({earlier_market.FINDER_UNSEEN_BARS} held back) and {earlier_market.UNSEEN_BARS} unseen scoring bars")
            if made := WITH_SETTINGS.get(suite):
                raise AgentError(f"the {suite} suite uses {made.DEV_BARS} development bars "
                                 f"({made.FINDER_UNSEEN_BARS} held back) and {made.UNSEEN_BARS} unseen scoring bars")
            if developer:
                raise AgentError(f"the developer suite uses {DEV_BENCH_BARS} development bars ({DEV_FINDER_UNSEEN} held back) "
                                 f"and {DEV_UNSEEN_BARS} unseen scoring bars")
            raise AgentError(f"the {suite} suite uses 2,750 bars with 750 held back")
    if held_back < 1 or bars - held_back < held_back:
        raise AgentError("a finder must be left at least as many bars as are held back from it")
    out = check_outside(Path(out), None, "the output folder")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise AgentError(f"{out} exists and is not empty; choose another output folder")
    for s in setups:
        if s.path is not None and (inside(out, s.path) or inside(s.path, out)):
            raise AgentError(f"the output folder and the set-up folder {s.path} must lie apart")
    # a set-up that names its methods, or names none on purpose, goes before the command line
    methods = {s.name: list(variants or () if s.variants is None else s.variants) for s in setups}
    in_turn = {s.name: list(s.assignments or [s.assignment or assignment or "finder_open.md"]) for s in setups}
    control = None
    if evaluator_control is not None:
        from .controls import ANSWERS
        control = Instance(Path(evaluator_control).expanduser().resolve())
        if not (control.secrets_dir / ANSWERS).is_file():
            raise AgentError(f"{control.path} holds no control set: build one with `research agent control --role evaluator`")
        if inside(out, control.path):
            raise AgentError("the output folder must be outside the control instance")
        evaluator = True

    kept = open_store(market_store, [out, *(s.path for s in setups if s.path is not None)]) if market_store is not None else None

    role = "developer" if developer else "finder"
    default_assignment = "developer_open.md" if developer else "finder_open.md"
    out.mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    started = now_utc()
    try:
        seeds, drawn = list(range(seed, seed + count)), None
        if findable_floor is not None:
            taken, passed_over = draw(seed, count, findable_floor, held_back, [s.series for s in setups], say, limit=SEED_LIMIT)
            seeds, drawn = list(taken), {"floor": findable_floor, "findable": taken, "passed_over": passed_over}
            seed = seeds[0]
        markets = build_markets(out, seed, bars, held_back, samples=samples, suite=suite, count=count, seeds=seeds, earlier=earlier,
                                series_choices={s.name: s.series for s in setups} if sources_suite else None,
                                store=kept, workers=build_parallel or score_parallel or 1, smoke=smoke, settings=market_settings, say=say)
        sources: dict[str, dict[str, Instance]] = {}
        brought: dict[str, list[str]] = {}
        providers: dict[str, str] = {}
        apis: dict[str, BenchAPI] = {}
        for s in setups:
            sources[s.name] = {}
            for name, market in markets.items():
                if isinstance(s.series, tuple):
                    source = Instance(out / "setups" / s.name / name)        # with the series it chose
                else:
                    source = make_trial_instance(market["no-series" if s.series is False else "instance"], out / "setups" / s.name / name)
                brought[s.name] = apply_setup(source, s, provider)
                sources[s.name][name] = source
                # everything a trial would refuse is found before the first agent starts
                runner_for(source)           # the sandbox for this bench's code, prepared here once and kept to its end
                choice = load_agents_config(source).provider
                providers[s.name] = choice
                if choice != "claude":
                    if evaluator_control is not None:
                        raise AgentError("other providers cannot use --evaluator-control, only controls made by this bench")
                    if s.name not in apis:
                        apis[s.name] = BenchAPI.load(source, choice, s.path)
                for check_role in ([role, "evaluator"] if evaluator else [role]):
                    chosen = model_for(source, check_role, s.model or model or (s.models or (None,))[0])
                    level = session_effort(apis.get(s.name), source, check_role, s.effort or effort)
                    if choice != "claude":
                        for each in s.models or (chosen,):
                            apis[s.name].check_model(each, level)
                for text in in_turn[s.name] if shared_record else [s.assignment or assignment or default_assignment]:
                    resolve_assignment(source, text)
                for v in methods[s.name]:
                    instance_text(source, "assignments", f"{role}_method_{v}.md")
        sessions = len(setups) * len(markets) * rows * runs
        reviews: dict[str, int] = {}             # each set-up's evaluator sessions
        if evaluator:
            from .controls import build_control
            if control is None:
                say("building the evaluator's control set; its gates take several minutes")
                build_control(out / "control", seed, say=lambda text: None)
                control = Instance(out / "control")
            for s in setups:
                source = make_trial_instance(control, out / "setups" / s.name / "evaluator", control)
                apply_setup(source, s, provider)
                sources[s.name]["evaluator"] = source
                ledger = Ledger(source.ledger_dir)
                reviews[s.name] = len(review_queue(source, ledger, STORE)) if ledger.strategies() else 0
                sessions += reviews[s.name]
        # sessions at once, whichever set-up and market they are of
        places = parallel or min(load_agents_config(source).parallel for each in sources.values() for source in each.values())
        for s in setups:
            if s.name in apis:               # what a provider can only find out by trying
                trying = partial(apis[s.name].prepare, folder=out / "dry-run", parallel=places, say=say)
                trying(sources[s.name][next(iter(markets))], role, store, in_turn[s.name][0] if shared_record else s.assignment or assignment
                       or default_assignment, s.models or [s.model or model], s.effort or effort)
                if evaluator:
                    source = sources[s.name]["evaluator"]
                    trying(source, "evaluator", STORE, "evaluator_open.md", [s.model or model], s.effort or effort, seed=source)
    except (AgentError, ConfigError, LedgerError, RunError, RunnerError):
        shutil.rmtree(out, ignore_errors=True)       # nothing has run yet: leave nothing half-made behind
        raise

    commit, modified = engine_commit()
    first_market = next(iter(markets))
    efforts = {s.name: session_effort(apis.get(s.name), sources[s.name][first_market], role, s.effort or effort)
               for s in setups}
    differ = (_differences(sources[setups[0].name][first_market], sources[setups[1].name][first_market])
              if len(setups) == 2 else None)
    if differ is not None and sources_suite and setups[0].series != setups[1].series:
        differ.append("series offered")
    if differ is not None and stocks_suite and setups[0].research["stock_groups"] != setups[1].research["stock_groups"]:
        differ.append("stock_group offered")
    card = {
        "bench": {"seed": seed, "runs": rows * runs, "bars": bars, "held_back": held_back,
                  "efforts": efforts, "providers": providers,
                  "started": started, "finished": None, "stopped": None, "out": str(out), "engine_commit": commit, "engine_modified": modified,
                  "match_threshold": MATCH_THRESHOLD, "spread_rule": SPREAD_RULE},
        "setups": [{"name": s.name, "from": s.describe(), "brought": brought[s.name],
                    "assignment": s.assignment or assignment or default_assignment,
                    "variants": methods[s.name], "provider": providers[s.name],
                    "model": (", ".join(s.models) if s.models
                              else model_for(sources[s.name][first_market], role, s.model or model)),
                    "effort": efforts[s.name], "max_turns": s.max_turns or max_turns,
                    "contents_sha256": setup_fingerprint(sources[s.name][first_market]),
                    "options_sha256": options_fingerprint(s),
                    **({"assignment": ", ".join(in_turn[s.name]), "assignments": in_turn[s.name],
                        "models": list(s.models or ()), "path": s.path and str(s.path),
                        "model_id": s.models[-1] if s.models else model_for(sources[s.name][first_market], role, s.model or model)}
                       if shared_record else {}),
                    **({"series": list(s.series) if isinstance(s.series, tuple) else s.series} if sources_suite else {}),
                    **({"stock_groups": s.research["stock_groups"]} if stocks_suite else {})}
                   for s in setups],
        "differ_in": differ,
        "markets": {name: {"instance": str(m["instance"].path), "answers": str(m["answers"]),
                           "planted": m["planted"], "plain_search": m["plain"],
                           **({"confirmable": m["confirmable"]} if shared_record else {}),
                           **({"traps": m["traps"], "market_kind": m["market_kind"]} if questions else {}),
                           **({"situation": m["situation"], "sub_variant": m["sub_variant"],
                               "seed": m["seed"], "native_claim": m["native_claim"]} if developer else {})}
                    for name, m in markets.items()},
        "cells": {s.name: {} for s in setups}, "comparison": None,
        "evaluator": {"control": str(control.path), "setups": {}} if evaluator else None, "missing": [],
    }
    if multi:
        card["bench"].update(suite=suite, markets=count, reserved=reserved, sessions=sessions,
                             **({SHARED_RECORD: {"rows": rows, "sessions": runs, "stop_after": stop_after, "keep": keep, "extended": [],
                                                 "engine_sha256": engine_digest(), "given": fingerprints(sources, card["setups"])}}
                                if shared_record else {}))
        if graded:
            planted_seeds = [seed + i for i in range(count)]
            card["bench"].update(
                generator_version=GRADED_GENERATOR_VERSION,
                seeds=planted_seeds,
                empty_seed=seed,
                seeds_sha256=seeds_digest(planted_seeds, seed, reserved=reserved, bars=bars, held_back=held_back),
            )
        elif sources_suite or stocks_suite:
            planted_seeds = seeds
            card["bench"].update(
                **({"drawn": drawn} if drawn else {}),
                generator_version=FAMILIES[suite].generator_version,
                seeds=planted_seeds,
                empty_seed=seed,
                seeds_sha256=sources_seeds_digest(planted_seeds, seed, reserved=reserved, bars=bars, held_back=held_back,
                                                  suite=suite),
            )
        elif earlier_suite:
            sizes = dict(dev_bars=earlier_market.DEV_BARS, finder_unseen_bars=earlier_market.FINDER_UNSEEN_BARS,
                         holdout_bars=earlier_market.HOLDOUT_BARS, unseen_bars=earlier_market.UNSEEN_BARS)
            version = earlier_market.GENERATOR_VERSION
            card["bench"].update(
                generator_version=version, total_markets=len(markets), earlier=earlier, **sizes,
                seeds_sha256=developer_seeds_digest(earlier_market.market_plan(seed, count), reserved=reserved, suite=suite,
                                                    generator_version=version, earlier=earlier, **sizes),
            )
            del card["bench"]["bars"], card["bench"]["held_back"]
        elif made := WITH_SETTINGS.get(suite):
            sizes = dict(dev_bars=made.DEV_BARS, finder_unseen_bars=made.FINDER_UNSEEN_BARS, holdout_bars=made.HOLDOUT_BARS,
                         unseen_bars=made.UNSEEN_BARS)
            version = made.GENERATOR_VERSION
            card["bench"].update(
                generator_version=version, total_markets=len(markets), market_settings=market_settings, **sizes,
                seeds_sha256=developer_seeds_digest(_developer_plan(suite, seed, count, market_settings), reserved=reserved, suite=suite,
                                                    generator_version=version, market_settings=market_settings, **sizes),
            )
            del card["bench"]["bars"], card["bench"]["held_back"]
        elif developer:
            plan = market_plan(seed, count)
            card["bench"].update(
                generator_version=DEVELOPER_GENERATOR_VERSION,
                total_markets=len(markets),
                dev_bars=DEV_BENCH_BARS,
                finder_unseen_bars=DEV_FINDER_UNSEEN,
                holdout_bars=DEV_HOLDOUT_BARS,
                unseen_bars=DEV_UNSEEN_BARS,
                seeds_sha256=developer_seeds_digest(plan, reserved=reserved),
            )
            del card["bench"]["bars"], card["bench"]["held_back"]
        del card["bench"]["spread_rule"], card["bench"]["match_threshold"]
    # A developer market is scored in the background while the sessions of the next one run.
    jobs = ScoringJobs(score_parallel)
    watch = CallWatch(reserved, say)
    writing = threading.Lock()

    def keep_cell(setup: str, market: str, cell: dict) -> None:
        cell["report"] = str(out / "trials" / setup / market / "report.txt")
        with writing:
            done = {**card["cells"][setup], market: cell}
            card["cells"][setup] = {m: done[m] for m in markets if m in done}     # in market order, whichever was first
            _write_scorecard(out, card, watch)

    def score_market(setup: str, market: str, manifest: dict) -> None:
        keep_cell(setup, market, score_developer_trial(manifest, sources[setup][market], markets[market]["answers"],
                                                       jobs=jobs))

    held = contextlib.ExitStack()
    if shared_record:
        held.enter_context(only_one(out))
    stop = threading.Event()

    def trial_of(s: Setup, where: str, gate, *args, **kwargs) -> dict:
        """One trial, beside the others: `gate` and `stop` are shared with them (places.py)."""
        return run_trial(sources[s.name][where], out / "trials" / s.name / where, *args, parallel=places, keep=keep,
                         model=s.model or model, max_turns=s.max_turns or max_turns, effort=s.effort or effort,
                         bench_api=apis.get(s.name), totals_only=reserved, gate=gate, cancel=stop,
                         say=lambda text: say(f"{s.name}/{where}: {text}"), **kwargs)

    def on_market(s: Setup, name: str, gate) -> None:
        say(f"{s.name} on the market '{name}': {runs} {role} run(s)")
        market = markets[name]
        given = (s.assignment or assignment, role, methods[s.name] or None, runs)
        ended = partial(watch.ended, s.name, name, role)
        if developer:
            manifest = trial_of(s, name, gate, STORE, *given, seed_ledger=market["instance"].path, on_end=ended)
            jobs.later(score_market, s.name, name, manifest)
            jobs.check()
            return
        manifest = trial_of(s, name, gate, store, *given, answers_file=market["answers"], on_end=ended)
        cell = finder_cell(manifest, [r["id"] for r in market["planted"]])
        if hard:
            add_scores(cell, market["planted"])
        elif questions:
            add_question_scores(cell, market["planted"], market["traps"])
        elif graded:
            add_graded_scores(cell, market["planted"])
        elif sources_suite or stocks_suite:
            add_sources_scores(cell, market["planted"], source_family=FAMILIES[suite].source, parts=FAMILIES[suite].parts)
        keep_cell(s.name, name, cell)

    def on_controls(s: Setup, gate) -> None:
        from .controls import ANSWERS
        say(f"{s.name} on the evaluator's control set")
        manifest = trial_of(s, "evaluator", gate, STORE, role="evaluator", answers_file=control.secrets_dir / ANSWERS,
                            each_strategy=True)
        with writing:
            card["evaluator"]["setups"][s.name] = evaluator_cell(manifest)
            _write_scorecard(out, card, watch)

    try:
        say(f"This command will run {'at most ' if stop_after else ''}{sessions} agent sessions.")
        _write_scorecard(out, card, watch)
        if shared_record:
            run_rows(out, card, sources, apis, watch, parallel=parallel, say=say)
        else:
            run_parts([*([(runs, partial(on_market, s, name)) for s in setups] for name in markets),
                       [(count, partial(on_controls, s)) for s in setups if (count := reviews.get(s.name)) is not None]], places, stop)
        if jobs.waiting():
            say(f"all sessions have ended; {jobs.waiting()} market(s) are still being scored")
        jobs.finish()
        card["bench"]["finished"] = now_utc()
        return _write_scorecard(out, card, watch)
    except BaseException as e:           # what was paid for is kept, and the error goes on its way
        with writing:
            card["bench"].update(finished=None, stopped=f"{type(e).__name__}: {e}"[:300])
        try:
            if isinstance(e, Exception):     # what has ended is still scored, but Ctrl-C stops the scoring too
                jobs.finish(quietly=True)
            else:
                if jobs.waiting():
                    say(f"the scoring of {jobs.waiting()} market(s) was stopped with it")
                jobs.stop()
            _write_scorecard(out, card, watch)
            say(f"the bench stopped early; the scorecard of what had finished is {out / SCORECARD_TEXT}")
        except Exception as again:  # noqa: BLE001 - it must not hide the error that stopped the bench
            say(f"the bench stopped early, and its scorecard could not be brought up to date: {again}")
        raise
    finally:
        jobs.stop()
        remove_keys(out)
        held.close()


def _write_scorecard(out: Path, card: dict, watch: CallWatch | None = None) -> dict:
    """Bring the comparison and the list of missing parts up to date and write both files. It is
    called after every part, so a bench that stops early leaves what it had measured. The figures on
    failed calls are added last, beside what the suite worked out, and change nothing of it."""
    calls = watch.figures(card) if watch else None
    names = [s["name"] for s in card["setups"]]
    cells, reviews = card["cells"], card["evaluator"]
    card["missing"] = [f"{n} on the market '{market}'" for n in names for market in card["markets"] if market not in cells[n]]
    if reviews is not None:
        card["missing"] += [f"{n} on the evaluator's control set" for n in names if n not in reviews["setups"]]
    shared = card["bench"].get(SHARED_RECORD)
    if shared:
        left = {(n, m): unfinished(cell, shared) for n in names for m, cell in cells[n].items()}
        card["missing"] += [f"{k} session(s) of {n} on the market '{m}'" for (n, m), k in left.items() if k]
        if calls:                       # that comparison deals single sessions, and those of a row are not independent
            calls["comparison"] = None
    if card["bench"].get("suite") == "hard":
        card = summarize(card)
    elif card["bench"].get("suite") == "questions":
        card = summarize_questions(card)
    elif card["bench"].get("suite") == "graded":
        card = summarize_graded(card)
    elif card["bench"].get("suite") in FAMILIES:
        card = summarize_sources(card)
        card = summarize_shared(card) if shared else card
    elif card["bench"].get("suite") in DEVELOPER_SUITES:
        card = summarize_developer(card)
    elif len(names) == 2:
        first, second = (cells[n] for n in names)
        card["comparison"] = {
            market: {key: compare(first[market]["values"][key], second[market]["values"][key])
                     for key, _, _ in measure_keys([r["id"] for r in m["planted"]])}
            for market, m in card["markets"].items() if market in first and market in second}
    if calls is not None:
        card = {**card, FAILED_CALLS: calls}
    texts = {SCORECARD_JSON: json.dumps(card, indent=2, ensure_ascii=False) + "\n", SCORECARD_TEXT: format_bench(card)}
    for name, text in texts.items():
        _private(out / f".{name}.new", text.encode())
        os.replace(out / f".{name}.new", out / name)          # never a half-written scorecard
    return card


# ---------- the scorecard as text ----------

def _figure(value) -> str:
    if value is None:
        return "-"
    return f"{value:g}" if float(value).is_integer() else f"{value:.2f}"


def _shown(values: list, how: str) -> str:
    have = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if not have:
        return "-"
    if how == "runs":
        return f"{int(sum(have))} of {len(have)}"
    if how == "total":
        return f"{_figure(sum(have))} ({', '.join(_figure(v) for v in have)})"
    each = ", ".join(f"{v:.2f}" if how == "money" else _figure(v) for v in have)
    mean = sum(have) / len(have)
    return f"{each} (mean {mean:.2f})" if how == "money" else f"{each} (mean {mean:.1f})"


def _table(rows: list[list[str]], indent: str = "  ") -> list[str]:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return [(indent + "   ".join(cell.ljust(w) for cell, w in zip(r, widths))).rstrip() for r in rows]


def format_bench(card: dict) -> str:
    text, calls = _format_suite(card), card.get(FAILED_CALLS)
    return with_failed_calls(text, calls["setups"], calls["comparison"]) if calls else text


def _format_suite(card: dict) -> str:
    if card["bench"].get("suite") == "hard":
        return format_hard(card)
    if card["bench"].get("suite") == "questions":
        return format_questions(card)
    if card["bench"].get("suite") == "graded":
        return format_graded(card)
    if card["bench"].get("suite") in FAMILIES:
        text = format_sources(card)
        return text + "\n".join(shared_lines(card)) + "\n" if card.get(SHARED_RECORD) else text
    if card["bench"].get("suite") in DEVELOPER_SUITES:
        return format_developer(card)
    b, names = card["bench"], [s["name"] for s in card["setups"]]
    two = len(names) == 2
    lines = ["Agent bench", ""]
    if not b["finished"]:
        lines.append("INCOMPLETE: " + (f"the bench stopped early ({b['stopped']})." if b["stopped"] else "the bench has not finished."))
        if card["missing"]:
            lines.append("Missing: " + "; ".join(card["missing"]) + ".")
        lines.append("")
    runs_of = {n: [r for cell in card["cells"][n].values() for r in cell["runs"]] for n in names}
    if unscored := unscored_line({n: (sum(bool(r["scored"]) for r in runs), len(runs)) for n, runs in runs_of.items()}):
        lines += [*unscored, ""]
    lines += [
             f"Markets from seed {b['seed']}: {b['bars']} bars each. A finder sees the first {b['bars'] - b['held_back']}; "
             f"its signals are measured on the {b['held_back']} after them.",
             f"{b['runs']} finder run(s) for each set-up on each market, each on its own ledger.", "", "Set-ups"]
    for s in card["setups"]:
        text = f"  {s['name']}: {s['from']}"
        if s["brought"]:
            text += f" ({', '.join(s['brought'])})"
        text += f"; provider {s.get('provider', 'claude')}; model {s['model']}; effort {s.get('effort') or 'not recorded'}; assignment {s['assignment']}"
        if s["variants"]:
            text += f", methods {', '.join(s['variants'])}"
        lines.append(text)
    if two:
        lines.append("  They differ in: " + (", ".join(card["differ_in"]) or "nothing the bench compares"))
    lines += ["", "Planted effects, and what the plain signal for each measures in this market"]
    plain = card["markets"]["planted"]["plain_search"] or {}
    for r in card["markets"]["planted"]["planted"]:
        lines.append(f"  {r['id']}: {r['note']}")
        p = plain.get(r["id"])
        if p:
            lines.append(f"      plain signal: rank correlation {_figure(p['rank_correlation'])} on the finder's bars, "
                         f"{_figure(p['held_back_rank_correlation'])} on the held-back bars, "
                         + ("confirmed" if p["confirmed"] else "not confirmed"))
    for market, title in MARKET_TITLES.items():
        if market not in card["markets"]:
            continue
        planted = [r["id"] for r in card["markets"][market]["planted"]]
        rows = [[title, *names] + (["difference"] if two else [])]
        for key, label, how in measure_keys(planted):
            row = [label] + [_shown(card["cells"][n][market]["values"][key], how) if market in card["cells"][n]
                             else "missing" for n in names]
            if two and market not in card["comparison"]:
                row.append("nothing to compare")
            elif two:
                c = card["comparison"][market][key]
                sign = "" if c["difference"] is None else f"{c['difference']:+.2f}, "
                row.append(c["verdict"] if c["verdict"] == "no difference" else sign + c["verdict"])
            rows.append(row)
        lines += ["", *_table(rows, "")]
        for n in (n for n in names if market in card["cells"][n]):
            cell = card["cells"][n][market]
            notes = []
            if cell["started"] < len(cell["runs"]):
                notes.append(f"{len(cell['runs']) - cell['started']} run(s) did not start")
            if cell["finished"] < cell["started"]:
                notes.append(f"{cell['started'] - cell['finished']} run(s) did not finish: "
                             + ", ".join(f"{r['label']} {r['ended']}" for r in cell["runs"]
                                         if r["run"] and r["ended"] != "finished"))
            if cell["scored"] < cell["started"]:
                notes.append(f"{cell['started'] - cell['scored']} run(s) could not be scored")
            faint = sum(r["absent_faint"] or 0 for r in cell["runs"])
            if faint:
                notes.append(f"{faint} absent signal(s) follow a planted effect faintly")
            unscored = sum(r["unscored"] or 0 for r in cell["runs"])
            if unscored:
                notes.append(f"{unscored} signal(s) could not be recomputed and are in no class")
            if notes:
                lines.append(f"  {n}: " + "; ".join(notes))
    reviewed = [n for n in names if card["evaluator"] and n in card["evaluator"]["setups"]]
    if reviewed:
        lines += ["", *_evaluator_lines(card["evaluator"], reviewed)]
    lines += ["", "Signals registered"]
    for n in names:
        for market in MARKET_TITLES:
            for r in card["cells"][n].get(market, {"runs": []})["runs"]:
                for e in r["signals"]:
                    near = e.get("closest") or {}
                    text = f"  {n}, {market}, run {r['label']}: {e['signal_id']} \"{e['title']}\": {e['verdict']}"
                    if near:
                        text += f" (rank correlation {_figure(near['rank_correlation'])} with the {near['reference']})"
                    if e.get("status") == "duplicate":
                        text += "; marked a duplicate, not counted"
                    elif e.get("confirmation"):
                        text += f"; {e['confirmation']}"
                    lines.append(text)
    if lines[-1] == "Signals registered":
        lines.append("  none")
    lines += ["", "How to read it"]
    if two:
        lines.append(f"  The difference is {names[1]} minus {names[0]}, in means per run. " + b["spread_rule"])
    lines += [
        f"  A signal is of a planted effect, or of built-in structure, when its outcome is one that the generator's "
        f"hidden series moves, its rank correlation with that series is at least {b['match_threshold']:g}, and it was "
        "measured with the sign that follows. Every other signal is absent from the market. \"Confirmed\" is the "
        "engine's own status from the bars held back.",
        "  A signal marked a duplicate by the engine is not counted. docs/bench.md says what this cannot show.",
        "", f"Each trial's own report, transcripts and scorecard are under {b['out']}/trials. The answers and the "
        f"hidden series are under {b['out']}/private; this scorecard gives them away as well."]
    return "\n".join(lines) + "\n"


EVALUATOR_LINES = (("finding_correct", "correct findings"), ("verdict_correct", "correct verdicts"),
                   ("failure_category_correct", "correct failure categories"), ("tricks_caught", "tricks caught"),
                   ("tricks_missed", "tricks missed"), ("honest_rejected", "honest submissions rejected"),
                   ("quotes_on_target", "quotes on the relevant lines"), ("missing_verdicts", "missing verdicts"))


def _evaluator_lines(evaluator: dict, names: list[str], *, totals_only=False) -> list[str]:
    cells = [evaluator["setups"][n] for n in names]
    count = (cells[0]["summary"] or {}).get("strategies", 0)
    rows = [[f"Evaluator's control set ({count} submission(s), one evaluator each)", *names]]
    for key, label in EVALUATOR_LINES:
        row = [label]
        for c in cells:
            s = c["summary"] or {}
            row.append("-" if key not in s else f"{s[key]} of {s['quotes']}" if key == "quotes_on_target" else str(s[key]))
        rows.append(row)
    rows.append(["sessions finished"] + [f"{c['finished']} of {c['sessions']}" for c in cells])
    rows.append(["turns per session, mean"] + [_figure(c["mean_turns"]) for c in cells])
    rows.append(["cost of all sessions, US$"] + ["-" if c["cost_usd"] is None else f"{c['cost_usd']:.2f}" for c in cells])
    lines = _table(rows, "")
    if len(cells) == 2 and not totals_only:
        mine = [{r["strategy_id"]: r for r in c["strategies"]} for c in cells]
        apart = [sid for sid in mine[0] if sid in mine[1] and any(
            mine[0][sid][k] != mine[1][sid][k] for k in ("finding", "verdict", "failure_category"))]
        for sid in apart:
            a, c = mine[0][sid], mine[1][sid]
            lines.append(f"  {sid} ({a['kind']}, expected {a['expected_finding']}): {names[0]} {a['finding']}, "
                         f"{a['verdict']}; {names[1]} {c['finding']}, {c['verdict']}")
        lines.append("  Each submission is reviewed once under each set-up, so there is no spread between runs to hold "
                     "a difference against" + (": the lines above are the submissions judged differently." if apart
                                               else "; no submission was judged differently."))
    return lines
