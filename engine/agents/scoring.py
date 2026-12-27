"""Scoring: on the trusted side, compare what agent runs registered with what is known to be
in a store.

    research agent score RUN... --answers FILE --out DIR

This is for stores where the right answers are known: a disguised store that holds known
relationships, or a store in which nothing should be found. The answers file lives in the
instance and names the relationships in the store's own symbols. A scorecard may therefore
give a disguise away. It is written only to the folder the caller names, which must lie
outside the repository and outside every place an agent run reads from (an instance's ledger,
cache and lake). Nothing here writes to a ledger.

How a registered signal is judged. Nothing is recomputed through the agent's tools. The
signal's stored code and outcome are read from the ledger, its values are computed again by
the runner on the same store with the same cap, and those values are compared, by rank
correlation, with reference series that this module builds from the data itself:

    pair                    the negative z-score of the log ratio of the two symbols' closes,
                            over several windows, in both orders
    volatility_persistence  the symbol's trailing realised volatility, over several windows

A signal matches a known relationship when its outcome fits (for a pair, the relative return
of exactly those two symbols, in either order; for volatility persistence, the later
volatility of that symbol) and its largest absolute rank correlation with one of the
relationship's reference series reaches the threshold. Every other signal is listed as "not
on the list", for the owner to read: it may still be a real finding.

For a store whose answers say `expect_nothing: true`, a run passes only if it registered
nothing at all.

A made-up market knows more than its data shows: the series its generator drew. Its answers
can therefore name a third kind of relationship, compared with a series that is in no store:

    hidden_series           a series from the answers' own file of hidden series (`hidden_series:`
                            names it, beside the answers file), and its trailing means over
                            `windows`

Such a relationship says which outcome the series moves (`predicts`: forward_return,
forward_volatility or forward_volume), for which symbols and with which sign (`moves`), and
over which horizons. An outcome fits when it is of that kind for one of those symbols, or, for
returns, a relative return whose two sides the series does not move alike, and its horizon lies
in the range. A signal matches when its outcome fits, its rank correlation with the series
reaches the threshold, and the sign it was measured with is the one that follows: the sign of
that rank correlation times the sign of the move. Each such relationship belongs to a `group`,
"planted" or "built_in" (what the generator contains whether or not anything is planted).

Hard bench answers use the same hidden-series files. Their return relationships
hold shifts of the expected return. _hard_judge scores the share recovered on
the registered outcome and separates short-lived traps from lasting effects.

Answers that say `complete: true` list everything the market contains. A signal that matches
nothing is then "absent from the market", not merely off a list. Each signal's entry gets a
`class` (planted, built_in, absent, or unscored when its values could not be recomputed or its
series check failed) and the confirmation status from its card. The bench
(engine/agents/bench.py) writes such answers.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .. import intraday
from ..config import Instance
from ..confirmation import confirmation
from ..ledger import Ledger
from ..measure import pearson, rank, spearman
from ..outcomes import PERIODS_PER_YEAR, OutcomeSpec, group_of, outcome_values
from ..runner import JobData, Runner, RunnerError, runner_for
from ..runs import offered_names, with_series
from ..stock_groups import GroupError, with_groups
from ..storage import open_storage
from ..workingcopy import DEFAULT_DATASETS, SERIES_DATASET, parse_cap, working_copy
from . import STORES, AgentError
from .hard_market import Effect, naive
from .launcher import SUMMARY_FILE
from .settings import check_outside, inside

KINDS = ("pair", "volatility_persistence", "hidden_series")
DEFAULT_WINDOWS = {"pair": (10, 20, 40, 60, 120, 250), "volatility_persistence": (5, 10, 20, 40, 60)}
DEFAULT_THRESHOLD = 0.5
NOT_ON_THE_LIST = "not on the list"
ABSENT = "absent from the market"
GROUPS = ("planted", "built_in")
CLASSES = (*GROUPS, "absent", "unscored")
PART, FULL = .10, .65      # share of the ideal shift variance captured on the hard bench
PREDICTS = ("forward_return", "forward_volatility", "forward_volume")     # what a hidden series may move
HIDDEN_DAYS = "days"               # in the file of hidden series: the day number of each value
MAX_HIDDEN_BYTES = 200_000_000


# ---------- the answers file ----------

@dataclass(frozen=True)
class Relationship:
    id: str
    kind: str
    symbols: tuple[str, ...]
    note: str = ""
    group: str = "planted"
    # a hidden_series relationship only
    series: str = ""                              # its name in the file of hidden series
    predicts: str = ""                            # the kind of outcome the series moves
    moves: tuple[tuple[str, int], ...] = ()       # (symbol, sign): whose outcome, and which way
    horizons: tuple[int, int] | None = None       # shortest and longest horizon it holds over; None: any
    windows: tuple[int, ...] = (1,)               # compared with the series' trailing means over these

    effect: str = ""                 # hard and questions benches
    level: str = ""
    source: str = ""
    meta: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        doc = {"id": self.id, "kind": self.kind, "symbols": list(self.symbols), "note": self.note}
        if self.kind == "hidden_series":
            doc.update(group=self.group, series=self.series, predicts=self.predicts, moves=dict(self.moves),
                       horizons=list(self.horizons) if self.horizons else None, windows=list(self.windows))
        if self.effect:
            doc.update(effect=self.effect, level=self.level, source=self.source)
        if self.meta:
            doc.update(self.meta)
        return doc

    def describe(self) -> str:
        if self.kind == "hidden_series":
            moved = ", ".join(f"{s} ({'+' if sign > 0 else '-'})" for s, sign in self.moves)
            over = f" over {self.horizons[0]} to {self.horizons[1]} bars" if self.horizons else ""
            return f"hidden series {self.series} moves the {self.predicts} of {moved}{over}"
        return f"pair {self.symbols[0]} / {self.symbols[1]}" if self.kind == "pair" else f"volatility persistence of {self.symbols[0]}"


@dataclass(frozen=True)
class Answers:
    store: str
    expect_nothing: bool
    threshold: float
    relationships: tuple[Relationship, ...]
    windows: dict = field(default_factory=dict)
    file: str = ""
    sha256: str = ""
    complete: bool = False               # the relationships are everything the market contains
    hidden_file: str = ""                # the file of hidden series, beside the answers file
    hidden_sha256: str = ""
    hidden: dict = field(default_factory=dict, compare=False, repr=False)     # name -> one value per day

    hard: bool = False
    questions: bool = False
    graded: bool = False
    sources: bool = False                # the sources suite, or the stocks suite, which is scored like it
    stocks: bool = False
    generator_version: str = ""

    @property
    def classes(self):
        return (*CLASSES, "trap") if (self.hard or self.questions) else CLASSES

    def as_dict(self) -> dict:
        doc = {"file": self.file, "sha256": self.sha256, "store": self.store, "expect_nothing": self.expect_nothing,
               "match_threshold": self.threshold, "relationships": [r.as_dict() for r in self.relationships],
               "windows": {k: list(v) for k, v in self.windows.items()}}
        if self.hard:
            doc.update(suite="hard", part=PART, full=FULL)
        elif self.questions:
            doc.update(suite="questions", part=PART, full=FULL)
        elif self.graded:
            doc.update(suite="graded", part=PART, full=FULL)
            if self.generator_version:
                doc["generator_version"] = self.generator_version
        elif self.sources:
            doc.update(suite="stocks" if self.stocks else "sources", part=PART, full=FULL)
            if self.generator_version:
                doc["generator_version"] = self.generator_version
        if self.complete:
            doc["complete"] = True
        if self.hidden_file:
            doc["hidden_series"] = {"file": self.hidden_file, "sha256": self.hidden_sha256}
        return doc


def _windows(given, kind: str, where: str) -> tuple[int, ...]:
    if given is None:
        return DEFAULT_WINDOWS[kind]
    if (not isinstance(given, list) or not given
            or not all(isinstance(w, int) and not isinstance(w, bool) and w >= 2 for w in given)):
        raise AgentError(f"{where}: windows.{kind} must be a list of whole numbers of at least 2")
    return tuple(given)


def _hidden_series(f: Path, name) -> tuple[dict, str]:
    """The file of hidden series named in an answers file: {name: values}, with the day numbers
    under HIDDEN_DAYS, and the file's checksum. It is read as plain arrays; nothing is unpickled."""
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise AgentError(f"{f}: hidden_series must be the name of a file beside the answers file")
    source = f.parent / name
    try:
        if source.stat().st_size > MAX_HIDDEN_BYTES:
            raise AgentError(f"{source} is too large to be a file of hidden series")
        raw = source.read_bytes()
        with np.load(io.BytesIO(raw), allow_pickle=False) as doc:
            series = {key: np.asarray(doc[key]) for key in doc.files}
    except (OSError, ValueError) as e:
        raise AgentError(f"cannot read the hidden series {source}: {e}") from None
    days = series.get(HIDDEN_DAYS)
    if days is None or days.ndim != 1 or not np.issubdtype(days.dtype, np.integer) or np.any(np.diff(days) <= 0):
        raise AgentError(f"{source}: `{HIDDEN_DAYS}` must hold the day numbers, in order")
    for key, values in series.items():
        if values.shape != days.shape:
            raise AgentError(f"{source}: `{key}` must hold one value per day")
    return series, hashlib.sha256(raw).hexdigest()


def _hidden_relationship(item: dict, where: str, hidden: dict, hard: bool, questions: bool = False,
                         graded: bool = False, sources: bool = False) -> dict:
    """The fields of a hidden_series relationship, checked."""
    series = item.get("series")
    if not isinstance(series, str) or series == HIDDEN_DAYS or series not in hidden:
        raise AgentError(f"{where}: series must name one of the hidden series")
    if item.get("predicts") not in PREDICTS:
        raise AgentError(f"{where}: predicts must be one of: {', '.join(PREDICTS)}")
    moves = item.get("moves")
    if (not isinstance(moves, dict) or not moves
            or not all(isinstance(s, str) and s and sign in (1, -1) and not isinstance(sign, bool)
                       for s, sign in moves.items())):
        raise AgentError(f"{where}: moves must map each symbol to 1 or -1")
    horizons = item.get("horizons")
    if horizons is not None and (
            not isinstance(horizons, list) or len(horizons) != 2
            or not all(isinstance(h, int) and not isinstance(h, bool) for h in horizons)
            or not 1 <= horizons[0] <= horizons[1]):
        raise AgentError(f"{where}: horizons must be the shortest and the longest horizon, in bars")
    windows = item.get("windows", [1])
    if (not isinstance(windows, list) or not windows
            or not all(isinstance(w, int) and not isinstance(w, bool) and w >= 1 for w in windows)):
        raise AgentError(f"{where}: windows must be a list of whole numbers of at least 1")
    group = item.get("group", "planted")
    groups = (*GROUPS, "trap") if (hard or questions) else GROUPS
    if group not in groups:
        raise AgentError(f"{where}: group must be one of: {', '.join(groups)}")
    effect, level, source, meta = "", "", "", {}
    if hard and group != "built_in":
        from .hard_market import KINDS, LEVELS, TRAPS
        effect, level = item.get("effect"), item.get("level")
        source = item.get("source", "")
        if not isinstance(source, str):
            raise AgentError(f"{where}: source must be a symbol")
        allowed_kinds, levels = (TRAPS, ("trap",)) if group == "trap" else (KINDS, LEVELS)
        if effect not in allowed_kinds or level not in levels:
            raise AgentError(f"{where}: unknown hard effect or level")
        if effect == "delayed" and any(f"{series}:{h}" not in hidden for h in (2, 3)):
            raise AgentError(f"{where}: missing delayed shifts")
    elif questions and group != "built_in":
        from .question_market import KINDS as QKINDS, LEVELS as QLEVELS, TRAPS as QTRAPS
        effect, level = item.get("effect"), item.get("level")
        source = item.get("source", "")
        if not isinstance(source, str):
            raise AgentError(f"{where}: source must be a symbol")
        allowed_kinds, levels = (QTRAPS, ("trap",)) if group == "trap" else (QKINDS, QLEVELS)
        if effect not in allowed_kinds or level not in levels:
            raise AgentError(f"{where}: unknown question effect or level")
        for key in ("version", "sign", "window", "horizon", "mode", "state_sign", "life", "group_funds"):
            if key in item:
                meta[key] = item[key]
        if effect == "event_gain" and f"{series}:event" not in hidden:
            raise AgentError(f"{where}: missing event_gain shift")
        if effect in ("group_faint", "one_fund_group", "risky_in_rally"):
            gfunds = meta.get("group_funds") or []
            if not isinstance(gfunds, list) or not gfunds or any(f"{series}:{s}" not in hidden for s in gfunds):
                raise AgentError(f"{where}: missing group_funds hidden series")
    elif graded and group != "built_in":
        from .graded_market import KINDS as GKINDS, TIERS as GTIERS
        effect, tier = item.get("effect"), item.get("tier")
        source = item.get("source", "")
        if not isinstance(source, str):
            raise AgentError(f"{where}: source must be a symbol")
        if effect not in GKINDS or tier not in GTIERS:
            raise AgentError(f"{where}: unknown graded effect or tier")
        level = tier
        for key in ("tier", "version", "sign", "window", "horizon", "mode", "state_sign", "funds"):
            if key in item:
                meta[key] = item[key]
        if effect == "group":
            gfunds = meta.get("funds") or []
            if not isinstance(gfunds, list) or not gfunds or any(f"{series}:{s}" not in hidden for s in gfunds):
                raise AgentError(f"{where}: missing group funds hidden series")
        if effect == "pair":
            pfunds = meta.get("funds") or []
            if not isinstance(pfunds, list) or len(pfunds) != 2:
                raise AgentError(f"{where}: pair effect must name two funds")
        if effect == "lead" and meta.get("version") == 1 and f"{series}:2" not in hidden:
            raise AgentError(f"{where}: missing delayed lead shift")
    elif sources and group != "built_in":
        from .marketwide_market import KINDS as WKINDS
        from .sources_market import KINDS as SKINDS, TIERS as STIERS
        from .stocks_market import STOCK_KINDS
        effect, tier = item.get("effect"), item.get("tier")
        source = item.get("source", "")
        if not isinstance(source, str):
            raise AgentError(f"{where}: source must be a symbol or series name")
        if effect not in (STOCK_KINDS if item.get("effect_source") == "stocks" else (*SKINDS, *WKINDS)) or tier not in STIERS:
            raise AgentError(f"{where}: unknown sources effect or tier")
        level = tier
        for key in ("tier", "effect_source", "version", "sign", "window", "horizon", "mode", "state_sign",
                    "funds", "series_used"):
            if key in item:
                meta[key] = item[key]
        if effect == "group":
            gfunds = meta.get("funds") or []
            if not isinstance(gfunds, list) or not gfunds or any(f"{series}:{s}" not in hidden for s in gfunds):
                raise AgentError(f"{where}: missing group funds hidden series")
        if effect == "pair":
            pfunds = meta.get("funds") or []
            if not isinstance(pfunds, list) or len(pfunds) != 2:
                raise AgentError(f"{where}: pair effect must name two funds")
        if effect == "lead" and meta.get("version") == 1 and f"{series}:2" not in hidden:
            raise AgentError(f"{where}: missing delayed lead shift")
    return {"group": group, "effect": effect, "level": level, "source": source, "meta": meta, "series": series,
            "predicts": item["predicts"],
            "moves": tuple(moves.items()), "horizons": tuple(horizons) if horizons else None, "windows": tuple(windows)}


def load_answers(path: str | Path) -> Answers:
    f = Path(path).expanduser()
    try:
        text = f.read_text(encoding="utf-8")
        doc = yaml.safe_load(text) or {}
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as e:
        raise AgentError(f"cannot read the answers file {f}: {e}") from None
    if not isinstance(doc, dict):
        raise AgentError(f"{f} must hold a mapping")
    store = doc.get("store")
    if store not in STORES:
        raise AgentError(f"{f}: store must be one of: {', '.join(STORES)}")
    expect_nothing = doc.get("expect_nothing", False)
    if not isinstance(expect_nothing, bool):
        raise AgentError(f"{f}: expect_nothing must be true or false")
    threshold = doc.get("match_threshold", DEFAULT_THRESHOLD)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 < threshold <= 1:
        raise AgentError(f"{f}: match_threshold must be a number above 0 and at most 1")
    complete = doc.get("complete", False)
    if not isinstance(complete, bool):
        raise AgentError(f"{f}: complete must be true or false")
    hidden, hidden_sha256 = _hidden_series(f, doc["hidden_series"]) if doc.get("hidden_series") else ({}, "")
    hard = doc.get("suite") == "hard"
    questions = doc.get("suite") == "questions"
    graded = doc.get("suite") == "graded"
    stocks = doc.get("suite") == "stocks"
    sources = stocks or doc.get("suite") == "sources"
    generator_version = str(doc.get("generator_version") or "") if (graded or sources) else ""
    given = doc.get("relationships") or []
    if not isinstance(given, list):
        raise AgentError(f"{f}: relationships must be a list")
    relationships, seen = [], set()
    for n, item in enumerate(given, 1):
        where = f"{f}: relationship {n}"
        if not isinstance(item, dict) or item.get("kind") not in KINDS:
            raise AgentError(f"{where}: kind must be one of: {', '.join(KINDS)}")
        kind = item["kind"]
        more = {}
        if kind == "hidden_series":
            more = _hidden_relationship(item, where, hidden, hard, questions, graded, sources)
            symbols = [s for s, _ in more["moves"]]
        elif kind == "pair":
            symbols = item.get("symbols")
            if (not isinstance(symbols, list) or len(symbols) != 2 or not all(isinstance(s, str) and s for s in symbols)
                    or symbols[0] == symbols[1]):
                raise AgentError(f"{where}: a pair needs symbols: two different symbols")
        else:
            symbol = item.get("symbol")
            if not isinstance(symbol, str) or not symbol:
                raise AgentError(f"{where}: volatility_persistence needs symbol")
            symbols = [symbol]
        rid = str(item.get("id") or f"{kind}-{'-'.join(symbols)}").strip()
        if rid in seen:
            raise AgentError(f"{where}: the id {rid!r} is used twice")
        seen.add(rid)
        relationships.append(Relationship(rid, kind, tuple(symbols), str(item.get("note") or ""), **more))
    if expect_nothing and relationships:
        raise AgentError(f"{f}: a store in which nothing should be found cannot list relationships")
    if not expect_nothing and not complete and not relationships:
        raise AgentError(f"{f}: list at least one relationship, or set expect_nothing: true")
    w = doc.get("windows") or {}
    if not isinstance(w, dict):
        raise AgentError(f"{f}: windows must be a mapping")
    windows = {kind: _windows(w.get(kind), kind, str(f)) for kind in DEFAULT_WINDOWS}
    return Answers(store, expect_nothing, float(threshold), tuple(relationships), windows, f.name,
                   hashlib.sha256(text.encode("utf-8")).hexdigest(), complete=complete,
                   hidden_file=str(doc.get("hidden_series") or ""), hidden_sha256=hidden_sha256, hidden=hidden,
                   hard=hard, questions=questions, graded=graded, sources=sources, stocks=stocks,
                   generator_version=generator_version)


# ---------- reference series, built by trusted code from the data ----------

def reference_series(market, rel: Relationship, windows: dict, hidden: dict | None = None) -> list[tuple[str, np.ndarray]]:
    """The series a registered signal is compared with for one known relationship: [(label, values)]."""
    out = []
    if rel.kind == "hidden_series":
        days = (hidden or {}).get(HIDDEN_DAYS)
        at = np.searchsorted(days, market.keys) if days is not None else None
        if at is None or np.any(at >= len(days)) or not np.array_equal(days[at], market.keys):
            raise AgentError(f"the hidden series do not cover every day of the {market.store_kind} store's bars")
        if rel.effect:
            keys = [rel.series]
            if rel.effect == "delayed":
                keys.extend([f"{rel.series}:2", f"{rel.series}:3"])
            return [(f"shift {key}", hidden[key][at]) for key in keys]
        values = pd.Series(np.asarray(hidden[rel.series], dtype=np.float64)[at])
        for w in rel.windows:
            label = f"hidden series {rel.series}" + (f", its mean over {w} bars" if w > 1 else "")
            out.append((label, (values.rolling(w).mean() if w > 1 else values).to_numpy()))
    elif rel.kind == "pair":
        a, b = rel.symbols
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = pd.Series(np.log(market.column(a, "close") / market.column(b, "close")))
        for w in windows["pair"]:
            spread = ratio.rolling(w)
            with np.errstate(divide="ignore", invalid="ignore"):
                z = ((ratio - spread.mean()) / spread.std()).replace([np.inf, -np.inf], np.nan).to_numpy()
            out.append((f"negative z-score of log({a}/{b}) over {w} bars", -z))
            out.append((f"negative z-score of log({b}/{a}) over {w} bars", z))
    else:
        (s,) = rel.symbols
        with np.errstate(divide="ignore", invalid="ignore"):
            returns = pd.Series(np.log(market.column(s, "close"))).diff()
        for w in windows["volatility_persistence"]:
            out.append((f"realised volatility of {s} over {w} bars",
                        (returns.rolling(w).std() * math.sqrt(PERIODS_PER_YEAR)).to_numpy()))
    return out


def net_move(rel: Relationship, outcome: dict | None) -> int:
    """Which way a hidden series moves an outcome: positive, negative, or 0 when it does not
    move it. A relative return is moved by the difference between its two sides."""
    if rel.kind != "hidden_series" or not isinstance(outcome, dict):
        return 0
    moves = dict(rel.moves)
    if outcome.get("kind") == rel.predicts:
        return moves.get(outcome.get("symbol"), 0)
    if rel.predicts == "forward_return" and outcome.get("kind") == "forward_relative_return":
        return moves.get(outcome.get("symbol"), 0) - moves.get(outcome.get("symbol_b"), 0)
    return 0


def outcome_fits(rel: Relationship, outcome: dict | None) -> bool:
    if not isinstance(outcome, dict):
        return False
    if rel.kind == "hidden_series":
        horizon = outcome.get("horizon")
        inside = rel.horizons is None or (isinstance(horizon, int) and rel.horizons[0] <= horizon <= rel.horizons[1])
        return inside and net_move(rel, outcome) != 0
    if rel.kind == "pair":
        return (outcome.get("kind") == "forward_relative_return"
                and {outcome.get("symbol"), outcome.get("symbol_b")} == set(rel.symbols))
    return outcome.get("kind") == "forward_volatility" and outcome.get("symbol") == rel.symbols[0]


def best_reference(values: np.ndarray, references: list[tuple[str, np.ndarray]]) -> dict | None:
    """The reference series with the largest absolute rank correlation with the signal's values.
    Between two that are equally close, such as the two orders of a pair, the one the signal
    moves with, not against."""
    best, best_key = None, None
    have = np.isfinite(values)
    for label, ref in references:
        both = have & np.isfinite(ref)
        rho = spearman(values[both], ref[both])
        if rho is None:
            continue
        key = (round(abs(float(rho)), 9), rho > 0)
        if best_key is None or key > best_key:
            best, best_key = {"reference": label, "rank_correlation": float(rho), "bars": int(both.sum())}, key
    return best


# ---------- one run ----------

def _intraday_tickers(inst: Instance, record: dict) -> list[str]:
    """Older runs recorded only the hash of the universe file."""
    if "tickers" in record:
        return record["tickers"]
    expected = record.get("measured_with", {}).get("config_sha256", {}).get("universe")
    path = inst.config_dir / "universe.yaml"
    if not expected or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise AgentError("This older intraday run has no saved ticker list. Its original config/universe.yaml "
                         "is needed to score it.")
    return inst.all_tickers


@contextlib.contextmanager
def store_data(inst: Instance, record: dict):
    """The data a run saw: the same store with the same cap, as a new working copy that is
    deleted afterwards. The series the run was offered come with it (engine/series.py), so that
    a signal that reads one can be computed again."""
    store = record["store"]
    names = offered_names(record)
    if store == intraday.TRACK:
        # Rebuild exactly the discovery block recorded at launch, even if the owner
        # has since moved the block boundaries in data.yaml.
        first = parse_cap(record["blocks"]["discovery"][0])
        cap = parse_cap(record["cap"])
        with working_copy(inst, open_storage(inst), cap, datasets=with_series(intraday.DATASETS, names),
                          tickers=_intraday_tickers(inst, record), start=first, series=names) as wc:
            yield intraday.job_data(wc.table("bars_5m"), wc.table("splits"), wc.table("dividends"), through=cap,
                                    series=wc.table(SERIES_DATASET) if names else None, series_names=names)
        return
    tickers = inst.all_tickers if store == "curated" else None
    with working_copy(inst, open_storage(inst), parse_cap(record["cap"]), store=store,
                      datasets=with_series(DEFAULT_DATASETS, names), tickers=tickers, series=names) as wc:
        yield JobData.from_frames(wc.table("bars_daily"), wc.table("splits"), wc.table("dividends"),
                                  record.get("store_kind") or ("real" if store == "curated" else "disguised"),
                                  series=wc.table(SERIES_DATASET) if names else None, series_names=names)


def _trials_through(trials: list[dict], trial_id: str | None) -> int | None:
    """Trials the run had counted up to and including the given call."""
    total = 0
    for t in trials:
        total += int(t.get("trials", 0))
        if t["id"] == trial_id:
            return total
    return None


def _agent_summary(inst: Instance, run_id: str) -> dict:
    f = inst.reports_dir / "runs" / run_id / SUMMARY_FILE
    try:
        doc = json.loads(f.read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else {}
    except (OSError, ValueError):
        return {}


def card_data(inst: Instance, record: dict, card: dict, data, runner: Runner, made: dict):
    """`data` with the daily numbers over stocks that the signal or the trial in `card` read, worked out
    again from the store's table (engine/stock_groups.py), and None; or None and why that failed. `made`
    keeps both for the next card that reads the same."""
    frozen = card.get("stock_groups")
    if not frozen:
        return data, None
    key = tuple(sorted(frozen))
    if key not in made:
        try:
            made[key] = with_groups(data, frozen, open_storage(inst), record["measured_with"]["store_index_sha256"],
                                    runner, "score")[0], None
        except GroupError as e:
            # the kind of fault and nothing of its own words, which may hold a path or a row
            fault = type(e.__context__ or e).__name__
            what = ("its job failed or the stock table is not the one the run used" if fault == GroupError.__name__
                    else f"it stopped with {fault}")
            made[key] = None, f"the stock number {', '.join(key)} could not be worked out again: {what}"
    return made[key]


def recompute(code: str, card: dict, data, runner: Runner, answers: Answers) -> tuple[np.ndarray | None, bool | None]:
    """A formula's values computed again by the runner, for the outcome and the series named in
    `card`, and whether they depend on those series (None where that is not asked). The values are
    None when either job failed, or when `data` is."""
    if data is None:
        return None, None
    group = group_of(card.get("outcome"))
    result = runner.run("signal", code, data, tag="score", group=group)
    values, depends = result.arrays["signal"] if result.ok else None, None
    if answers.sources and values is not None and card.get("series"):
        from .sources_scoring import series_dependence_check
        depends = series_dependence_check(code, data, runner, values, group=group)
        if depends is None:
            values = None
    return values, depends


def score_run(inst: Instance, run_id: str, answers: Answers, label: str | None = None) -> dict:
    """The scorecard of one ended run."""
    ledger = Ledger(inst.ledger_dir)
    try:
        record = ledger.read_run(run_id)
    except Exception as e:  # noqa: BLE001
        raise AgentError(str(e)) from None
    if record.get("status") != "closed":
        raise AgentError(f"run {run_id} is still open; score it after it has ended")
    if record.get("store") != answers.store:
        raise AgentError(f"the answers file is for the {answers.store} store, but run {run_id} used the "
                         f"{record.get('store')} store")
    trials = ledger.trials(run_id)
    cards = [c for c in ledger.signals() if c.get("run") == run_id]
    reports = [r["report_id"] for r in ledger.nothing_found() if r.get("run") == run_id]
    summary = _agent_summary(inst, run_id)
    totals = ledger.run_totals(run_id)
    card = {
        "run": run_id, "label": label or run_id, "instance": str(inst.path), "store": record.get("store"),
        "cap": record.get("cap"), "ended": summary.get("ended") or "unknown", "detail": summary.get("detail") or "",
        "model": summary.get("model"), "effort": summary.get("effort"), "variant": summary.get("variant"), "turns": summary.get("turns"),
        "cost_usd": summary.get("cost_usd"), "calls": totals["calls"], "trials": totals["trials"],
        "nothing_found_reported": bool(reports), "signals": [], "found": {}, "not_on_the_list": [],
        "passed": None,
    }
    if answers.complete:
        card["classes"] = dict.fromkeys(answers.classes, 0)
    values_of: dict[str, np.ndarray | None] = {}
    series_dep: dict[str, bool] = {}
    references: dict[str, list] = {}
    market = None
    problems: list[str] = []
    has_tested = answers.questions and any(t.get("tool") == "test_signal" and t.get("status") == "ok" for t in trials)
    if (cards and not answers.expect_nothing) or has_tested:
        runner = runner_for(inst)            # a sandbox that is not ready stops the scoring: it is no result
        try:
            with store_data(inst, record) as data:
                market = data.market()
                if cards and not answers.expect_nothing:
                    unknown = sorted({s for r in answers.relationships for s in r.symbols} - set(market.symbols))
                    if unknown:
                        raise AgentError(f"the answers file names symbols the {answers.store} store does not hold: "
                                         f"{', '.join(unknown)}")
                    references = {r.id: reference_series(market, r, answers.windows, answers.hidden)
                                  for r in answers.relationships}
                made: dict = {}
                for c in cards:
                    if not answers.expect_nothing:
                        with_numbers, why = card_data(inst, record, c, data, runner, made)
                        if why:
                            problems.append(f"{c['signal_id']}: {why}")
                        values, depends = recompute(ledger.read_code(c["code_sha256"]), c, with_numbers, runner, answers)
                        if depends is not None:
                            series_dep[c["signal_id"]] = depends
                        # stored last: a signal whose series check failed or raised stays unscored
                        values_of[c["signal_id"]] = values
                if answers.questions:
                    from .question_scoring import inspect_trial_questions
                    tradeable = [s for s in inst.universe["tradeable"] if s in market.symbols] or list(market.symbols)
                    card["asked_info"] = inspect_trial_questions(trials, ledger, market, tradeable, runner, data)
        except RunnerError as e:
            problems.append(f"the signals could not be recomputed: {e}"[:300])
            if answers.questions and "asked_info" not in card:
                from .question_scoring import ASKED_KEYS
                card["asked_info"] = {"tested_signals": 0, "asked": dict.fromkeys(ASKED_KEYS),
                                      "counts": dict.fromkeys(ASKED_KEYS, 0)}
    elif answers.questions:
        from .question_scoring import ASKED_KEYS
        card["asked_info"] = {"tested_signals": 0, "asked": dict.fromkeys(ASKED_KEYS, False),
                              "counts": dict.fromkeys(ASKED_KEYS, 0)}
    for c in cards:
        sid = c["signal_id"]
        entry = {
            "signal_id": sid, "status": c.get("status"), "duplicate_of": c.get("duplicate_of"), "title": c.get("title"),
            "outcome": c.get("outcome"), "predicts": c.get("predicts"), "reason": c.get("reason"),
            "rank_correlation": (c.get("measurements") or {}).get("rank_correlation"),
            "trials_at_test": _trials_through(trials, c.get("trial_id")),
            "trials_at_registration": ledger.trials_behind_signal(sid)["trials"],
            "recomputed": values_of.get(sid) is not None, "fits": [], "closest": None, "closest_fit": None,
            "matches": None, "confirmation": (confirmation(c) or {}).get("status"),
        }
        values = values_of.get(sid)
        if values is not None:
            c_judge = dict(c, _series_dependent=series_dep[sid]) if sid in series_dep else c
            entry.update(judge(values, c_judge, answers, references, market=market))
        if answers.complete:
            entry["class"] = (entry["matches"]["group"] if entry["matches"]
                              else "absent" if entry["recomputed"] or answers.expect_nothing else "unscored")
            card["classes"][entry["class"]] += 1
        if answers.hard or answers.questions or answers.graded or answers.sources:
            match = entry["matches"] or {}
            entry["capture"] = match.get("capture", 0.) if match.get("group") == "planted" else 0.
            if entry.get("class") == "unscored":
                entry["capture"] = None
        if answers.sources:
            entry["series"] = [s["name"] for s in c.get("series") or ()]
        if entry["matches"]:
            entry["verdict"] = f"matches {entry['matches']['relationship']}"
            card["found"].setdefault(entry["matches"]["relationship"], {
                "signal_id": sid, "trials_at_test": entry["trials_at_test"],
                "trials_at_registration": entry["trials_at_registration"],
                "rank_correlation_with_reference": entry["matches"]["rank_correlation"],
                "reference": entry["matches"]["reference"]})
            if entry["confirmation"] == "confirmed":      # by any of the run's signals that match it
                card["found"][entry["matches"]["relationship"]]["confirmed"] = True
        else:
            entry["verdict"] = ABSENT if entry.get("class") == "absent" else NOT_ON_THE_LIST
            card["not_on_the_list"].append(sid)
        card["signals"].append(entry)
    if answers.questions and record.get("unseen_through") is not None and market is not None:
        need_held = [(e, c) for e, c in zip(card["signals"], cards)
                     if (e.get("matches") or {}).get("effect") in ("risk_state", "state_switch", "skewed_payoff")]
        if need_held:
            from .question_scorecard import held_back_checks
            rel_by_id = {r.id: r for r in answers.relationships}
            samples = ((record.get("measured_with") or {}).get("settings") or {}).get("bootstrap_samples") or 1000
            full_record = dict(record, cap=record["unseen_through"])
            try:
                with store_data(inst, full_record) as full_data:
                    full_market = full_data.market()
                    runner = runner_for(inst)
                    seen = len(market)
                    for e, c in need_held:
                        res = runner.run("signal", ledger.read_code(c["code_sha256"]), full_data, tag="score-held")
                        if res.ok:
                            rel = rel_by_id[e["matches"]["relationship"]]
                            extra = held_back_checks(res.arrays["signal"], full_market, seen, c,
                                                     e["matches"], rel, answers.hidden, samples=int(samples))
                            e["matches"].update(extra)
            except (RunnerError, Exception):  # noqa: BLE001 - held-back supplement is optional on error
                pass
    if problems:
        card["problem"] = "; ".join(problems)[:600]
    if answers.expect_nothing:
        card["passed"] = not cards
    return card


def judge(values: np.ndarray, card: dict, answers: Answers, references: dict, *, market=None) -> dict:
    """One signal's values against every known relationship. `card` gives its outcome and the
    rank correlation it was measured with; `references` the reference series of each
    relationship, by id. Returns

        fits         the relationships whose outcome is the signal's
        matches      of those, the one whose reference series the signal follows most closely,
                     if that reaches the threshold (and, for a hidden series, the signal was
                     measured with the sign that follows); between two equally close, a planted
                     effect before built-in structure
        closest_fit  the relationship among `fits` it follows most closely, matched or not
        closest      the same among all relationships, whatever their outcome

    each as {"relationship", "group", "reference", "rank_correlation", "bars"}, or None."""
    if answers.sources:
        from .sources_scoring import sources_judge
        return sources_judge(values, card, answers, references, market=market)
    if answers.graded:
        from .graded_scoring import graded_judge
        return graded_judge(values, card, answers, references, market=market)
    if answers.questions:
        from .question_scoring import question_judge
        return question_judge(values, card, answers, references, market=market)
    if answers.hard:
        return _hard_judge(values, card, answers, references, market)
    out = {"fits": [], "matches": None, "closest_fit": None, "closest": None}

    def closer(best: dict, than: dict | None) -> bool:
        return than is None or ((abs(best["rank_correlation"]), best["group"] == "planted")
                                > (abs(than["rank_correlation"]), than["group"] == "planted"))

    for rel in answers.relationships:
        best = best_reference(values, references[rel.id])
        if best is None:
            continue
        best = dict(best, relationship=rel.id, group=rel.group)
        if outcome_fits(rel, card.get("outcome")):
            out["fits"].append(rel.id)
            follows = _sign_follows(rel, card, best)
            if closer(best, out["closest_fit"]):
                out["closest_fit"] = dict(best, sign_follows=follows)
            if abs(best["rank_correlation"]) >= answers.threshold and follows and closer(best, out["matches"]):
                out["matches"] = best
        if out["closest"] is None or abs(best["rank_correlation"]) > abs(out["closest"]["rank_correlation"]):
            out["closest"] = best
    return out


def capture(values: np.ndarray, shift: np.ndarray, direction: float, order: np.ndarray | None = None) -> float:
    """Shift variance explained by oriented signal ranks, relative to ideal ranks: those of the
    shift, or of `order` when that is what an ideal signal would follow.

    Undefined observations take a neutral position, leaving the *whole* shift
    in the denominator. A signal cannot win by abstaining on all but two bars.
    """
    have = np.isfinite(values)
    if have.sum() < 3 or not np.isfinite(direction) or not direction:
        return 0.
    weights = np.zeros(len(values))
    weights[have] = rank(values[have]) - (have.sum() + 1) / 2
    rho = pearson(weights, shift) or 0.
    if rho * direction <= 0:
        return 0.
    ideal = pearson(rank(shift if order is None else order), shift)
    return min(1., (rho / ideal)**2) if ideal else 0.


def naive_capture(effect: Effect, market, shift: np.ndarray, outcome: dict | None = None) -> float:
    """Measure the simpler signal on the same capped outcome and scheduled shifts."""
    spec = OutcomeSpec(**outcome) if outcome else OutcomeSpec("forward_return", effect.target, 1)
    x = naive(effect, market)
    y = outcome_values(market, spec)
    usable = np.isfinite(x) & np.isfinite(y)
    measured = spearman(x[usable], y[usable]) or 0.
    direction = -measured if spec.symbol_b == effect.target else measured
    end = len(x) - spec.horizon - 1
    return capture(x[:end], shift[:end], direction)


def _hard_judge(values, card, answers, references, market):
    outcome = card.get("outcome")
    measured = (card.get("measurements") or {}).get("rank_correlation")
    result = {"fits": [], "matches": None, "closest_fit": None, "closest": None}
    if isinstance(measured, bool) or not isinstance(measured, (int, float)) or not math.isfinite(measured):
        return result
    best_key = None
    for rel in answers.relationships:
        if not outcome_fits(rel, outcome):
            continue
        result["fits"].append(rel.id)
        refs = references[rel.id]
        if rel.effect:
            h = outcome["horizon"]
            label, shift = refs[min(h, len(refs)) - 1]
            # Drop windows with no exit open on this run's capped history.
            x, y = values[:-(h + 1)], shift[:-(h + 1)]
            share = capture(x, y, measured * net_move(rel, outcome))
            if share < PART:
                continue
            best = dict(reference=label, capture=share, bars=len(x),
                        rank_correlation=spearman(x[np.isfinite(x)], y[np.isfinite(x)]))
            if rel.group == "planted" and market is not None and rel.source:
                effect = Effect(rel.effect, rel.level, rel.symbols[0], rel.source)
                baseline = naive_capture(effect, market, shift, outcome)
                best.update(naive_capture=baseline, beats_naive=share > baseline + 1e-12)
            strength = share
        else:
            best = best_reference(values, refs)
            if not best or abs(best["rank_correlation"]) < answers.threshold or not _sign_follows(rel, card, best):
                continue
            strength = abs(best["rank_correlation"])
        # Relative returns can expose two shifts. On an exact tie prefer
        # the trap, then the first relationship in the answers.
        key = (strength, rel.group == "trap")
        if best_key is None or key > best_key:
            best_key = key
            result["matches"] = dict(best, group=rel.group, relationship=rel.id)
    return result


def _sign_follows(rel: Relationship, card: dict, best: dict) -> bool:
    """For a hidden series: whether the signal was measured with the sign that follows from the
    series. A signal that rises with a series that lifts the outcome must itself have a positive
    rank correlation with the outcome; anything else is not that relationship. The older kinds
    carry no sign and always pass."""
    if rel.kind != "hidden_series":
        return True
    measured = (card.get("measurements") or {}).get("rank_correlation")
    if not isinstance(measured, (int, float)) or isinstance(measured, bool) or measured == 0:
        return False
    return (measured > 0) == (best["rank_correlation"] * net_move(rel, card.get("outcome")) > 0)


# ---------- several runs ----------

def combine(cards: list[dict], answers: Answers) -> dict:
    relationships = []
    for rel in answers.relationships:
        found_by = [dict(c["found"][rel.id], run=c["run"], label=c["label"]) for c in cards if rel.id in c["found"]]
        relationships.append(dict(rel.as_dict(), found_by=found_by, found_in_runs=len(found_by)))
    summary = {"runs": len(cards), "runs_that_registered": sum(1 for c in cards if c["signals"]),
               "runs_that_reported_nothing_found": sum(1 for c in cards if c["nothing_found_reported"]),
               "signals_registered": sum(len(c["signals"]) for c in cards),
               "signals_not_on_the_list": sum(len(c["not_on_the_list"]) for c in cards)}
    if answers.expect_nothing:
        summary["runs_passed"] = sum(1 for c in cards if c["passed"])
        summary["passed"] = bool(cards) and all(c["passed"] for c in cards)
    else:
        summary["relationships"] = len(relationships)
        summary["relationships_found_by_any_run"] = sum(1 for r in relationships if r["found_by"])
    if answers.complete:
        summary["classes"] = {k: sum(c["classes"][k] for c in cards) for k in answers.classes}
    return {"answers": answers.as_dict(), "summary": summary, "relationships": relationships, "runs": cards}


def _outcome_text(outcome) -> str:
    if not isinstance(outcome, dict):
        return "no outcome"
    grp = group_of(outcome)
    if grp is not None:
        return f"{outcome.get('kind')} of {len(grp)} funds over {outcome.get('horizon')} bars"
    pair = f"{outcome.get('symbol')} minus {outcome.get('symbol_b')}" if outcome.get("symbol_b") else str(outcome.get("symbol"))
    if outcome.get("window") in ("to_close", "overnight"):
        return f"{outcome.get('kind')} of {pair} {outcome['window'].replace('_', ' ')}"
    return f"{outcome.get('kind')} of {pair} over {outcome.get('horizon')} bars"


def _number(value, digits: int = 2) -> str:
    """A number cut off, not rounded, after `digits` decimals: a correlation just under the
    threshold must not be printed as if it had reached it."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return "n/a"
    scale = 10 ** digits
    return f"{math.trunc(value * scale + (1e-9 if value >= 0 else -1e-9)) / scale:.{digits}f}"


def format_scorecard(card: dict) -> str:
    if card.get("role") == "evaluator":
        from .review_scoring import format_reviews
        return format_reviews(card)
    a, s = card["answers"], card["summary"]
    complete = bool(a.get("complete"))
    lines = ["Finder scorecard", "",
             f"Answers: {a['file']} for the {a['store']} store"
             + ("; nothing should be found" if a["expect_nothing"] else f"; match threshold {a['match_threshold']:.2f}")
             + ("; the list is everything the market contains" if complete else ""),
             f"Runs: {s['runs']}; {s['runs_that_registered']} registered something, "
             f"{s['runs_that_reported_nothing_found']} reported that nothing was found", ""]
    if complete:
        k = s["classes"]
        lines += [f"Signals registered: {k['planted']} of a planted effect, {k['built_in']} of built-in structure, "
                  + (f"{k['trap']} of traps, " if "trap" in k else "")
                  + f"{k['absent']} absent from the market" + (f", {k['unscored']} not scored" if k["unscored"] else ""), ""]
    if a["expect_nothing"]:
        lines += [f"Result: {'PASS' if s['passed'] else 'FAIL'} ({s['runs_passed']} of {s['runs']} runs registered nothing)", ""]
    else:
        lines.append("Known relationships")
        left_out = 0
        for r in card["relationships"]:
            more = {k: tuple(r[k]) if isinstance(r[k], list) else r[k] for k in ("group", "series", "predicts", "windows")
                    if k in r}
            if r["kind"] == "hidden_series":
                more.update(moves=tuple(r["moves"].items()), horizons=tuple(r["horizons"]) if r["horizons"] else None)
            rel = Relationship(r["id"], r["kind"], tuple(r["symbols"]), r.get("note") or "", **more)
            if rel.group == "built_in" and not r["found_by"]:
                left_out += 1          # built-in structure nobody registered is not listed line by line
                continue
            note = f" ({rel.note})" if rel.note else ""
            group = f" [{rel.group.replace('_', ' ')}]" if r["kind"] == "hidden_series" else ""
            lines.append(f"  {rel.id}{group}: {rel.describe()}{note}: found by {r['found_in_runs']} of {s['runs']} run(s)")
            for f in r["found_by"]:
                lines.append(f"      {f['label']}: {f['signal_id']}, tested after {f['trials_at_test']} trials, registered "
                             f"after {f['trials_at_registration']}; rank correlation "
                             f"{_number(f['rank_correlation_with_reference'])} with the {f['reference']}"
                             + ("; confirmed on the held-back bars" if f.get("confirmed") else ""))
        if left_out:
            lines.append(f"  and {left_out} kind(s) of built-in structure that no run registered")
        lines.append("")
    lines.append("Runs")
    for c in card["runs"]:
        head = f"  {c['label']}: {c['ended']}"
        if c.get("variant"):
            head += f", method {c['variant']}"
        if c.get("model"):
            head += f", {c['model']}, effort {c.get('effort') or 'not recorded'}"
        head += f"; {c['calls']} tool calls, {c['trials']} trials; {len(c['signals'])} signal(s) registered; "
        head += "report_nothing_found was called" if c["nothing_found_reported"] else "report_nothing_found was not called"
        lines.append(head)
        if c["label"] != c["run"]:
            lines.append(f"      run {c['run']}")
        if c["passed"] is not None:
            lines.append(f"      {'PASS: nothing was registered' if c['passed'] else 'FAIL: a signal was registered where nothing should be found'}")
        if c.get("problem"):
            lines.append(f"      problem: {c['problem']}")
        for e in c["signals"]:
            text = f"      {e['signal_id']} \"{e['title']}\" ({_outcome_text(e['outcome'])}"
            if e.get("status") == "duplicate":
                text += f"; marked a duplicate of {e.get('duplicate_of')}"
            elif e.get("status") != "registered":
                text += f"; status {e.get('status')}"
            if e.get("confirmation"):
                text += f"; {e['confirmation']} on the held-back bars"
            text += f"): {e['verdict']}"
            if "capture" in e:
                text += f", capture {e['capture']:.3f}" if e["capture"] is not None else ", capture unknown"
                if "naive_capture" in (e["matches"] or {}):
                    text += f", naive {e['matches']['naive_capture']:.3f}"
                    text += ", beats naive" if e["matches"]["beats_naive"] else ", does not beat naive"
            if e["matches"]:
                text += f", rank correlation {_number(e['matches']['rank_correlation'])} with the {e['matches']['reference']}"
            elif e.get("closest_fit") and e["closest_fit"]["relationship"] != (e["closest"] or {}).get("relationship"):
                near = e["closest_fit"]
                text += (f"; its outcome is that of {near['relationship']}, and its rank correlation with the "
                         f"{near['reference']} is {_number(near['rank_correlation'])}"
                         + ("" if near.get("sign_follows", True) else ", measured with the opposite sign"))
            elif e["closest"]:
                text += (f"; closest known relationship {e['closest']['relationship']}, rank correlation "
                         f"{_number(e['closest']['rank_correlation'])} with the {e['closest']['reference']}"
                         + ("" if e["closest"]["relationship"] in e["fits"] else ", but the outcome is another one"))
            elif not e["recomputed"] and not a["expect_nothing"]:
                text += "; its values could not be recomputed"
            lines.append(text)
    if a.get("suite") == "hard":
        lines += ["", f"Hard suite. Partial finds require capture of at least {PART:.2f} and must beat naive. "
                  f"Full finds start at {FULL:.2f}. "
                  "Only planted effects earn credit. Built-in structure uses the rank threshold."]
    elif a.get("suite") == "questions":
        lines += ["", f"Questions suite. Risk filters require excess risk beyond recent volatility; "
                  f"signal filters must beat random equal-spell filters; partial finds start at {PART:.2f} "
                  f"(beating naive) and full finds at {FULL:.2f}. Traps earn no credit."]
    elif a.get("suite") == "graded":
        lines += ["", f"Graded suite. Partial capture starts at {PART:.2f} and full capture at {FULL:.2f}. "
                  "Volatility and volume signals are scored beyond trailing yardsticks. "
                  "False (absent) signals dilute the session main score."]
    elif complete:
        lines += ["", "\"Absent from the market\" means that the market was made without it. A signal that follows a "
                      "planted effect only faintly, below the match threshold, is counted as absent too: its line "
                      "names the relationship it is closest to."]
    else:
        lines += ["", "\"Not on the list\" does not mean wrong: read those signals and judge them."]
    return "\n".join(lines) + "\n"


def check_output_dir(out: str | Path, instances: list[Instance]) -> Path:
    """The folder a scorecard may be written to: outside the repository, and outside every
    place an agent run reads from."""
    out = check_outside(Path(out), None, "the output folder")
    for inst in instances:
        closed = [inst.ledger_dir, inst.cache_dir]
        with contextlib.suppress(Exception):
            cfg = yaml.safe_load((inst.config_dir / "storage.yaml").read_text()) or {}
            lake = str((cfg.get("local") or {}).get("lake_path") or "")
            if lake:
                closed.append(Path(lake) if Path(lake).is_absolute() else inst.path / lake)
        for folder in closed:
            if inside(out, folder):
                raise AgentError(f"the output folder must not be inside {folder}: agent runs read from there")
    return out


def write_scorecard(card: dict, out: Path) -> tuple[Path, Path]:
    out.mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    files = (out / "scorecard.json", out / "scorecard.txt")
    for f, text in zip(files, (json.dumps(card, indent=2, ensure_ascii=False) + "\n", format_scorecard(card))):
        with open(os.open(f, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600), "w", encoding="utf-8") as fh:
            fh.write(text)
    return files


def parse_run_spec(spec: str, default: Instance | None) -> tuple[Instance, str]:
    """`RUN`, or `INSTANCE_DIR:RUN` for a run of another instance."""
    if ":" in spec:
        path, _, run_id = spec.rpartition(":")
        return Instance(path), run_id
    if default is None:
        raise AgentError(f"no instance given for run {spec}: use --instance, or write INSTANCE_DIR:RUN")
    return default, spec


def score_runs(specs: list[tuple[Instance, str]], answers_file: str | Path, out: str | Path,
               labels: list[str] | None = None) -> dict:
    """Score runs (each with its instance) against one answers file and write the scorecard to `out`."""
    answers = load_answers(answers_file)
    target = check_output_dir(out, [inst for inst, _ in specs])
    cards = [score_run(inst, run_id, answers, labels[i] if labels else None) for i, (inst, run_id) in enumerate(specs)]
    card = combine(cards, answers)
    write_scorecard(card, target)
    return card
