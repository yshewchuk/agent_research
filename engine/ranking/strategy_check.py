"""`research strategies rank --check FOLDER`: does the order of the list hold up where the truth is known?

FOLDER is a finished developer benchmark (`research agent bench --suite developer`). Its strategies were made by
developers on made-up markets, and the benchmark has measured each on 5,000 later days that no developer saw. Here they
are ranked from what their sessions knew, by the same formula and settings as the real list, and the order is set
against those later days. Two simple orders stand beside it: the development result alone, and the evidence check's
share alone. Nothing in the folder is changed, and no strategy is run again.

What such a record cannot test: there are no final tests and no paper accounts in it, a strategy's other settings are
known by their plain returns only (strategy_evidence), its results at dearer costs and filled late are not known, and
near-copies are not looked for. What came later is in the
measure of the job alone, so for the return job the part of the list that prices the risk can only cost it order here.
"""
from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..gates import CLAIMS, LOWER_RISK
from ..gates.findings import WEAKNESSES
from ..ledger import Ledger
from .evidence import entry, near_copies, not_beyond, results
from .model import RETURN as RETURNS
from .model import family
from .strategies import JOBS, add_support, expect
from .strategy_evidence import YEAR, read
from .strategy_model import Settings
from .strength import Forecast

SUITE = "developer"
MINE, SIMPLE = "this list", ("the development result alone", "the evidence check alone")
LEAST, LEAST_MARKETS = 12, 5     # strategies and markets of a job, before anything is said of its order
DRAWS = 2000


class NotReadable(Exception):
    """Why a folder cannot be checked."""


@dataclass(frozen=True)
class Case:
    """One submitted strategy: what each order goes by, and what came later."""
    market: str
    claim: str
    passed: bool
    scores: dict[str, float]
    truth: float


@dataclass
class Checked:
    folder: Path
    cases: list[Case]
    left_out: dict[str, int]


def check(folder: Path, settings: Settings = Settings()) -> Checked:
    unreadable = NotReadable(f"{folder} holds no scorecard.json of a finished benchmark")
    try:
        card = json.loads((folder / "scorecard.json").read_text())
        bench = {**card["bench"]}
    except (OSError, ValueError, KeyError, TypeError):
        raise unreadable from None
    if bench.get("suite") != SUITE:
        raise NotReadable(f"it is a benchmark of the suite {bench.get('suite')}, and only the suite {SUITE} says what each strategy did later")
    if bench.get("reserved"):
        raise NotReadable("it is a benchmark on reserved markets, whose single results are not kept")
    if not bench.get("finished"):
        raise NotReadable("the benchmark is not finished")
    try:
        sessions = _sessions(card.get("cells") or {})
    except (AttributeError, KeyError, TypeError):
        raise unreadable from None
    cases, left_out, strengths = [], {}, {}
    with tempfile.TemporaryDirectory(prefix="rank-check-") as scratch:
        for setup, market, row in sessions:
            for found in _session(folder, setup, market, row, settings, strengths, Path(scratch)):
                if isinstance(found, Case):
                    cases.append(found)
                else:
                    left_out[found] = left_out.get(found, 0) + 1
    return Checked(folder, cases, left_out)


def _sessions(cells: Mapping) -> list[tuple[str, str, Mapping]]:
    """(set-up, market, session) of every scored session that handed in strategies. Anything else than a scorecard's own
    shape raises."""
    out = [(setup, market, row) for setup, markets in cells.items() for market, cell in markets.items()
           for row in cell["runs"] if row.get("scored") and row.get("strategies")]
    for scored in (s for *_, row in out for s in row["strategies"]):
        if not isinstance(scored["strategy_id"], str) or not isinstance(scored.get("unseen_measure"), int | float | None):
            raise TypeError(scored)
    return out


def _session(folder: Path, setup: str, market: str, row: Mapping, settings: Settings, strengths: dict, scratch: Path) -> Iterator[Case | str]:
    trial = folder / "trials" / setup / market
    places = (trial / "runs" / str(row.get("label")) / "ledger-copy",
              trial / "instances" / Path(row.get("instance") or "-").name / "ledger")
    kept = next((d for d in places if d.is_dir()), None)
    if kept is None:
        yield from ["the records of the session are gone"] * len(row["strategies"])
        return
    # a copy: opening a ledger without its history would write in the folder
    copy = scratch / "ledger"
    shutil.rmtree(copy, ignore_errors=True)
    shutil.copytree(kept, copy, ignore=shutil.ignore_patterns(".git"))
    ledger = Ledger(copy)
    if market not in strengths:                                  # every session of a market has the same signals
        strengths[market] = signal_strengths(ledger.signals())
    specs = {s["strategy_id"]: s for s in ledger.strategies()}
    for scored in row["strategies"]:
        spec, truth = specs.get(scored["strategy_id"]), scored.get("unseen_measure")
        if spec is None or truth is None:
            yield "nothing is known of what came later"
            continue
        # an older scorecard names only the checks of the first gate that found something
        if scored.get("gates_faults") or any(name not in WEAKNESSES for name in (scored.get("gates_failure") or {}).get("checks") or []):
            yield "the checks found a fault, so the list would not hold them"
            continue
        outlook = (spec.get("development") or {}).get("outlook") or {}
        try:
            s = read(spec, {"gates": {}, "figures": outlook.get("figures"), "bars_per_year": YEAR}, settings.return_weight)
            share = float(outlook["evidence"]["share"])
            alone = -outlook["figures"]["difference"]["downside_swings"] if s.claim == LOWER_RISK else s.submitted
        except (ValueError, KeyError, TypeError):
            yield "the backtest lacks a figure"
            continue
        add_support(s, strengths[market])
        yield Case(market, s.claim, bool(scored.get("gates_passed")),
                   dict(zip((MINE, *SIMPLE), (expect(s, settings).expected, float(alone), share))), float(truth))


def signal_strengths(cards: Sequence[dict]) -> dict[str, tuple[str, str, float]]:
    """As strategies.support, from the cards alone and for the signals of one made-up market."""
    have = [c for c in cards if not not_beyond(c) and results(c) is not None]
    entries = [e for group in near_copies(have, {}) if (e := entry(group)) is not None]
    if not entries:
        return {}
    forecast = Forecast([e.pair for e in entries])
    return {c["signal_id"]: (e.signal_id, "return" if family(e.pair.kind) == RETURNS else "risk", forecast.strength(i).expected)
            for i, e in enumerate(entries) for c in e.cards}


# ---------- orders against the truth ----------

def _ranks(x: np.ndarray) -> np.ndarray:
    """Average ranks, ties sharing one."""
    _, back, count = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(count) - (count - 1) / 2)[back]


def order_agrees(score: np.ndarray, truth: np.ndarray) -> float:
    a, b = _ranks(score), _ranks(truth)
    return 0.0 if min(a.std(), b.std()) == 0 else float(np.corrcoef(a, b)[0, 1])


def thirds(score: np.ndarray, truth: np.ndarray) -> float:
    """What the best third by this order did later, over what the last third did."""
    order, third = np.argsort(-score, kind="stable"), max(1, len(score) // 3)
    return float(truth[order[:third]].mean() - truth[order[-third:]].mean())


def judged(cases: Sequence[Case], seed: int = 0) -> dict:
    """{order: {"order": (value, low, high), "thirds": ..., "over": this list's lead over it}}, with 90% ranges from drawing
    whole markets again: strategies of one market share its luck."""
    truth = np.array([c.truth for c in cases])
    scores = {name: np.array([c.scores[name] for c in cases]) for name in (MINE, *SIMPLE)}
    markets = sorted({c.market for c in cases})
    rows = [np.flatnonzero([c.market == m for c in cases]) for m in markets]
    rng = np.random.default_rng(seed)
    drawn = [np.concatenate([rows[i] for i in rng.integers(len(rows), size=len(rows))]) for _ in range(DRAWS)]
    agree = {name: np.array([order_agrees(x[d], truth[d]) for d in drawn]) for name, x in scores.items()}

    def ranged(value, draws):
        return (value, *(float(q) for q in np.quantile(draws, [0.05, 0.95])))

    out = {}
    for name, x in scores.items():
        now = order_agrees(x, truth)
        out[name] = {"order": ranged(now, agree[name]), "thirds": ranged(thirds(x, truth), [thirds(x[d], truth[d]) for d in drawn]),
                     "over": ranged(order_agrees(scores[MINE], truth) - now, agree[MINE] - agree[name])}
    return out


def _range(x: tuple[float, float, float], form: str = "+.2f") -> str:
    return f"{x[0]:{form}} ({x[1]:{form}} to {x[2]:{form}})"


def _lead(name: str, x: tuple[float, float, float]) -> str:
    verdict = "is better than" if x[1] > 0 else "is worse than" if x[2] < 0 else "cannot be told from"
    return f"    This list {verdict} {name}: its rank correlation less that one's is {_range(x)}."


def check_text(found: Checked) -> Iterator[str]:
    yield f"The order of `research strategies rank` against what came later, on the made-up markets of {found.folder}."
    yield f"{len(found.cases)} strategies of {len({c.market for c in found.cases})} markets. Each order sees the development side only."
    yield "  rank correlation   1 is the true order, 0 a coin toss"
    yield "  thirds             what the best third by an order did later, over what the last third did, in the measure of the job"
    yield "  (range)            90%, from drawing whole markets again"
    for why, n in sorted(found.left_out.items()):
        yield f"  Left out: {n}, because {why}."
    for claim in CLAIMS:
        mine = [c for c in found.cases if c.claim == claim]
        if not mine:
            continue
        yield ""
        yield JOBS[claim]
        for words, some in (("All without a fault, as in the list", mine),
                            ("Those that held every check on development data", [c for c in mine if c.passed])):
            markets = len({c.market for c in some})
            yield f"  {words}: {len(some)} strategies, {markets} markets"
            if len(some) < LEAST or markets < LEAST_MARKETS:
                yield f"    Too few to say anything (at least {LEAST} on {LEAST_MARKETS} markets)."
                continue
            result = judged(some)
            for name, r in result.items():
                yield f"    {name:30s} rank correlation {_range(r['order'])}, thirds {_range(r['thirds'], '+.3f')}"
            for name in SIMPLE:
                yield _lead(name, result[name]["over"])
