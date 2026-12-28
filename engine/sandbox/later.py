"""What came after each bar, for `study`: the outcomes of the outcome menu and the rank
correlation, computed inside the sandbox.

The engine measures a signal with engine/outcomes.py and engine/measure.py, which submitted code
cannot reach. The same arithmetic is written here, step for step, so that `study` and `test_signal`
give the same numbers to the last digit; tests/test_study.py compares the two on every kind and
window of the engine's menu, and fails when the menu gains one that is not here. Change them
together.

This reads bars after the current one, so it belongs to `explore` and `chart` alone (see `study`).
It reads them from the market the code was given, which ends at the run's cap: a window that would
pass the last bar has no outcome.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import yardstick
from .fills import DEFAULT_PLACEMENT_BARS, shortest_hold, window

KINDS = ("forward_return", "forward_relative_return", "forward_volatility", "forward_downside_volatility",
         "forward_volume")
GROUP_KIND = "forward_group_return"      # ranks funds against each other day by day
MIN_GROUP = 5
MAX_GROUP = 30
MIN_FUNDS = MIN_GROUP - 1        # with a value and an outcome for a day to count: one may be missing, or left out
MIN_BLOCK = 10                   # days in a block, at least (engine/measure.py)
POSITIONS = 10                   # places in a control's daily ranking that `remainder` tells apart
GROUP_VOLATILITY_BARS = yardstick.GROUP_VOLATILITY_BARS
RETURNS = ("forward_return", "forward_relative_return")
WINDOWS = ("bars", "to_close", "overnight")
PERIODS_PER_YEAR = 252
MIN_PAIRS = 3
ENTRIES = ("by_hand", "next_open")       # where a five-minute return starts: engine/outcomes.py
_FIELDS = ("kind", "symbol", "symbol_b", "pairs", "horizon", "window", "entry")
PAIRS = 'pairs: a list of two different symbols of data.symbols each, such as [("<fund>", "<fund>"), ...]'


@dataclass(frozen=True)
class Outcome:
    kind: str
    symbol: str
    horizon: int | None = None
    symbol_b: str | None = None
    window: str | None = None            # five-minute bars only
    entry: str = "by_hand"               # five-minute returns only

    @property
    def fund(self) -> str:
        return f"{self.symbol}-{self.symbol_b}" if self.symbol_b else self.symbol

    @property
    def span(self) -> str:
        return self.window if self.horizon is None else f"h{self.horizon}"


def _listed(value) -> list:
    return list(value) if isinstance(value, (list, tuple)) else [value]


def parse(doc: dict, symbols: list[str], intraday: bool, placement_bars: int = DEFAULT_PLACEMENT_BARS) -> list[Outcome]:
    """The outcomes an object asks for. It is the object `test_signal` takes, and `kind`, `symbol`,
    `horizon`, `window` and `entry` may also be lists: then every combination is meant. For
    `forward_relative_return`, `pairs` may stand in place of `symbol` and `symbol_b`: many pairs at once.
    `placement_bars`: how long an order takes to place (fills.py). Raises ValueError naming the first two things that
    are wrong, which is what fits a reply."""
    problems = []
    # a claim says which figure of a test is judged; what came after each bar is the same
    unknown = sorted(str(k)[:40] for k in set(doc) - set(_FIELDS) - {"claim"})
    if unknown:
        problems.append(f"an outcome has no field {', '.join(unknown[:5])}; its fields are {', '.join(_FIELDS)}")
    kinds, funds = _listed(doc.get("kind")), _listed(doc.get("symbol"))
    if GROUP_KIND in kinds:
        raise ValueError(f"{GROUP_KIND} goes with study.screen, levels, states and baseline, on its own and not in a list "
                         "with other outcomes; here give forward_return and a list of funds as symbol")
    if not kinds or any(k not in KINDS for k in kinds):
        problems.append(f"kind must be one of {', '.join(KINDS)}")
    other, pairs = doc.get("symbol_b"), doc.get("pairs")
    if pairs is not None:
        if kinds != ["forward_relative_return"] or "symbol" in doc or other is not None:
            problems.append("pairs goes with forward_relative_return alone, in place of symbol and symbol_b")
        elif not isinstance(pairs, (list, tuple)) or not pairs or any(
                not isinstance(p, (list, tuple)) or len(p) != 2 or p[0] == p[1] or any(s not in symbols for s in p) for p in pairs):
            problems.append(f"give {PAIRS}")
    else:
        if not funds or any(s not in symbols for s in funds):
            problems.append("symbol must be a symbol of data.symbols, or a list of them")
        if ("forward_relative_return" in kinds) != (other is not None):
            problems.append("symbol_b goes with forward_relative_return, and only with it")
        elif other is not None and other not in symbols:
            problems.append("symbol_b must be a symbol of data.symbols" + (
                f"; for several pairs give, in place of symbol and symbol_b, {PAIRS}" if isinstance(other, (list, tuple)) else ""))
    windows = _listed(doc.get("window", "bars")) if intraday else [None]
    if not intraday and "window" in doc:
        problems.append("window is for five-minute bars; on daily bars give horizon")
    elif intraday and (not windows or any(w not in WINDOWS for w in windows)):
        problems.append(f"window must be one of {', '.join(WINDOWS)}")
    entries = _listed(doc.get("entry", "by_hand"))
    if "entry" in doc and not intraday:
        problems.append("entry is for five-minute returns; on daily bars every return starts at the next open")
    elif not entries or any(e not in ENTRIES for e in entries):
        problems.append(f"entry must be one of {', '.join(ENTRIES)}")
    elif entries != ["by_hand"] and set(kinds) - set(RETURNS):
        problems.append(f"entry is for returns only: {', '.join(RETURNS)}")
    least = shortest_hold(placement_bars if "by_hand" in entries else 0)
    horizons = _listed(doc["horizon"]) if doc.get("horizon") is not None else []
    if any(isinstance(h, bool) or not isinstance(h, (int, np.integer)) or h < 1 for h in horizons):
        problems.append("horizon must be a whole number of bars, 1 or more, or a list of them")
    elif intraday and any(h < least for h in horizons) and set(kinds) & set(RETURNS):
        problems.append(f"horizon must be {least} or more for a return: the order that leaves "
                        "can be placed only once the one that enters has filled")
    in_bars = not intraday or "bars" in windows
    if in_bars != bool(horizons):
        problems.append("horizon is needed: how many bars the outcome runs" if in_bars
                        else "horizon goes with the window 'bars' only")
    if problems:
        raise ValueError("; ".join(problems[:2]))
    out = []
    for kind in kinds:
        for symbol, against in pairs or [(s, other if kind == "forward_relative_return" else None) for s in funds]:
            if symbol == against:
                continue                                      # a fund against itself, in a list of every fund
            for window in windows:
                if kind == "forward_volume" and window == "overnight":
                    raise ValueError("forward_volume has no overnight window: nothing trades between the close and "
                                     "the open")
                for h in (horizons if window in (None, "bars") else [None]):
                    for entry in entries:
                        out.append(Outcome(kind, symbol, None if h is None else int(h), against, window, entry))
    if not out:
        raise ValueError("symbol and symbol_b must be different funds")
    return list(dict.fromkeys(out))


def parse_group(doc: dict, symbols: list[str], intraday: bool) -> tuple[tuple[str, ...], int]:
    """Validate a `forward_group_return` outcome: (sorted symbols, horizon)."""
    if intraday:
        raise ValueError(f"{GROUP_KIND} is measured on daily bars only; on five-minute bars choose an outcome of one "
                         "fund or one pair")
    problems = []
    horizon, funds = doc.get("horizon"), doc.get("symbols")
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
        problems.append("horizon must be a whole number of bars, 1 or more")
    if not isinstance(funds, (list, tuple)) or not all(isinstance(s, str) for s in funds):
        problems.append(f"{GROUP_KIND} needs symbols: a list of {MIN_GROUP} to {MAX_GROUP} funds to rank")
    else:
        unknown = sorted({s[:40] for s in funds if s not in symbols})
        if unknown:
            problems.append(f"symbols names funds that are not in data.symbols: {', '.join(unknown[:10])}")
        if len(set(funds)) != len(funds):
            problems.append("symbols names a fund more than once")
        if not MIN_GROUP <= len(funds) <= MAX_GROUP:
            problems.append(f"symbols must name {MIN_GROUP} to {MAX_GROUP} funds; it names {len(funds)}")
    if doc.get("claim", "order") != "order":
        problems.append(f"claim must be order, or left out, for {GROUP_KIND}")
    other = sorted(str(k)[:40] for k in set(doc) - {"kind", "symbols", "horizon", "claim"})
    if other:
        problems.append(f"{GROUP_KIND} does not take field(s): {', '.join(other[:10])}")
    if problems:
        raise ValueError("; ".join(problems[:2]))
    return tuple(sorted(funds)), int(horizon)


def names(outcomes: list[Outcome]) -> list[str]:
    """A short name for each: the fund, and whatever else differs between them."""
    kinds, spans, entries = {o.kind for o in outcomes}, {o.span for o in outcomes}, {o.entry for o in outcomes}
    return [" ".join([o.fund] + ([o.kind.removeprefix("forward_").removesuffix("_return")] if len(kinds) > 1 else [])
                     + ([o.span] if len(spans) > 1 else []) + ([o.entry] if len(entries) > 1 else [])) for o in outcomes]


# ---------- the outcomes (the arithmetic of engine/outcomes.py) ----------

def _rows(x: np.ndarray, size: int) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(x, size)


def _daily_return(o: np.ndarray, h: int) -> np.ndarray:
    n, out = len(o), np.full(len(o), np.nan)
    if n > h + 1:
        out[: n - h - 1] = o[h + 1:] / o[1: n - h] - 1.0
    return out


def _log_returns(c: np.ndarray) -> np.ndarray:
    r = np.full(len(c), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        r[1:] = np.log(c[1:] / c[:-1])
    return r


def _daily(read, o: Outcome) -> np.ndarray:
    h = o.horizon
    if o.kind == "forward_return":
        return _daily_return(read(o.symbol, "open"), h)
    if o.kind == "forward_relative_return":
        return _daily_return(read(o.symbol, "open"), h) - _daily_return(read(o.symbol_b, "open"), h)
    x = read(o.symbol, "volume" if o.kind == "forward_volume" else "close")
    out = np.full(len(x), np.nan)
    if len(x) > h and o.kind == "forward_volume":
        out[: len(x) - h] = _rows(x[1:], h).mean(axis=1)
    elif len(x) > h:
        w = _rows(_log_returns(x)[1:], h)
        if o.kind == "forward_downside_volatility":
            out[: len(x) - h] = np.sqrt((np.minimum(w, 0.0) ** 2).mean(axis=1))
        else:
            out[: len(x) - h] = np.abs(w[:, 0]) if h == 1 else w.std(axis=1, ddof=1)
    return out if o.kind == "forward_volume" else out * np.sqrt(PERIODS_PER_YEAR)


def _at(x: np.ndarray, where: np.ndarray) -> np.ndarray:
    inside = (where >= 0) & (where < len(x))
    out = np.full(len(where), np.nan)
    out[inside] = x[where[inside]]
    return out


def _sum_over(x: np.ndarray, first: np.ndarray, last: np.ndarray) -> np.ndarray:
    n = len(x)
    ok = (first <= last) & (first >= 0) & (last < n)
    total = np.concatenate(([0.0], np.cumsum(np.where(np.isfinite(x), x, 0.0))))
    gaps = np.concatenate(([0], np.cumsum(~np.isfinite(x))))
    a, b = np.clip(first, 0, n), np.clip(last + 1, 0, n)
    return np.where(ok & (gaps[b] - gaps[a] == 0), total[b] - total[a], np.nan)


def _five_minute(read, to_close: np.ndarray, o: Outcome, symbol: str, placement_bars: int) -> np.ndarray:
    t = np.arange(len(to_close))
    last = t + to_close                                       # the last bar of each bar's session
    if o.kind in RETURNS:
        op = read(symbol, "open")
        enter, leave = window(o.window, to_close, o.horizon, 0 if o.entry == "next_open" else placement_bars)
        return _at(op, leave) / _at(op, enter) - 1.0
    if o.window == "overnight":
        night = np.log(_at(read(symbol, "open"), last + 1) / _at(read(symbol, "close"), last))
        return np.abs(np.minimum(night, 0.0) if o.kind == "forward_downside_volatility" else night)
    stop = t + o.horizon if o.window == "bars" else np.where(t < last, last, -1)
    if o.kind == "forward_volume":
        return _sum_over(read(symbol, "volume"), t + 1, stop) / (stop - t)
    r = _log_returns(read(symbol, "close"))
    if o.kind == "forward_downside_volatility":
        r = np.minimum(r, 0.0)
    return np.sqrt(_sum_over(r * r, t + 1, stop))


def _five_minute_ends(to_close: np.ndarray, o: Outcome, placement_bars: int) -> np.ndarray:
    """The last bar each five-minute outcome reads (its exit), by position: what must have ended
    before the outcome is known."""
    t = np.arange(len(to_close))
    last = t + to_close
    if o.kind in RETURNS:
        leave = window(o.window, to_close, o.horizon, 0 if o.entry == "next_open" else placement_bars)[1]
        return np.where(leave < 0, t, leave)
    if o.window == "bars":
        return t + o.horizon
    if o.window == "to_close":
        return last
    return last + 1


def values(market, bars: int, o: Outcome, close: np.ndarray | None = None,
           placement_bars: int | None = None) -> np.ndarray:
    """The outcome of each of the market's first `bars` bars, NaN where it has none."""
    pb = market.placement_bars if placement_bars is None else placement_bars

    def read(symbol, field):
        if close is not None and field == "close" and symbol == o.symbol:
            return np.asarray(close[:bars], dtype=np.float64)
        return market.column(symbol, field)[:bars]

    with np.errstate(divide="ignore", invalid="ignore"):
        if market.clock is None:
            return _daily(read, o)
        to_close = market.clock["to_close"][:bars]
        out = _five_minute(read, to_close, o, o.symbol, pb)
        return out if o.symbol_b is None else out - _five_minute(read, to_close, o, o.symbol_b, pb)


def baseline(market, bars: int, o: Outcome, close: np.ndarray | None = None,
             placement_bars: int | None = None) -> np.ndarray:
    """The engine's baseline predictor for each of the market's first `bars` bars, known at that
    bar's close. One implementation, shared by `study.baseline`, `test_signal` and registration
    (`engine/outcomes.py`)."""
    pb = market.placement_bars if placement_bars is None else placement_bars

    def read(symbol: str, field: str) -> np.ndarray:
        if close is not None and field == "close" and symbol == o.symbol:
            return np.asarray(close[:bars], dtype=np.float64)
        return market.column(symbol, field)[:bars]

    if market.clock is None:
        h = o.horizon
        if o.kind == "forward_return":
            return yardstick.trailing_return(read(o.symbol, "close"), h)
        if o.kind == "forward_relative_return":
            return yardstick.trailing_return(read(o.symbol, "close"), h) - yardstick.trailing_return(
                read(o.symbol_b, "close"), h)
        ends = np.arange(bars) + h
        target = values(market, bars, o, close=close, placement_bars=pb)
        if o.kind == "forward_volume":
            return yardstick.daily_volume(read(o.symbol, "volume"), target, ends)
        size = _log_returns(read(o.symbol, "close"))
        if o.kind == "forward_downside_volatility":
            return yardstick.daily_volatility(size, target * np.sqrt(2.0), ends) / np.sqrt(2.0)
        if o.kind == "forward_volatility":
            return yardstick.daily_volatility(size, target, ends)
        raise ValueError(f"unknown outcome kind {o.kind!r}")

    since_open = market.clock["since_open"][:bars]
    to_close = market.clock["to_close"][:bars]
    if o.kind in RETURNS:
        y = values(market, bars, o, close=close, placement_bars=pb)
        return yardstick.same_slot_baseline(y, _five_minute_ends(to_close, o, pb), since_open)
    down = o.kind == "forward_downside_volatility"
    whole = Outcome("forward_volatility", o.symbol, o.horizon, None, o.window, o.entry) if down else o
    level = values(market, bars, whole, close=close, placement_bars=pb)
    ends = _five_minute_ends(to_close, whole, pb)
    last_sessions = yardstick.same_slot_baseline(level, ends, since_open)
    if o.kind == "forward_volume":
        size = read(o.symbol, "volume")
    elif o.kind in ("forward_volatility", "forward_downside_volatility"):
        size = _log_returns(read(o.symbol, "close"))
    else:
        raise ValueError(f"unknown outcome kind {o.kind!r}")
    if not down:
        return yardstick.five_minute(np.abs(size), level, level, ends, since_open, last_sessions)
    target = values(market, bars, o, close=close, placement_bars=pb) * np.sqrt(2.0)
    return yardstick.five_minute(np.abs(size), target, level, ends, since_open, last_sessions) / np.sqrt(2.0)


def group_baselines(market, bars: int, symbols: tuple[str, ...] | list[str], horizon: int) -> dict[str, np.ndarray]:
    """The engine's baseline rankings for `forward_group_return`, one column per fund in `symbols`:
    trailing return over `horizon`, and trailing 120-bar realised volatility."""
    closes = [market.column(s, "close")[:bars] for s in symbols]
    return {
        "trailing_return": np.column_stack([yardstick.trailing_return(c, horizon) for c in closes]),
        "trailing_volatility": np.column_stack([yardstick.trailing_volatility(c, GROUP_VOLATILITY_BARS) for c in closes]),
    }


def group_values(market, bars: int, symbols: tuple[str, ...] | list[str], horizon: int) -> np.ndarray:
    """The outcome `forward_group_return`: the later return of each fund, one column per fund in `symbols`."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.column_stack([_daily_return(market.column(s, "open")[:bars], horizon) for s in symbols])


# ---------- one day's ranking of a group (engine/groups.py measures a signal with these) ----------

def centred_ranks(x: np.ndarray, use: np.ndarray) -> np.ndarray:
    """Each row's average ranks among the entries in `use`, less their mean; 0 elsewhere. The
    entries in `use` must be finite."""
    rows, funds = x.shape
    x = np.where(use, x, np.inf)                              # the others are sorted behind them
    order = np.argsort(x, axis=1, kind="stable")
    ordered = np.take_along_axis(x, order, axis=1)
    new = np.ones(x.shape, dtype=bool)
    new[:, 1:] = ordered[:, 1:] != ordered[:, :-1]
    new = new.ravel()
    starts = np.flatnonzero(new)
    ends = np.append(starts[1:], new.size)
    placed = ((starts + ends + 1) / 2.0)[np.cumsum(new) - 1].reshape(rows, funds) - funds * np.arange(rows)[:, None]
    out = np.empty(x.shape)
    np.put_along_axis(out, order, placed, axis=1)
    return np.where(use, out - (use.sum(axis=1, keepdims=True) + 1) / 2.0, 0.0)


def terms_of(a: np.ndarray, b: np.ndarray, use: np.ndarray, least: int = MIN_FUNDS) -> tuple[np.ndarray, np.ndarray]:
    """`daily_terms` of two tables whose `centred_ranks` among `use` are a and b."""
    size = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    counts = (use.sum(axis=1) >= least) & (size > 0)
    return np.where(counts[:, None], a * b / np.where(size > 0, size, 1.0)[:, None], 0.0), counts


def daily_terms(x: np.ndarray, y: np.ndarray, least: int = MIN_FUNDS) -> tuple[np.ndarray, np.ndarray]:
    """(terms, counts): `counts` says which days count, and each such day's row of `terms` adds
    up to its rank correlation, a term being what one fund contributes to it."""
    use = np.isfinite(x) & np.isfinite(y)
    return terms_of(centred_ranks(x, use), centred_ranks(y, use), use, least)


def _unit_ranks(x: np.ndarray, use: np.ndarray) -> np.ndarray:
    ranks = centred_ranks(x, use)
    size = np.sqrt((ranks * ranks).sum(axis=1, keepdims=True))
    return ranks / np.where(size > 0, size, 1.0)


def remainder(x: np.ndarray, y: np.ndarray, controls: list[np.ndarray]) -> np.ndarray | None:
    """One value per day, NaN on days that do not count, whose mean is the partial rank correlation of x
    and y across the funds once the controls' rankings are removed; None when nothing of x or y is left,
    or no day counts.

    A control is removed by place: the average rank (of x, and of y) of the funds that hold each
    place in the control's daily ranking is taken out, over all days at once, for all controls
    together. A straight line through the places would not do: when one fund is far riskier than
    the rest, which are alike, a signal that only puts it first would seem to add to a ranking
    by risk. A group of up to POSITIONS funds has a place for each; a larger one shares them."""
    use = np.isfinite(x) & np.isfinite(y)
    for c in controls:
        use &= np.isfinite(c)
    use &= use.sum(axis=1, keepdims=True) >= MIN_FUNDS
    a, b = _unit_ranks(x, use), _unit_ranks(y, use)
    counts = (a != 0).any(axis=1) & (b != 0).any(axis=1)
    use &= counts[:, None]
    if not counts.any():
        return None
    held = use.sum(axis=1, keepdims=True)
    design = []
    for c in controls:
        share = (centred_ranks(c, use) + held / 2.0) / np.maximum(held, 1)          # (rank - 1/2) / funds
        place = np.minimum(np.floor(POSITIONS * share + 1e-9), POSITIONS - 1)[use]
        design.append((place[:, None] == np.arange(POSITIONS)).astype(np.float64))
    columns = np.hstack(design)
    both = np.column_stack([a[use], b[use]])
    left = both - columns @ np.linalg.lstsq(columns, both, rcond=None)[0]
    days = int(counts.sum())
    power = (left * left).sum(axis=0)
    if power.min() < 1e-9 * days:
        return None
    each = np.zeros(use.shape)
    each[use] = left[:, 0] * left[:, 1]
    out = np.full(len(use), np.nan)
    out[counts] = each[counts].sum(axis=1) * days / np.sqrt(float(power[0] * power[1]))
    return out


def overlap_kept(window: int, block: int) -> float:
    """How much of the variance that overlapping outcome windows cause is seen in the sums of
    blocks, since a block cuts the overlap at its ends: exact for a signal that stays the same
    while its outcomes overlap. Dividing a block variance by it makes up for the rest."""
    return 1.0 - (window ** 2 - 1) / (3.0 * window * block)


# ---------- rank correlation (the arithmetic of engine/measure.py) ----------

def rank(x: np.ndarray) -> np.ndarray:
    """Average ranks from 1; equal values share the mean of the ranks they span."""
    order = np.argsort(x, kind="mergesort")
    ordered = x[order]
    new = np.concatenate(([True], ordered[1:] != ordered[:-1]))
    starts = np.flatnonzero(new)
    ends = np.concatenate((starts[1:], [len(x)]))
    out = np.empty(len(x), dtype=np.float64)
    out[order] = ((starts + ends + 1) / 2.0)[np.cumsum(new) - 1]
    return out


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Rank correlation of two arrays without missing values; NaN where it is not defined."""
    return ranked_together(rank(x), rank(y)) if len(x) >= MIN_PAIRS else float("nan")


def ranked_together(a: np.ndarray, b: np.ndarray) -> float:
    """The rank correlation of two arrays whose `rank` is a and b."""
    if len(a) < MIN_PAIRS:
        return float("nan")
    da, db = a - a.mean(), b - b.mean()
    size = float(np.sqrt(float(da @ da) * float(db @ db)))
    if size == 0.0 or not np.isfinite(size):
        return float("nan")
    return float(max(-1.0, min(1.0, float(da @ db) / size)))


def design(count: int, controls: list[np.ndarray]) -> np.ndarray:
    """What `left_over` takes out of ranks: a constant and the ranks of the controls, `count` values each."""
    return np.column_stack([np.ones(count)] + [rank(c) for c in controls])


def left_over(ranks: np.ndarray, taken: np.ndarray) -> np.ndarray | None:
    """What is left of the `rank` of an array once the columns of `design` are taken out by least squares; None
    when there are too few values, or nothing is left. The correlation of what is left of two arrays is their
    partial rank correlation (engine/measure.py)."""
    if len(ranks) < MIN_PAIRS + taken.shape[1] - 1:
        return None
    e = ranks - taken @ np.linalg.lstsq(taken, ranks, rcond=None)[0]
    return None if float(e @ e) < 1e-9 * len(ranks) else e
