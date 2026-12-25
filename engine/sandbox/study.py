"""`study`: how values known at each bar relate to what came later.

For `explore` and `chart` only. It reads bars after the current one, so a signal or a strategy may
not have it: code for those is refused before it runs (engine/staticcheck.py), and the process
that runs it does not hand it over (child.py). It reads the market the code was given, which ends
at the run's cap, and nothing else.

    outcome   what came after each bar, for one fund, a pair or every fund
    baseline  the engine's baseline predictor for each bar, for one fund, a pair or a group
    screen    many values against many outcomes: rank correlations
    levels    the outcome by level of a value, or of several values together
    states    the outcome, and a relationship, inside and outside a state
    path      the average path before and after an event, against other bars
    lags      one relationship over a range of delays
    nearby    one calculation over a small range of settings

Each but `outcome` and `baseline` returns a small table that fits an `explore` reply, and takes `periods`: the
number of consecutive stretches of the history to show it for. An outcome is the object
`test_signal` takes (later.py), in which `symbol`, `horizon`, `kind` and `window` may be lists, or a
Series, a DataFrame or a dict of Series of the caller's own.

Luck
----
Every table with comparisons in it says how many there were (`tried`) and what the strongest of
them would reach by luck alone (`luck`): with nothing there, all of them stay below their `luck` in
about 95 of 100 histories. It is worked out from the data at hand:

1. The values are slid along the history against the outcomes, whole and in step, round the end to
   the beginning, and each comparison is made again at every slide. A slide keeps everything about
   the values (how slowly they move, how they resemble each other) and everything about the
   outcomes (overlapping windows, quiet and wild stretches, funds that move together), and breaks
   only the tie between a bar's value and that bar's outcome. The size of a comparison over the
   slides is its size by luck. On five-minute bars whole sessions are slid, so that every bar keeps
   its time of day. Slides that nearly line up with the true position are left out. One thing a slide
   does break: values and outcomes are often wild in the same stretches, which makes the true
   comparison noisier than any slid one. The squares of the two columns say by how much, and the size
   is raised by it.
2. The strongest of many is larger than one. How much larger depends on how alike the comparisons
   are, which the slides show: {draws} sets of random numbers with the same likeness give the size that
   the strongest exceeds one time in twenty.
3. A slow value has few separate slides, so its size by luck is itself uncertain; the level is
   raised as Student's t raises that of a normal quantity.
4. A slow value made from a fund's own past is pulled towards the opposite sign of what follows in
   any finite history, with nothing there: the best known case is a price level against later
   returns. The pull is estimated from the slides that set the values against earlier outcomes and
   added to the level.

tests/test_study.py and docs/measurements.md give how often made-up markets with nothing in them pass
the level. Where a value turns so seldom that the history holds only a few of its swings, no such
level is exact, and the row is marked in `note`.

Everything reduces to one comparison, the correlation of two columns: ranks for a rank correlation;
a column of 1 and 0 against the outcome for a difference between means, which is that
correlation times a known factor; and for a difference between two rank correlations a column of 1
and 0 against each bar's contribution to the correlation (its influence function).
"""
from __future__ import annotations

import functools as _functools
import hashlib as _hashlib
import inspect as _inspect
from collections import Counter as _Counter
from dataclasses import dataclass as _dataclass
from dataclasses import replace as _replace

import numpy as np
import pandas as pd

from . import later as _later
from . import ta as _ta

MAX_CELLS = 400               # what an explore reply holds (the runner's own limit)
MAX_NAME = 40
MAX_TRIED = 500               # comparisons one call may make
MAX_PERIODS = 40              # stretches of the history in one call
MAX_PARTS = 20                # levels of one value
MAX_LEVELLED = 3              # values taken together by level
DRAWS = 2000
SEED = 20240229
LUCK_LEVEL = 0.95
MIN_SLIDES = 40               # fewer days or sessions than this cannot say what luck would do
NEAR_BEFORE, NEAR_AFTER = 0.10, 0.02       # share of the slides left out on either side of the true position
PULL = 4.0                    # see _pull
FEW_CASES, FEW_SPELLS, FEW_SWINGS = 30, 10, 15
__doc__ = __doc__.replace("{draws}", str(DRAWS))

CATALOGUE: dict[str, str] = {}             # {call: what it gives}
__all__: list[str] = []


def _offer(line: str):
    def wrap(fn):
        signature = _inspect.signature(fn)
        call = f"{fn.__name__}{signature}".replace("'", '"')
        CATALOGUE[call] = line
        __all__.append(fn.__name__)

        @_functools.wraps(fn)
        def public(*args, **kwargs):
            try:
                signature.bind(*args, **kwargs)
                return fn(*args, **kwargs)
            except (TypeError, ValueError) as e:
                reason = e.reason if isinstance(e, _ta._BadCall) else str(e)[:200]
                raise (_ta._BadType if isinstance(e, TypeError) else _ta._BadValue)(
                    reason, f"study.{fn.__name__}", f"study.{call}") from None
        return public
    return wrap


# ---------- the bars, and what may be put on them ----------

class _Bars:
    """The bars the code was given, laid out for sliding: one row per day, or on five-minute bars one
    row per session with a place for every bar of a full session."""

    def __init__(self, data):
        market = getattr(data, "_m", None)
        if market is None:
            raise TypeError("the first argument must be data, as explore and chart receive it")
        self.market, self.count, self.days = market, data._asof + 1, data.days
        self.symbols = list(market.symbols)
        self.intraday = market.clock is not None
        if self.intraday:
            day = market.clock["session"][:self.count]
            self.row = np.cumsum(np.concatenate(([False], day[1:] != day[:-1]))).astype(np.int64)
            place = market.clock["since_open"][:self.count] - 1
            self.width = int(place.max()) + 1
            self.at = self.row * self.width + place
        else:
            self.row = self.at = np.arange(self.count)
            self.width = 1
        self.rows = int(self.row[-1]) + 1

    def column(self, x, what: str) -> np.ndarray:
        """One value per bar, from a Series on data.days (or some of them) or an array."""
        if isinstance(x, pd.Series):
            if not x.index.equals(self.days):
                if not x.index.is_unique or len(x.index.difference(self.days)):
                    raise ValueError(f"{what} must be indexed by data.days")
                x = x.reindex(self.days)
            x = pd.to_numeric(x, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
        elif isinstance(x, np.ndarray) and x.shape == (self.count,):
            x = x.astype(np.float64)
        else:
            raise TypeError(f"{what} must be a Series with one value per bar, indexed by data.days")
        return np.where(np.isfinite(x), x, np.nan)

    def label(self, i: int) -> str:
        return str(self.market.session_label(i) if self.intraday else self.market.label(i))

    def stretches(self, count, columns: list[np.ndarray]) -> list[tuple[str | None, np.ndarray]]:
        """`count` consecutive stretches of equal length (whole sessions on five-minute bars), from the
        first bar on which any column has a value to the last: [(first and last day, bars in it)]."""
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or not 1 <= count <= MAX_PERIODS:
            raise ValueError(f"periods must be a whole number from 1 to {MAX_PERIODS}")
        if count == 1:
            return [(None, np.ones(self.count, dtype=bool))]
        known = np.flatnonzero(np.any([np.isfinite(c) for c in columns], axis=0))
        first, last = (int(self.row[known[0]]), int(self.row[known[-1]])) if len(known) else (0, self.rows - 1)
        edges = np.linspace(first, last + 1, int(count) + 1).round().astype(int)
        out = []
        for a, b in zip(edges[:-1], edges[1:]):
            inside = (self.row >= a) & (self.row < b)
            have = np.flatnonzero(inside)
            out.append((f"{self.label(have[0])} to {self.label(have[-1])}" if len(have) else "empty", inside))
        return out


@_dataclass(frozen=True)
class _Column:
    name: str
    x: np.ndarray
    fund: str | None = None             # the fund it belongs to, when it came as a column of a frame
    span: int = 1                       # an outcome's: rows its window runs over


def _values(bars: _Bars, given, what: str = "values") -> list[_Column]:
    """The values a caller gives: a Series, a frame (one per column), or a dict of either."""
    out = []

    def add(name, v):
        if isinstance(v, pd.DataFrame):
            for c in v.columns:
                out.append(_Column(f"{name} {c}".strip()[:MAX_NAME], bars.column(v[c], f"{what} {c}"), str(c)))
        else:
            out.append(_Column(str(name)[:MAX_NAME] or "value", bars.column(v, f"{what} {name}".strip())))

    if isinstance(given, dict):
        for name, v in given.items():
            add(str(name), v)
    elif isinstance(given, pd.DataFrame):
        add("", given)
    elif isinstance(given, (pd.Series, np.ndarray)):
        add("value", given)
    else:
        raise TypeError(f'{what} must be a Series, a DataFrame, or a dict of names to Series, such as '
                        '{"x": x, "y": y}')
    if not out:
        raise ValueError(f"{what} is empty")
    if len({c.name for c in out}) < len(out):
        raise ValueError(f"two of {what} have the same name")
    return out


def _outcomes(bars: _Bars, given) -> list[_Column]:
    asked = given if isinstance(given, (list, tuple)) else [given]
    if asked and all(isinstance(d, dict) and "kind" in d for d in asked):
        wanted = list(dict.fromkeys(o for d in asked
                                    for o in _later.parse(d, bars.symbols, bars.intraday, bars.market.placement_bars)))
        if len(wanted) > MAX_TRIED:
            raise ValueError(f"that is {len(wanted)} outcomes; at most {MAX_TRIED} comparisons are made in one call")
        out = []
        for o, name in zip(wanted, _later.names(wanted)):
            span = o.horizon or 1
            if bars.intraday:            # sessions: this one, and those a longer window reaches into
                span = 1 + (o.window == "overnight" or (o.horizon or 0) // bars.width)
            out.append(_Column(name[:MAX_NAME], _later.values(bars.market, bars.count, o), o.symbol, span))
        if len({c.name for c in out}) < len(out):
            raise ValueError("two of the outcomes would have the same name in the table; ask for them in separate calls")
        return out
    if isinstance(given, (pd.Series, pd.DataFrame, np.ndarray)) or (isinstance(given, dict) and given and all(
            isinstance(v, (pd.Series, pd.DataFrame, np.ndarray)) for v in given.values())):
        return _values(bars, given, "outcome")
    raise TypeError('outcome must be an object such as {"kind": "forward_return", "symbol": "...", '
                    + ('"window": "to_close"}' if bars.intraday else '"horizon": 5}')
                    + " (symbol may be a list), or a Series of your own")


# ---------- what luck would give ----------

@_dataclass
class _Ask:
    """One comparison: the correlation of x and y over the bars where both have a value. For a pool, x
    and y hold a column for each fund, and it is the average over all bars of all funds of the product
    of the two, each standardised within its fund (or only less its mean there, when not `even`)."""
    x: np.ndarray | list
    y: np.ndarray | list
    ranks: bool = False                 # correlate their ranks
    even: bool = True                   # give every column the same size
    luck: float = float("nan")          # what the strongest of all the comparisons reaches by luck
    swings: float = float("inf")        # how many separate slides there are
    funds: float = float("nan")         # a pool's: how many funds that do not move together it is worth

    @property
    def pairs(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return list(zip(self.x, self.y)) if isinstance(self.x, list) else [(self.x, self.y)]


@_dataclass
class _Daily:
    """One comparison that is an average over days: what each day gives, NaN where it does not count."""
    days: np.ndarray
    horizon: int
    least: float = 0.0                  # its size by luck is no smaller than this
    luck: float = float("nan")
    swings: float = float("inf")


def _standard(v: np.ndarray, ranks: bool, even: bool = True) -> np.ndarray:
    known = np.isfinite(v)
    out, u = np.zeros(len(v)), v[known]
    if len(u):
        u = _later.rank(u) if ranks else u
        u = u - u.mean()
        size = np.sqrt((u * u).mean())
        out[known] = (u / size if even else u) if size > 0 else 0.0
    return out


def _t_quantile(z: float, freedom: np.ndarray) -> np.ndarray:
    """The Student t quantile at the probability of the normal quantile z (Cornish-Fisher series)."""
    f = freedom
    return (z + (z ** 3 + z) / (4 * f) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * f ** 2)
            + (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * f ** 3))


def _pull(products: np.ndarray, usable: float) -> float:
    """How far a finite history alone moves a correlation when the values are made from the past of
    what the outcomes measure. Taking the mean out moves it by minus the sum over earlier outcomes
    of their correlation with the values, over the number of bars; estimating the values' own size
    moves it by as much again (the bias of a slow predictor's coefficient, in two equal parts for
    a slow value). Sliding round takes the whole sum out evenly over all slides, which halves
    what the earlier half shows. So: four times the earlier half, over the number of bars."""
    size = len(products)
    return -PULL * float(products[size - size // 2:].sum()) / (usable * size)


def _by_luck(asks: list[_Ask | _Daily], bars: _Bars) -> None:
    """Give every comparison its `luck` (see the module text)."""
    placed, averages = [], [ask for ask in asks if isinstance(ask, _Daily)]
    for ask in asks:
        if isinstance(ask, _Daily):
            continue
        both = np.flatnonzero(np.any([np.isfinite(x) & np.isfinite(y) for x, y in ask.pairs], axis=0))
        if len(both):
            first, last = int(bars.row[both[0]]), int(bars.row[both[-1]]) + 1
            if last - first >= MIN_SLIDES:
                placed.append((last - first, first, last, ask))
    # Comparisons over nearly the same stretch are slid in step. One over a much shorter stretch (a
    # fund that starts late) is slid over its own, or most of its slides would hold no bars.
    placed.sort(key=lambda p: -p[0])
    groups: list[tuple[int, int, list[_Ask]]] = []
    for length, first, last, ask in placed:
        for g_first, g_last, members in groups:
            if g_first <= first and last <= g_last and length >= 0.75 * (g_last - g_first):
                members.append(ask)
                break
        else:
            groups.append((first, last, [ask]))
    rng = np.random.default_rng(SEED)
    best, sizes = np.zeros(DRAWS), []
    families = [(members, *_slide(members, first, last, bars)) for first, last, members in groups]
    averages = [ask for ask in averages if np.isfinite(ask.days).sum() >= 2 * _block(ask.horizon)]
    if averages:
        families.append((averages, *_over_days(averages)))
    for members, size, pull, freedom, likeness in families:
        sizes.append((members, size, pull, freedom))
        weight, axes = np.linalg.eigh(likeness)
        draws = rng.normal(size=(DRAWS, len(members))) @ (axes * np.sqrt(np.maximum(weight, 0.0))).T
        best = np.maximum(best, np.abs(draws).max(axis=1))
    strongest = float(np.quantile(best, LUCK_LEVEL))
    for members, size, pull, freedom in sizes:
        level = _t_quantile(strongest, freedom) * size + np.abs(pull)
        for ask, luck, count in zip(members, level, freedom):
            ask.luck = float(luck) if luck > 0 else float("nan")
            if isinstance(ask, _Ask):
                ask.swings = float(count)


def _block(horizon: int) -> int:
    return max(2 * horizon, _later.MIN_BLOCK)


def _over_days(asks: list[_Daily]):
    """What `_slide` returns, for averages over days: the size by luck of each, from the sums of all
    blocks of days. It is the range test_signal gives (engine/groups.py, `date_range` and `widening`)
    worked out without drawing: blocks as long, and the same allowance for the overlap a block cuts at
    its ends, for the average being taken out, and, as the freedom of Student's t, for few blocks."""
    longest = max(_block(ask.horizon) for ask in asks)
    size, freedom, sums = np.empty(len(asks)), np.empty(len(asks)), []
    for k, ask in enumerate(asks):
        there, block = np.isfinite(ask.days), _block(ask.horizon)
        count = int(there.sum())
        off = np.zeros(len(there) + 2 * longest)              # room for the blocks that reach past the ends
        off[longest:-longest][there] = ask.days[there] - ask.days[there].mean()
        total = np.concatenate(([0.0], np.cumsum(off)))
        of_blocks = total[block:] - total[:-block]
        kept = _later.overlap_kept(ask.horizon, block) * (count - block) / count
        size[k] = max(np.sqrt(float(of_blocks @ of_blocks) / block / kept) / count, ask.least)
        freedom[k] = count / block - 1.0
        sums.append(total[longest:] - total[:-longest])
    sums = np.array(sums)
    length = np.sqrt((sums * sums).sum(axis=1))
    sums /= np.where(length > 0, length, 1.0)[:, None]
    return size, np.zeros(len(asks)), freedom, sums @ sums.T


def _separate(products: np.ndarray, count: int) -> float:
    """How many of `count` entries are as good as separate, from their products with themselves at
    each distance: the fewer, the longer they resemble their neighbours."""
    if products[0] <= 0:
        return float(count)
    like = products[1:max(2, count // 4)] / products[0]
    return count / (1.0 + 2.0 * float((like ** 2).sum()))


@_dataclass
class _Laid:
    """A column laid out in rows (days or sessions) for sliding."""
    waves: np.ndarray                   # the transform of its standardised values, 0 where it has none
    there: np.ndarray                   # the transform of where it has one
    where: bytes                        # a digest of the same, to do each pattern once
    square: np.ndarray                  # its standardised values squared
    squares: np.ndarray                 # their sum at each place of the day
    count: np.ndarray                   # how many it has at each place of the day
    swings: float                       # how many separate values its own slowness leaves
    even: np.ndarray                    # its standardised values


def _slide(asks: list[_Ask], first: int, last: int, bars: _Bars):
    """Every comparison at every slide of its values along rows first..last-1. Returns, for each: its
    size by luck, its pull and its number of separate slides; and how alike the comparisons are."""
    width, slides = bars.width, last - first
    length = slides * width
    inside = (bars.row >= first) & (bars.row < last)
    at = bars.at[inside] - first * width
    known: dict = {}
    left = _Counter((id(v), ask.ranks, ask.even) for ask in asks for pair in ask.pairs for v in pair)

    def transform(v: np.ndarray, ask: _Ask):
        key = (id(v), ask.ranks, ask.even)
        if key not in known:
            laid = np.full(length, np.nan)
            laid[at] = v[inside]
            have, even = np.isfinite(laid), _standard(laid, ask.ranks, ask.even)
            square = (even * even).astype(np.float32)
            waves = np.fft.rfft(even)
            own = np.fft.irfft(waves * np.conj(waves), length)[::width]
            known[key] = _Laid(waves, np.fft.rfft(have.astype(np.float64)),
                               _hashlib.blake2b(np.packbits(have).tobytes(), digest_size=16).digest(), square,
                               square.reshape(slides, width).sum(axis=0, dtype=np.float64),
                               have.reshape(slides, width).sum(axis=0), _separate(own, slides), even)
        left[key] -= 1
        return known[key] if left[key] else known.pop(key)          # a pool has too many to keep them all

    overlap: dict = {}
    begin = max(1, int(np.ceil(NEAR_AFTER * slides)))
    end = slides - max(1, int(np.ceil(NEAR_BEFORE * slides)))
    slid = np.empty((len(asks), end - begin))
    usable, pull, wild, swings = np.empty(len(asks)), np.empty(len(asks)), np.ones(len(asks)), np.empty(len(asks))
    for k, ask in enumerate(asks):
        pairs = [(transform(x, ask), transform(y, ask)) for x, y in ask.pairs]
        shared, products = 0.0, []
        for x, y in pairs:
            if (x.where, y.where) not in overlap:
                both = np.fft.irfft(np.conj(x.there) * y.there, length)[::width]
                overlap[x.where, y.where] = np.maximum(both.round(), 1.0)
            shared = shared + overlap[x.where, y.where]
            products.append(np.fft.irfft(np.conj(x.waves) * y.waves, length))
        whole = products[0] if len(pairs) == 1 else np.sum(products, axis=0)
        usable[k], pull[k], swings[k] = shared[0], _pull(whole, shared[0]), np.mean([x.swings for x, _y in pairs])
        # the mean product of squares where the two are, over its mean when they are slid
        here, slid_there = _squares(pairs, shared[0], slides)
        if slid_there > 0:
            wild[k] = max(1.0, here / slid_there)
        r = whole[::width] / shared
        slid[k] = ((r - r.mean()) * np.sqrt(shared))[begin:end]
        if isinstance(ask.x, list):
            ask.funds = _worth([p / shared for p in products], np.sqrt(shared), slid[k], begin, end)
    size = np.sqrt((slid ** 2).mean(axis=1))
    even = slid / np.where(size > 0, size, 1.0)[:, None]
    # how many of the slides are separate: neighbours resemble each other when values or outcomes are
    # slow. The value's own slowness is the steadier guide where it is the slower of the two.
    count = even.shape[1]
    for k, row in enumerate(even):
        f = np.fft.rfft(row, 2 * count)
        swings[k] = min(swings[k], _separate(np.fft.irfft(f * np.conj(f), 2 * count), count))
    return size * np.sqrt(wild / usable), pull, np.maximum(swings, 8.0), even @ even.T / count


def _squares(pairs: list[tuple[_Laid, _Laid]], shared: float, slides: int) -> tuple[float, float]:
    """The mean square of the products where the two columns are, and its mean over all slides. For a
    pool (a row is a day) it is that of the sum over the funds of a day, which holds what they share."""
    if len(pairs) == 1:
        x, y = pairs[0]
        return float(x.square @ y.square) / shared, float(x.squares @ y.squares) / max(float(x.count @ y.count), 1.0)
    a, b = (np.column_stack([pair[i].even for pair in pairs]) for i in (0, 1))
    slid = float(((a.T @ a) * (b.T @ b)).sum()) / slides
    there = sum(float(x.count @ y.count) for x, y in pairs) / slides
    return float(((a * b).sum(axis=1) ** 2).sum()) / shared, slid / max(there, 1.0)


def _worth(parts: list[np.ndarray], scale: np.ndarray, whole: np.ndarray, begin: int, end: int) -> float:
    """How many funds that do not move together a pool is worth: over the slides, funds that add
    nothing to each other move the pool by the sum of what each moves it, and separate ones by the
    root of the sum of squares. From 1, for copies of one fund, to the number of funds."""
    each = [float(np.sqrt((((p - p.mean()) * scale)[begin:end] ** 2).mean())) for p in parts]
    funds, size = sum(e > 0 for e in each), float(np.sqrt((whole ** 2).mean()))
    return min(max((sum(each) / size) ** 2, 1.0), float(funds)) if size > 0 else float("nan")


# ---------- tables ----------

def _short(v, digits: int = 4) -> float:
    """A number as a table shows it: four significant digits."""
    v = float(v)
    return float(f"{v:.{digits}g}") if np.isfinite(v) else float("nan")


def _r(v) -> float:
    """A share, or the luck of a correlation, as a table shows it: four decimals. The correlations
    themselves are not rounded, so that they equal the ones test_signal gives."""
    return round(float(v), 4) if np.isfinite(v) else float("nan")


def _table(rows: list[dict], index: list, advice: str) -> pd.DataFrame:
    out = pd.DataFrame(rows, index=index)
    out = out.drop(columns=[c for c in ("period", "outcome") if c in out and out[c].isna().all()])
    for c in ("bars", "sessions", "spells"):                   # counts stay whole beside a row without one
        if c in out and out[c].isna().any():
            out[c] = pd.Series([None if v != v or v is None else int(v) for v in out[c]], index=out.index, dtype=object)
    _check_size(len(out), out.shape[1], advice)
    return out


def _check_size(rows: int, columns: int, advice: str) -> None:
    if rows * columns > MAX_CELLS:
        raise ValueError(f"the table would have {rows} rows of {columns} columns; an explore reply holds "
                         f"{MAX_CELLS} cells. {advice}")


def _cases(bars: _Bars, usable: np.ndarray, span: int) -> dict:
    out = {"bars": int(usable.sum())}
    if bars.intraday:
        out["sessions"] = len(np.unique(bars.row[usable]))
    return out


def _note(cases: dict, span: int, swings: float = float("inf"), spells: int | None = None) -> str | None:
    said = []
    if cases.get("sessions", cases["bars"]) / span < FEW_CASES:
        said.append("few cases")
    if spells is not None and spells < FEW_SPELLS:
        said.append("few spells")
    if swings < FEW_SWINGS:
        said.append("few swings")
    return ", ".join(said) or None


def _spells(on: np.ndarray, known: np.ndarray, usable: np.ndarray) -> int:
    """Separate stretches of True that hold a usable bar. The stretches are those of the bars on which
    the state is known, so a bar without an outcome does not join the two on either side of it."""
    here = on[known]
    first = here & ~np.concatenate(([False], here[:-1]))
    return len(np.unique(np.cumsum(first)[here & usable[known]]))


def _check_tried(count: int) -> int:
    if count > MAX_TRIED:
        raise ValueError(f"that is {count} comparisons; at most {MAX_TRIED} are made in one call")
    return count


# ---------- the functions ----------

@_offer("what came after each bar, NaN where there is nothing yet: a Series for one outcome, a DataFrame with a column "
        "for each of several")
def outcome(data, outcome):
    bars = _Bars(data)
    columns = _outcomes(bars, outcome)
    if len(columns) == 1:
        return pd.Series(columns[0].x, index=bars.days, name=columns[0].name)
    return pd.DataFrame({c.name: c.x for c in columns}, index=bars.days)


@_offer("the engine's baseline predictor for each bar (known at that bar's close, NaN until defined): a Series for one "
        "outcome, a DataFrame for several, or for forward_group_return a dict of DataFrames (trailing_return and "
        "trailing_volatility) with one column per fund")
def baseline(data, outcome):
    bars = _Bars(data)
    if isinstance(outcome, dict) and outcome.get("kind") == _later.GROUP_KIND:
        funds, horizon = _later.parse_group(outcome, bars.symbols, bars.intraday)
        frames = _later.group_baselines(bars.market, bars.count, funds, horizon)
        return {name: pd.DataFrame(np.where(np.isfinite(arr), arr, np.nan), index=bars.days, columns=list(funds))
                for name, arr in frames.items()}
    asked = outcome if isinstance(outcome, (list, tuple)) else [outcome]
    if not asked or not all(isinstance(d, dict) and "kind" in d for d in asked):
        example = '{"kind": "forward_return", "symbol": "...", ' + (
            '"window": "to_close"}' if bars.intraday else '"horizon": 5}')
        raise TypeError(f"outcome must be an outcome object from the menu, such as {example}"
                        + ("" if bars.intraday else f" (or {_later.GROUP_KIND} with symbols)"))
    if any(d.get("kind") == _later.GROUP_KIND or (isinstance(d.get("kind"), (list, tuple))
                                                  and _later.GROUP_KIND in d.get("kind")) for d in asked):
        raise ValueError(f"ask for {_later.GROUP_KIND} on its own, not in a list with other outcomes")
    wanted = list(dict.fromkeys(o for d in asked
                                for o in _later.parse(d, bars.symbols, bars.intraday, bars.market.placement_bars)))
    if len(wanted) > MAX_TRIED:
        raise ValueError(f"that is {len(wanted)} outcomes; at most {MAX_TRIED} are computed in one call")
    labels = [n[:MAX_NAME] for n in _later.names(wanted)]
    if len(set(labels)) < len(labels):
        raise ValueError("two of the outcomes would have the same name; ask for them in separate calls")
    series = [np.where(np.isfinite(b), b, np.nan) for b in (_later.baseline(bars.market, bars.count, o) for o in wanted)]
    if len(wanted) == 1:
        return pd.Series(series[0], index=bars.days, name=labels[0])
    return pd.DataFrame(dict(zip(labels, series)), index=bars.days)


def _relate(bars: _Bars, values: list[_Column], outcomes: list[_Column], pairs: list[tuple[int, int]],
            periods: int) -> list[dict]:
    """Rank correlations of the pairs, period by period, with what luck would give for the best."""
    stretches = bars.stretches(periods, [v.x for v in values] + [y.x for y in outcomes])
    tried = _check_tried(len(pairs) * len(stretches))
    rows, asks = [], []
    for period, inside in stretches:
        cut = inside if period else None
        xs = [v.x if cut is None else np.where(cut, v.x, np.nan) for v in values]
        ys = [y.x if cut is None else np.where(cut, y.x, np.nan) for y in outcomes]
        for i, j in pairs:
            usable = np.isfinite(xs[i]) & np.isfinite(ys[j])
            cases = _cases(bars, usable, outcomes[j].span)
            rows.append({"value": values[i].name, "period": period, "outcome": outcomes[j].name,
                         "rank_correlation": _later.spearman(xs[i][usable], ys[j][usable]), **cases})
            asks.append(_Ask(xs[i], ys[j], ranks=True))
    _by_luck(asks, bars)
    for row, ask, (_i, j) in zip(rows, asks, pairs * len(stretches)):
        row.update(luck=ask.luck, tried=tried, note=_note(row, outcomes[j].span, ask.swings))
    return rows


def _show(rows: list[dict], advice: str) -> pd.DataFrame:
    names = [r.pop("value") for r in rows]
    for r in rows:
        r["luck"] = _r(r["luck"])
    return _table(rows, names, advice)


@_offer("rank correlation of every value with every outcome, strongest first (the first `rows`). same_fund=True sets "
        "each column of a frame of funds only against outcomes of the fund it is named after")
def screen(data, values, outcome, same_fund=False, periods=1, rows=40):
    bars = _Bars(data)
    values, outcomes = _values(bars, values), _outcomes(bars, outcome)
    pairs = [(i, j) for i, v in enumerate(values) for j, y in enumerate(outcomes)
             if not same_fund or (v.fund is not None and v.fund == y.fund)]
    if not pairs:
        raise ValueError("same_fund needs values as a DataFrame with a column per fund, and outcomes of those funds")
    if isinstance(rows, bool) or not isinstance(rows, (int, np.integer)) or rows < 1:
        raise ValueError("rows must be a whole number of 1 or more")
    found = _relate(bars, values, outcomes, pairs, periods)
    if periods == 1:
        found.sort(key=lambda r: -abs(r["rank_correlation"]) if np.isfinite(r["rank_correlation"]) else 1.0)
        found = found[:min(int(rows), MAX_CELLS // 7)]
    return _show(found, "Ask for fewer values, outcomes or periods.")


def _cut(x: np.ndarray, how) -> tuple[np.ndarray, int]:
    """The level of each value: 0 .. k-1, in k parts of equal count, or between the cut points given."""
    if isinstance(how, (list, tuple)):
        cuts = [float(c) for c in how if isinstance(c, (int, float, np.number)) and not isinstance(c, bool)]
        if len(cuts) != len(how) or not cuts or any(b <= a for a, b in zip(cuts, cuts[1:])) or len(cuts) >= MAX_PARTS:
            raise ValueError(f"levels, as cut points, must be 1 to {MAX_PARTS - 1} increasing numbers, such as [-1, 0, 1]")
        return np.searchsorted(cuts, x, side="left"), len(cuts) + 1
    if isinstance(how, bool) or not isinstance(how, (int, np.integer)) or not 2 <= how <= MAX_PARTS:
        raise ValueError(f"levels must be a number of equal parts from 2 to {MAX_PARTS}, or a list of cut points")
    if not len(x):
        return np.empty(0, dtype=np.int64), int(how)
    return np.minimum(how - 1, np.floor(float(how) * (_later.rank(x) - 1.0) / len(x))).astype(np.int64), int(how)


def _figures(y: np.ndarray) -> dict:
    if not len(y):
        return dict.fromkeys(("mean", "median", "spread", "above_zero"), float("nan"))
    return {"mean": _short(y.mean()), "median": _short(np.median(y)), "spread": _short(y.std()),
            "above_zero": _r((y > 0).mean())}


@_offer("the outcome by level of a value: bars, mean, median, spread (standard deviation), share above_zero. levels is a "
        "number of equal parts or a list of cut points (a value on a cut is below it). With two or three values in a "
        "dict, every combination of their levels, and levels may be a dict of the same names. luck is how far a level's "
        "mean may lie from the mean of all")
def levels(data, values, outcome, levels, periods=1):
    bars = _Bars(data)
    values, outcomes = _values(bars, values), _outcomes(bars, outcome)
    if len(values) > MAX_LEVELLED:
        raise ValueError(f"levels takes one, two or three values; {len(values)} were given")
    hows = [levels.get(v.name) if isinstance(levels, dict) else levels for v in values]
    stretches = bars.stretches(periods, [v.x for v in values] + [y.x for y in outcomes])
    # before anything is worked out: a large grid of a long history would not fit in memory
    cells = int(np.prod([_cut(np.empty(0), how)[1] for how in hows]))
    advice = "Ask for fewer levels, outcomes or periods."
    _check_size((cells + 1) * len(outcomes) * len(stretches), 10 if len(values) == 1 else 8, advice)
    # a row is named after its levels: long names of values are cut, never the numbers of the levels
    room = (MAX_NAME + 2) // len(values) - 5
    short = [v.name if sum(len(w.name) + 5 for w in values) <= MAX_NAME + 2 else v.name[:room].rstrip()
             for v in values]
    rows, index, asks = [], [], []
    for period, inside in stretches:
        for y in outcomes:
            usable = inside & np.isfinite(y.x) & np.all([np.isfinite(v.x) for v in values], axis=0)
            here = y.x[usable]
            cuts = [_cut(v.x[usable], how) for v, how in zip(values, hows)]
            shape = tuple(k for _level, k in cuts)
            cell = np.ravel_multi_index([level for level, _k in cuts], shape) if len(here) else np.empty(0, int)
            whole = np.where(inside, y.x, np.nan)
            for c in range(int(np.prod(shape))):
                chosen = cell == c
                place = np.unravel_index(c, shape)
                name = f"{place[0] + 1} of {shape[0]}" if len(values) == 1 else \
                    ", ".join(f"{v} {p + 1}" for v, p in zip(short, place))
                row = {"period": period, "outcome": y.name if len(outcomes) > 1 else None}
                if len(values) == 1:
                    x = values[0].x[usable][chosen]
                    row.update({"from": _short(x.min()) if len(x) else float("nan"),
                                "to": _short(x.max()) if len(x) else float("nan")})
                at = np.zeros(bars.count, dtype=bool)
                at[np.flatnonzero(usable)[chosen]] = True
                row.update(_cases(bars, at, y.span), **_figures(here[chosen]))
                share = chosen.mean() if len(chosen) else 0.0
                ask = _Ask(np.where(usable, at.astype(np.float64), np.nan), whole)
                rows.append((row, y.span, ask, here.std() * np.sqrt((1 - share) / share) if share > 0 else np.nan))
                index.append(name)
                if 0 < share < 1:
                    asks.append(ask)
            row = {"period": period, "outcome": y.name if len(outcomes) > 1 else None}
            rows.append(({**row, **_cases(bars, usable, y.span), **_figures(here)}, y.span, None, None))
            index.append("all")
    tried = _check_tried(len(asks))
    _by_luck(asks, bars)
    for row, span, ask, factor in rows:
        row["luck"] = float("nan") if ask is None else _short(ask.luck * factor)
        row["tried"] = tried
        row["note"] = _note(row, span, float("inf") if ask is None else ask.swings)
    return _table([r for r, *_ in rows], index, advice)


@_offer("the outcome inside and outside a state (True or False per bar), the difference, and in the row luck how large "
        "that difference may be; spells counts separate stretches. With a value, also its rank_correlation with the "
        "outcome inside and outside")
def states(data, state, outcome, value=None, periods=1):
    bars = _Bars(data)
    outcomes = _outcomes(bars, outcome)
    flag = bars.column(state, "state")
    if not (np.isnan(flag) | (flag == 0) | (flag == 1)).all():
        raise ValueError("state must be a condition, True or False on every bar, such as x > 0")
    values = [] if value is None else _values(bars, value, "value")
    if len(values) > 1:
        raise ValueError("states takes one value at a time")
    rows, index, asks, later_rows = [], [], [], []
    for period, inside in bars.stretches(periods, [flag] + [y.x for y in outcomes]):
        for y in outcomes:
            usable = inside & np.isfinite(flag) & np.isfinite(y.x)
            if values:
                usable &= np.isfinite(values[0].x)
            on = flag[usable] == 1
            both = (usable & (flag == 1), usable & (flag == 0))
            head = {"period": period, "outcome": y.name if len(outcomes) > 1 else None}
            parts, share, known = [], on.mean() if len(on) else 0.0, np.isfinite(flag)
            for value_of_state, at in zip((1, 0), both):
                spells = _spells(flag == value_of_state, known, at)
                part = {**head, **_cases(bars, at, y.span), "spells": spells, **_figures(y.x[at])}
                if values:
                    part["rank_correlation"] = _later.spearman(values[0].x[at], y.x[at])
                part["note"] = _note(part, y.span, spells=spells)
                parts.append(part)
            gap = {**head, "mean": _short(y.x[both[0]].mean() - y.x[both[1]].mean()) if 0 < share < 1 else float("nan")}
            level = {**head, "mean": float("nan")}
            slid = np.where(usable, flag, np.nan)
            if 0 < share < 1:
                ask = _Ask(slid, np.where(inside, y.x, np.nan))
                asks.append(ask)
                later_rows.append((level, "mean", ask, y.x[usable].std() / np.sqrt(share * (1 - share)), _short))
            if values:
                insides = [_later.spearman(values[0].x[at], y.x[at]) for at in both]
                gap["rank_correlation"], level["rank_correlation"] = insides[0] - insides[1], float("nan")
                effect = _influence(values[0].x, y.x, usable)
                if effect is not None and 0 < share < 1:
                    ask = _Ask(slid, effect)
                    asks.append(ask)
                    size = effect[usable].std() / np.sqrt(share * (1 - share))
                    later_rows.append((level, "rank_correlation", ask, size, _r))
            rows += [*parts, gap, level]
            index += ["inside", "outside", "difference", "luck"]
    tried = _check_tried(len(asks))
    _by_luck(asks, bars)
    for row, name, ask, factor, shown in later_rows:
        row[name] = shown(ask.luck * factor)
        if ask.swings < FEW_SWINGS:
            row["note"] = "few swings"
    for row in rows:
        row["tried"] = tried
    columns = [c for c in ("period", "outcome", "bars", "sessions", "spells", "mean", "median", "spread", "above_zero",
                           "rank_correlation", "tried", "note") if any(c in r for r in rows)]
    return _table([{c: r.get(c) for c in columns} for r in rows], index, "Ask for fewer outcomes or periods.")


def _influence(x: np.ndarray, y: np.ndarray, usable: np.ndarray) -> np.ndarray | None:
    """Each bar's contribution to the rank correlation of x and y: averaged over some of the bars and
    less its average over the others, it is the difference between their two correlations, to first
    order, when the relationship is the same in both."""
    a, b = (_standard(np.where(usable, v, np.nan), True) for v in (x, y))
    if not (a.any() and b.any()):
        return None
    r = float((a * b)[usable].mean())
    return np.where(usable, a * b - 0.5 * r * (a * a + b * b), np.nan)


MEASURES = ("return", "change", "level")


@_offer('the average path of a series (or of a fund\'s close, by symbol) from `before` bars before an event to `after` '
        'bars after it: measure "return" = value / value on the event bar - 1, "change" = value - value on the event '
        'bar, "level" = the value itself. others is the same around the other bars. An event is the first bar of each '
        "stretch on which `event` is True")
def path(data, event, series, before, after, measure, periods=1):
    bars = _Bars(data)
    flag = bars.column(event, "event")
    if not (np.isnan(flag) | (flag == 0) | (flag == 1)).all():
        raise ValueError("event must be a condition, True or False on every bar, such as x > 0")
    if isinstance(series, str):
        if series not in bars.symbols:
            raise ValueError("series must be a Series, or a symbol of data.symbols")
        x = bars.market.column(series, "close")[:bars.count]
    else:
        x = bars.column(series, "series")
    if measure not in MEASURES:
        raise ValueError(f"measure must be one of {', '.join(MEASURES)}")
    for n, what in ((before, "before"), (after, "after")):
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0 or n >= bars.count:
            raise ValueError(f"{what} must be a whole number of bars, 0 or more, within the history")
    on = flag == 1
    starts = on & ~np.concatenate(([False], on[:-1]))
    stretches = bars.stretches(periods, [x])
    room = max(2, MAX_CELLS // (8 if periods == 1 else 9) // len(stretches) - 1)
    every = max(1, int(np.ceil((before + after) / room)))
    steps = [k for k in range(-int(before), int(after) + 1) if k % every == 0 or k == after]
    rows, index, asks, later_rows = [], [], [], []
    with np.errstate(divide="ignore", invalid="ignore"):
        for period, inside in stretches:
            for k in steps:
                there = np.full(bars.count, np.nan)
                if k >= 0:
                    there[:bars.count - k] = x[k:]
                else:
                    there[-k:] = x[:k]
                y = there / x - 1.0 if measure == "return" else there - x if measure == "change" else \
                    np.where(np.isfinite(x), there, np.nan)
                y = np.where(np.isfinite(y) & inside, y, np.nan)
                usable = np.isfinite(y) & np.isfinite(flag)
                here, others = y[usable & starts], y[usable & ~starts]
                row = {"period": period, "events": len(here), "mean": _short(here.mean()) if len(here) else np.nan,
                       "median": _short(np.median(here)) if len(here) else np.nan,
                       "others": _short(others.mean()) if len(others) else np.nan}
                row["difference"] = _short(here.mean() - others.mean()) if len(here) and len(others) else np.nan
                row["luck"] = float("nan")
                if k > 0 and len(here) and len(others):
                    ask = _Ask(np.where(usable, starts.astype(np.float64), np.nan), y)
                    share = len(here) / (len(here) + len(others))
                    asks.append(ask)
                    later_rows.append((row, ask, y[usable].std() / np.sqrt(share * (1 - share))))
                rows.append(row)
                index.append(k)
    tried = _check_tried(len(asks))
    _by_luck(asks, bars)
    for row, ask, factor in later_rows:
        row["luck"] = _short(ask.luck * factor)
    for row in rows:
        row["tried"] = tried
        row["note"] = "few events" if row["events"] < FEW_SPELLS else None
    return _table(rows, index, "Ask for fewer periods.")


@_offer("rank correlation of the outcome with the value as it was each of `lags` bars earlier; a lag below 0 takes the "
        "value from that many bars later instead")
def lags(data, value, outcome, lags, periods=1):
    bars = _Bars(data)
    values, outcomes = _values(bars, value, "value"), _outcomes(bars, outcome)
    if not isinstance(lags, (list, tuple, range)) or not len(lags) or any(
            isinstance(k, bool) or not isinstance(k, (int, np.integer)) or abs(k) >= bars.count for k in lags):
        raise ValueError("lags must be a list of whole numbers of bars, such as [0, 1, 2]")
    if len(values) > 1:
        raise ValueError("lags takes one value at a time")
    _check_tried(len(set(lags)) * len(outcomes))
    moved = [_Column(f"lag {k}", pd.Series(values[0].x).shift(int(k)).to_numpy()) for k in dict.fromkeys(lags)]
    pairs = [(i, j) for j in range(len(outcomes)) for i in range(len(moved))]
    return _show(_relate(bars, moved, outcomes, pairs, periods), "Ask for fewer lags, outcomes or periods.")


@_offer("rank correlation of the outcome with calculate(setting) for each of `settings`, in the order given; a setting "
        "may be a tuple, passed as several arguments")
def nearby(data, calculate, settings, outcome, periods=1):
    bars = _Bars(data)
    if not callable(calculate):
        raise TypeError("calculate must be a function of one setting that returns a Series, such as lambda n: "
                        "ta.sma(x, n)")
    if not isinstance(settings, (list, tuple, range)) or not len(settings):
        raise ValueError("settings must be a list of settings to try, such as [18, 20, 22]")
    outcomes = _outcomes(bars, outcome)
    _check_tried(len(settings) * len(outcomes) * (periods if isinstance(periods, int) else 1))
    values = [_Column(str(s)[:MAX_NAME], bars.column(calculate(*s) if isinstance(s, tuple) else calculate(s),
                                                     "what calculate returns")) for s in settings]
    pairs = [(i, j) for j in range(len(outcomes)) for i in range(len(values))]
    return _show(_relate(bars, values, outcomes, pairs, periods), "Ask for fewer settings, outcomes or periods.")
