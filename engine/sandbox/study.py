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
number of consecutive stretches of the history to show it for. A table that would not fit keeps its
strongest rows (`_fit`), and the reply says how many were left out (`_left_out`). `tried` and `luck` always
count everything that was worked out. An outcome is the object
`test_signal` takes (later.py), in which `symbol`, `horizon`, `kind` and `window` may be lists, or a
Series, a DataFrame or a dict of Series of the caller's own.

On daily bars `screen`, `levels` and `states` also look at several funds together, given values with a
column per fund. With the outcome forward_group_return the funds are ranked against each other within
each day, and a day is one observation. With pool=True one formula is measured in each fund, and the
figures of the funds are averaged. These tables say how much evidence there is (`independent`): the
outcome windows that do not overlap, less in a pool the more its funds move together.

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

A pool is slid as one: all of its funds in step, so that what they share is in the size by luck. Funds
that move together leave the pool nearly the size of one of them, and that ratio is what `independent`
counts them by. A figure of a group is an average over days and is not slid, since a ranking that
seldom changes would stay what it is at every slide. Its size by luck is that of the range test_signal
gives, from the sums of blocks of days, and it takes its place among the others in step 2.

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
from itertools import islice as _islice

import numpy as np
import pandas as pd

from . import later as _later
from . import ta as _ta

MAX_CELLS = 400               # what an explore reply holds (the runner's own limit)
MAX_NAME = 40
MAX_TRIED = 2000              # comparisons one call may make on up to 2,500 daily bars: 10 to 20 s of the sandbox's 30
MAX_TRIED_BARS = 5_000_000    # comparisons times daily bars: on a longer history a call may make fewer (`_most`)
MAX_TRIED_INTRADAY = 500      # on five-minute bars, where 500 on 1,000 sessions take 19 s; on daily bars never fewer
MAX_PERIODS = 40              # stretches of the history in one call
MAX_PARTS = 20                # levels of one value
MAX_LEVELLED = 3              # values taken together by level
MAX_BEYOND = 10               # columns a relationship is taken beyond
MAX_COLUMNS = 2000            # columns that a call over several funds works through: see _check_work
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


def _most(bars: int, intraday: bool) -> int:
    """The comparisons one call may make on this many bars, so that the largest stays within the sandbox's time."""
    return MAX_TRIED_INTRADAY if intraday else min(MAX_TRIED, max(MAX_TRIED_INTRADAY, MAX_TRIED_BARS // bars))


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
        self.most = _most(self.count, self.intraday)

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
        if _count(count) == 1:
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


def _count(periods) -> int:
    if isinstance(periods, bool) or not isinstance(periods, (int, np.integer)) or not 1 <= periods <= MAX_PERIODS:
        raise ValueError(f"periods must be a whole number from 1 to {MAX_PERIODS}")
    return int(periods)


@_dataclass(frozen=True)
class _Column:
    name: str
    x: np.ndarray
    fund: str | None = None             # the fund or pair it belongs to, when it came as a column of a frame
    span: int = 1                       # an outcome's: rows its window runs over
    of: object = None                   # an outcome of the menu (later.Outcome)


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
        raise ValueError(f"two of {what} have the same name, of which {MAX_NAME} characters are read")
    return out


def _wanted(bars: _Bars, asked) -> dict:
    """The outcomes of the menu asked for, and for each the name of a column that belongs to it: that of
    its fund, or of one of `pairs` "AAA-BBB"."""
    out: dict = {}
    for d in asked:
        for o in _later.parse(d, bars.symbols, bars.intraday, bars.market.placement_bars):
            out.setdefault(o, o.symbol if d.get("pairs") is None else o.fund)
    return out


def _worked_out(bars: _Bars, o) -> np.ndarray:
    """The values of an outcome of the menu, which the account names once they are there."""
    out = _later.values(bars.market, bars.count, o)
    bars.market.measured.add(f"{o.kind} of {o.fund}, {o.span}")
    return out


def _worked_out_group(bars: _Bars, funds: tuple[str, ...], horizon: int) -> list[np.ndarray]:
    out = list(_later.group_values(bars.market, bars.count, funds, horizon).T)
    bars.market.measured.add(f"{_later.GROUP_KIND} of {', '.join(funds)}, h{horizon}")
    return out


def _outcomes(bars: _Bars, given) -> list[_Column]:
    asked = given if isinstance(given, (list, tuple)) else [given]
    if asked and all(isinstance(d, dict) and "kind" in d for d in asked):
        wanted = _wanted(bars, asked)
        if len(wanted) > bars.most:
            raise ValueError(f"that is {len(wanted)} outcomes; at most {bars.most} comparisons are made in one call")
        out = []
        for (o, fund), name in zip(wanted.items(), _later.names(list(wanted))):
            span = o.horizon or 1
            if bars.intraday:            # sessions: this one, and those a longer window reaches into
                span = 1 + (o.window == "overnight" or (o.horizon or 0) // bars.width)
            out.append(_Column(name[:MAX_NAME], _worked_out(bars, o), fund, span, o))
        if len({c.name for c in out}) < len(out):
            raise ValueError("two of the outcomes would have the same name in the table; ask for them in separate calls")
        return out
    if isinstance(given, (pd.Series, pd.DataFrame, np.ndarray)) or (isinstance(given, dict) and given and all(
            isinstance(v, (pd.Series, pd.DataFrame, np.ndarray)) for v in given.values())):
        return _values(bars, given, "outcome")
    raise TypeError('outcome must be an object such as {"kind": "forward_return", "symbol": "...", '
                    + ('"window": "to_close"}' if bars.intraday else '"horizon": 5}')
                    + " (symbol may be a list), or a Series of your own")


# ---------- several funds taken together ----------
#
# A group (the outcome forward_group_return) is ranked within each day, as engine/groups.py measures a
# signal; a pool is one calculation made in each of several funds, whose results are averaged. Both
# are given a table of values: a frame with a column per fund. Daily bars only.

@_dataclass(frozen=True)
class _Funds:
    """One outcome of several funds, or of several pairs of funds."""
    name: str
    funds: tuple[str, ...]
    lines: tuple[str, ...]              # what each fund's own line is called
    after: list[np.ndarray]             # what came after each bar, one column per fund
    horizon: int
    of: tuple = ()                      # the outcomes of the menu a pool is made of (later.Outcome)


def _tables(given, what: str = "values") -> list[tuple[str, object]]:
    """[(name, a frame with a column per fund)] from one frame or a dict of them; a pool may be given a
    Series for a frame."""
    if isinstance(given, (pd.DataFrame, pd.Series, np.ndarray)):
        given = {"value": given}
    if not isinstance(given, dict) or not all(isinstance(v, (pd.DataFrame, pd.Series, np.ndarray)) for v in given.values()):
        raise TypeError(f'{what} must be a DataFrame with a column per fund, or a dict of names to such frames, such as '
                        '{"x": x, "y": y}')
    if not given:
        raise ValueError(f"{what} is empty")
    out = [(str(name)[:MAX_NAME] or "value", v) for name, v in given.items()]
    if len({name for name, _v in out}) < len(out):
        raise ValueError(f"two of {what} have the same name")
    return out


def _columns(bars: _Bars, table, funds: tuple[str, ...], what: str, ranked: bool = False) -> list[np.ndarray]:
    """One column of values for each of `funds`. A Series is the same column for every fund of a pool."""
    if not isinstance(table, pd.DataFrame):
        if ranked:
            raise TypeError(f"{what} must be a DataFrame with a column for every fund of symbols: the funds are ranked by it")
        return [bars.column(table, what)] * len(funds)
    missing = [f for f in funds if f not in table.columns]
    if missing:
        raise ValueError(f"{what} must have a column for every fund of the outcome; missing: {', '.join(missing[:10])}")
    table = table[list(funds)]
    if table.shape[1] == len(funds) and table.index.equals(bars.days) and all(t == np.float64 for t in table.dtypes):
        x = table.to_numpy()                                  # the usual case, all at once
        return list(np.where(np.isfinite(x), x, np.nan).T.copy())
    return [bars.column(table[f], f"{what} {f}") for f in funds]


def _groups(bars: _Bars, given) -> list[_Funds] | None:
    """The groups asked for, or None when the outcome is of another kind. `horizon` may be a list, and
    the outcome a list of groups."""
    asked = list(given) if isinstance(given, (list, tuple)) else [given]
    kinds = [_later._listed(d.get("kind")) if isinstance(d, dict) else [] for d in asked]
    if not any(_later.GROUP_KIND in k for k in kinds):
        return None
    if any(k != [_later.GROUP_KIND] for k in kinds):
        raise ValueError(f"ask for {_later.GROUP_KIND} on its own, not in a list with other outcomes")
    wanted = list(dict.fromkeys(_later.parse_group({**d, "horizon": h}, bars.symbols, bars.intraday)
                                for d in asked for h in _later._listed(d.get("horizon")) or [None]))
    groups, horizons = list(dict.fromkeys(f for f, _h in wanted)), {h for _f, h in wanted}
    _check_work(sum(len(funds) for funds, _h in wanted))
    return [_Funds(" ".join(["group"] + ([str(groups.index(funds) + 1)] if len(groups) > 1 else [])
                            + ([f"h{h}"] if len(horizons) > 1 else [])),
                   funds, funds, _worked_out_group(bars, funds, h), h) for funds, h in wanted]


def _pools(bars: _Bars, given) -> list[_Funds]:
    """The outcomes of a pool: one for each kind, horizon and so on, with every fund it is asked of."""
    asked = given if isinstance(given, (list, tuple)) else [given]
    out = []
    if asked and all(isinstance(d, dict) and "kind" in d for d in asked):
        wanted = _wanted(bars, asked)
        _check_work(len(wanted))
        together: dict = {}
        for (o, fund), name in zip(wanted.items(), _later.names(list(wanted))):
            pool = _replace(o, symbol="pool", symbol_b=o.symbol_b if fund == o.symbol else None)
            together.setdefault(pool, []).append((o, fund, name[:MAX_NAME]))
        for (pool, of), name in zip(together.items(), _later.names(list(together))):
            out.append(_Funds(name[:MAX_NAME], tuple(fund for _o, fund, _n in of), tuple(n for *_, n in of),
                              [_worked_out(bars, o) for o, *_ in of], pool.horizon,
                              tuple(o for o, *_ in of)))
    else:
        for name, table in _tables(given, "outcome"):
            if not isinstance(table, pd.DataFrame):
                raise TypeError("the outcome of a pool must be an outcome object with a list of funds as symbol, or a "
                                "DataFrame with a column per fund")
            funds, name = tuple(str(c) for c in table.columns), "" if name == "value" else name
            out.append(_Funds(f"{name} pool".strip(), funds, tuple(f"{name} {f}".strip() for f in funds),
                              [bars.column(table[c], f"outcome {c}") for c in table.columns], 1))
    if any(len(o.funds) < 2 for o in out):
        raise ValueError("a pool needs the outcomes of two funds or more: give symbol as a list")
    taken = {line for o in out for line in o.lines}
    if clash := next((o.name for o in out if o.name in taken), None):
        raise ValueError(f"the line of the pool and that of one of its funds would both be called {clash!r}: give that column another name")
    return out


def _together(bars: _Bars, given, pool) -> tuple[list[_Funds] | None, list[_Funds] | None]:
    """(groups, pools): what a call asks of several funds together; two times None when it does not."""
    groups = _groups(bars, given)
    if not (isinstance(pool, bool) or pool == "only"):
        raise ValueError('pool must be True, False or "only"')
    if not pool:
        return groups, None
    if groups:
        raise ValueError(f"pool goes with outcomes of one fund each; {_later.GROUP_KIND} takes its funds together already")
    if bars.intraday:
        raise ValueError("pool works on daily bars only; on five-minute bars give a list of funds as symbol without it")
    return None, _pools(bars, given)


def _check_work(columns: int) -> None:
    """A column is a value in one fund; a pool works through each again for every outcome, period and
    level, while a group is ranked once. The most allowed takes a few seconds."""
    if columns > MAX_COLUMNS:
        raise ValueError(f"that is {columns} columns of values and funds to work through; at most {MAX_COLUMNS} are taken in "
                         "one call. Ask for fewer values, funds, horizons or periods")


# ---------- what a relationship is taken beyond ----------

def _beyond(given) -> tuple[bool, dict]:
    """(whether `beyond` names the engine's baseline, the columns it gives by name)."""
    given = given if isinstance(given, dict) else {"": given}
    engine = [name for name, v in given.items() if isinstance(v, str) and v == "baseline"]
    if not given or any(isinstance(v, str) and v != "baseline" or v is None for v in given.values()):
        raise ValueError('beyond must be "baseline", a Series, a DataFrame, or a dict of names to these')
    own = {str(name): v for name, v in given.items() if name not in engine}
    if len(own) + len(engine) < len(given):
        raise ValueError("two of beyond have the same name")
    return bool(engine), own


def _controls(controls: list) -> list:
    if not 1 <= len(controls) <= MAX_BEYOND:
        raise ValueError(f"beyond must give from 1 to {MAX_BEYOND} columns for an outcome; it gives {len(controls)}")
    return controls


def _expected(bars: _Bars, o) -> np.ndarray:
    """The engine's baseline for an outcome of the menu."""
    if o is None:
        raise ValueError('the engine has a baseline for outcomes of its menu only; for one of your own give beyond the columns')
    b = _later.baseline(bars.market, bars.count, o)
    return np.where(np.isfinite(b), b, np.nan)


def _beyond_each(bars: _Bars, given, outcomes: list[_Column], pairs: list[tuple[int, int]],
                 same_fund: bool) -> list[list[np.ndarray]] | None:
    """For each outcome the columns to take out; none for an outcome that no pair (value, outcome) asks for. With
    `same_fund`, a fund's column goes with its outcomes."""
    if given is None:
        return None
    engine, own = _beyond(given)
    asked = {j for _i, j in pairs}
    funds = dict.fromkeys(y.fund for j, y in enumerate(outcomes) if j in asked)
    for name, table in own.items() if same_fund else ():
        named = {c.fund for c in _values(bars, {name: table}, "beyond")} - {None}
        if missing := [f for f in funds if named and f not in named]:
            raise ValueError("with same_fund a frame given as beyond needs a column for each fund or pair, named after it; "
                             f"missing: {', '.join(missing[:5])}")
    own = _values(bars, own, "beyond") if own else []
    return [_controls([c.x for c in own if not same_fund or c.fund in (None, y.fund)] + ([_expected(bars, y.of)] if engine else []))
            if j in asked else [] for j, y in enumerate(outcomes)]


def _beyond_funds(bars: _Bars, given, o: _Funds, ranked: bool) -> list[list[np.ndarray]]:
    """The same for several funds together: for each column to take out, that of every fund."""
    engine, own = _beyond(given)
    out = [_columns(bars, table, o.funds, f"beyond {name}".strip(), ranked) for name, table in own.items()]
    if engine and ranked:
        out += [list(b.T) for b in _later.group_baselines(bars.market, bars.count, o.funds, o.horizon).values()]
    elif engine:
        out.append([_expected(bars, of) for of in o.of or [None]])
    return _controls(out)


def _left(x: np.ndarray, y: np.ndarray, controls: list[np.ndarray], usable: np.ndarray,
          kept: dict) -> tuple[np.ndarray, np.ndarray, float]:
    """What is left of the ranks of x and y on the usable bars, all NaN when nothing is, and the rank
    correlation of the two before anything is taken out. `kept` holds what another value on the same bars
    needs again, for the outcomes of one stretch."""
    def spread(ranks, taken):
        out, e = np.full(len(usable), np.nan), _later.left_over(ranks, taken)
        if e is not None:
            out[usable] = e
        return out

    key = (id(y), np.packbits(usable).tobytes())
    if key not in kept:
        taken, ranks = _later.design(int(usable.sum()), [c[usable] for c in controls]), _later.rank(y[usable])
        kept[key] = taken, ranks, spread(ranks, taken)
    taken, ranks_y, ey = kept[key]
    ranks_x = _later.rank(x[usable])
    return spread(ranks_x, taken), ey, _later.ranked_together(ranks_x, ranks_y)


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
    families = [(members, *_slide(members, _quick(first, last, members), last, bars)) for first, last, members in groups]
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


def _quick(first: int, last: int, asks: list[_Ask]) -> int:
    """Where to begin sliding. A pool takes many transforms, and one of a length with a large prime factor
    takes several times as long: a few of the first rows are left out until the length has none."""
    if any(isinstance(ask.x, list) for ask in asks):
        while last - first > MIN_SLIDES:
            rest = last - first
            for factor in (2, 3, 5, 7):
                while rest % factor == 0:
                    rest //= factor
            if rest == 1:
                break
            first += 1
    return first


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
    alike = sums @ sums.T
    for k, ask in enumerate(asks):
        if not length[k] and ask.least > 0:                    # the same every day: no blocks to compare, yet it has a size by luck
            alike[k, k] = 1.0
    return size, np.zeros(len(asks)), freedom, alike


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
    there: np.ndarray                   # where it has one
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
            known[key] = _Laid(waves, have,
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
                a, b = (np.fft.rfft(there.astype(np.float64)) for there in (x.there, y.there))
                both = np.fft.irfft(np.conj(a) * b, length)[::width]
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


@_dataclass
class _Made:
    """A table as a caller has it, and what is needed to make it smaller."""
    call: str
    table: pd.DataFrame
    blocks: list[list[int]]             # positions of rows that are read together
    strength: list[float]               # of each row
    whole: bool                         # a block is shown whole or not at all
    of: int                             # rows there were at first
    first: pd.DataFrame                 # a copy: the caller's code may change the table


_made: dict[int, _Made] = {}            # by the id of the table, which this keeps alive
_not_made: list[dict] = []              # comparisons that were asked for and not made


def _fit(made: _Made, cells: int) -> pd.DataFrame | None:
    """The table cut to `cells`: its strongest blocks, in the order they had. Where not even one fits, the
    strongest rows of the strongest block and its last row, which is that of all its bars; or None when
    blocks are shown whole."""
    room, keep = cells // max(made.table.shape[1], 1), []
    if len(made.table) <= room:
        return made.table
    order = sorted(made.blocks, key=lambda b: -max(made.strength[k] for k in b))
    for block in order:
        if len(keep) + len(block) > room:
            break
        keep += block
    if not keep:
        if made.whole or room < 2:
            return None
        *others, last = order[0]
        keep = sorted(others, key=lambda k: -made.strength[k])[:room - 1] + [last]
    keep.sort()
    place = {k: i for i, k in enumerate(keep)}
    out = made.table.iloc[keep].copy()
    _made[id(out)] = _replace(made, table=out, first=out.copy(), strength=[made.strength[k] for k in keep],
                              blocks=[b for b in ([place[k] for k in block if k in place] for block in made.blocks) if b])
    del _made[id(made.table)]
    return out


def _least(made: _Made) -> int:
    """The cells `_fit` needs to show anything of this table."""
    strongest = max(made.blocks, key=lambda b: max(made.strength[k] for k in b), default=[])
    return min(len(made.table), len(strongest) if made.whole else 2) * max(made.table.shape[1], 1)


def _is_ours(table) -> bool:
    """Whether a table was made here. One that the code has changed since is its own."""
    return id(table) in _made and table.equals(_made[id(table)].first)


def _fitted(tables: list, cells: int, others: bool = False) -> list | None:
    """These tables, those made here cut so that all of them hold at most `cells` cells together; None when
    that cannot be done. `others`: those of the code's own are cut too, to their first rows. For what
    `explore` returns (tables.py)."""
    def size(t):
        return max(1, *t.shape, t.shape[0] * t.shape[1])

    def first_rows(t, room):
        return t.iloc[:room // max(t.shape[1], 1)] if size(t) > room else t

    where: dict = {}                                          # one may be returned twice
    for k, t in enumerate(tables):
        if _is_ours(t):
            where.setdefault(id(t), []).append(k)
    parts = [(places, _least(_made[key]), _functools.partial(_fit, _made[key])) for key, places in where.items()]
    if others:
        parts += [([k], max(t.shape[1], 1) if len(t) else size(t), _functools.partial(first_rows, t))
                  for k, t in enumerate(tables) if not _is_ours(t)]
    todo = sum(len(places) for places, *_ in parts)
    kept = sum(least * len(places) for places, least, _cut in parts)            # for the tables still to come
    cuttable = {k for places, *_ in parts for k in places}
    left, out = cells - sum(size(t) for k, t in enumerate(tables) if k not in cuttable), list(tables)
    if kept > left:                                           # said before anything is cut: the caller may ask again
        return None
    for places, least, cut in sorted(parts, key=lambda part: size(tables[part[0][0]])):
        kept -= least * len(places)
        # a small one leaves its share to the larger, and none takes what another needs to be shown at all
        fitted = cut(min(max(left // todo, least), (left - kept) // len(places)))
        if fitted is None:
            return None
        for k in places:
            out[k] = fitted
        left, todo = left - size(fitted) * len(places), todo - len(places)
    return out if parts and left >= 0 else None


def _left_out() -> list[dict]:
    """What this process did not show or make, for the reply: plain numbers."""
    return [{"call": m.call, "shown": len(m.table), "of": m.of} for m in _made.values() if len(m.table) < m.of] + _not_made


def _strength(*figures) -> float:
    """How far the largest of (figure, its luck) reaches beyond that luck, as a multiple of it."""
    return max((abs(v) / size for v, size in figures if v is not None and size is not None
                and np.isfinite(v) and np.isfinite(size) and size > 0), default=0.0)


def _table(call: str, rows: list[dict], index: list, blocks: list[list[int]], strength: list[float],
           whole: bool = True) -> pd.DataFrame:
    out = pd.DataFrame(rows, index=index)
    out = out.drop(columns=[c for c in ("period", "outcome") if c in out and out[c].isna().all()])
    for c in ("bars", "days", "sessions", "spells"):           # counts stay whole beside a row without one
        if c in out and out[c].isna().any():
            out[c] = pd.Series([None if v != v or v is None else int(v) for v in out[c]], index=out.index, dtype=object)
    _made[id(out)] = made = _Made(call, out, blocks, strength, whole, len(out), out.copy())
    return _fit(made, MAX_CELLS)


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


def _few(independent: float, swings: float = float("inf"), spells: float | None = None) -> str | None:
    """`_note`, from the number of separate windows."""
    return _note({"bars": independent if np.isfinite(independent) else float("inf")}, 1, swings, spells)


def _check_tried(bars: _Bars, count: int, fewer: str = "values, outcomes or periods") -> int:
    if count > bars.most:
        raise ValueError(f"that is {count} comparisons; at most {bars.most} are made in one call. Ask for fewer {fewer}")
    return count


def _whole_values(bars: _Bars, tables: list, comparisons: int, columns: int, fewer: str = "values, outcomes or periods") -> list:
    """As many of the values as one call may take, each with all of its funds, from the first on; the rest are
    never made. `comparisons` and `columns` are those of one value: where not even one fits, the call is refused."""
    fit = min(bars.most // comparisons, MAX_COLUMNS // columns)
    if not fit:
        _check_tried(bars, len(tables) * comparisons, fewer)
        _check_work(len(tables) * columns)
    if fit < len(tables):
        _not_made.append({"call": "screen", "values": fit, "of": len(tables)})
    return tables[:fit]


def _in_blocks(rows: list, size: int) -> list[list[int]]:
    return [list(range(k, k + size)) for k in range(0, len(rows), size)]


def _finish(call: str, rows: list[dict], index: list, tried: int, figures: tuple, size: int) -> pd.DataFrame:
    """A table over several funds; `size` rows are read together."""
    beside = {"levels": (("difference", "luck"),), "states": (("mean", "mean_luck"), ("rank_correlation", "luck"))}[call]
    strength = [0.0 if call == "states" and name != "difference" else _strength(*((row.get(v), row.get(by)) for v, by in beside))
                for name, row in zip(index, rows)]
    return _table(call, [{**{c: row.get(c) for c in ("period", "outcome", *figures)}, "tried": tried, "note": row.get("note")}
                         for row in rows], index, _in_blocks(rows, size), strength, whole=call != "levels")


def _condition(flag: np.ndarray, what: str = "state") -> np.ndarray:
    if not (np.isnan(flag) | (flag == 0) | (flag == 1)).all():
        raise ValueError(f"{what} must be a condition, True or False on every bar, such as x > 0")
    return flag


def _shorter(names: list[str]) -> list[str]:
    """A row is named after its levels: long names of values are cut, never the numbers of the levels."""
    room = (MAX_NAME + 2) // len(names) - 5
    return names if sum(len(n) + 5 for n in names) <= MAX_NAME + 2 else [n[:room].rstrip() for n in names]


def _level_name(shape: tuple, c: int, names: list[str]) -> str:
    place = np.unravel_index(c, shape)
    return f"{place[0] + 1} of {shape[0]}" if len(names) == 1 else ", ".join(f"{n} {p + 1}" for n, p in zip(names, place))


# ---------- a group, ranked each day ----------

class _Ranked:
    """A table with a column per fund, each day's ranks worked out once."""

    def __init__(self, columns: list[np.ndarray]):
        self.x = np.column_stack(columns)
        self.known = np.isfinite(self.x)
        self.ranks = _later.centred_ranks(self.x, self.known)

    def among(self, use: np.ndarray) -> np.ndarray:
        """Its ranks among `use`, which are some of the funds that have a value."""
        fewer = (use != self.known).any(axis=1)
        if not fewer.any():
            return self.ranks
        out = self.ranks.copy()
        out[fewer] = _later.centred_ranks(self.x[fewer], use[fewer])
        return out


def _by_day(x: _Ranked, y: _Ranked, controls: list[np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(the rank correlation of each day, NaN where a day does not count; the funds ranked on it): what
    engine/groups.py averages. With `controls`, among the funds that have a value in each of them."""
    use = np.all([x.known, y.known, *(np.isfinite(c) for c in controls or ())], axis=0)
    terms, counts = _later.terms_of(x.among(use), y.among(use), use)
    return np.where(counts, terms.sum(axis=1), np.nan), use.sum(axis=1)


def _beyond_by_day(x: _Ranked, y: _Ranked, controls: list[np.ndarray], inside: np.ndarray) -> np.ndarray:
    """The same for the days `inside`, once the controls' rankings are taken out; all NaN when nothing is left."""
    days = _later.remainder(*(np.where(inside[:, None], v.x, np.nan) for v in (x, y)), controls)
    return np.full(len(inside), np.nan) if days is None else days


def _average(days: np.ndarray, ranked: np.ndarray, horizon: int) -> _Daily:
    """Its size by luck is never below that of funds put in a new random order every day, or a
    ranking that is right every day would have none."""
    there = np.isfinite(days)
    least = np.sqrt((1.0 / (ranked[there] - 1.0)).mean() / there.sum()) if there.any() else 0.0
    return _Daily(days, horizon, float(least))


def _mean(v: np.ndarray) -> float:
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else float("nan")


def _windows(days: np.ndarray, horizon: int) -> dict:
    count = int(np.isfinite(days).sum())
    return {"days": count, "independent": round(count / horizon, 1)}


def _relate_groups(bars: _Bars, values, groups: list[_Funds], periods: int, beyond=None) -> list[dict]:
    """The mean daily rank correlation of every table of values with every group outcome."""
    each = len(groups) * _count(periods)
    # taking rankings out of a group is most of the work, and is done again for each outcome
    tables = _whole_values(bars, _tables(values), each,
                           sum(len(funds) for funds in ({o.funds for o in groups} if beyond is None else [o.funds for o in groups])))
    tried = len(tables) * each
    after = [_Ranked(o.after) for o in groups]
    controls = [None if beyond is None else [np.column_stack(c) for c in _beyond_funds(bars, beyond, o, True)] for o in groups]
    seen, found = np.any([y.known.any(axis=1) for y in after], axis=0), []
    for name, table in tables:
        ranked: dict = {}
        for o, y, out in zip(groups, after, controls):
            if o.funds not in ranked:
                ranked = {o.funds: _Ranked(_columns(bars, table, o.funds, f"values {name}", ranked=True))}
                seen |= ranked[o.funds].known.any(axis=1)
            x = ranked[o.funds]
            found.append((name, o, *_by_day(x, y, out), (x, y, out) if out else None))
    rows, asks = [], []
    for period, inside in bars.stretches(periods, [np.where(seen, 1.0, np.nan)]):
        for name, o, days, many, left in found:
            days = judged = np.where(inside, days, np.nan)
            row = {"value": name, "period": period, "outcome": o.name if len(groups) > 1 else None,
                   "rank_correlation": _mean(days)}
            if left:
                judged = _beyond_by_day(*left, inside)
                row["partial_rank_correlation"] = _mean(judged)
            asks.append(_average(judged, many, o.horizon))
            rows.append({**row, **_windows(days, o.horizon)})
    _by_luck(asks, bars)
    for row, ask in zip(rows, asks):
        row.update(luck=ask.luck, tried=tried, note=_few(row["independent"]))
    return rows


def _level_groups(bars: _Bars, tables, hows: list, groups: list[_Funds], periods: int) -> pd.DataFrame:
    """The outcome by level, day by day: what the funds in a level did, and that less what the group did."""
    shape = tuple(_cut(np.empty(0), how)[1] for how in hows)
    smallest = min(len(o.funds) for o in groups)
    if any(k > smallest for how, k in zip(hows, shape) if not isinstance(how, (list, tuple))):
        raise ValueError(f"a group of {smallest} funds has at most {smallest} equal parts")
    cells = int(np.prod(shape))
    _check_tried(bars, cells * len(groups) * _count(periods), "levels, outcomes or periods")
    found, seen = [], np.zeros(bars.count, dtype=bool)
    for o in groups:
        y = np.column_stack(o.after)
        xs = [np.column_stack(_columns(bars, t, o.funds, f"values {name}", ranked=True)) for name, t in tables]
        use = np.isfinite(y) & np.all([np.isfinite(x) for x in xs], axis=0)
        many = use.sum(axis=1)
        counts, at = (many >= _later.MIN_FUNDS) & _later.centred_ranks(y, use).any(axis=1), []
        for x, how, k in zip(xs, hows, shape):
            ranks = _later.centred_ranks(x, use)
            counts &= ranks.any(axis=1)
            level = np.zeros(use.shape, dtype=np.int64)
            if isinstance(how, (list, tuple)):
                level[use] = _cut(x[use], how)[0]
            else:
                place = (ranks + (many[:, None] + 1) / 2.0)[use]
                level[use] = np.minimum(k - 1, np.floor(float(k) * (place - 1.0) / np.broadcast_to(many[:, None], use.shape)[use]))
            at.append(level)
        cell = np.ravel_multi_index(at, shape)
        known = np.where(use, y, 0.0)
        whole = np.where(counts, known.sum(axis=1) / np.maximum(many, 1), np.nan)
        levels = []
        for c in range(cells):
            chosen = use & (cell == c)
            of = chosen.sum(axis=1)
            day = counts & (of > 0) & (of < many)            # a level with all of the funds is compared with nothing
            levels.append(np.where(day, np.where(chosen, known, 0.0).sum(axis=1) / np.maximum(of, 1), np.nan))
        seen |= np.isfinite(y).any(axis=1) | np.any([np.isfinite(x).any(axis=1) for x in xs], axis=0)
        found.append((o, whole, levels))
    rows, index, asks = [], [], []
    short = _shorter([name for name, _t in tables])
    for period, inside in bars.stretches(periods, [np.where(seen, 1.0, np.nan)]):
        for o, whole, levels in found:
            head = {"period": period, "outcome": o.name if len(groups) > 1 else None}
            for c, level in enumerate([*levels, None]):
                here = np.where(inside, whole if level is None else level, np.nan)
                less = here - whole
                row = {**head, **_windows(here, o.horizon), "mean": _short(_mean(here))}
                if level is not None:
                    row.update(difference=_short(_mean(less)), above_group=_r(_mean(np.where(np.isfinite(less), less > 0, np.nan))))
                    if np.isfinite(less).any():
                        asks.append((row, _Daily(less, o.horizon)))
                rows.append(row)
                index.append("all" if level is None else _level_name(shape, c, short))
    _by_luck([ask for _row, ask in asks], bars)
    for row, ask in asks:
        row["luck"] = _short(ask.luck)
    return _finish("levels", rows, index, len(asks), ("days", "independent", "mean", "difference", "above_group", "luck"),
                   cells + 1)


def _state_groups(bars: _Bars, state, groups: list[_Funds], value, periods: int) -> pd.DataFrame:
    """The mean daily rank correlation on the days inside and outside a state."""
    if value is None:
        raise ValueError(f"with {_later.GROUP_KIND} states needs a value: a DataFrame with a column per fund, whose ranking is "
                         "measured inside and outside the state")
    if isinstance(state, pd.DataFrame):
        raise ValueError(f"with {_later.GROUP_KIND} state must be one condition for each day. A condition of each fund is a "
                         "value for levels, with the cut points [0.5]")
    (name, table), *more = _tables(value, "value")
    if more:
        raise ValueError("states takes one value at a time")
    flag = _condition(bars.column(state, "state"))
    found = [(o, *_by_day(_Ranked(_columns(bars, table, o.funds, "value", ranked=True)), _Ranked(o.after))) for o in groups]
    rows, index, asks, gaps = [], [], [], []
    for period, inside in bars.stretches(periods, [flag] + [days for _o, days, _m in found]):
        for o, days, many in found:
            here = np.where(inside & np.isfinite(flag), days, np.nan)
            head = {"period": period, "outcome": o.name if len(groups) > 1 else None}
            means = []
            for at in (1, 0):
                part = np.where(flag == at, here, np.nan)
                spells = _spells(flag == at, np.isfinite(flag), np.isfinite(part))
                row = {**head, **_windows(part, o.horizon), "spells": spells, "rank_correlation": _mean(part)}
                row["note"] = _few(row["independent"], spells=spells)
                means.append(row["rank_correlation"])
                rows.append(row)
                if np.isfinite(part).any():
                    asks.append((row, _average(part, many, o.horizon), 1.0))
            row = {**head, "rank_correlation": means[0] - means[1]}
            rows.append(row)
            index += ["inside", "outside", "difference"]
            there = np.isfinite(here)
            share = (flag[there] == 1).mean() if there.any() else 0.0
            if 0 < share < 1:
                ask = _Ask(np.where(there, flag, np.nan), here)
                asks.append((row, ask, here[there].std() / np.sqrt(share * (1 - share))))
                gaps.append((row, ask))
    _check_tried(bars, len(asks), "outcomes or periods")
    _by_luck([ask for _row, ask, _factor in asks], bars)
    for row, ask, factor in asks:
        row["luck"] = _r(ask.luck * factor)
    for row, ask in gaps:
        row["note"] = _few(float("inf"), ask.swings)
    return _finish("states", rows, index, len(asks), ("days", "independent", "spells", "rank_correlation", "luck"), 3)


# ---------- a pool: one calculation in each of several funds ----------

def _in_pool(funds: float, of: int, count: int, horizon: int) -> float:
    """The separate windows behind `count` bars of a pool of `of` funds that is worth `funds` of them."""
    return round((1.0 if of == 1 else funds / of) * count / horizon, 1) if of else float("nan")


def _lines(o: _Funds, alone: bool) -> list[tuple[str, list[int]]]:
    every = [(o.name, list(range(len(o.funds))))]
    return every if alone else every + [(name, [k]) for k, name in enumerate(o.lines)]


def _by_weight(values: list, weights: list) -> float:
    """The average of what the funds of a line give; that of a single fund as it is."""
    if len(values) < 2:
        return float(values[0]) if values else float("nan")
    return float(np.dot(weights, values) / sum(weights))


def _within(inside: np.ndarray, columns: list[np.ndarray]) -> list[np.ndarray]:
    """The columns in one stretch. One that stands for several funds stays one."""
    if inside.all():
        return columns
    cut = {id(c): np.where(inside, c, np.nan) for c in columns}
    return [cut[id(c)] for c in columns]


def _placed(v: np.ndarray, use: np.ndarray, order: np.ndarray | None = None) -> np.ndarray:
    """The ranks of v among the bars in `use` (`_later.rank`), NaN on the others. `order`: the bars from the
    lowest v to the highest, when that is known: sorting is most of the work."""
    order = np.argsort(v, kind="stable") if order is None else order
    order = order[use[order]]
    out, ordered = np.full(len(v), np.nan), v[order]
    if len(order):
        new = np.concatenate(([True], ordered[1:] != ordered[:-1]))
        starts = np.flatnonzero(new)
        out[order] = ((starts + np.append(starts[1:], len(order)) + 1) / 2.0)[np.cumsum(new) - 1]
    return out


def _relate_pools(bars: _Bars, values, pools: list[_Funds], periods: int, alone: bool, beyond=None) -> list[dict]:
    """The rank correlation in each fund, and their average weighted by bars."""
    each = _count(periods) * sum(len(_lines(o, alone)) for o in pools)
    tables = _whole_values(bars, _tables(values), each, _count(periods) * sum(len(o.funds) for o in pools),
                           'values, outcomes or periods, or for pool="only"')
    tried = len(tables) * each
    controls = [None if beyond is None else list(zip(*_beyond_funds(bars, beyond, o, False))) for o in pools]
    given: dict = {}
    for name, table in tables:
        for o in pools:
            if (name, o.funds) not in given:
                given[name, o.funds] = _columns(bars, table, o.funds, f"values {name}")
    rows, asks = [], []
    for period, inside in bars.stretches(periods, [c for columns in [*given.values(), *(o.after for o in pools)] for c in columns]):
        after = [_within(inside, o.after) for o in pools]
        orders = [[np.argsort(y, kind="stable") for y in ys] for ys in after]
        places = [[_placed(y, np.isfinite(y), order) for y, order in zip(ys, of)] for ys, of in zip(after, orders)]
        kept: dict = {}
        for name, _table_ in tables:
            here: dict = {}
            for o, ys, order, outcomes, out in zip(pools, after, orders, places, controls):
                if o.funds not in here:
                    here[o.funds] = _within(inside, given[name, o.funds])
                usable = [np.isfinite(x) & np.isfinite(y) for x, y in zip(here[o.funds], ys)]
                if out:
                    usable = [np.all([u, *(np.isfinite(c) for c in cs)], axis=0) for u, cs in zip(usable, out)]
                    xs, outcomes, plain = zip(*(_left(x, y, cs, u, kept) for x, y, cs, u in zip(here[o.funds], ys, out, usable)))
                    each = [_later.ranked_together(x[u], y[u]) for x, y, u in zip(xs, outcomes, usable)]
                    figures = {"rank_correlation": plain, "partial_rank_correlation": each}
                else:
                    xs = [_placed(x, u) for x, u in zip(here[o.funds], usable)]
                    each = [_later.ranked_together(x[u], _placed(y, u, by)[u]) for x, y, u, by in zip(xs, ys, usable, order)]
                    figures = {"rank_correlation": each}
                for line, of in _lines(o, alone):
                    of = [k for k in of if np.isfinite(each[k])] or of
                    bar = [int(usable[k].sum()) for k in of]
                    rows.append({"value": name, "period": period, "outcome": line, "bars": sum(bar), **{
                        c: _by_weight([v[k] for k in of], bar) if sum(bar) else float("nan") for c, v in figures.items()}})
                    asks.append((_Ask([xs[k] for k in of], [outcomes[k] for k in of]), len(of), o.horizon))
    _by_luck([ask for ask, *_ in asks], bars)
    for row, (ask, of, horizon) in zip(rows, asks):
        row["independent"] = _in_pool(ask.funds, of, row["bars"], horizon)
        row.update(luck=ask.luck, tried=tried, note=_few(row["independent"], ask.swings))
    return rows


def _level_pools(bars: _Bars, tables, hows: list, pools: list[_Funds], periods: int, alone: bool) -> pd.DataFrame:
    """The outcome by level, the levels being those of each fund's own values."""
    shape = tuple(_cut(np.empty(0), how)[1] for how in hows)
    cells, lines = int(np.prod(shape)), sum(len(_lines(o, alone)) for o in pools)
    _check_tried(bars, cells * lines * _count(periods), 'levels, outcomes or periods, or for pool="only"')
    _check_work(cells * _count(periods) * sum(len(o.funds) for o in pools))
    given = [[_columns(bars, t, o.funds, f"values {name}") for name, t in tables] for o in pools]
    rows, index, asks, blocks = [], [], [], []
    short = _shorter([name for name, _t in tables])
    known = [c for of in given for columns in of for c in columns] + [y for o in pools for y in o.after]
    for period, inside in bars.stretches(periods, known):
        for o, values in zip(pools, given):
            ys, chosen, away = _within(inside, o.after), [], []
            for k, y in enumerate(ys):
                xs = [columns[k] for columns in values]
                usable = np.isfinite(y) & np.all([np.isfinite(x) for x in xs], axis=0)
                cell = np.full(bars.count, -1)
                if usable.any():
                    cell[usable] = np.ravel_multi_index([_cut(x[usable], how)[0] for x, how in zip(xs, hows)], shape)
                chosen.append(cell)
                away.append(y - y[usable].mean() if usable.any() else y)
            columns = [[np.where(cell >= 0, cell == c, np.nan) for cell in chosen] for c in range(cells)]
            for line, of in _lines(o, alone):
                total, there = sum(int((chosen[k] >= 0).sum()) for k in of), sum(bool((chosen[k] >= 0).any()) for k in of)
                block = []
                for c in [*range(cells), None]:
                    at = [chosen[k] >= 0 if c is None else chosen[k] == c for k in of]
                    here = np.concatenate([ys[k][a] for k, a in zip(of, at)])
                    figures, ask = _figures(here), None
                    row = {"period": period, "outcome": line, "bars": len(here), "mean": figures["mean"],
                           "above_zero": figures["above_zero"]}
                    if c is not None and 0 < len(here) < total:
                        row["difference"] = _short(np.concatenate([away[k][a] for k, a in zip(of, at)]).mean())
                        ask = _Ask([columns[c][k] for k in of], [ys[k] for k in of], even=False)
                        asks.append((row, ask, total / len(here)))
                    block.append((row, ask))
                    index.append("all" if c is None else _level_name(shape, c, short))
                rows += [row for row, _ask in block]
                blocks.append((block, there, o.horizon))
    _by_luck([ask for _row, ask, _factor in asks], bars)
    for row, ask, factor in asks:
        row["luck"] = _short(ask.luck * factor)
    for block, there, horizon in blocks:
        worth = _mean(np.array([ask.funds for _row, ask in block if ask is not None]))
        for row, ask in block:
            row["independent"] = _in_pool(worth if ask is None else ask.funds, there, row["bars"], horizon)
            row["note"] = _few(row["independent"], float("inf") if ask is None else ask.swings)
    return _finish("levels", rows, index, len(asks), ("bars", "independent", "mean", "difference", "above_zero", "luck"), cells + 1)


def _state_pools(bars: _Bars, state, pools: list[_Funds], value, periods: int, alone: bool) -> pd.DataFrame:
    """The outcome, and a relationship, inside and outside each fund's own state. A difference is that
    of the same fund; over a pool, their average, a fund counting for more the more it has of both."""
    tables = [] if value is None else _tables(value, "value")
    if len(tables) > 1:
        raise ValueError("states takes one value at a time")
    _check_work((4 if tables else 1) * _count(periods) * sum(len(o.funds) for o in pools))
    flags = [[_condition(c) for c in _columns(bars, state, o.funds, "state")] for o in pools]
    values = [_columns(bars, tables[0][1], o.funds, "value") if tables else None for o in pools]
    rows, index, asks, blocks = [], [], [], []
    known = [c for of in flags for c in of] + [y for o in pools for y in o.after]
    for period, inside in bars.stretches(periods, known):
        for o, flag, xs in zip(pools, flags, values):
            ys, funds = _within(inside, o.after), range(len(o.funds))
            use = [np.isfinite(ys[k]) & np.isfinite(flag[k]) & (np.isfinite(xs[k]) if xs else True) for k in funds]
            parts = [[use[k] & (flag[k] == at) for k in funds] for at in (1, 0)]
            bar = [[int(p.sum()) for p in part] for part in parts]
            weight = [a * b / max(a + b, 1) for a, b in zip(*bar)]
            slid = [np.where(use[k], flag[k], np.nan) for k in funds]
            if xs:
                related = [[_later.spearman(xs[k][part[k]], ys[k][part[k]]) for k in funds] for part in parts]
                effects = [_influence(xs[k], ys[k], use[k]) for k in funds]
            for line, of in _lines(o, alone):
                head, block = {"period": period, "outcome": line}, []
                for at, part, count in zip((1, 0), parts, bar):
                    here = np.concatenate([ys[k][part[k]] for k in of])
                    figures = _figures(here)
                    row = {**head, "bars": len(here), "mean": figures["mean"], "above_zero": figures["above_zero"],
                           "spells": sum(_spells(flag[k] == at, np.isfinite(flag[k]), part[k]) for k in of)}
                    if xs:
                        told = [k for k in of if np.isfinite(related[1 - at][k])]
                        row["rank_correlation"] = _by_weight([related[1 - at][k] for k in told], [count[k] for k in told])
                        if told:
                            asks.append((row, "luck", _Ask([np.where(part[k], xs[k], np.nan) for k in told], [ys[k] for k in told],
                                                           ranks=True), 1.0))
                    block.append(row)
                gap = dict(head)
                rows += [*block, gap]
                index += ["inside", "outside", "difference"]

                def compare(name, luck, each, of, columns):
                    of = [k for k in of if weight[k] > 0 and np.isfinite(each[k])]
                    if of:
                        gap[name] = _by_weight([each[k] for k in of], [weight[k] for k in of])
                        ask = _Ask([slid[k] for k in of], [columns[k] for k in of], even=False)
                        asks.append((gap, luck, ask, sum(bar[0][k] + bar[1][k] for k in of) / sum(weight[k] for k in of)))
                        return ask

                means = [ys[k][parts[0][k]].mean() - ys[k][parts[1][k]].mean() if weight[k] else float("nan") for k in funds]
                ask = compare("mean", "mean_luck", means, of, ys)
                if xs:
                    compare("rank_correlation", "luck", [a - b for a, b in zip(*related)],
                            [k for k in of if effects[k] is not None], effects)
                blocks.append((block, gap, ask, sum(bool(use[k].any()) for k in of), o.horizon))
    _check_tried(bars, len(asks), 'outcomes or periods, or for pool="only"')
    _by_luck([ask for *_, ask, _factor in asks], bars)
    for row, name, ask, factor in asks:
        row[name] = (_short if name == "mean_luck" else _r)(ask.luck * factor)
    for block, gap, ask, there, horizon in blocks:
        worth = float("nan") if ask is None else ask.funds
        for row in block:
            row["independent"] = _in_pool(worth, there, row["bars"], horizon)
            row["note"] = _few(row["independent"], spells=row["spells"] * worth / there if there and np.isfinite(worth) else None)
        gap["note"] = None if ask is None else _few(float("inf"), ask.swings)
        gap["mean"] = _short(gap.get("mean", float("nan")))
    return _finish("states", rows, index, len(asks), ("bars", "independent", "spells", "mean", "above_zero", "mean_luck",
                                                      *(("rank_correlation", "luck") if tables else ())), 3)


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
    if len(wanted) > bars.most:
        raise ValueError(f"that is {len(wanted)} outcomes; at most {bars.most} are computed in one call")
    labels = [n[:MAX_NAME] for n in _later.names(wanted)]
    if len(set(labels)) < len(labels):
        raise ValueError("two of the outcomes would have the same name; ask for them in separate calls")
    series = [np.where(np.isfinite(b), b, np.nan) for b in (_later.baseline(bars.market, bars.count, o) for o in wanted)]
    if len(wanted) == 1:
        return pd.Series(series[0], index=bars.days, name=labels[0])
    return pd.DataFrame(dict(zip(labels, series)), index=bars.days)


def _first(bars: _Bars, call: str, pairs, asked: int, periods: int) -> list[tuple[int, int]]:
    """As many of the `asked` pairs as one call may compare, from the first on; the rest are never made."""
    most = bars.most // _count(periods)
    if asked > most:
        _not_made.append({"call": call, "made": most * int(periods), "asked": asked * int(periods)})
    return list(_islice(pairs, most))


def _relate(bars: _Bars, values: list[_Column], outcomes: list[_Column], pairs: list[tuple[int, int]],
            periods: int, beyond: list[list[np.ndarray]] | None = None) -> list[dict]:
    """Rank correlations of the pairs, period by period, with what luck would give for the best. `beyond`:
    for each outcome the columns to take out of both first. Luck then slides what is left of the values
    against what is left of the outcomes."""
    stretches = bars.stretches(periods, [v.x for v in values] + [y.x for y in outcomes])
    tried = len(pairs) * len(stretches)
    rows, asks = [], []
    for period, inside in stretches:
        cut = inside if period else None
        xs = [v.x if cut is None else np.where(cut, v.x, np.nan) for v in values]
        ys = [y.x if cut is None else np.where(cut, y.x, np.nan) for y in outcomes]
        kept: dict = {}
        for i, j in pairs:
            usable = np.isfinite(xs[i]) & np.isfinite(ys[j])
            if beyond:
                usable = np.all([usable, *(np.isfinite(c) for c in beyond[j])], axis=0)
                x, y, plain = _left(xs[i], ys[j], beyond[j], usable, kept)
                asks.append(_Ask(x, y))
                figures = {"rank_correlation": plain, "partial_rank_correlation": _later.ranked_together(x[usable], y[usable])}
            else:
                asks.append(_Ask(xs[i], ys[j], ranks=True))
                figures = {"rank_correlation": _later.spearman(xs[i][usable], ys[j][usable])}
            rows.append({"value": values[i].name, "place": i, "period": period, "outcome": outcomes[j].name,
                         **figures, **_cases(bars, usable, outcomes[j].span)})
    _by_luck(asks, bars)
    for row, ask, (_i, j) in zip(rows, asks, pairs * len(stretches)):
        row.update(luck=ask.luck, tried=tried, note=_note(row, outcomes[j].span, ask.swings))
    return rows


def _judged(row: dict) -> float:
    """The figure that the order of the rows and `luck` are for: the partial one where there is one."""
    return row.get("partial_rank_correlation", row["rank_correlation"])


def _show(call: str, rows: list[dict]) -> pd.DataFrame:
    """The rows of a value and an outcome in all periods are read together, and are as strong as the average
    of the periods: a relationship that turns round is weak."""
    together: dict = {}
    for k, r in enumerate(rows):
        together.setdefault((r["value"], r.pop("place", None), r["outcome"]), []).append(k)      # two settings may share a name
    strength = [0.0] * len(rows)
    for of in together.values():
        known = [(_judged(rows[k]), rows[k].get("bars", rows[k].get("days"))) for k in of if np.isfinite(_judged(rows[k]))]
        for k in of if known else ():
            strength[k] = abs(sum(r * n for r, n in known) / sum(n for _r, n in known))
    names = [r.pop("value") for r in rows]
    for r in rows:
        r["luck"] = _r(r["luck"])
    return _table(call, rows, names, list(together.values()), strength)


@_offer("rank correlation of every value with every outcome, strongest first (the first `rows`). same_fund=True sets "
        "each column of a frame only against outcomes of the fund, or of the pair, it is named after. beyond "
        "asks what a value tells you that something simpler does not tell you already. Name the simpler thing: \"baseline\" (the "
        "engine's own simple predictor of that outcome, as in test_signal), a Series, a DataFrame, or a dict of names to "
        "these. The table then also has partial_rank_correlation, what is left of the relationship once the simpler thing is "
        "accounted for: near 0, the value adds little to it. The order of the rows and luck are then for that figure")
def screen(data, values, outcome, same_fund=False, periods=1, rows=40, pool=False, beyond=None):
    bars = _Bars(data)
    if isinstance(rows, bool) or not isinstance(rows, (int, np.integer)) or rows < 1:
        raise ValueError("rows must be a whole number of 1 or more")
    groups, pools = _together(bars, outcome, pool)
    if groups:
        return _strongest(_relate_groups(bars, values, groups, periods, beyond), periods, rows)
    if pools:
        return _strongest(_relate_pools(bars, values, pools, periods, pool == "only", beyond), periods, rows,
                          [o.name for o in pools])
    values, outcomes = _values(bars, values), _outcomes(bars, outcome)
    pairs = _same_fund(values, outcomes) if same_fund else [(i, j) for i in range(len(values)) for j in range(len(outcomes))]
    first = _first(bars, "screen", pairs, len(pairs), periods)
    return _strongest(_relate(bars, values, outcomes, first, periods, _beyond_each(bars, beyond, outcomes, first, same_fund)),
                      periods, rows)


def _same_fund(values: list[_Column], outcomes: list[_Column]) -> list[tuple[int, int]]:
    """Each value with the outcomes of the fund, or of the pair, that it is named after."""
    names, two = [v.name if v.fund is None else v.fund for v in values], [y.fund for y in outcomes if y.of and y.fund != y.of.symbol]
    missing, other = ([n for n in dict.fromkeys(a) if n not in b] for a, b in ((two, names), (names, [y.fund for y in outcomes])))
    if two and (missing or other):
        said = [f"{what}: {', '.join(n[:3])}" for what, n in (("missing", missing), ("the name of no pair", other)) if n]
        raise ValueError(f"with pairs same_fund needs one column for each pair, named after its two funds in the order given, "
                         f"such as {two[0]!r}; {'; '.join(said)}")
    pairs = [(i, j) for i, name in enumerate(names) for j, y in enumerate(outcomes) if name == y.fund]
    if not pairs:
        raise ValueError("same_fund needs values as a DataFrame with a column per fund, and outcomes of those funds")
    return pairs


def _strongest(found: list[dict], periods: int, rows: int, pools: list[str] = ()) -> pd.DataFrame:
    """The table of a screen. The lines of pools come first; those of single funds follow, value by
    value in the same order and fund by fund."""
    if periods == 1:
        first = sorted((r for r in found if not pools or r["outcome"] in pools),
                       key=lambda r: -abs(_judged(r)) if np.isfinite(_judged(r)) else 1.0)
        place = {r["value"]: k for k, r in reversed(list(enumerate(first)))}
        others = [r for r in found if pools and r["outcome"] not in pools]
        found = (first + sorted(others, key=lambda r: place[r["value"]]))[:int(rows)]
    return _show("screen", found)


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
def levels(data, values, outcome, levels, periods=1, pool=False):
    bars = _Bars(data)

    def each(names):
        if len(names) > MAX_LEVELLED:
            raise ValueError(f"levels takes one, two or three values; {len(names)} were given")
        return [levels.get(name) if isinstance(levels, dict) else levels for name in names]

    groups, pools = _together(bars, outcome, pool)
    if groups or pools:
        tables = _tables(values)
        hows = each([name for name, _table_ in tables])
        return _level_groups(bars, tables, hows, groups, periods) if groups else \
            _level_pools(bars, tables, hows, pools, periods, pool == "only")
    values, outcomes = _values(bars, values), _outcomes(bars, outcome)
    hows = each([v.name for v in values])
    stretches = bars.stretches(periods, [v.x for v in values] + [y.x for y in outcomes])
    # before anything is worked out: a large grid of a long history would not fit in memory
    cells = int(np.prod([_cut(np.empty(0), how)[1] for how in hows]))
    _check_tried(bars, cells * len(outcomes) * len(stretches), "levels, outcomes or periods")
    short = _shorter([v.name for v in values])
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
                index.append(_level_name(shape, c, short))
                if 0 < share < 1:
                    asks.append(ask)
            row = {"period": period, "outcome": y.name if len(outcomes) > 1 else None}
            rows.append(({**row, **_cases(bars, usable, y.span), **_figures(here)}, y.span, None, None))
            index.append("all")
    _by_luck(asks, bars)
    for row, span, ask, factor in rows:
        row["luck"] = float("nan") if ask is None else _short(ask.luck * factor)
        row["tried"] = len(asks)
        row["note"] = _note(row, span, float("inf") if ask is None else ask.swings)
    blocks = _in_blocks(rows, cells + 1)
    strength = [_strength((rows[k][0]["mean"] - rows[block[-1]][0]["mean"], rows[k][0]["luck"])) for block in blocks for k in block]
    return _table("levels", [r for r, *_ in rows], index, blocks, strength, whole=False)


@_offer("the outcome in the rows inside and outside (of a state, True or False per bar), difference, and luck (how large "
        "that difference may be); spells counts separate stretches. With a value, also its rank_correlation with the "
        "outcome inside and outside")
def states(data, state, outcome, value=None, periods=1, pool=False):
    bars = _Bars(data)
    groups, pools = _together(bars, outcome, pool)
    if groups:
        return _state_groups(bars, state, groups, value, periods)
    if pools:
        return _state_pools(bars, state, pools, value, periods, pool == "only")
    outcomes = _outcomes(bars, outcome)
    flag = _condition(bars.column(state, "state"))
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
    tried = _check_tried(bars, len(asks), "outcomes or periods")
    _by_luck(asks, bars)
    for row, name, ask, factor, shown in later_rows:
        row[name] = shown(ask.luck * factor)
        if ask.swings < FEW_SWINGS:
            row["note"] = "few swings"
    for row in rows:
        row["tried"] = tried
    columns = [c for c in ("period", "outcome", "bars", "sessions", "spells", "mean", "median", "spread", "above_zero",
                           "rank_correlation", "tried", "note") if any(c in r for r in rows)]
    blocks = _in_blocks(rows, 4)
    strength = [_strength(*((rows[b[2]].get(c), rows[b[3]].get(c)) for c in ("mean", "rank_correlation"))) for b in blocks for _k in b]
    return _table("states", [{c: r.get(c) for c in columns} for r in rows], index, blocks, strength)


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
    flag = _condition(bars.column(event, "event"), "event")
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
    tried = _check_tried(bars, len(asks), "periods")
    _by_luck(asks, bars)
    for row, ask, factor in later_rows:
        row["luck"] = _short(ask.luck * factor)
    for row in rows:
        row["tried"] = tried
        row["note"] = "few events" if row["events"] < FEW_SPELLS else None
    return _table("path", rows, index, _in_blocks(rows, len(steps)), [_strength((r["difference"], r["luck"])) for r in rows])


@_offer("rank correlation of the outcome with the value as it was each of `lags` bars earlier; a lag below 0 takes the "
        "value from that many bars later instead; beyond as in screen")
def lags(data, value, outcome, lags, periods=1, beyond=None):
    bars = _Bars(data)
    values, outcomes = _values(bars, value, "value"), _outcomes(bars, outcome)
    if not isinstance(lags, (list, tuple, range)) or not len(lags) or any(
            isinstance(k, bool) or not isinstance(k, (int, np.integer)) or abs(k) >= bars.count for k in lags):
        raise ValueError("lags must be a list of whole numbers of bars, such as [0, 1, 2]")
    if len(values) > 1:
        raise ValueError("lags takes one value at a time")
    lags = list(dict.fromkeys(lags))
    pairs = _first(bars, "lags", ((i, j) for j in range(len(outcomes)) for i in range(len(lags))),
                   len(lags) * len(outcomes), periods)
    moved = [_Column(f"lag {k}", pd.Series(values[0].x).shift(int(k)).to_numpy()) for k in lags[:len(pairs)]]
    return _show("lags", _relate(bars, moved, outcomes, pairs, periods, _beyond_each(bars, beyond, outcomes, pairs, False)))


@_offer("rank correlation of the outcome with calculate(setting) for each of `settings`, in the order given; a setting "
        "may be a tuple, passed as several arguments; beyond as in screen")
def nearby(data, calculate, settings, outcome, periods=1, beyond=None):
    bars = _Bars(data)
    if not callable(calculate):
        raise TypeError("calculate must be a function of one setting that returns a Series, such as lambda n: "
                        "ta.sma(x, n)")
    if not isinstance(settings, (list, tuple, range)) or not len(settings):
        raise ValueError("settings must be a list of settings to try, such as [18, 20, 22]")
    outcomes = _outcomes(bars, outcome)
    pairs = _first(bars, "nearby", ((i, j) for j in range(len(outcomes)) for i in range(len(settings))),
                   len(settings) * len(outcomes), periods)
    values = [_Column(str(s)[:MAX_NAME], bars.column(calculate(*s) if isinstance(s, tuple) else calculate(s),
                                                     "what calculate returns")) for s in settings[:len(pairs)]]
    return _show("nearby", _relate(bars, values, outcomes, pairs, periods, _beyond_each(bars, beyond, outcomes, pairs, False)))
