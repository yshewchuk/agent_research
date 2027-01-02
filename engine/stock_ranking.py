"""Putting single stocks in order: what a score is worth. In words, in docs/stock-ranking.md.

A finder's select(s) and score(s) give one number per day and member of the year's sample. The sandbox
sees shuffled columns without names (engine/sandbox/stock_groups.py). Here, in the engine, the columns
get their IDs back and each score is set against what the stock did later. Nothing below returns a
stock, and no array with one column per stock leaves the engine's memory except the small copy that
tells two signals apart (`order`).

A day is one observation, as for a group of funds (engine/groups.py): the rank correlation across the
stocks that take part, and its mean over the days that count.

One calendar year of days is measured at a time, with the year before for what a stock usually does and
the sessions after for what it did next.

The best stocks by a score, and all that took part, can also be read as a series of one daily return (`DailyReturns`).
Such a series is defined like that of a stock group and worked out again in the same places (engine/stock_groups.py).
"""
from __future__ import annotations

import secrets
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .groups import _mean, daily_correlations, daily_terms, date_range
from .lookahead import choose_cutoffs, test_bands
from .measure import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, MIN_BLOCK, MIN_PERIOD_BARS, _sign, period_labels, windows_apart
from .runner import OUTPUT_LIMIT
from .sandbox.later import centred_ranks
from .sandbox.stock_groups import SCORES, Program
from .stock_files import index_of, read_year
from .stock_groups import TOO_LONG, GroupError, Panels
from .stock_table import DATASET
from .stops import is_limit, stopped
from .storage import Unreachable
from .util import canonical_json, sha256_hex

KINDS = ("return", "volatility", "volume")
HORIZONS = (3, 5, 10, 20, 40, 60)
OUTCOMES = tuple(f"{kind}_{h}" for kind in KINDS for h in HORIZONS)
BEST = (5, 10, 20, 30)
PICKS = BEST[-1]
SERIES = (*(f"best_{k}" for k in BEST), "all")       # whose daily return can be read
TOP = 10                                 # the best single picks whose share of the gain is given
YEAR = 252
LEVELS = (1, 2, 5, 10, 20, 40, 100, 250) # a stock's own past volatility or volume is taken over each of these
RANGES = (1, 5, 20, 100)                 # and its volatility also from each day's high and low, over these
TRADED = 20                              # sessions behind the floor on traded value
FALL = 63                                # sessions over which a stock that vanished had lost more than half
FEW = 60                                 # fewer sessions than this say nothing of how far a stock moves with the market
QUIET = 0.01                             # volatility a year below which one is as quiet as another

# config/research.yaml, `stock_ranking`: who takes part, and what a holder of a fallen stock that vanishes loses on top
RULES = {"least_close": 5.0, "least_traded_value": 2_000_000.0, "least_stocks": 50, "vanished_loss": 0.30}

BLOCK = "single_stocks"                  # of config/assignment_sets.yaml: only a session whose assignment holds it is offered any of this

COLUMNS = ("stock_id", "date", "known_date", "return_flagged", "high", "low", "close", "volume", "traded_value", "close_return",
           "intraday_return", "overnight_return", "dividend")


def check_rules(given) -> dict:
    """The rules in `given` over RULES, or none where it is off. Raises ValueError with every problem in it."""
    if given is None or given is False:
        return {}
    if given is True:
        given = {}
    if not isinstance(given, dict):
        raise ValueError("stock_ranking must be true or false, or hold its settings as `name: value` lines")
    problems = [f"stock_ranking has no setting {k}" for k in given if k not in RULES]
    ranges = {"least_close": (0, None), "least_traded_value": (0, None), "least_stocks": (PICKS, None), "vanished_loss": (0, 1)}
    for name, (low, high) in ranges.items():
        v = given.get(name, RULES[name])
        kinds = int if name == "least_stocks" else (int, float)
        if isinstance(v, bool) or not isinstance(v, kinds) or not v >= low or (high is not None and v > high) or v == float("inf"):
            problems.append(f"stock_ranking.{name} must be a number {f'of {low} or more' if high is None else f'from {low} to {high}'}"
                            f", not {v!r}")
    if problems:
        raise ValueError("; ".join(problems))
    return {name: type(default)(given.get(name, default)) for name, default in RULES.items()}


def available(storage, index: dict, cap: str) -> bool:
    """Whether the stock table reaches back before this day and was built with dividends."""
    files = [e for e in index["files"] if e["dataset"] == DATASET and e["date_min"] <= cap and e["rows"]]
    return bool(files) and "dividend" in pq.read_schema(pa.BufferReader(read_year(storage, max(files, key=lambda e: e["partition"])))).names


def spec(outcome: str) -> tuple[str, int]:
    kind, _, h = outcome.rpartition("_")
    if outcome not in OUTCOMES:
        raise ValueError(f"no such outcome: {outcome}")
    return kind, int(h)


# ---------- the scores ----------

@dataclass
class Scores:
    """values[d, c]: the score on day d of the stock that column c holds in the block d lies in."""
    keys: np.ndarray
    values: np.ndarray
    blocks: list                          # (first day, day after the last, the ID of each column)
    last: int | None = None               # the last day with a stock on it

    def table(self, days: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(IDs, the scores of these days with one column for each ID)."""
        ids = np.unique(np.concatenate([b[2] for b in self.blocks])) if self.blocks else np.empty(0, np.uint64)
        out = np.full((len(days), len(ids)), np.nan)
        for start, end, mine in self.blocks:
            here = np.flatnonzero((days >= start) & (days < end))
            out[here[:, None], np.searchsorted(ids, mine)] = self.values[days[here], :len(mine)]
        return ids, out


def compute_scores(storage, index_sha256, runner, tag, keys, code, edges) -> tuple[Scores, dict]:
    """Run select and score over these sessions, and the record of their look-ahead check, whose cut-offs are drawn from
    the bands between `edges` (engine/lookahead.py). Raises GroupError, which quotes nothing."""
    try:
        index = index_of(storage, index_sha256)
        panels = Panels(storage, index, keys, Program(code, SCORES))
        seed = secrets.randbits(63)
        cuts = choose_cutoffs(len(keys), seed, edges)
        result = runner.stock_group(code, SCORES, 0, panels, len(keys), cuts, tag)
        if not result.ok and result.error["type"] == OUTPUT_LIMIT:
            raise GroupError(f"{OUTPUT_LIMIT}: {TOO_LONG} ({result.error['message']})", too_long=True)
        if not result.ok or panels.last is None:
            raise GroupError(result.error["type"] if is_limit(result.error) else None)
        # a table for each year. The runner has checked that each is a plain one of 64-bit floats of exactly its days and columns
        values = np.full((len(keys), max(len(ids) for _, _, ids in panels.columns)), np.nan)
        for (start, end, ids), table in zip(panels.columns, result.arrays.values(), strict=True):
            if np.isinf(table).any():
                raise GroupError()
            values[start:end, :len(ids)] = table
        return Scores(keys, values, panels.columns, panels.last), {"seed": seed, "cutoffs": cuts}
    except (Unreachable, GroupError):
        raise
    except Exception as exc:
        raise GroupError(stopped(exc)) from None


# ---------- the stocks' own rows ----------

class _Years:
    """The rows of the stocks that were ever scored, a calendar year at a time, up to the last session."""

    def __init__(self, storage, index, keys, ids):
        self.storage, self.keys, self.ids, self.held = storage, keys, ids, {}
        self.entries = {int(e["partition"].removeprefix("year=")): e for e in index["files"] if e["dataset"] == DATASET}
        self.year = keys.astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970

    def _load(self, year):
        entry = self.entries.get(year)
        if entry is None:
            return None
        raw = read_year(self.storage, entry)
        days, wanted, batches = pa.array(self.keys.astype("datetime64[D]")), pa.array(self.ids), []
        for batch in pq.ParquetFile(pa.BufferReader(raw)).iter_batches(columns=list(COLUMNS), use_threads=False):
            batches.append(batch.filter(pc.and_(pc.is_in(batch["stock_id"], wanted), pc.is_in(batch["date"], days))))
        rows = pa.Table.from_batches(batches)
        out = {name: rows[name].to_numpy() for name in COLUMNS}
        late = out.pop("known_date") > out["date"]
        out["traded_value"] = np.where(late, np.nan, out["traded_value"])       # what was not known cannot let a stock in
        out["day"] = np.searchsorted(self.keys, out.pop("date").astype("datetime64[D]").astype(np.int64))
        out["stock"] = np.searchsorted(self.ids, out.pop("stock_id"))
        return out

    def rows(self, first, last, year, ids):
        """{column: days first..last by these stocks}, and the last session each was seen in through `year` + 1."""
        self.held = {y: r for y, r in self.held.items() if y >= self.year[first]}
        for y in range(self.year[first], year + 2):
            if y not in self.held and y <= self.year[-1]:
                self.held[y] = self._load(y)
        place = np.full(len(self.ids), -1)
        place[np.searchsorted(self.ids, ids)] = np.arange(len(ids))
        shape = (last - first, len(ids))
        out = {name: np.full(shape, np.nan) for name in COLUMNS[4:]}
        out["present"], out["flagged"] = np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool)
        seen = np.full(len(ids), -1)
        for held in filter(None, self.held.values()):
            column = place[held["stock"]]
            mine = column >= 0
            np.maximum.at(seen, column[mine], held["day"][mine])
            use = mine & (held["day"] >= first) & (held["day"] < last)
            at = held["day"][use] - first, column[use]
            for name in COLUMNS[4:]:
                out[name][at] = held[name][use]
            out["present"][at], out["flagged"][at] = True, held["return_flagged"][use]
        return out, seen


def _sums(x):
    """Sums of the rows before each place, so that rows a..b-1 add up to s[b] - s[a]."""
    return np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])


class _Block:
    """One year of days and everything about its stocks that an outcome is made of. Rows count from `first`."""

    def __init__(self, years: _Years, start, end, ids, member, longest):
        self.first, last = max(0, start - YEAR), min(len(years.keys), end + longest + 1)
        rows, seen = years.rows(self.first, last, years.year[start], ids)
        self.t = np.arange(start, end) - self.first
        self.seen = seen - self.first
        self.present, self.rows, self.member = rows["present"], rows, member
        with np.errstate(all="ignore"):
            change = rows["close_return"] + np.nan_to_num(rows["dividend"])
            self.sound = self.present & ~rows["flagged"] & np.isfinite(change)
            log = np.log(np.maximum(1.0 + change, 1e-9))
            self.close = np.log(rows["close"])
        self.change = np.where(self.sound, change, 0.0)
        # a return the source cannot vouch for is no part of a stock's past
        self.log = np.where(self.sound, log, 0.0)
        self.moved, self.squares = _sums(self.log), _sums(self.log ** 2)
        self.count, self.broken = _sums(self.sound.astype(float)), _sums((self.present & ~self.sound).astype(float))

    def over(self, sums, a, b):
        """What rows a..b-1 add up to, for each day."""
        return sums[np.clip(b, 0, len(sums) - 1)] - sums[np.clip(a, 0, len(sums) - 1)]

    def volatility(self, a, b):
        """A year's volatility from the sound rows a..b-1, and how many there are."""
        n = self.over(self.count, a, b)
        with np.errstate(all="ignore"):
            var = (self.over(self.squares, a, b) - self.over(self.moved, a, b) ** 2 / n) / (n - 1)
        return np.sqrt(np.maximum(var, 0.0) * YEAR), n

    def shares(self):
        """Sums of each day's volume in shares of one day: the change in close that is not a return is a split."""
        if not hasattr(self, "_shares"):
            at = np.maximum.accumulate(np.where(np.isfinite(self.close), np.arange(len(self.close))[:, None], -1), axis=0)
            before = np.concatenate([np.full((1, at.shape[1]), -1), at[:-1]])
            previous = np.where(before >= 0, np.take_along_axis(self.close, np.maximum(before, 0), axis=0), np.nan)
            with np.errstate(all="ignore"):
                split = np.log1p(self.rows["close_return"]) - (self.close - previous)
            split = np.where(np.isfinite(split) & (np.abs(split) > 0.01), split, 0.0)
            with np.errstate(all="ignore"):
                volume = np.where(self.sound, self.rows["volume"] * np.exp(-np.cumsum(split, axis=0)), 0.0)
            self._shares = _sums(np.nan_to_num(volume))
        return self._shares

    def ranges(self, a, b):
        """The size of a day's move from low to high, over the sound rows a..b-1."""
        if not hasattr(self, "_ranges"):
            with np.errstate(all="ignore"):
                size = np.log(self.rows["high"] / self.rows["low"]) ** 2
            self._ranges = _sums(np.where(self.sound & np.isfinite(size), size, 0.0))
        with np.errstate(all="ignore"):
            return np.sqrt(self.over(self._ranges, a, b) / self.over(self.count, a, b) * YEAR), self.over(self.count, a, b)

    def volume(self, a, b):
        n = self.over(self.count, a, b)
        with np.errstate(all="ignore"):
            return self.over(self.shares(), a, b) / n, n

    def eligible(self, rules):
        """Members priced and traded enough, by what was known at each close."""
        enough = _sums((np.nan_to_num(self.rows["traded_value"]) >= rules["least_traded_value"]).astype(float))
        often = self.over(enough, self.t + 1 - TRADED, self.t + 1) > TRADED / 2
        return self.member & often & (np.nan_to_num(self.rows["close"])[self.t] >= rules["least_close"])

    def market(self):
        """(how far each stock moves when the average of the year's sample moves by one, its usual volatility), both
        from the last year's sessions. An estimate is pulled towards 1 by as much as the day's estimates differ by
        chance alone: a score that favours stocks with large swings would otherwise also pick those whose movement
        with the market is overrated. One that has too few sessions moves like the average."""
        average = (self.change.sum(axis=1) / np.maximum(self.sound.sum(axis=1), 1))[:, None]
        m = np.where(self.sound, average, 0.0)
        a, b = self.t + 1 - YEAR, self.t + 1
        count = self.over(self.count, a, b)
        x, y, xy, xx, yy = (self.over(_sums(v), a, b) for v in (m, self.change, m * self.change, m * m, self.change ** 2))
        few = count < FEW
        with np.errstate(all="ignore"):
            own = xx - x * x / count
            beta = (xy - x * y / count) / own
            chance = (yy - y * y / count - beta ** 2 * own) / (count - 2) / own
            few |= ~np.isfinite(beta) | ~np.isfinite(chance)
            far = _mean_of(np.where(few, 0.0, (beta - 1) ** 2), ~few)
            pulled = np.clip(1 - _mean_of(np.where(few, 0.0, chance), ~few) / far, 0, 1)[:, None]
        volatility, _ = self.volatility(a, b)
        return np.where(few, 1.0, 1 + pulled * (beta - 1)), np.where(few, np.nan, volatility)


def _returns(block: _Block, h: int, loss: float):
    """Each day's return from the next open over h sessions, and who has none and why."""
    a, b = block.t + 1, block.t + h + 1
    inside = (b < len(block.present))[:, None]                      # the window ends within the data
    a, b = np.minimum(a, len(block.present) - 1), np.minimum(b, len(block.present) - 1)
    rows = block.rows
    opened = block.present[a] & np.isfinite(rows["intraday_return"][a])
    broken = block.over(block.broken, a, b + 1) > 0
    with np.errstate(all="ignore"):
        last = np.where(block.present[b], np.log(np.maximum(1 + rows["overnight_return"][b] + np.nan_to_num(rows["dividend"][b]), 1e-9)), 0.0)
        log = np.log(np.maximum(1 + rows["intraday_return"][a], 1e-9)) + block.over(block.moved, a + 1, b) + last
    gone = opened & (block.seen >= a[:, None]) & (block.seen < b[:, None])
    end = np.clip(block.seen, 0, len(block.present) - 1)
    at = np.arange(len(end))
    fell = block.moved[end + 1, at] - block.moved[np.maximum(end + 1 - FALL, 0), at] < np.log(0.5)
    value = np.exp(log) * np.where(gone & fell, 1 - loss, 1.0) - 1
    value = np.where(inside & opened & ~broken & np.isfinite(value), value, np.nan)
    return value, {"flagged": inside & opened & broken, "not_traded_next_day": inside & ~opened,
                   "vanished": np.isfinite(value) & gone, "vanished_after_a_fall": np.isfinite(value) & gone & fell}


def _beyond_own_past(block: _Block, kind: str, h: int, part):
    """The logarithm of each stock's later volatility or volume less what its own past leads one to expect: a straight-line
    fit, across that day's stocks, on the logarithms of its own levels over LEVELS sessions, for volatility also from RANGES."""
    measure, least, past = block.volume, 1.0, [(block.volume, n) for n in LEVELS]
    if kind == "volatility":
        measure, least = block.volatility, QUIET
        past = [(measure, n) for n in LEVELS if n > 1] + [(block.ranges, n) for n in RANGES]
    t = block.t
    later, n = measure(t + 1, t + h + 1)
    inside = (t + h < len(block.present))[:, None]
    have = inside & (n == h)
    levels = []
    with np.errstate(all="ignore"):
        for level, length in past:
            x, known = level(t + 1 - length, t + 1)
            levels.append(np.where(known >= (min(length, 2 * TRADED) + 1) // 2, np.log(np.maximum(x, least)), np.nan))
        y = np.where(have, np.log(np.maximum(later, least)), np.nan)
    known = np.all([np.isfinite(x) for x in levels], axis=0)
    use = part & np.isfinite(y) & known
    each = np.maximum(use.sum(axis=1, keepdims=True), 1)

    def centred(x):
        x = np.where(use, x, 0.0)
        return np.where(use, x - x.sum(axis=1, keepdims=True) / each, 0.0)

    x, y = np.stack([centred(v) for v in levels], axis=2), centred(y)
    turned = x.transpose(0, 2, 1)
    slopes = np.linalg.pinv(turned @ x, rcond=1e-10, hermitian=True) @ (turned @ y[:, :, None])
    left = np.where(use, y - (x @ slopes)[:, :, 0], np.nan)
    return left, {"rows_missing_or_flagged": inside & ~have, "too_short_a_past": have & ~known}


# ---------- the daily return of the best stocks ----------

class DailyReturns:
    """What the stocks at the top earned each day, and all that took part: one number a day for each of SERIES and each
    number of sessions in `held`, known at that day's close.

    The stocks picked by a day's scores are bought in equal parts at the next open and sold at the open `h` sessions
    later, as in `_returns`. So the picks of up to `h` days are in hand side by side, and a day's number is the mean of what
    each of these gained from the close before (the newest from its open, and the oldest up to its last one). A day without
    picks in hand has none.

    `_returns` may look ahead, and this may not. Only the first day itself leaves a pick out: a stock that does not
    trade at its open, or whose return that day is doubtful. A doubtful return later counts as no change. A stock that had lost more than
    half and is not seen on a day is worth `vanished_loss` less from then on, and its last price again if it comes back."""

    def __init__(self, days: int, held, rules: dict):
        self.held, self.rules = sorted(set(held)), rules
        self.total, self.parts = ({h: np.zeros((days, len(SERIES))) for h in self.held} for _ in range(2))

    def table(self, h: int) -> np.ndarray:
        """Days by SERIES."""
        with np.errstate(all="ignore"):
            return np.where(self.parts[h] > 0, self.total[h] / self.parts[h], np.nan)

    def add(self, block: _Block, start: int, score, part) -> None:
        rows, t, size = block.rows, int(block.t[0]), len(block.present)
        n = min(len(score), size - t - 1)                            # the days with a next one
        if n <= 0:
            return
        opened = block.sound & np.isfinite(rows["intraday_return"])
        bought = part[:n] & np.isfinite(score[:n]) & opened[t + 1:t + 1 + n]
        bought &= bought.sum(axis=1, keepdims=True) >= self.rules["least_stocks"]
        count = bought.sum(axis=1)
        if not count.any():
            return                                                   # also where the year has fewer stocks than PICKS
        picks = np.argsort(np.where(bought, -score[:n], np.inf), axis=1, kind="stable")[:, :PICKS]

        with np.errstate(all="ignore"):
            first = np.where(opened, 1 + rows["intraday_return"], 1.0)
            last = 1 + rows["overnight_return"] + np.nan_to_num(rows["dividend"])
        last = np.where(block.sound & np.isfinite(last), last, 1.0)
        grown, worth_if_gone = np.exp(block.log), self._worth_if_gone(block)

        def value(worth, m):
            best = np.cumsum(np.take_along_axis(worth, picks[:m], axis=1), axis=1)[:, np.array(BEST) - 1] / BEST
            return np.column_stack([best, worth.sum(axis=1) / np.maximum(count[:m], 1)])

        worth, before = bought.astype(float), np.ones((n, len(SERIES)))
        for j in range(1, self.held[-1] + 2):
            m = min(n, size - t - j)
            if m <= 0:
                break
            now, which = slice(t + j, t + j + m), np.flatnonzero(count[:m])
            if j - 1 in self.held:                                   # sold at this open
                sold = value(worth[:m] * last[now] * worth_if_gone[now], m)
                self._take(j - 1, start + j + which, before[which], sold[which])
            worth[:m] *= (first if j == 1 else grown)[now]
            after = np.where(before[:m] > 0, value(worth[:m] * worth_if_gone[now], m), 0.0)
            for h in self.held:
                if j <= h:
                    self._take(h, start + j + which, before[which], after[which])
            before[:m] = after

    def _take(self, h, days, before, after):
        """Picks that are worth nothing any more have lost it all once, and are in hand no longer."""
        there = before > 0
        self.total[h][days] += np.divide(after, before, out=np.ones_like(before), where=there) - 1
        self.parts[h][days] += there

    def _worth_if_gone(self, block):
        """1, or what is left of the last price on a day that a fallen stock is not seen."""
        rows = np.arange(len(block.present))
        fell = block.moved[rows + 1] - block.moved[np.maximum(rows + 1 - FALL, 0)] < np.log(0.5)
        seen = np.maximum.accumulate(np.where(block.present, rows[:, None], 0), axis=0)
        return np.where(~block.present & np.take_along_axis(fell, seen, axis=0), 1 - self.rules["vanished_loss"], 1.0)


def score_name(code: str, rules: dict) -> str:
    return "SG." + sha256_hex(canonical_json({"code": code, "rules": rules}))[:20].upper()


def series_name(definition: dict) -> str:
    return f"{score_name(definition['code'], definition['rules'])}.{definition['sessions_held']}.{definition['stocks']}"


def daily_return(storage, index_sha256, runner, tag, keys, definition, bands) -> tuple[np.ndarray, int | None, dict]:
    """(one series worked out again from its definition, the last day with a stock on it, the record of its look-ahead check)."""
    scores, screen = compute_scores(storage, index_sha256, runner, tag, keys, definition["code"], test_bands(bands))
    index, h = index_of(storage, index_sha256), definition["sessions_held"]
    daily = DailyReturns(len(keys), [h], definition["rules"])
    for start, _, _, score, block, part in _blocks(storage, index, scores, definition["rules"], h):
        daily.add(block, start, score, part)
        del block                                                    # before the next year is read
    return daily.table(h)[:, SERIES.index(definition["stocks"])], scores.last, screen


# ---------- one day's figures ----------

def _mean_of(x, which):
    n = which.sum(axis=1)
    with np.errstate(all="ignore"):
        return np.where(which, x, 0.0).sum(axis=1) / n


def _correlation(x, y, least):
    terms, counts = daily_terms(x, y, least)
    return np.where(counts, terms.sum(axis=1), np.nan)


class _Days:
    """What each day gave, for one outcome."""

    def __init__(self, n, returns):
        names = ["rho", *(["plain_rho", "best_fifth_plain", "best_30_plain"] if returns else [])]
        self.returns = returns
        self.one = {k: np.full(n, np.nan) for k in (*names, "volatility_best", "volatility_rest", "moves_best", "moves_rest")}
        self.stocks = np.zeros(n)
        self.fifths, self.best = np.full((n, 5), np.nan), np.full((n, len(BEST)), np.nan)
        self.ids, self.gains = np.zeros((n, PICKS), np.uint64), np.full((n, PICKS), np.nan)
        self.left_out: dict[str, np.ndarray] = {}

    def add(self, start, end, ids, score, outcome, part, left_out, beta, volatility, least):
        days = slice(start, end)
        use = part & np.isfinite(outcome)
        for name, which in left_out.items():
            self.left_out.setdefault(name, np.zeros(len(self.stocks)))[days] = (which & part).sum(axis=1)
        enough = use.sum(axis=1) >= least
        self.stocks[days] = use.sum(axis=1)
        x, y = np.where(use & enough[:, None], score, np.nan), np.where(use, outcome, 0.0)
        use = np.isfinite(x)
        rho = _correlation(x, np.where(use, y, np.nan), least)
        counts = np.isfinite(rho)
        where = np.flatnonzero(counts) + start
        if not len(where):
            return
        x, y, use, beta, volatility = x[counts], y[counts], use[counts], beta[counts], volatility[counts]
        self.one["rho"][where] = rho[counts]
        everyone = _mean_of(y, use)
        over = y - everyone[:, None]

        # from the highest score down; equal scores stand in the order of their IDs, which is no order at all
        order = np.argsort(np.where(use, -x, np.inf), axis=1, kind="stable")
        picks = order[:, :PICKS]
        gains = np.take_along_axis(over, picks, axis=1)
        self.ids[where], self.gains[where] = ids[picks], gains
        for i, k in enumerate(BEST):
            self.best[where, i] = gains[:, :k].mean(axis=1)

        size = use.sum(axis=1)[:, None]
        below = centred_ranks(x, use) + (size - 1) / 2.0                 # how many score lower, a tie counting half
        fifth = np.where(use, np.minimum(4, np.floor(5.0 * below / size)), -1)
        for i in range(5):
            self.fifths[where, i] = _mean_of(over, fifth == i)
        best, rest = fifth == 4, use & (fifth < 4)
        known = np.isfinite(volatility)
        for name, which in (("best", best), ("rest", rest)):
            self.one[f"volatility_{name}"][where] = _mean_of(volatility, which & known)
            self.one[f"moves_{name}"][where] = _mean_of(beta, which & known)
        if self.returns:
            plain = y - beta * everyone[:, None]
            self.one["plain_rho"][where] = _correlation(x, np.where(use, plain, np.nan), least)
            plain = plain - _mean_of(plain, use)[:, None]
            self.one["best_fifth_plain"][where] = _mean_of(plain, best)
            self.one["best_30_plain"][where] = np.take_along_axis(plain, picks, axis=1).mean(axis=1)


# ---------- all of it ----------

def _blocks(storage, index, scores: Scores, rules, longest, first=0):
    """Each year of days that ends after `first`: (its first day, the day after its last, the IDs, their scores, the
    stocks' own rows, who takes part). The columns stand in the order of the IDs."""
    years = _Years(storage, index, scores.keys, np.unique(np.concatenate([b[2] for b in scores.blocks])))
    for start, end, ids in scores.blocks:
        if end <= first:
            continue
        order = np.argsort(ids)
        ids, score = ids[order], scores.values[start:end, order]
        block = _Block(years, start, end, ids, np.isfinite(score), longest)
        yield start, end, ids, score, block, block.eligible(rules)
        del block


def measure(storage, index_sha256, scores: Scores, outcomes, rules, labels, calendar=True, when=None, first=0,
            seed: int = BOOTSTRAP_SEED, samples: int = BOOTSTRAP_SAMPLES, daily: DailyReturns | None = None) -> dict[str, dict]:
    """{outcome: its figures} for the days from `first` on. `when`: one value per session, 1 for the days that count, 0 for
    the others; a day without a value is in neither. `daily` is filled on the way, from the days of the same years."""
    index = index_of(storage, index_sha256)
    n, longest = len(scores.keys), max(spec(o)[1] for o in outcomes)
    days = {o: _Days(n, spec(o)[0] == "return") for o in outcomes}
    for start, end, ids, score, block, part in _blocks(storage, index, scores, rules, longest, first):
        if daily:
            daily.add(block, start, score, part)
        beta, volatility = block.market()
        for outcome in outcomes:
            kind, h = spec(outcome)
            value, left_out = _returns(block, h, rules["vanished_loss"]) if kind == "return" else _beyond_own_past(block, kind, h, part)
            days[outcome].add(start, end, ids, score, value, part, left_out, beta, volatility, rules["least_stocks"])
        del block
    seen = np.arange(n) >= first
    out = {}
    for outcome, each in days.items():
        h = spec(outcome)[1]
        chosen = seen if when is None else seen & (when == 1)
        out[outcome] = {"bars": int(seen.sum()), **_figures(each, chosen, h, labels, calendar, seed, samples)}
        if when is not None:
            out[outcome]["days_chosen"] = int(chosen.sum())
            out[outcome]["other_days"] = _figures(each, seen & (when == 0), h, labels, calendar, seed, samples)
    return out


def _share_of_best(gains, where, h):
    """Of the best 30's gain over all that took part, on days whose windows do not overlap, the part of the TOP best picks."""
    kept, free = [], -1
    for d in where:
        if d >= free:
            kept.append(d)
            free = d + h
    picks = gains[kept].ravel()
    total = float(picks.sum())
    return {"picks": len(picks), "share_of_gain": float(np.sort(picks)[-TOP:].sum() / total) if total > 0 and len(picks) >= TOP else None}


def _changed(ids, counted, where, gap):
    """The share of the best 30 that is no longer among them `gap` sessions later, over the days that count."""
    pairs = [d for d in where if d + gap < len(counted) and counted[d + gap]]
    if not pairs:
        return None
    return float(np.mean([1 - len(np.intersect1d(ids[d], ids[d + gap], assume_unique=True)) / PICKS for d in pairs]))


def _figures(each: _Days, chosen, h, labels, calendar, seed, samples) -> dict:
    def told(x):
        """Volatility and volume are measured in logarithms and told as how much more or less than expected."""
        return None if x is None else x if each.returns else float(np.expm1(x))

    def mean(x):
        x = x[counts]
        return _mean(x[np.isfinite(x)])

    def result(x):
        x = np.where(chosen, x, np.nan)
        return {"rank_correlation": _mean(x[np.isfinite(x)]), "rank_correlation_range_90": date_range(x, h, seed, samples)}

    counts = chosen & np.isfinite(each.one["rho"])
    counted = np.isfinite(each.one["rho"])
    where = np.flatnonzero(counts)
    out = {
        "usable_bars": len(where),
        "independent_observations": windows_apart(where, h),
        **result(each.one["rho"]),
        "fifths": [told(mean(each.fifths[:, i])) for i in range(5)],
        "best": {str(k): told(mean(each.best[:, i])) for i, k in enumerate(BEST)},
    }
    if each.returns:
        out["without_market"] = {**result(each.one["plain_rho"]), "best_fifth": mean(each.one["best_fifth_plain"]),
                                 "best_30": mean(each.one["best_30_plain"])}
    out["best_fifth_and_rest"] = {"usual_volatility": [mean(each.one[f"volatility_{k}"]) for k in ("best", "rest")],
                                  "moves_with_market": [mean(each.one[f"moves_{k}"]) for k in ("best", "rest")]}
    out["best_30_replaced"] = {"next_day": _changed(each.ids, counted, where, 1), "over_the_horizon": _changed(each.ids, counted, where, h)}
    if each.returns:
        out["ten_best_picks"] = _share_of_best(each.gains, where, h)
    periods, kind = period_labels(labels, calendar)
    periods, rows = np.array(periods, dtype=object), []
    for p in dict.fromkeys(periods[chosen]):
        inside = counts & (periods == p)
        enough = inside.sum() >= MIN_PERIOD_BARS
        row = {"period": p, "usable_bars": int(inside.sum()), "rank_correlation": float(each.one["rho"][inside].mean()) if enough else None}
        if each.returns:
            row["without_market"] = float(np.nanmean(each.one["plain_rho"][inside])) if enough else None
        rows.append({**row, "best_30": told(float(each.best[inside, -1].mean())) if enough else None})
    measured = [r for r in rows if r["rank_correlation"] is not None]
    sign = _sign(out["rank_correlation"])
    out["stability"] = {"period": kind, "periods": rows, "periods_measured": len(measured),
                        "periods_same_sign": sum(sign != 0 and _sign(r["rank_correlation"]) == sign for r in measured)}
    out["took_part"] = {"stocks_per_day": float(each.stocks[counts].mean()) if len(where) else None,
                        "days_not_counted": int((chosen & ~counted).sum()),
                        "stock_days": int(each.stocks[counts].sum()),
                        **{name: int(n[chosen].sum()) for name, n in each.left_out.items()}}
    return out


# ---------- whether two scores order the same stocks alike ----------

EVERY = 10                               # sessions from one compared day to the next
STEPS = 250                              # places a day's order is kept in
MISSING = 255
ORDER = {"order": 1, "every": EVERY, "steps": STEPS}


def order_shape(scores: Scores) -> tuple[int, int]:
    return len(range(0, len(scores.keys), EVERY)), len(np.unique(np.concatenate([b[2] for b in scores.blocks])))


def order(scores: Scores) -> np.ndarray:
    """Where a score puts each stock, lowest 0 to highest STEPS, on every tenth session: one column for each stock that was
    a member in these years, so two scores over the same sessions have the same columns."""
    _, x = scores.table(np.arange(0, len(scores.keys), EVERY))
    use = np.isfinite(x)
    others = np.maximum(use.sum(axis=1, keepdims=True) - 1, 1)
    return np.where(use, np.round(STEPS * (centred_ranks(x, use) / others + 0.5)), MISSING).astype(np.uint8)


def alike(mine: np.ndarray, other: np.ndarray, mine_when=None, other_when=None) -> dict:
    """The mean rank correlation of two orders over the days that count for both, and the share of each one's days these
    are. `..._when`: a score's `when` for every session."""
    def table(places, when):
        x = np.where(places == MISSING, np.nan, places.astype(float))
        return x if when is None else np.where((when[::EVERY] == 1)[:, None], x, np.nan)

    x, y = table(mine, mine_when), table(other, other_when)
    daily = daily_correlations(x, y, PICKS)
    one, two = (np.isfinite(v).sum(axis=1) >= PICKS for v in (x, y))
    both = int((one & two).sum())
    return {"rank_correlation": _mean(daily), "share_of_this": round(both / max(int(one.sum()), 1), 4),
            "share_of_other": round(both / max(int(two.sum()), 1), 4)}
