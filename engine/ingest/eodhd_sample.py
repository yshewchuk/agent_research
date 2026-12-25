"""A yearly sample of US common stocks from EODHD, failed companies included, with the daily
history and split list of every stock that was ever in it.

The members of a year are chosen from trading in the December before it and nothing later: the
most traded by value, and a draw by a hash of the code from the other stocks trading over a set
value a day. Both go by the median day of that December, counting a day without trading as 0, so a
few wrong prices cannot buy a place. A year is chosen once.

    1  every December exchange session of the years still to choose, whole market    100 calls each
    2  the two symbol lists                                                          1 call each
    3  the history of every common stock whose ticker was reused (`XYZ_old`), which
       the whole-market files leave out, with its split list                         2 calls each
    4  the split list of every other common stock that traded in those Decembers     1 call each
    5  the history of any stock whose place in the sample depends on whether
       EODHD adjusted its volume for a large later split                             1 call each
    6  the history of every member no second source confirms                         1 call each
    7  EODHD's list of exchanges, and the symbol lists of the others and of those
       in `extra_exchanges`, which EODHD serves without listing them                 1 call each
    8  for the stocks of step 6, the history of every stock with the same code
       (or the part of it before an ending) on another exchange                      1 call each
    9  the history of every remaining member                                         1 call each

Steps 5 to 8 are repeated while stocks are left out and others take their places. A history of the US
list (steps 3, 5, 6 and 9) is stored only with a split list fetched on the same UTC day, so a code
whose list is of an earlier day costs 1 call more: none for these steps when a run ends in one day.

Prices come as traded, while EODHD adjusts pre-split volume for most later splits and leaves others
as traded. Both this chooser and the market table (`eodhd_stocks.py`) decide each stock and split
with one shared rule (`eodhd_volume.py`), using later days solely to repair EODHD's volume
bookkeeping and never to judge the stock: nothing else about later days reaches the choice. The
rule reads a history, so it is applied to the December bars of that same history: the whole-market
files can have the volumes of a stock on another basis. Small ratios (under 3x) and undecided splits
take the safe side, which gives the smaller volume so a wrong basis never moves a stock up the
ranking. So does a verdict by which a stock trades more shares a day than any does. Parts of shares in
a December's volumes come before any verdict: they show that a reverse split was applied to them
(`_divided_by`). The whole-market files have them where a history is rounded (`_unrounded`). How many
stocks rank by the lower reading is in the report.

A company counts once, under its most traded code. Codes are one company's by issuer or name, and
also when they carry the same closes while the price moves (`_same_closes`): a renamed company can be
sent under its old and new code with volumes that differ. Of codes with the same closes and volumes
of the same order the one listed today is kept, so that a company has one code in every year.

Left out of the ranking, and listed with the reason in the manifest:
    - codes in the setting `leave_out`, which the owner has found not to be US stocks
    - units, warrants, rights and preferred shares that EODHD calls common stock (`other_paper`)
    - a stock without a usable split list; when that is more than a few, the year is refused, and
      the next run on a later day asks for them again
    - a stock with EODHD's placeholder price on most days (on fewer days, only those are dropped)
    - a stock whose price jumps by a large factor both up and down with no split to explain it. A
      jump in one direction only is kept: it can be a company that failed.
    - where the lake holds whole-market days (`raw/market_days`, exchange-listed stocks only,
      volume as traded), a stock whose close and volume (on any split basis) do not match a
      consistent ticker there on most overlapping days
    - elsewhere, a stock whose series is that of another exchange (`eodhd_foreign.py`), or could not
      be compared because a download failed. One that merely looks foreign is kept and reported.
      Neither today's exchange, nor delisted status, nor how a stock did later leaves a stock out.
    - a stock whose close before a large later split is not as traded, or cannot be shown to be
Raw files keep the prices as received.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
import gzip
import hashlib
import itertools
import json
import math
import re
import statistics
import zlib
from datetime import date, timedelta
from pathlib import Path
from typing import Iterable, Protocol

import numpy as np

from ..cache import Cache
from ..config import ConfigError
from ..sessions import sessions_between
from ..storage import Storage
from ..util import canonical_json
from .eodhd import (MAX_FAILURES, RECENT_DAYS, DailyLimitReached, EodhdAuthError, EodhdClient, EodhdError, RawZone,
                    check_csv, fetched_on, rows, run_all)
from .eodhd_foreign import OLD_CODE, Run, compare, in_month, namesakes, stock_exchanges
from .eodhd_stocks import check
from .eodhd_volume import SplitDecision, decide_splits, is_decidable, read_bars, safe_divisor, upper_divisor

DEFAULTS = {"first_year": 2008, "most_traded": 1000, "smaller": 500, "smaller_min_daily_value": 1_000_000,
            "extra_exchanges": ["MCX"], "leave_out": []}
SAMPLE_VERSION = 6           # raise when the selection rule changes so earlier years are chosen again
BULK_CALLS = 100
MIN_BULK_ROWS = 100          # fewer rows than this on a real session is a broken answer
CODES_A_FILE = 200
SHARE_CLASS = re.compile(r"\b(class|cl|series|adr|ads)\b.*")
# How the US exchanges and their data feeds mark other paper after a dash. A single letter is a class
# of shares, as in BRK-B, except U for units.
OTHER_PAPER_CODE = re.compile(r"-(UN?|(WS|WT|RT|PR)(-?[A-Z])?|P-?[A-Z])$")
# The same in a name, where the word stands last or before a series, a date or terms. The units of a
# partnership or trust are its shares, and a company can begin its name with such a word.
OTHER_PAPER_NAME = re.compile(
    r" (warrants?\b|((?<!common )(?<!depositary )(?<!lp )(?<!llc )(?<!partners )(?<!trust )units?|wts?|rights?|preferred|pfd)"
    r"( (shares?|stock|securities|series|ser|class|cl|exp\w*|[a-z]|\d.*)( .*)?)?$)")
SAME_DAYS = 10               # days with equal closes that show two codes to be one company's
SAME_SHARE = 0.9             # of their common days, on which the closes must be equal
SAME_VOLUME = 1.05
PART_DAYS = 2                # of a December, with parts of shares, that show a division
MAX_PART_SPLITS = 10         # later splits of which every choice is tried
PARTS_TRADED = "2026-02-23"  # from this day US trades are reported with their parts of shares
MAX_SHARES = 5e9             # a day: more than any US stock trades on the median day of a month
MAX_FOREIGN = 25_000         # histories of other exchanges a lake may hold, each paid with one call
MAX_LISTS_UNREAD = 5         # symbol lists of other exchanges that may be missing
SHOWN_CODES = 20             # of a long list, in the report; the manifest has them all
CHECKED_TOP = 50             # the most traded, whose checks the report counts

PLACEHOLDER = 999999.9999    # the close EODHD sends when it has none
JUMP = 10.0                  # between neighbouring days, a price this many times higher or lower
NO_SPLITS = "no usable split list"
PLACEHOLDERS = "placeholder prices on most days"
FLIPS = "price jumps back and forth"
OWNERS_CHOICE = "listed in eodhd.sample.leave_out"
OTHER_PAPER = "unit, warrant, right or preferred share"
NOT_IN_MARKET_DAYS = "not matched in market days"
FOREIGN_SERIES = "series of another exchange"
NOT_COMPARED = "not compared with the same code on other exchanges, a download failed"
PRICE_ADJUSTED = "price not as traded before a large split"
PRICE_UNDECIDED = "price basis before a large split undecided"
UNDECIDED = "safe (undecided)"           # the volume basis of a stock ranked by the lower of two readings
OTHER_VOLUME = ", by the history alone"  # added where the whole-market files have other volumes

NOT_SENT = "not sent"        # in place of the history of an exchange that refuses

CLOSE_REL_TOL = 0.005        # 0.5% relative tolerance matching close against second source
CLOSE_ABS_TOL = 0.01         # or 1 cent for low-priced stocks
VOL_TOL = 1.35               # volume agreement factor against second source (well under a 2x split)
VOL_ABS_TOL = 10.0           # share tolerance for tiny volumes

Bars = list[tuple[str, float, float, str]]     # (day, close as traded, volume, day the bar was fetched)
DayIndex = tuple[list[float], list[tuple[str, float, float]]]  # closes sorted ascending, matching (ticker, close, vol)


class MarketDays(Protocol):
    """Optional second source of as-traded US exchange bars (exchange-listed stocks only)."""

    def day(self, day: str) -> list[tuple[str, float, float]] | None:
        """[(ticker, close, volume)] as traded on `day`, or None when unavailable."""
        ...


class LakeMarketDays:
    """Reads `raw/market_days/<year>/<day>.json.gz` from the lake when present."""

    def __init__(self, storage: Storage):
        self._storage = storage
        self._keys: dict[str, str] = {}
        for key in storage.list("raw/market_days"):
            name = key.rsplit("/", 1)[-1]
            if name.endswith(".json.gz") and len(name) == len("YYYY-MM-DD.json.gz"):
                self._keys[name[:10]] = key

    def has_day(self, day: str) -> bool:
        return day in self._keys

    def day(self, day: str) -> list[tuple[str, float, float]] | None:
        key = self._keys.get(day)
        if not key:
            return None
        try:
            obj = json.loads(gzip.decompress(self._storage.get(key)))
        except (OSError, EOFError, zlib.error, ValueError, KeyError):
            return None
        out: list[tuple[str, float, float]] = []
        for r in obj.get("results") or ():
            try:
                ticker = r["T"]
                close, vol = float(r["c"]), float(r["v"])
            except (KeyError, TypeError, ValueError):
                continue
            if ticker and 0 < close < math.inf and 0 < vol < math.inf:
                out.append((str(ticker), close, vol))
        return out or None


def _index_day(rows_m: list[tuple[str, float, float]]) -> DayIndex:
    ordered = sorted(rows_m, key=lambda r: r[1])
    return [r[1] for r in ordered], ordered


def _close_matches(close: float, index: DayIndex) -> list[tuple[str, float, float]]:
    closes, ordered = index
    lo_c = min(close - CLOSE_ABS_TOL, close * (1.0 - CLOSE_REL_TOL))
    hi_c = max(close + CLOSE_ABS_TOL, close * (1.0 + CLOSE_REL_TOL))
    i = bisect_left(closes, lo_c)
    j = bisect_right(closes, hi_c)
    return [row for row in ordered[i:j]
            if abs(close - row[1]) <= max(CLOSE_ABS_TOL, CLOSE_REL_TOL * max(close, row[1]))]


def _vol_matches(a: float, b: float) -> bool:
    if abs(a - b) <= VOL_ABS_TOL:
        return True
    lo, hi = (a, b) if a <= b else (b, a)
    return lo > 0 and hi <= lo * VOL_TOL


def _candidate_masks(rel: list[tuple[str, float]]) -> list[tuple[bool, ...]]:
    k = len(rel)
    if k == 0:
        return [()]
    if k <= 8:
        return list(itertools.product((False, True), repeat=k))
    masks: list[tuple[bool, ...]] = [
        (False,) * k,
        (True,) * k,
        tuple(r > 1.0 for _, r in rel),
    ]
    for cut in range(1, k):
        masks.append((True,) * cut + (False,) * (k - cut))
        masks.append((False,) * cut + (True,) * (k - cut))
    return list(dict.fromkeys(masks))


def _ticker_consistent(ticker_days: dict[str, list[int]], total: int) -> bool:
    """Whether one ticker (or two non-overlapping tickers for a mid-month rename) matches most days."""
    need = total // 2 + 1
    if any(len(days) >= need for days in ticker_days.values()):
        return True
    if total >= 6:
        top = sorted((days for days in ticker_days.values() if len(days) >= 3), key=len, reverse=True)[:5]
        pair_need = math.ceil(0.75 * total)
        for i, a in enumerate(top):
            for b in top[i + 1:]:
                if (a[-1] < b[0] or b[-1] < a[0]) and len(a) + len(b) >= pair_need:
                    return True
    return False


def match_market_days(
    bars: Bars,
    splits: list[tuple[str, float]],
    ref_by_day: dict[str, DayIndex],
) -> tuple[bool, str, dict[str, float], bool] | None:
    """Check `bars` against a second source of as-traded whole-market days.

    Returns None when no bar falls on a day covered by `ref_by_day` (unchecked).
    Otherwise returns `(matched, basis_label, split_divisors, settled_all)` where `split_divisors`
    maps each split date to its volume divisor where matched days before that split show it, for the
    close as well, and `settled_all` is True when no other large split matters to the bars.
    """
    overlap = [bar for bar in bars if bar[0] in ref_by_day]
    if not overlap:
        return None
    total = len(overlap)
    need = total // 2 + 1
    per_day_close = [_close_matches(bar[1], ref_by_day[bar[0]]) for bar in overlap]
    if sum(bool(m) for m in per_day_close) < need:
        return False, "", {}, True

    rel = _relevant_splits(overlap, splits)

    # Group candidate masks by the per-day divisors they induce on the overlap bars.
    by_divs: dict[tuple[float, ...], list[tuple[bool, ...]]] = {}
    for mask in _candidate_masks(rel):
        divs = tuple(
            math.prod(r for (sd, r), adj in zip(rel, mask) if adj and day < sd <= fetched)
            for day, _, _, fetched in overlap
        )
        by_divs.setdefault(divs, []).append(mask)

    matched_options: list[tuple[tuple[float, ...], list[tuple[bool, ...]], dict[str, list[int]]]] = []
    for divs, masks in by_divs.items():
        ticker_days: dict[str, list[int]] = {}
        for idx, ((_, _, vol_e, _), c_rows) in enumerate(zip(overlap, per_day_close)):
            if not c_rows:
                continue
            v_cand = vol_e / divs[idx]
            seen_t: set[str] = set()
            for ticker, _, vol_m in c_rows:
                if ticker not in seen_t and _vol_matches(v_cand, vol_m):
                    seen_t.add(ticker)
                    ticker_days.setdefault(ticker, []).append(idx)
        if _ticker_consistent(ticker_days, total):
            matched_options.append((divs, masks, ticker_days))

    if not matched_options:
        return False, "", {}, True

    # If multiple distinct divisor profiles match (e.g. a tiny split within vendor tolerance),
    # pick the safe side: the larger divisor gives the smaller traded value, never moving a stock up.
    if len(matched_options) == 1:
        _, masks, ticker_days = matched_options[0]
        if not rel:
            chosen_mask, label = (), "as_traded"
        elif (True,) * len(rel) in masks:
            chosen_mask, label = (True,) * len(rel), "adjusted"
        elif (False,) * len(rel) in masks:
            chosen_mask, label = (False,) * len(rel), "unadjusted"
        else:
            chosen_mask, label = masks[0], "mixed"
    else:
        # Pick the option with the smallest median traded value on the overlap (safe side).
        _, best_masks, ticker_days = min(
            matched_options,
            key=lambda opt: statistics.median(bar[1] * bar[2] / d for bar, d in zip(overlap, opt[0])),
        )
        chosen_mask = best_masks[0]
        # Check whether any split distinguishing the matching options is decidable.
        differing_decidable = any(
            is_decidable(r) for i, (_, r) in enumerate(rel)
            if len({m[i] for _, ms, _ in matched_options for m in ms}) > 1
        )
        label = UNDECIDED if differing_decidable else "safe (small split)"

    # Bars with the same splits after them stand or fall together. Where most of them match no day of
    # the second source, their closes may be on another basis, and it shows nothing about those splits.
    matched_days = {i for days in ticker_days.values() if len(days) >= min(3, need) for i in days}
    stretches: dict[tuple[str, ...], list[bool]] = {}
    for idx, bar in enumerate(overlap):
        stretches.setdefault(tuple(d for d, _ in rel if bar[0] < d), []).append(idx in matched_days)
    not_shown = {d for later, found in stretches.items() if 2 * sum(found) <= len(found) for d in later}
    split_divs = {sd: (r if adj else 1.0) for (sd, r), adj in zip(rel, chosen_mask) if sd not in not_shown}
    settled_all = not any(is_decidable(r) for d, r in _relevant_splits(bars, splits) if d not in split_divs)
    return True, label, split_divs, settled_all


class YearRefused(EodhdError):
    """One year cannot be chosen; the others can."""


def sample_settings(given: dict | None) -> dict:
    """`eodhd.sample` of config/data.yaml, checked, with the defaults for what is absent."""
    if not isinstance(given or {}, dict) or set(given or {}) - set(DEFAULTS):
        raise ConfigError(f"config/data.yaml: eodhd.sample may hold only {', '.join(DEFAULTS)}")
    settings = {**DEFAULTS, **(given or {})}
    for name, code in (("extra_exchanges", r"[A-Za-z0-9]+"), ("leave_out", r"[\w.-]+")):
        found = settings[name]
        if not isinstance(found, list) or not all(isinstance(c, str) and re.fullmatch(code, c) for c in found):
            raise ConfigError(f"config/data.yaml: eodhd.sample.{name} must be a list of EODHD's codes, in quotes where "
                              "YAML reads something else, such as ON")
    numbers = [v for k, v in settings.items() if k not in ("extra_exchanges", "leave_out")]
    if not all(type(v) is int and v >= 0 for v in numbers) or settings["first_year"] < 1990:
        raise ConfigError("config/data.yaml: eodhd.sample must hold whole numbers, with first_year from 1990 on")
    return settings


def other_paper(code: str, name: str) -> bool:
    """Whether a code listed as common stock is a unit, warrant, right or preferred share, by its
    ending or its name."""
    words = re.sub(r"[^a-z0-9]+", " ", name.lower().replace(".", "")).strip()
    return bool(OTHER_PAPER_CODE.search(OLD_CODE.sub("", code)) or OTHER_PAPER_NAME.search(words))


def split_ratios(text: str) -> list[tuple[str, float]] | None:
    """[(day, new shares for one old)], or None when a row cannot be read."""
    out = []
    try:
        for row in rows(text):
            new, old = list(row.values())[-1].split("/")
            ratio = float(new) / float(old)
            if not 0 < ratio < math.inf:
                return None
            out.append((date.fromisoformat(row["date"]).isoformat(), ratio))
    except (ValueError, ZeroDivisionError):
        return None
    return out


def _both_ways(closes: list[float]) -> bool:
    """Whether the price jumps by a large factor both up and down."""
    steps = [b / a for a, b in zip(closes, closes[1:])]
    return any(s >= JUMP for s in steps) and any(s <= 1 / JUMP for s in steps)


def flips(bars: Bars, splits: list[tuple[str, float]]) -> bool:
    """Whether the closes switch between price scales. They must do so as traded and also with splits
    undone: a split beside a real fall is one jump each way as traded, and a split listed on the
    wrong day is one jump each way once undone."""
    undone = [close * math.prod(r for d, r in splits if d <= day) for day, close, _, _ in bars]
    return _both_ways([bar[1] for bar in bars]) and _both_ways(undone)


def _combine_str_splits(splits: list[tuple[str, float]]) -> list[tuple[str, float]]:
    combined: dict[str, float] = {}
    for d, r in splits:
        combined[d] = combined.get(d, 1.0) * r
    return [(d, r) for d, r in sorted(combined.items()) if r != 1.0]


def _relevant_splits(bars: Bars, splits: list[tuple[str, float]]) -> list[tuple[str, float]]:
    return [(d, r) for d, r in _combine_str_splits(splits) if any(day < d <= fetched for day, _, _, fetched in bars)]


def _bar_divisor(day: str, fetched: str, splits: list[tuple[str, float]],
                 decisions: list[SplitDecision] | None, mode: str,
                 split_divs: dict[str, float] | None = None) -> float:
    """What to divide the volume of one bar by: for each later split what the second source showed, else
    the verdict of the history, else the safe or upper bound."""
    after = {d: r for d, r in _combine_str_splits(splits) if day < d <= fetched}
    known = {d: split_divs[d] for d in after if d in split_divs} if split_divs else {}
    divisor = math.prod(known.values())
    after = {d: r for d, r in after.items() if d not in known}
    for dec in decisions or ():
        theirs = {d for d in dec.iso_days if day < d}
        if theirs and theirs <= after.keys():
            divisor *= dec.divisor(np.datetime64(day))
            after = {d: r for d, r in after.items() if d not in theirs}
    for r in after.values():
        divisor *= upper_divisor(r) if mode == "upper" and is_decidable(r) else safe_divisor(r)
    return divisor


def daily_value(bars: Bars, splits: list[tuple[str, float]], sessions: int,
                decisions: list[SplitDecision] | None = None, *, mode: str = "safe",
                split_divs: dict[str, float] | None = None) -> float:
    """The median day's traded value, with volume put back on its as-traded basis using `decisions`
    from the shared split-basis rule (or `safe`/`upper` bounds before a history is checked)."""
    values = [close * volume / _bar_divisor(day, fetched, splits, decisions, mode, split_divs)
              for day, close, volume, fetched in bars]
    return statistics.median(values + [0.0] * (sessions - len(values)))


def _same_days(bars: Bars, decembers: list) -> Bars:
    """The days of `bars` as the stock's own history has them, or none when it lacks half of them.
    `decembers` is the day of that history, and its days, closes and volumes in every December."""
    if not decembers:
        return []
    fetched, days, closes, volumes = decembers
    held = {str(day): (float(close), float(volume), fetched) for day, close, volume in zip(days, closes, volumes)}
    own = [(bar[0], *held[bar[0]]) for bar in bars if bar[0] in held]
    return own if 2 * len(own) > len(bars) else []


def _median_volume(bars: Bars) -> float:
    return statistics.median(bar[2] for bar in bars)


def _unrounded(own: Bars, market: Bars) -> Bars:
    """The bars of a stock's own history with their volumes as the whole-market files have them, since a
    history can be rounded to whole shares. Only days on which the two are the same but for rounding:
    on the others the files can be on another basis, and say nothing about the history."""
    sent = {day: volume for day, _, volume, _ in market}
    return [(day, close, sent[day], fetched) for day, close, volume, fetched in own
            if abs(sent[day] - volume) <= max(0.5, 1e-5 * volume)]


def _divided_by(bars: Bars, splits: list[tuple[str, float]]) -> dict[str, float]:
    """{day: ratio} of the large reverse splits that EODHD must have applied to these volumes. Before
    `PARTS_TRADED` trades were reported in whole shares, so parts of shares on two days or more come
    from a division. With several later splits, one is shown only when no choice of the others leaves
    whole shares, and with very many none is. A large forward split among them takes the proof away:
    such stocks have parts of shares for other reasons. This says nothing about bars other than these."""
    rel = _relevant_splits(bars, splits)
    if not rel or len(rel) > MAX_PART_SPLITS or bars[-1][0] >= PARTS_TRADED:
        return {}
    if any(r > 1 and is_decidable(r) for _, r in rel):
        return {}
    decimals = max(len(repr(float(bar[2])).partition(".")[2]) for bar in bars)

    def parts(volumes: list[float], undone: float) -> bool:
        rounding = 0.5 * 10.0 ** -decimals / undone + 0.001
        return sum(abs(v / undone - round(v / undone)) > rounding for v in volumes) >= PART_DAYS

    shown = {}
    for day, ratio in rel:
        volumes = [volume for bar_day, _, volume, _ in bars if bar_day < day]
        others = [r for d, r in rel if d != day]
        if is_decidable(ratio) and all(parts(volumes, math.prod(some)) for n in range(len(others) + 1)
                                       for some in itertools.combinations(others, n)):
            shown[day] = ratio
    return shown


def _history_basis_label(bars: Bars, splits: list[tuple[str, float]], decisions: list[SplitDecision] | None,
                         divided: Iterable[str] = ()) -> str:
    """The basis that `daily_value` uses, for the report. `divided` are the splits that parts of shares show."""
    rel = [(d, r) for d, r in _relevant_splits(bars, splits) if d not in divided]
    if not rel:
        return "adjusted" if divided else "as_traded"
    verdicts = {d: dec for dec in decisions or () for d in dec.iso_days}
    first = np.datetime64(bars[0][0])
    if any(not verdicts[d].holds(first) if d in verdicts else is_decidable(r) for d, r in rel):
        return UNDECIDED
    decided = {verdicts[d].verdict for d, _ in rel if d in verdicts} - {"small"} | ({"adjusted"} if divided else set())
    return "mixed" if len(decided) > 1 else decided.pop() if decided else "safe (small split)"


def _price_fault(bars: Bars, splits: list[tuple[str, float]], decisions: list[SplitDecision] | None,
                 shown: Iterable[str] = ()) -> str | None:
    """Why the closes cannot be ranked: before a large later split they are not as traded, or that is
    not known. The second source has confirmed them before the splits in `shown`."""
    price = {d: dec.price for dec in decisions or () for d in dec.iso_days}
    found = {price.get(d, "undecided") for d, r in _relevant_splits(bars, splits) if is_decidable(r) and d not in shown}
    return PRICE_ADJUSTED if "adjusted" in found else PRICE_UNDECIDED if "undecided" in found else None


def _rounding(close: float) -> float:
    """How far above `close` another one is still the same but for rounding: less than half a cent or
    0.05%, whichever is more, and half of 0.0001 under a dollar. Up to 10 dollars that is half a cent,
    since many blank-check companies trade within a cent or two of each other there."""
    return max(0.005, 0.0005 * close) if close >= 1 else 0.00005


def _one_price(a: float, b: float) -> bool:
    return abs(a - b) < _rounding(min(a, b))


def _same_closes(bars: dict[str, Bars]) -> dict[str, set[str]]:
    """{code: the others with its closes}. Two companies do not share a month of closes while the price
    moves, whatever their volumes: these are a renamed company under two codes, or warrants sent with
    the closes of the shares. A day on which the close stands still counts only when the volumes are
    the same as well, and a wrong price on a day or two does no harm."""
    by_code = {c: {day: (close, volume) for day, close, volume, _ in b} for c, b in sorted(bars.items())
               if len(b) >= SAME_DAYS}
    by_day: dict[str, list[tuple[float, str]]] = {}
    for code, days in by_code.items():
        for day, (close, _) in days.items():
            by_day.setdefault(day, []).append((close, code))
    equal: Counter[tuple[str, str]] = Counter()
    for found in by_day.values():
        found.sort()
        for i, (close, code) in enumerate(found, 1):
            near = found[i:bisect_left(found, (close + _rounding(close),), i)]
            equal.update((code, other) if code < other else (other, code) for _, other in near)
    twins: dict[str, set[str]] = {}
    for (a, b), n in equal.items():
        common = sorted(by_code[a].keys() & by_code[b].keys())
        if n < max(SAME_DAYS, SAME_SHARE * len(common)):
            continue
        shown, last = 0, math.inf
        for (close, v), (other, w) in ((by_code[a][d], by_code[b][d]) for d in common):
            if _one_price(close, other):
                shown += not _one_price(close, last) or max(v, w) <= SAME_VOLUME * min(v, w)
                last = close
        if shown >= SAME_DAYS:
            twins.setdefault(a, set()).add(b)
            twins.setdefault(b, set()).add(a)
    return twins


def _company_groups(codes: Iterable[str], twins: dict[str, set[str]], listed: dict[str, dict]) -> list[list[str]]:
    """Group codes belonging to one company by issuer ISIN, share-class-stripped name, or equal closes."""
    ordered = sorted(codes)
    parent = {code: code for code in ordered}

    def root(code: str) -> str:
        while parent[code] != code:
            code = parent[code]
        return code

    first: dict[tuple, str] = {}
    for code in ordered:
        isin = listed[code].get("Isin") or ""
        name = re.sub(r"[^a-z0-9]", "", SHARE_CLASS.sub("", (listed[code].get("Name") or "").lower()))
        marks = [("isin", isin[:8] if isin.startswith("US") else isin) if isin else None,
                 ("name", name) if name else None]
        for mark in filter(None, marks):
            parent[root(code)] = root(first.setdefault(mark, code))
        for twin in twins.get(code, set()) & parent.keys():
            parent[root(twin)] = root(code)
    groups: dict[str, list[str]] = {}
    for code in ordered:
        groups.setdefault(root(code), []).append(code)
    return list(groups.values())


def _best_codes(groups: list[list[str]], values: dict[str, float], twins: dict[str, set[str]],
                listed: dict[str, dict]) -> dict[str, float]:
    """The code that stands for each company: the most traded. Where others with its closes trade at
    least half as much, the choice among them is by listing (today's before a former one's), then by
    value, so that a renamed company does not change its code from year to year."""
    kept: dict[str, float] = {}
    for group in groups:
        def listing(c: str) -> tuple[bool, bool]:
            return not listed[c]["active"], bool(OLD_CODE.search(c))

        most = min(group, key=lambda c: (-values[c], *listing(c), c))
        same = [c for c in group if c == most or (c in twins.get(most, ()) and 2 * values[c] >= values[most])]
        best = min(same, key=lambda c: (*listing(c), -values[c], c))
        kept[best] = values[best]
    return kept


def one_code_a_company(values: dict[str, float], bars: dict[str, Bars], listed: dict[str, dict]) -> dict[str, float]:
    """Keep one code of each company. Codes belong to one company when they share the issuer part of a
    US ISIN (or a whole foreign one), the name without its share class, or the closes of the month."""
    twins = _same_closes(bars)
    return _best_codes(_company_groups(values, twins, listed), values, twins, listed)


def _codes_needing_history(v_min: dict[str, float], v_max: dict[str, float], unsettled: set[str],
                           groups: list[list[str]], settings: dict, top_n: int = 30) -> list[str]:
    """Unsettled codes whose place in `most_traded`, `smaller`, multi-code deduplication, or the
    top-`top_n` ranking can depend on how their decidable later splits are resolved."""
    if not unsettled:
        return []
    m, k, s_min = settings["most_traded"], settings["smaller"], settings["smaller_min_daily_value"]
    g_bounds = [(g, max(v_min[c] for c in g), max(v_max[c] for c in g)) for g in groups]
    pos_mins = sorted((lo for _, lo, _ in g_bounds if lo > 0), reverse=True)
    pos_maxs = sorted((hi for _, _, hi in g_bounds if hi > 0), reverse=True)
    t_lo = pos_mins[m - 1] if m > 0 and len(pos_mins) >= m else 0.0
    t_hi = math.inf if m == 0 else pos_maxs[m - 1] if len(pos_maxs) >= m else 0.0
    r = min(top_n, m)
    t_top_lo = pos_mins[r - 1] if r > 0 and len(pos_mins) >= r else 0.0

    h_cutoff: str | None = None
    if k > 0:
        definite_others = [g[0] for g, lo, hi in g_bounds if len(g) == 1 and hi < t_lo and lo > s_min]
        if len(definite_others) >= k:
            h_cutoff = sorted(hashlib.sha256(c.encode()).hexdigest() for c in definite_others)[k - 1]

    needed: set[str] = set()
    for g, lo, hi in g_bounds:
        u_in_g = [c for c in g if c in unsettled]
        if not u_in_g:
            continue
        contenders = [c for c in g if v_max[c] >= lo]
        ambiguous_winner = len(contenders) > 1
        # Crosses the most_traded boundary, or enters the top-N report ranking.
        if m > 0 and hi >= t_lo and (lo <= t_hi or hi >= t_top_lo or ambiguous_winner):
            if lo <= t_hi or hi >= t_top_lo:
                for c in u_in_g:
                    if v_max[c] >= t_lo or (ambiguous_winner and c in contenders):
                        needed.add(c)
            elif ambiguous_winner:
                needed.update(c for c in u_in_g if c in contenders)
        # Crosses the smaller threshold, or has an ambiguous winner inside the smaller draw.
        if k > 0 and hi > s_min and lo <= t_hi:
            for c in u_in_g:
                crosses_smaller = v_min[c] <= s_min < v_max[c]
                if (crosses_smaller or (ambiguous_winner and c in contenders)) and (
                    h_cutoff is None or hashlib.sha256(c.encode()).hexdigest() <= h_cutoff
                ):
                    needed.add(c)
    return sorted(needed)


def choose(values: dict[str, float], settings: dict) -> dict[str, list[str]]:
    """One year's members, from {code: median daily value traded in the December}."""
    ranked = sorted((c for c in values if values[c] > 0), key=lambda c: (-values[c], c))
    most = ranked[: settings["most_traded"]]
    others = [c for c in ranked[len(most):] if values[c] > settings["smaller_min_daily_value"]]
    drawn = sorted(others, key=lambda c: hashlib.sha256(c.encode()).hexdigest())
    return {"most_traded": most, "smaller": drawn[: settings["smaller"]]}


def _bars(text_rows, fetched: str, code: str | None = None) -> dict[str, Bars]:
    """{code: bars with a price and volume}, from rows of one code or of the whole market."""
    out: dict[str, Bars] = {}
    for row in text_rows:
        try:
            close, volume = float(row["close"]), float(row["volume"])
        except ValueError:
            continue
        if 0 < close < math.inf and 0 < volume < math.inf:
            out.setdefault(code or row["code"], []).append((row["date"], close, volume, fetched))
    return out


class _Sample:
    def __init__(self, client: EodhdClient, raw: RawZone, settings: dict,
                 market_days: MarketDays | None = None):
        self.client, self.raw, self.settings = client, raw, settings
        self.market_days: MarketDays = market_days if market_days is not None else LakeMarketDays(raw.storage)
        self.failed: dict[str, dict[str, str]] = {"eod": {}, "splits": {}, "foreign_eod": {}}
        self.known: set[str] = set()       # every code in the symbol lists, whatever its type
        self.since = ""                    # lists fetched on or after this day are recent enough
        self.not_ready: list[int] = []
        self.refused: dict[str, str] = {}
        self.new_years: list[str] = []
        self.rechosen_years: list[str] = []
        self.changed_years: list[str] = []
        self.volume_check_calls = 0
        self._histories: dict[tuple[str, str], tuple[list[SplitDecision], list]] = {}
        self.foreign_calls = 0
        self.lists_unread: list[str] = []
        self.refusing: set[str] = set()    # configured exchanges that refuse to send histories
        self._notes: dict[str, dict] = {}  # for the manifest, once the members are stored
        self._elsewhere: dict[str, set[str]] | None = None      # {exchange: the US codes it lists too}
        self._runs: dict[str, list[Run]] = {}
        saved = raw.keys("sample/members-")
        self.members: dict[str, dict] = json.loads(raw.read(saved[-1])) if saved else {}

    # downloads
    def fetch_batch(self, kind: str, codes: list[str], day: date) -> bool:
        """Fetch the history (`eod`) or split list of each code into one file named for `day`; False,
        with nothing stored, when the day ended meanwhile. Codes that keep failing are noted and left.
        `foreign_eod` takes codes with their exchange, and is stored on any day: it needs no split list."""
        def one(code: str) -> str | None:
            what = f"{kind} of {code}"
            path = f"eod/{code}" if kind == "foreign_eod" else f"{kind}/{code}.US"
            exchange = code.rpartition(".")[2] if kind == "foreign_eod" else ""
            if exchange in self.refusing:
                return NOT_SENT
            try:
                body = self.client.get(path, what, 1, fmt="csv")
            except EodhdAuthError:
                if exchange not in self.settings["extra_exchanges"]:
                    raise
                self.refusing.add(exchange)      # it is not on EODHD's list: no fault of the key
                return NOT_SENT
            if kind != "splits" and body is not None and body.split() == [b"Value"]:
                return None          # EODHD's answer for a stock it has no prices of
            text = None if body is None else check_csv(body, "date", what)
            # A stock without splits has an empty list; a history without a day is no history.
            if text is None or (kind != "splits" and not next(rows(text), None)):
                return None
            if kind != "foreign_eod":
                try:
                    check(kind, text)
                except ValueError as e:
                    raise EodhdError(f"EODHD's answer for {what}: {e}") from None
            return text

        failures = self.failed[kind]
        texts, failed, stopped = run_all(one, [c for c in codes if c not in failures])
        failures |= {code: str(e) for code, e in failed.items()}
        same_day = kind == "foreign_eod" or self.client.today() == day
        # When EODHD no longer has what an earlier file holds, that file stays the latest.
        latest = self.raw.latest(kind)
        texts = {c: t for c, t in texts.items() if t is not NOT_SENT
                 and (t is not None or c not in latest or c in self.raw.files[latest[c]]["missing"])}
        if texts and same_day:
            self.raw.write(f"{kind}/{day}", ".json.gz", canonical_json(texts))
        if stopped:
            raise stopped
        if len(failures) > MAX_FAILURES:
            raise EodhdError(f"{len(failures)} requests for {kind} failed, the last with: {list(failures.values())[-1]}")
        return same_day

    def fetch_splits(self, codes: Iterable[str], since: str, *, retry_missing: bool = True) -> None:
        """The split list of each code, unless one fetched on or after `since` is held. One that
        EODHD did not have is asked for again on a later day when `retry_missing` is true."""
        latest, today = self.raw.latest("splits"), self.client.today().isoformat()
        pending = [c for c in sorted(codes) if c not in latest or fetched_on(latest[c]) < since
                   or (retry_missing and c in self.raw.files[latest[c]]["missing"] and fetched_on(latest[c]) < today)]
        for i in range(0, len(pending), CODES_A_FILE):
            while not self.fetch_batch("splits", pending[i: i + CODES_A_FILE], self.client.today()):
                pass

    def fetch_histories(self, codes: Iterable[str], refetch_before: str = "") -> None:
        """The history of each code, stored only when a split list of the same UTC day is: a split
        between the two days would be in the history's volume and not in the list."""
        latest = self.raw.latest("eod")
        lists = {(c, fetched_on(key)) for key in self.raw.keys("splits/") for c in self.raw.files[key]["codes"]}
        pending = [c for c in sorted(codes) if c not in latest or fetched_on(latest[c]) < refetch_before
                   or (c, fetched_on(latest[c])) not in lists]
        for i in range(0, len(pending), CODES_A_FILE):
            batch, stored = pending[i: i + CODES_A_FILE], False
            while not stored:
                day = self.client.today()
                self.fetch_splits(batch, day.isoformat())
                splits = self.raw.latest("splits")
                paired = [c for c in batch if c in splits and fetched_on(splits[c]) == day.isoformat()]
                stored = self.fetch_batch("eod", paired, day)

    def _december_sessions(self, year: int) -> list[date]:
        return sessions_between(date(year - 1, 12, 1), date(year - 1, 12, 31))

    def _december_keys(self, year: int) -> dict[str, str]:
        """{session_iso: latest bulk key} for actual XNYS sessions of December `year - 1`.
        Files already stored for closed days are ignored."""
        valid = {d.isoformat() for d in self._december_sessions(year)}
        by_day: dict[str, str] = {}
        for key in self.raw.keys(f"bulk/{year - 1}-12-"):
            day = key.rsplit("/", 1)[-1][:10]
            if day in valid:
                by_day[day] = key
        return by_day

    def fetch_december(self, year: int) -> bool:
        """The whole market on each XNYS session of the December before `year`; False while its
        last days may not be published yet. Files already in the lake are reused."""
        have = set(self._december_keys(year))
        days = [d for d in self._december_sessions(year) if d.isoformat() not in have]

        def one(day: date) -> bool:
            what = f"the whole market on {day}"
            body = self.client.get("eod-bulk-last-day/US", what, BULK_CALLS, date=day.isoformat(), fmt="csv")
            text = check_csv(body or b"", "date", what)
            matched = sum(1 for row in rows(text) if row["date"] == day.isoformat())
            if matched >= MIN_BULK_ROWS:
                self.raw.write(f"bulk/{day}_{self.client.today()}", ".csv.gz", body)
                return True
            if self.client.today() - day <= timedelta(days=RECENT_DAYS):
                return False
            if matched == 0:
                raise EodhdError(f"EODHD's answer for {what} is empty")
            raise EodhdError(f"EODHD's answer for {what} has only {matched} row(s)")

        done, failed, stopped = run_all(one, days)
        if stopped:
            raise stopped
        if failed:
            raise YearRefused(str(next(iter(failed.values()))))
        return all(done.values())

    def _list(self, stem: str, path: str, what: str, since: str, *, empty: bool = False, **params) -> list[dict]:
        """One of EODHD's lists, unless one fetched on or after `since` is held."""
        held = self.raw.keys(f"{stem}-")
        if not held or fetched_on(held[-1]) < (since or self.client.today().isoformat()):
            body = self.client.get(path, what, 1, fmt="json", **params)
            if empty and (body is None or not body.strip()):
                body = b"[]"
            try:
                found = json.loads(body or b"")
            except ValueError:
                found = None
            if not isinstance(found, list) or not (found or empty) or not all(isinstance(s, dict) and s.get("Code") for s in found):
                raise EodhdError(f"EODHD's answer for {what} is not a list of symbols")
            held = [self.raw.write(f"{stem}-{self.client.today()}", ".json.gz", body)]
        return json.loads(self.raw.read(held[-1]))

    def symbols(self, which: str, since: str = "") -> list[dict]:
        return self._list(f"symbols/{which}", "exchange-symbol-list/US", f"the list of {which} symbols", since,
                          **({"delisted": 1} if which == "delisted" else {}))

    def elsewhere(self) -> dict[str, set[str]]:
        """{exchange: its codes}, active and delisted, of every stock exchange outside the US and of the
        `extra_exchanges`. A list that EODHD does not send is noted, and asked for again by the next run
        that chooses a year."""
        if self._elsewhere is None:
            before = self.client.calls
            extra = self.settings["extra_exchanges"]
            official = stock_exchanges(self._list("symbols/exchanges", "exchanges-list/", "the list of exchanges", self.since))
            exchanges = sorted({*official, *extra})
            unread: dict[tuple[str, str], str] = {}

            def one(item: tuple[str, str]) -> set[str]:
                exchange, which = item
                try:
                    found = self._list(f"foreign_symbols/{exchange}-{which}", f"exchange-symbol-list/{exchange}",
                                       f"the {which} symbols of {exchange}", self.since, empty=True,
                                       **({"delisted": 1} if which == "delisted" else {}))
                except DailyLimitReached:
                    raise
                except EodhdError as e:      # also an exchange outside the plan
                    unread[item] = str(e)
                    return set()
                return {s["Code"] for s in found}

            done, _, stopped = run_all(one, [(e, which) for e in exchanges for which in ("active", "delisted")])
            self.foreign_calls += self.client.calls - before
            if stopped:
                raise stopped
            self.lists_unread = sorted(map(" ".join, unread))
            missed = [why for (exchange, _), why in unread.items() if exchange in official]
            if len(missed) > MAX_LISTS_UNREAD:
                raise EodhdError(f"{len(missed)} symbol lists of other exchanges could not be read, for example: {missed[0]}")
            self._elsewhere = {}
            for (exchange, _), codes in done.items():
                self._elsewhere.setdefault(exchange, set()).update(codes)
        return self._elsewhere

    def fetch_foreign(self, series: Iterable[str]) -> None:
        """The history of each `CODE.EXCHANGE` that is not held. Each is asked for once: old prices of
        another exchange do not go out of date."""
        held = self.raw.latest("foreign_eod")
        pending = [name for name in sorted(series) if name not in held]
        if pending and len(held) + len(pending) > MAX_FOREIGN:
            raise EodhdError(f"comparing with other exchanges would take {len(held) + len(pending)} histories, "
                             f"more than MAX_FOREIGN ({MAX_FOREIGN})")
        before = self.client.calls
        try:
            for i in range(0, len(pending), CODES_A_FILE):
                self.fetch_batch("foreign_eod", pending[i: i + CODES_A_FILE], self.client.today())
        finally:
            self.foreign_calls += self.client.calls - before
        for exchange in self.refusing & self.elsewhere().keys():
            del self.elsewhere()[exchange]
            self.lists_unread.append(f"{exchange} histories")

    # choosing
    def december(self, year: int, stocks: dict[str, dict], old: dict[str, Bars]) -> tuple[dict[str, Bars], int, str, int]:
        """({code: bars}, days traded, the day the last file was fetched, codes in neither list)."""
        by_day = self._december_keys(year)
        bars: dict[str, Bars] = {}
        unlisted = set()
        for day, key in sorted(by_day.items()):
            for code, found in _bars((r for r in rows(self.raw.read(key)) if r["date"] == day), fetched_on(key)).items():
                if code in stocks:
                    bars.setdefault(code, []).extend(found[:1])
                elif code not in self.known:
                    unlisted.add(code)
        for code, found in old.items():
            found = [b for b in found if b[0] in by_day]
            if found and code not in bars:
                bars[code] = found
        return bars, len(by_day), max(map(fetched_on, by_day.values()), default=""), len(unlisted)

    def _history_ready(self, code: str, rel_splits: list[tuple[str, float]], as_of: str,
                       latest_eod: dict[str, str]) -> str | None:
        """Fetch day of a stored history for `code` if it covers all decidable `rel_splits`, else None."""
        key = latest_eod.get(code)
        if not key:
            return None
        hist_day = fetched_on(key)
        if hist_day >= as_of:
            return hist_day
        hist_date = date.fromisoformat(hist_day)
        decidable = [date.fromisoformat(d) for d, r in rel_splits if is_decidable(r)]
        if decidable and all(hist_date >= d + timedelta(days=60) for d in decidable):
            return hist_day
        return None

    def _paired_splits(self, code: str, day: str, fallback: list[tuple[str, float]]) -> list[tuple[str, float]]:
        """The split list fetched on `day` (paired with `code`'s history), or `fallback`."""
        for key in reversed(self.raw.keys(f"splits/{day}")):
            if code in self.raw.files[key]["codes"]:
                text = json.loads(self.raw.read(key))[code]
                if text is not None and (parsed := split_ratios(text)) is not None:
                    return parsed
        return fallback

    def _load_histories(self, codes: Iterable[str], fallback_splits: dict[str, list[tuple[str, float]]]
                        ) -> dict[str, tuple[list[SplitDecision], list]]:
        """{code: (the verdict on each split, the bars of its Decembers for `_same_days`)}, from the
        stored histories."""
        latest = self.raw.latest("eod")
        wanted = {code: (code, fetched_on(latest[code])) for code in codes if code in latest}
        for code, text in self.raw.texts("eod", [c for c, held in wanted.items() if held not in self._histories]):
            hist_day = wanted[code][1]
            bars = read_bars(text or "")
            active = [(d, r) for d, r in self._paired_splits(code, hist_day, fallback_splits[code]) if d <= hist_day]
            december = bars[0].astype("datetime64[M]").astype(int) % 12 == 11
            self._histories[code, hist_day] = decide_splits(*bars, active), [hist_day, *(c[december] for c in bars)]
        return {code: self._histories[held] for code, held in wanted.items()}

    def _reference_for(self, year: int) -> dict[str, DayIndex]:
        ref: dict[str, DayIndex] = {}
        for d in self._december_sessions(year):
            ds = d.isoformat()
            found = self.market_days.day(ds)
            if found:
                ref[ds] = _index_day(found)
        return ref

    def compare_elsewhere(self, codes: list[str], splits: dict[str, list[tuple[str, float]]]) -> None:
        """Fill `_runs` for the codes: their whole histories against every series with the same code on
        another exchange. A code without a history gets no run."""
        codes = [c for c in codes if c not in self._runs]
        if not codes:
            return
        self.fetch_histories(codes)
        listed = self.elsewhere()
        ours = {code: read_bars(text or "") for code, text in self.raw.texts("eod", codes)}
        for code in codes:
            self._runs[code] = []
        traded = [c for c in codes if c in ours and len(ours[c][0])]
        for i in range(0, len(traded), CODES_A_FILE):        # the histories of all of them are too much at once
            theirs = {code: namesakes(code, listed) for code in traded[i: i + CODES_A_FILE]}
            names = {name for found in theirs.values() for name in found}
            self.fetch_foreign(names)
            others = {name: read_bars(text) if text is not None else None
                      for name, text in self.raw.texts("foreign_eod", names)}
            for code, wanted in theirs.items():
                self._runs[code] = compare(ours[code], splits[code], {n: others[n] for n in wanted if n in others},
                                           [n for n in wanted if n not in others and n.rpartition(".")[2] in listed])

    def choose_year(self, year: int, stocks: dict[str, dict], old: dict[str, Bars]) -> None:
        bars, sessions, as_of, unlisted = self.december(year, stocks, old)
        if not bars:
            raise YearRefused(f"EODHD holds no trading for December {year - 1}: set eodhd.sample.first_year later")
        left_out: dict[str, list[str]] = {}
        for code in sorted(bars):
            owners = code in self.settings["leave_out"]
            if owners or other_paper(code, stocks[code].get("Name") or ""):
                left_out.setdefault(OWNERS_CHOICE if owners else OTHER_PAPER, []).append(code)
                del bars[code]
        self.fetch_splits(bars, as_of, retry_missing=str(year) not in self.members)
        latest = self.raw.latest("splits")       # a list older than the volume could lack a split
        current = [code for code in bars if code in latest and fetched_on(latest[code]) >= as_of]
        splits = {code: split_ratios(text) for code, text in self.raw.texts("splits", current) if text is not None}
        placeholder_days: dict[str, int] = {}
        candidates: dict[str, tuple[Bars, int]] = {}
        for code in sorted(bars):
            real = [bar for bar in bars[code] if abs(bar[1] - PLACEHOLDER) > 0.001]
            if dropped := len(bars[code]) - len(real):
                placeholder_days[code] = dropped
            if splits.get(code) is None:
                left_out.setdefault(NO_SPLITS, []).append(code)
            elif dropped * 2 > sessions or not real:
                left_out.setdefault(PLACEHOLDERS, []).append(code)
            elif flips(real, splits[code]):
                left_out.setdefault(FLIPS, []).append(code)
            else:
                candidates[code] = (real, sessions - dropped)
        lacking = left_out.get(NO_SPLITS, [])
        if len(lacking) > max(10, len(bars) // 100):
            raise YearRefused(f"{len(lacking)} of {len(bars)} stocks trading in December {year - 1} have no usable split "
                              f"list, for example {', '.join(lacking[:5])}")

        # Cross-check against whole-market days when available; settle volume basis for matched stocks.
        ref_by_day = self._reference_for(year)
        confirmed: dict[str, bool] = {}
        ref_divs: dict[str, dict[str, float]] = {}
        ref_settled: dict[str, str] = {}
        unchecked_count = 0
        kept_candidates: dict[str, tuple[Bars, int]] = {}
        for code, (real, eff_sessions) in candidates.items():
            res = match_market_days(real, splits[code], ref_by_day) if ref_by_day else None
            if res is not None:
                matched, m_label, split_divs, settled_all = res
                if matched:
                    confirmed[code] = True
                    ref_divs[code] = split_divs
                    if settled_all:
                        ref_settled[code] = m_label
                    kept_candidates[code] = (real, eff_sessions)
                else:
                    left_out.setdefault(NOT_IN_MARKET_DAYS, []).append(code)
            else:
                confirmed[code] = False
                unchecked_count += 1
                kept_candidates[code] = (real, eff_sessions)
        candidates = kept_candidates

        # Resolve split volume basis for stocks not already settled by market_days: use stored
        # histories first, then fetch full histories only when a stock's place depends on the answer.
        latest_eod = self.raw.latest("eod")
        ready_codes = []
        v_min: dict[str, float] = {}
        v_max: dict[str, float] = {}
        basis: dict[str, str] = {}
        higher: dict[str, float] = {}            # by the higher reading, where the basis is not proven
        by_parts: set[str] = set()               # stocks whose basis parts of shares have settled
        unsettled: set[str] = set()
        for code, (real, eff_sessions) in candidates.items():
            if code in ref_settled:
                v_min[code] = v_max[code] = daily_value(real, splits[code], eff_sessions, split_divs=ref_divs[code])
                basis[code] = ref_settled[code]
                continue
            overrides = ref_divs.get(code)
            rel = [(d, r) for d, r in _relevant_splits(real, splits[code]) if not overrides or d not in overrides]
            if not rel:
                v_min[code] = v_max[code] = daily_value(real, splits[code], eff_sessions, split_divs=overrides)
                basis[code] = "as_traded"
            elif not any(is_decidable(r) for _, r in rel):
                v_min[code] = v_max[code] = daily_value(real, splits[code], eff_sessions, mode="safe", split_divs=overrides)
                basis[code] = "safe (small split)"
            elif self._history_ready(code, rel, as_of, latest_eod):
                ready_codes.append(code)
            else:
                v_min[code] = daily_value(real, splits[code], eff_sessions, mode="safe", split_divs=overrides)
                v_max[code] = daily_value(real, splits[code], eff_sessions, mode="upper", split_divs=overrides)
                basis[code] = UNDECIDED
                unsettled.add(code)

        def leave_out(code: str, reason: str) -> None:
            left_out.setdefault(reason, []).append(code)
            for held in (candidates, confirmed, v_min, v_max):
                held.pop(code, None)

        def settle(codes: list[str]) -> None:
            """Decide the volume basis from the stored histories, and leave out who fails on price."""
            histories = self._load_histories(codes, splits)
            for code in codes:
                unsettled.discard(code)
                market, eff_sessions = candidates[code]
                real = market
                verdicts, decembers = histories.get(code, ([], []))
                known, note = ref_divs.get(code, {}), ""
                if not confirmed[code]:          # the second source has checked the whole-market bars of the others
                    if own := _same_days(real, decembers):
                        note = "" if _vol_matches(_median_volume(own), _median_volume(real)) else OTHER_VOLUME
                        real = own
                    else:
                        verdicts = []            # they are about a history without these days
                if fault := _price_fault(real, splits[code], verdicts, known):
                    leave_out(code, fault)
                    continue
                value = daily_value(real, splits[code], eff_sessions, verdicts, split_divs=known)
                label = _history_basis_label(real, splits[code], verdicts)
                divided = _divided_by(real, splits[code]) or _divided_by(_unrounded(real, market), splits[code])
                shown = daily_value(real, splits[code], eff_sessions, verdicts, split_divs={**divided, **known})
                if shown > 1.01 * value:         # else the verdicts say it already
                    by_parts.add(code)
                    value, label = shown, _history_basis_label(real, splits[code], verdicts, divided)
                if value > MAX_SHARES * statistics.median(bar[1] for bar in real):
                    value, label = daily_value(real, splits[code], eff_sessions, split_divs=known), UNDECIDED
                    by_parts.discard(code)
                if label == UNDECIDED:
                    higher[code] = daily_value(real, splits[code], eff_sessions, mode="upper", split_divs=known)
                v_min[code] = v_max[code] = value
                basis[code] = label + note

        settle(ready_codes)
        twins = _same_closes({c: real for c, (real, _) in candidates.items()})
        all_groups = _company_groups(candidates, twins, stocks)
        cleared: dict[str, bool] = {}            # compared with other exchanges, and whether that cleared it
        look_foreign: set[str] = set()
        foreign: dict[str, str] = {}
        while True:
            groups = [g for group in all_groups if (g := [c for c in group if c in candidates])]
            companies = _best_codes(groups, v_min, twins, stocks)
            chosen = choose(companies, self.settings)
            members = {c for group in chosen.values() for c in group}
            # A pick with a large split needs its history too: its price may be on the wrong basis.
            needed = sorted({*_codes_needing_history(v_min, v_max, unsettled, groups, self.settings),
                             *unsettled & members})
            if needed:
                before_calls = self.client.calls
                try:
                    self.fetch_histories(needed, as_of)
                finally:
                    self.volume_check_calls += self.client.calls - before_calls
                settle(needed)
                continue
            pending = sorted(c for c in members if not confirmed[c] and c not in cleared)
            if not pending:
                break
            self.compare_elsewhere(pending, splits)
            histories = self.raw.latest("eod")
            for code in pending:
                if code not in candidates:
                    continue
                runs = in_month(self._runs[code], year - 1, 12)
                if found := next((r.foreign for r in runs if r.foreign), None):
                    for same in sorted({code, *twins.get(code, ())} & candidates.keys()):
                        if not confirmed[same]:          # a second code with these closes is that series too
                            foreign[same] = found
                            leave_out(same, FOREIGN_SERIES)
                elif any(r.failed for r in runs) or code not in histories:
                    leave_out(code, NOT_COMPARED)
                else:
                    if any(r.looks_foreign for r in runs):
                        look_foreign.add(code)
                    cleared[code] = bool(runs) and all(r.compared and not r.looks_foreign for r in runs)

        def check_of(code: str) -> str:
            return "confirmed" if confirmed[code] else "cleared" if cleared[code] else "neither"

        sy = str(year)
        prior = self.members.get(sy)
        self.members[sy] = chosen
        if prior is None:
            self.new_years.append(sy)
        else:
            self.rechosen_years.append(sy)
            if chosen != prior:
                self.changed_years.append(sy)
        top_30 = [
            {
                "code": code,
                "name": stocks[code].get("Name") or "",
                "median_traded_value": round(companies[code], 2),
                "volume_basis": basis[code],
                "check": check_of(code),
            }
            for code in chosen["most_traded"][:30]
        ]
        checked = chosen["most_traded"][:CHECKED_TOP]
        least = min((companies[c] for c in chosen["most_traded"]), default=0.0)
        self._notes[sy] = {
            "version": SAMPLE_VERSION,
            **self.settings, "stocks": len(bars), "days": sessions, "left_out": left_out,
            "placeholder_days": placeholder_days, "second_codes": len(candidates) - len(companies),
            "unlisted_codes": unlisted, "confirmed": sum(confirmed.values()), "unchecked": unchecked_count,
            "foreign": foreign, "look_foreign": sorted(look_foreign & members),
            "checks": Counter(map(check_of, checked)), "confirmed_by_nothing": [c for c in checked if check_of(c) == "neither"],
            "settled_by_parts": sorted(by_parts & companies.keys()), "lower_reading": len(higher.keys() & companies.keys()),
            "higher_by_other_basis": sorted(c for c in higher.keys() & companies.keys() if higher[c] > least > companies[c]),
            "top_30": top_30}

    def _years_to_choose(self, rechoose: bool | Iterable[int]) -> list[int]:
        all_years = list(range(self.settings["first_year"], self.client.today().year + 1))
        requested: set[int] = set()
        if rechoose is True:
            requested = set(all_years)
        elif rechoose:
            requested = set(rechoose)
            bad = sorted(y for y in requested if y < self.settings["first_year"] or y > self.client.today().year)
            if bad:
                raise ValueError(f"cannot re-choose year(s) outside {self.settings['first_year']}.."
                                 f"{self.client.today().year}: {', '.join(map(str, bad))}")
        sample_meta = self.raw.manifest.data.get("sample") or {}
        return [
            y for y in all_years
            if str(y) not in self.members
            or y in requested
            or sample_meta.get(str(y), {}).get("version", 1) < SAMPLE_VERSION
        ]

    def choose_years(self, rechoose: bool | Iterable[int] = False) -> None:
        years = self._years_to_choose(rechoose)
        for year in years:
            try:
                if not self.fetch_december(year):
                    self.not_ready.append(year)
            except YearRefused as e:
                self.refused[str(year)] = str(e)
        years = [y for y in years if y not in self.not_ready and str(y) not in self.refused]
        if not years:
            return
        since = max((fetched_on(k) for y in years for k in self._december_keys(y).values()), default="")
        self.since = since
        lists = {which: self.symbols(which, since) for which in ("delisted", "active")}
        self.known = {s["Code"] for found in lists.values() for s in found}
        stocks = {s["Code"]: {**s, "active": which == "active"} for which, found in lists.items() for s in found
                  if s.get("Type") == "Common Stock"}
        reused = [code for code, s in stocks.items() if OLD_CODE.search(code) and not s["active"]]
        self.fetch_histories(reused)
        months = tuple(f"{y - 1}-12-" for y in years)
        old, latest = {}, self.raw.latest("eod")
        for code, text in self.raw.texts("eod", reused):
            old |= _bars((r for r in rows(text or "") if r["date"].startswith(months)), fetched_on(latest[code]), code)
        try:
            for year in sorted(years, reverse=True):
                try:
                    self.choose_year(year, stocks, old)
                except YearRefused as e:
                    self.refused[str(year)] = str(e)
        finally:
            self.new_years.sort()
            self.rechosen_years.sort()
            self.changed_years.sort()
            if self.new_years or self.changed_years:
                self.raw.write(f"sample/members-{self.client.today()}", ".json.gz", canonical_json(self.members))
            # Only now: a year noted under this version whose members were not stored would never be chosen again.
            self.raw.manifest.data["sample"] |= self._notes

    def fetch_members(self, refetch_before: str) -> list[str]:
        """The history and split list of every member. Returns the codes without a history."""
        codes = sorted({c for year in self.members.values() for group in year.values() for c in group})
        self.fetch_histories(codes, refetch_before)
        latest = self.raw.latest("eod")
        return [c for c in codes if c not in latest or c in self.raw.files[latest[c]]["missing"]]


def _first(codes: list[str]) -> str:
    return ", ".join(codes[:SHOWN_CODES]) + (", ..." if len(codes) > SHOWN_CODES else "")


def format_report(manifest_data: dict, members: dict[str, dict], summary: dict) -> str:
    """Human-checkable Markdown report covering every chosen year."""
    years = sorted(members)
    lines = ["# EODHD Yearly Stock Sample Report", ""]
    span = f"{years[0]} to {years[-1]}" if years else "none"
    lines.append(f"- Years chosen: {len(years)} ({span})")
    lines.append(f"- Newly chosen in this run: {', '.join(summary['new_years']) or 'none'}")
    if summary.get("rechosen_years"):
        changed = ", ".join(summary["changed_years"]) or "none"
        lines.append(f"- Re-chosen in this run: {', '.join(summary['rechosen_years'])} (changed: {changed})")
    lines.append(f"- EODHD calls used in this run: {summary['calls']:,} "
                 f"(split-basis history checks: {summary.get('volume_check_calls', 0):,}, "
                 f"other exchanges: {summary.get('foreign_calls', 0):,})")
    if summary.get("lists_unread"):
        lines.append(f"- What could not be read of other exchanges: {', '.join(summary['lists_unread'])}")
    if summary.get("refused"):
        lines.append(f"- Refused years: {', '.join(sorted(summary['refused']))}")
    if summary.get("not_ready"):
        lines.append(f"- Not ready yet: {', '.join(map(str, sorted(summary['not_ready'])))}")
    lines += ["- Known limit: a stock whose volume basis is not proven ranks by the lower of two readings, which can be far "
              "too low. These are mostly companies that later did a reverse split. Each year has their number.", ""]

    sample_meta = manifest_data.get("sample") or {}
    for year in years:
        meta = sample_meta.get(year) or {}
        groups = members[year]
        most_n = len(groups.get("most_traded") or ())
        small_n = len(groups.get("smaller") or ())
        lines.append(f"## {year}")
        lines.append("")
        lines.append(
            f"- December {int(year) - 1} sessions: {meta.get('days', '?')} | "
            f"Common stocks seen: {meta.get('stocks', '?')} | "
            f"Members: {most_n + small_n} ({most_n} most traded, {small_n} smaller)"
        )
        lines.append(
            f"- Confirmed by second source: {meta.get('confirmed', 0)} | "
            f"Could not be checked: {meta.get('unchecked', 0)}"
        )
        if checks := meta.get("checks"):
            confirmed, cleared, neither = (checks.get(k, 0) for k in ("confirmed", "cleared", "neither"))
            lines.append(f"- Of the {confirmed + cleared + neither} most traded: {confirmed} confirmed by the second source, "
                         f"{cleared} cleared by comparison with other exchanges, {neither} by neither")
        if codes := meta.get("confirmed_by_nothing"):
            lines.append(f"- Confirmed by nothing, among these: {', '.join(codes)}")
        if codes := meta.get("settled_by_parts"):
            lines.append(f"- Volume basis settled by parts of shares: {len(codes)} ({_first(codes)})")
        if n := meta.get("lower_reading"):
            lines.append(f"- Ranked by the lower volume reading, because the basis is not proven: {n}")
        if codes := meta.get("higher_by_other_basis"):
            lines.append(f"- Of these, among the most traded only by the higher reading: {len(codes)} ({_first(codes)})")
        if look := meta.get("look_foreign"):
            lines.append(f"- Members that trade on days New York was closed but match no other exchange: {', '.join(look)}")
        left_out = meta.get("left_out") or {}
        if left_out:
            lines.append("- Left out:")
            for reason, codes in sorted(left_out.items()):
                lines.append(f"  - {reason}: {len(codes)}" + (f" ({', '.join(codes)})" if reason == OWNERS_CHOICE else ""))
        else:
            lines.append("- Left out: none")
        lines.append("")
        top = meta.get("top_30") or []
        if top:
            lines.append("### 30 most traded")
            lines.append("")
            lines.append("| # | Code | Name | Median traded value | Volume basis | Check |")
            lines.append("|---:|---|---|---:|---|---|")
            for idx, item in enumerate(top, 1):
                name = str(item.get("name") or "").replace("|", "/")
                val = float(item.get("median_traded_value", 0.0))
                basis = item.get("volume_basis") or ""
                lines.append(f"| {idx} | {item['code']} | {name} | ${val:,.0f} | {basis} | {item.get('check', '')} |")
            lines.append("")
    return "\n".join(lines)


def write_report(reports_dir: Path, manifest_data: dict, members: dict[str, dict], summary: dict) -> Path:
    """Write the Markdown report into `<instance>/reports/eodhd_sample.md`."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / "eodhd_sample.md"
    path.write_text(format_report(manifest_data, members, summary), encoding="utf-8")
    return path


def ingest_eodhd_sample(client: EodhdClient, storage: Storage, cache: Cache, settings: dict,
                        refetch_before: date | None = None,
                        market_days: MarketDays | None = None,
                        rechoose: bool | Iterable[int] = False,
                        reports_dir: Path | None = None) -> dict:
    """Resumable: a run that is interrupted, or stops at the day's limit, goes on where it was.
    `refetch_before` downloads again what the members' files fetched before that day hold.
    `rechoose` chooses already-chosen years again from stored files without re-downloading them."""
    if refetch_before and refetch_before > client.today():
        raise ValueError("the day to download again from cannot be in the future")
    raw = RawZone(storage, cache, client.today)
    work = _Sample(client, raw, settings, market_days=market_days)
    stopped, no_history = None, []
    try:
        work.choose_years(rechoose=rechoose)
        no_history = work.fetch_members(refetch_before.isoformat() if refetch_before else "")
    except DailyLimitReached as e:
        stopped = str(e)
    finally:
        raw.manifest.data["refused_years"] = work.refused
        raw.save()
    sizes = {y: sum(map(len, groups.values())) for y, groups in work.members.items()}
    touched = sorted(set(work.new_years) | set(work.rechosen_years))
    summary = {
        "downloaded_files": raw.downloaded, "calls": client.calls, "stopped": stopped, "years": sizes,
        "new_years": work.new_years, "rechosen_years": work.rechosen_years, "changed_years": work.changed_years,
        "not_ready": work.not_ready, "no_history": no_history, "failed": work.failed,
        "refused": work.refused, "volume_check_calls": work.volume_check_calls,
        "foreign_calls": work.foreign_calls, "lists_unread": work.lists_unread,
        "left_out": {y: raw.manifest.data["sample"][y]["left_out"] for y in touched},
        "report_path": None,
    }
    if reports_dir is not None:
        summary["report_path"] = str(write_report(reports_dir, raw.manifest.data, work.members, summary))
    return summary
