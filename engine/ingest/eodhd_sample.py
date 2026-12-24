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
    6  the history of every remaining member                                         1 call each

A history (steps 3, 5 and 6) is stored only with a split list fetched on the same UTC day, so a code
whose list is of an earlier day costs 1 call more: none for steps 5 and 6 when a run ends in one day.

Prices come as traded, while EODHD adjusts pre-split volume for most later splits and leaves others
as traded. Both this chooser and the market table (`eodhd_stocks.py`) decide each stock and split
with one shared rule (`eodhd_volume.py`), using later days solely to repair EODHD's volume
bookkeeping and never to judge the stock: nothing else about later days reaches the choice. Small
ratios (under 3x) and undecided splits take the safe side, which gives the smaller volume so a
wrong basis never moves a stock up the ranking. Left out of the ranking, and listed with the
reason in the manifest:
    - a stock without a usable split list; when that is more than a few, the year is refused, and
      the next run on a later day asks for them again
    - a stock with EODHD's placeholder price on most days (on fewer days, only those are dropped)
    - a stock whose price jumps by a large factor both up and down with no split to explain it. A
      jump in one direction only is kept: it can be a company that failed.
    - where the lake holds whole-market days (`raw/market_days`, exchange-listed stocks only,
      volume as traded), a stock whose close and volume (on any split basis) do not match a
      consistent ticker there on most overlapping days; and in earlier unchecked years, a code that
      failed that check later when continuous prices show the same foreign series. Today's exchange
      and delisted status are never used to leave a stock out.
Raw files keep the prices as received.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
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

from ..cache import Cache
from ..config import ConfigError
from ..sessions import sessions_between
from ..storage import Storage
from ..util import canonical_json
from .eodhd import (MAX_FAILURES, RECENT_DAYS, DailyLimitReached, EodhdClient, EodhdError, RawZone, check_csv,
                    fetched_on, rows, run_all)
from .eodhd_volume import (SplitDecision, decide_csv, is_decidable, safe_divisor, upper_divisor)

DEFAULTS = {"first_year": 2008, "most_traded": 1000, "smaller": 500, "smaller_min_daily_value": 1_000_000}
SAMPLE_VERSION = 2           # raise when the selection rule changes so earlier years are chosen again
BULK_CALLS = 100
MIN_BULK_ROWS = 100          # fewer rows than this on a real session is a broken answer
CODES_A_FILE = 200
OLD_CODE = re.compile(r"_old\d*$", re.IGNORECASE)
SHARE_CLASS = re.compile(r"\b(class|cl|series|adr|ads)\b.*")
MIN_SAME_DAYS = 5            # identical days that show two codes to be one company

PLACEHOLDER = 999999.9999    # the close EODHD sends when it has none
JUMP = 10.0                  # between neighbouring days, a price this many times higher or lower
NO_SPLITS = "no usable split list"
PLACEHOLDERS = "placeholder prices on most days"
FLIPS = "price jumps back and forth"
NOT_IN_MARKET_DAYS = "not matched in market days"
FOREIGN_SERIES = "same series as a code not in market days later"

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
    maps each overlap-relevant split date to its volume divisor, and `settled_all` is True when no
    decidable split falls strictly before the overlap window.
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
    all_rel = _relevant_splits(bars, splits)
    overlap_dates = {d for d, _ in rel}
    pre_overlap_decidable = any(is_decidable(r) for d, r in all_rel if d not in overlap_dates)

    # Group candidate masks by the per-day divisors they induce on the overlap bars.
    by_divs: dict[tuple[float, ...], list[tuple[bool, ...]]] = {}
    for mask in _candidate_masks(rel):
        divs = tuple(
            math.prod(r for (sd, r), adj in zip(rel, mask) if adj and day < sd <= fetched)
            for day, _, _, fetched in overlap
        )
        by_divs.setdefault(divs, []).append(mask)

    matched_options: list[tuple[tuple[float, ...], list[tuple[bool, ...]]]] = []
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
            matched_options.append((divs, masks))

    if not matched_options:
        return False, "", {}, True

    # If multiple distinct divisor profiles match (e.g. a tiny split within vendor tolerance),
    # pick the safe side: the larger divisor gives the smaller traded value, never moving a stock up.
    if len(matched_options) == 1:
        _, masks = matched_options[0]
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
        best_divs, best_masks = min(
            matched_options,
            key=lambda opt: statistics.median(bar[1] * bar[2] / d for bar, d in zip(overlap, opt[0])),
        )
        chosen_mask = best_masks[0]
        # Check whether any split distinguishing the matching options is decidable.
        differing_decidable = any(
            is_decidable(r) for i, (_, r) in enumerate(rel)
            if len({m[i] for _, ms in matched_options for m in ms}) > 1
        )
        label = "safe (undecided)" if differing_decidable else "safe (small split)"

    split_divs = {sd: (r if adj else 1.0) for (sd, r), adj in zip(rel, chosen_mask)}
    return True, label, split_divs, not pre_overlap_decidable


class YearRefused(EodhdError):
    """One year cannot be chosen; the others can."""


def sample_settings(given: dict | None) -> dict:
    """`eodhd.sample` of config/data.yaml, checked, with the defaults for what is absent."""
    if not isinstance(given or {}, dict) or set(given or {}) - set(DEFAULTS):
        raise ConfigError(f"config/data.yaml: eodhd.sample may hold only {', '.join(DEFAULTS)}")
    settings = {**DEFAULTS, **(given or {})}
    if not all(type(v) is int and v >= 0 for v in settings.values()) or settings["first_year"] < 1990:
        raise ConfigError("config/data.yaml: eodhd.sample must hold whole numbers, with first_year from 1990 on")
    return settings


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


def _daily_value_with_map(bars: Bars, splits: list[tuple[str, float]], sessions: int,
                          split_divs: dict[str, float], *, mode: str = "safe") -> float:
    combined = _combine_str_splits(splits)
    values = []
    for day, close, volume, fetched in bars:
        div = 1.0
        for sd, r in combined:
            if day < sd <= fetched:
                if sd in split_divs:
                    div *= split_divs[sd]
                elif mode == "upper" and is_decidable(r):
                    div *= upper_divisor(r)
                else:
                    div *= safe_divisor(r)
        values.append(close * volume / div)
    return statistics.median(values + [0.0] * (sessions - len(values)))


def _bar_divisor(day: str, fetched: str, splits: list[tuple[str, float]],
                 decisions: list[SplitDecision] | None, mode: str,
                 split_divs: dict[str, float] | None = None) -> float:
    combined = _combine_str_splits(splits)
    overrides = split_divs or {}
    if decisions is not None:
        covered: set[str] = set()
        divisor = 1.0
        for dec in decisions:
            in_range = [d for d in dec.iso_days if day < d <= fetched and d not in overrides]
            if not in_range:
                continue
            if len(in_range) == len(dec.iso_days):
                divisor *= dec.divisor if math.isfinite(dec.divisor) else safe_divisor(dec.ratio)
                covered.update(in_range)
        for d, r in combined:
            if day < d <= fetched and d not in covered:
                if d in overrides:
                    divisor *= overrides[d]
                else:
                    divisor *= safe_divisor(r) if mode == "safe" else (upper_divisor(r) if is_decidable(r) else safe_divisor(r))
        return divisor
    divisor = 1.0
    for d, r in combined:
        if day < d <= fetched:
            if d in overrides:
                divisor *= overrides[d]
            elif mode == "upper" and is_decidable(r):
                divisor *= upper_divisor(r)
            else:
                divisor *= safe_divisor(r)
    return divisor


def daily_value(bars: Bars, splits: list[tuple[str, float]], sessions: int,
                decisions: list[SplitDecision] | None = None, *, mode: str = "safe",
                split_divs: dict[str, float] | None = None) -> float:
    """The median day's traded value, with volume put back on its as-traded basis using `decisions`
    from the shared split-basis rule (or `safe`/`upper` bounds before a history is checked)."""
    values = [close * volume / _bar_divisor(day, fetched, splits, decisions, mode, split_divs)
              for day, close, volume, fetched in bars]
    return statistics.median(values + [0.0] * (sessions - len(values)))


def _history_basis_label(bars: Bars, splits: list[tuple[str, float]],
                         decisions: list[SplitDecision] | None) -> str:
    rel = _relevant_splits(bars, splits)
    if not rel:
        return "as_traded"
    if decisions is None:
        return "safe (undecided)" if any(is_decidable(r) for _, r in rel) else "safe (small split)"
    rel_days = {d for d, _ in rel}
    verdicts = [dec.verdict for dec in decisions if rel_days.intersection(dec.iso_days)]
    covered = {d for dec in decisions for d in dec.iso_days}
    uncovered_decidable = any(is_decidable(r) for d, r in rel if d not in covered)
    if uncovered_decidable or any(v in ("undecided", "bad") for v in verdicts):
        return "safe (undecided)"
    decided = {v for v in verdicts if v in ("adjusted", "unadjusted")}
    if not decided:
        return "safe (small split)"
    if decided == {"adjusted"}:
        return "adjusted"
    if decided == {"unadjusted"}:
        return "unadjusted"
    return "mixed"


def _company_groups(codes: Iterable[str], bars: dict[str, Bars], listed: dict[str, dict]) -> list[list[str]]:
    """Group codes belonging to one company by issuer ISIN, share-class-stripped name, or matching bars."""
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
                 ("name", name) if name else None,
                 ("bars", *(bar[:3] for bar in bars[code])) if len(bars[code]) >= MIN_SAME_DAYS else None]
        for mark in filter(None, marks):
            parent[root(code)] = root(first.setdefault(mark, code))
    groups: dict[str, list[str]] = {}
    for code in ordered:
        groups.setdefault(root(code), []).append(code)
    return list(groups.values())


def one_code_a_company(values: dict[str, float], bars: dict[str, Bars], listed: dict[str, dict]) -> dict[str, float]:
    """Keep the most traded code of each company. Codes belong to one company when they share the
    issuer part of a US ISIN (or a whole foreign one), the name without its share class, or every
    bar of the month: a renamed or failed company can be listed under two tickers."""
    kept: dict[str, float] = {}
    for group in _company_groups(values, bars, listed):
        best = min(group, key=lambda c: (-values[c], not listed[c]["active"], bool(OLD_CODE.search(c)), c))
        kept[best] = values[best]
    return kept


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
    t_hi = pos_maxs[m - 1] if m > 0 and len(pos_maxs) >= m else 0.0
    r = min(top_n, m)
    t_top_lo = pos_mins[r - 1] if r > 0 and len(pos_mins) >= r else 0.0

    h_cutoff: str | None = None
    if k > 0:
        definite_others = []
        for g, lo, hi in g_bounds:
            if hi < t_lo and lo > s_min:
                if len(g) == 1:
                    definite_others.append(g[0])
                else:
                    best = max(g, key=lambda c: v_min[c])
                    if all(v_min[best] > v_max[other] for other in g if other != best):
                        definite_others.append(best)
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
        self.failed: dict[str, dict[str, str]] = {"eod": {}, "splits": {}}
        self.known: set[str] = set()       # every code in the symbol lists, whatever its type
        self.not_ready: list[int] = []
        self.refused: dict[str, str] = {}
        self.new_years: list[str] = []
        self.rechosen_years: list[str] = []
        self.changed_years: list[str] = []
        self.volume_check_calls = 0
        self._decisions_cache: dict[tuple[str, str], list[SplitDecision]] = {}
        self._confirmed_ever: set[str] = set()
        self._failed_close: dict[int, dict[str, float]] = {}
        self._dec_close: dict[int, dict[str, float]] = {}
        saved = raw.keys("sample/members-")
        self.members: dict[str, dict] = json.loads(raw.read(saved[-1])) if saved else {}

    # downloads
    def fetch_batch(self, kind: str, codes: list[str], day: date) -> bool:
        """Fetch the history (`eod`) or split list of each code into one file named for `day`; False,
        with nothing stored, when the day ended meanwhile. Codes that keep failing are noted and left."""
        def one(code: str) -> str | None:
            what = f"{kind} of {code}"
            body = self.client.get(f"{kind}/{code}.US", what, 1, fmt="csv")
            if kind == "eod" and body is not None and body.split() == [b"Value"]:
                return None          # EODHD's answer for a stock it has no prices of
            text = None if body is None else check_csv(body, "date", what)
            # A stock without splits has an empty list; a history without a day is no history.
            return None if text is None or (kind == "eod" and not next(rows(text), None)) else text

        failures = self.failed[kind]
        texts, failed, stopped = run_all(one, [c for c in codes if c not in failures])
        failures |= {code: str(e) for code, e in failed.items()}
        same_day = self.client.today() == day
        # When EODHD no longer has what an earlier file holds, that file stays the latest.
        latest = self.raw.latest(kind)
        texts = {c: t for c, t in texts.items()
                 if t is not None or c not in latest or c in self.raw.files[latest[c]]["missing"]}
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

    def symbols(self, which: str, since: str = "") -> list[dict]:
        existing = self.raw.keys(f"symbols/{which}-")
        if existing and since and fetched_on(existing[-1]) >= since:
            return json.loads(self.raw.read(existing[-1]))
        stem = f"symbols/{which}-{self.client.today()}"
        keys = self.raw.keys(stem)
        if not keys:
            what = f"the list of {which} symbols"
            params = {"delisted": 1} if which == "delisted" else {}
            body = self.client.get("exchange-symbol-list/US", what, 1, fmt="json", **params)
            try:
                found = json.loads(body or b"")
            except ValueError:
                found = None
            if not isinstance(found, list) or not found or not all(isinstance(s, dict) and s.get("Code") for s in found):
                raise EodhdError(f"EODHD's answer for {what} is not a list of symbols")
            keys = [self.raw.write(stem, ".json.gz", body)]
        return json.loads(self.raw.read(keys[-1]))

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

    def _load_decisions(self, codes: Iterable[str], fallback_splits: dict[str, list[tuple[str, float]]]) -> dict[str, list[SplitDecision]]:
        """Run the shared split-basis rule on stored histories for `codes`, caching by (code, fetch day)."""
        latest = self.raw.latest("eod")
        to_read = []
        out: dict[str, list[SplitDecision]] = {}
        for code in codes:
            if code not in latest:
                continue
            hist_day = fetched_on(latest[code])
            if (code, hist_day) in self._decisions_cache:
                out[code] = self._decisions_cache[code, hist_day]
            else:
                to_read.append(code)
        for code, text in self.raw.texts("eod", to_read):
            hist_day = fetched_on(latest[code])
            if text is None:
                decs: list[SplitDecision] = []
            else:
                paired = self._paired_splits(code, hist_day, fallback_splits[code])
                decs = decide_csv(text, paired, hist_day)
            self._decisions_cache[code, hist_day] = decs
            out[code] = decs
        return out

    def _reference_for(self, year: int) -> dict[str, DayIndex]:
        ref: dict[str, DayIndex] = {}
        for d in self._december_sessions(year):
            ds = d.isoformat()
            found = self.market_days.day(ds)
            if found:
                ref[ds] = _index_day(found)
        return ref

    def _is_same_foreign_series(self, code: str, year: int, splits_code: list[tuple[str, float]]) -> bool:
        """Whether an unchecked earlier-year code is the same continuous foreign series that failed
        `market_days` in a later year (without ever confirming, and without crashing to OTC pennies)."""
        if code in self._confirmed_ever:
            return False
        failed_later = [y for y, codes in self._failed_close.items() if y > year and code in codes]
        if not failed_later:
            return False
        y_late = min(failed_later)
        span = [y for y in sorted(self._dec_close) if year <= y <= y_late]
        if not span or span[0] != year or span[-1] != y_late:
            return False
        if any(code not in self._dec_close[y] for y in span):
            return False
        for y_a, y_b in zip(span, span[1:]):
            p_a, p_b = self._dec_close[y_a][code], self._dec_close[y_b][code]
            factor = math.prod(r for d, r in splits_code if f"{y_a - 1}-12-15" < d <= f"{y_b - 1}-12-15")
            if not (0.1 <= p_b / (p_a / factor) <= 10.0):
                return False
        p_early = self._dec_close[year][code]
        p_late = self._dec_close[y_late][code]
        total_factor = math.prod(r for d, r in splits_code if f"{year - 1}-12-15" < d <= f"{y_late - 1}-12-15")
        p_early_adj = p_early / total_factor
        # Failed US companies move to OTC after collapsing to penny prices; keep those.
        if p_late < 5.0:
            return False
        if p_late < 100.0 and p_late / p_early_adj < 0.25:
            return False
        return True

    def _seed_later_market_checks(self, later_years: list[int], stocks: dict[str, dict], old: dict[str, Bars]) -> None:
        """Populate later-year market-days outcomes from stored lake files (zero API calls) when
        choosing earlier unchecked years while later years are already chosen."""
        latest_splits = self.raw.latest("splits")
        for year in sorted(later_years, reverse=True):
            bars, sessions, as_of, _ = self.december(year, stocks, old)
            if not bars:
                continue
            closes = {}
            real_by_code = {}
            for code, code_bars in bars.items():
                real = [b for b in code_bars if abs(b[1] - PLACEHOLDER) > 0.001]
                if real:
                    closes[code] = statistics.median(b[1] for b in real)
                    real_by_code[code] = real
            self._dec_close[year] = closes
            ref = self._reference_for(year)
            if not ref:
                continue
            current = [c for c in real_by_code if c in latest_splits and fetched_on(latest_splits[c]) >= as_of]
            splits = {c: split_ratios(t) for c, t in self.raw.texts("splits", current) if t is not None}
            for code, real in real_by_code.items():
                if splits.get(code) is None:
                    continue
                res = match_market_days(real, splits[code], ref)
                if res is None:
                    continue
                if res[0]:
                    self._confirmed_ever.add(code)
                else:
                    self._failed_close.setdefault(year, {})[code] = closes[code]

    def choose_year(self, year: int, stocks: dict[str, dict], old: dict[str, Bars]) -> None:
        bars, sessions, as_of, unlisted = self.december(year, stocks, old)
        if not bars:
            raise YearRefused(f"EODHD holds no trading for December {year - 1}: set eodhd.sample.first_year later")
        self.fetch_splits(bars, as_of, retry_missing=str(year) not in self.members)
        latest = self.raw.latest("splits")       # a list older than the volume could lack a split
        current = [code for code in bars if code in latest and fetched_on(latest[code]) >= as_of]
        splits = {code: split_ratios(text) for code, text in self.raw.texts("splits", current) if text is not None}
        left_out: dict[str, list[str]] = {}
        placeholder_days: dict[str, int] = {}
        candidates: dict[str, tuple[Bars, int]] = {}
        year_closes: dict[str, float] = {}
        for code in sorted(bars):
            real = [bar for bar in bars[code] if abs(bar[1] - PLACEHOLDER) > 0.001]
            if real:
                year_closes[code] = statistics.median(bar[1] for bar in real)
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
        self._dec_close[year] = year_closes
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
                    self._confirmed_ever.add(code)
                    confirmed[code] = True
                    ref_divs[code] = split_divs
                    if settled_all:
                        ref_settled[code] = m_label
                    kept_candidates[code] = (real, eff_sessions)
                else:
                    self._failed_close.setdefault(year, {})[code] = year_closes[code]
                    left_out.setdefault(NOT_IN_MARKET_DAYS, []).append(code)
            elif self._is_same_foreign_series(code, year, splits[code]):
                left_out.setdefault(FOREIGN_SERIES, []).append(code)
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
        unsettled: set[str] = set()
        for code, (real, eff_sessions) in candidates.items():
            if code in ref_settled:
                v_min[code] = v_max[code] = _daily_value_with_map(real, splits[code], eff_sessions, ref_divs[code])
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
                basis[code] = "safe (undecided)"
                unsettled.add(code)

        if ready_codes:
            decs = self._load_decisions(ready_codes, splits)
            for code in ready_codes:
                real, eff_sessions = candidates[code]
                d = decs.get(code)
                v_min[code] = v_max[code] = daily_value(real, splits[code], eff_sessions, decisions=d,
                                                        split_divs=ref_divs.get(code))
                basis[code] = _history_basis_label(real, splits[code], d)

        groups = _company_groups(candidates, bars, stocks)
        attempted: set[str] = set()
        while unsettled:
            needed = [c for c in _codes_needing_history(v_min, v_max, unsettled, groups, self.settings)
                      if c not in attempted]
            if not needed:
                break
            attempted.update(needed)
            before_calls = self.client.calls
            try:
                self.fetch_histories(needed, as_of)
            finally:
                self.volume_check_calls += self.client.calls - before_calls
            decs = self._load_decisions(needed, splits)
            for code in needed:
                real, eff_sessions = candidates[code]
                d = decs.get(code)
                v_min[code] = v_max[code] = daily_value(real, splits[code], eff_sessions, decisions=d,
                                                        split_divs=ref_divs.get(code))
                basis[code] = _history_basis_label(real, splits[code], d)
                unsettled.discard(code)

        values = v_min
        companies = one_code_a_company(values, bars, stocks)
        chosen = choose(companies, self.settings)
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
                "confirmed": bool(confirmed[code]),
            }
            for code in chosen["most_traded"][:30]
        ]
        self.raw.manifest.data["sample"][sy] = {
            "version": SAMPLE_VERSION,
            **self.settings, "stocks": len(bars), "days": sessions, "left_out": left_out,
            "placeholder_days": placeholder_days, "second_codes": len(values) - len(companies),
            "unlisted_codes": unlisted, "confirmed": sum(confirmed.values()), "unchecked": unchecked_count,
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
        lists = {which: self.symbols(which, since) for which in ("delisted", "active")}
        self.known = {s["Code"] for found in lists.values() for s in found}
        stocks = {s["Code"]: {**s, "active": which == "active"} for which, found in lists.items() for s in found
                  if s.get("Type") == "Common Stock"}
        reused = [code for code, s in stocks.items() if OLD_CODE.search(code) and not s["active"]]
        self.fetch_histories(reused)
        later_chosen = [int(y) for y in self.members if int(y) not in years and int(y) > min(years)]
        all_needed_years = sorted(set(years) | set(later_chosen))
        months = tuple(f"{y - 1}-12-" for y in all_needed_years)
        old, latest = {}, self.raw.latest("eod")
        for code, text in self.raw.texts("eod", reused):
            old |= _bars((r for r in rows(text or "") if r["date"].startswith(months)), fetched_on(latest[code]), code)
        if later_chosen and any(not any(self.market_days.day(d.isoformat()) for d in reversed(self._december_sessions(y)))
                                for y in years):
            self._seed_later_market_checks(later_chosen, stocks, old)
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

    def fetch_members(self, refetch_before: str) -> list[str]:
        """The history and split list of every member. Returns the codes without a history."""
        codes = sorted({c for year in self.members.values() for group in year.values() for c in group})
        self.fetch_histories(codes, refetch_before)
        latest = self.raw.latest("eod")
        return [c for c in codes if c not in latest or c in self.raw.files[latest[c]]["missing"]]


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
                 f"(volume-basis history checks: {summary.get('volume_check_calls', 0):,})")
    if summary.get("refused"):
        lines.append(f"- Refused years: {', '.join(sorted(summary['refused']))}")
    if summary.get("not_ready"):
        lines.append(f"- Not ready yet: {', '.join(map(str, sorted(summary['not_ready'])))}")
    lines.append("")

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
        left_out = meta.get("left_out") or {}
        if left_out:
            lines.append("- Left out:")
            for reason, codes in sorted(left_out.items()):
                lines.append(f"  - {reason}: {len(codes)}")
        else:
            lines.append("- Left out: none")
        lines.append("")
        top = meta.get("top_30") or []
        if top:
            lines.append("### 30 most traded")
            lines.append("")
            lines.append("| # | Code | Name | Median traded value | Volume basis | Confirmed |")
            lines.append("|---:|---|---|---:|---|---|")
            for idx, item in enumerate(top, 1):
                name = str(item.get("name") or "").replace("|", "/")
                val = float(item.get("median_traded_value", 0.0))
                basis = item.get("volume_basis") or ""
                conf = "yes" if item.get("confirmed") else "no"
                lines.append(f"| {idx} | {item['code']} | {name} | ${val:,.0f} | {basis} | {conf} |")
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
        "left_out": {y: raw.manifest.data["sample"][y]["left_out"] for y in touched},
        "report_path": None,
    }
    if reports_dir is not None:
        summary["report_path"] = str(write_report(reports_dir, raw.manifest.data, work.members, summary))
    return summary
