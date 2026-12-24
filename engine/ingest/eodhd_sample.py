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
Raw files keep the prices as received.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
from datetime import date, timedelta
from typing import Iterable

from ..cache import Cache
from ..config import ConfigError
from ..sessions import sessions_between
from ..storage import Storage
from ..util import canonical_json
from .eodhd import (MAX_FAILURES, RECENT_DAYS, DailyLimitReached, EodhdClient, EodhdError, RawZone, check_csv,
                    fetched_on, rows, run_all)
from .eodhd_volume import (SplitDecision, decide_csv, is_decidable, safe_divisor, upper_divisor)

DEFAULTS = {"first_year": 2008, "most_traded": 1000, "smaller": 500, "smaller_min_daily_value": 1_000_000}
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

Bars = list[tuple[str, float, float, str]]     # (day, close as traded, volume, day the bar was fetched)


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


def _bar_divisor(day: str, fetched: str, splits: list[tuple[str, float]],
                 decisions: list[SplitDecision] | None, mode: str) -> float:
    if decisions is not None:
        covered: set[str] = set()
        divisor = 1.0
        for dec in decisions:
            in_range = [d for d in dec.iso_days if day < d <= fetched]
            if not in_range:
                continue
            if len(in_range) == len(dec.iso_days):
                divisor *= dec.divisor if math.isfinite(dec.divisor) else safe_divisor(dec.ratio)
                covered.update(in_range)
        for d, r in _combine_str_splits(splits):
            if day < d <= fetched and d not in covered:
                divisor *= safe_divisor(r) if mode == "safe" else (upper_divisor(r) if is_decidable(r) else safe_divisor(r))
        return divisor
    divisor = 1.0
    for d, r in _combine_str_splits(splits):
        if day < d <= fetched:
            if mode == "upper" and is_decidable(r):
                divisor *= upper_divisor(r)
            else:
                divisor *= safe_divisor(r)
    return divisor


def daily_value(bars: Bars, splits: list[tuple[str, float]], sessions: int,
                decisions: list[SplitDecision] | None = None, *, mode: str = "safe") -> float:
    """The median day's traded value, with volume put back on its as-traded basis using `decisions`
    from the shared split-basis rule (or `safe`/`upper` bounds before a history is checked)."""
    values = [close * volume / _bar_divisor(day, fetched, splits, decisions, mode)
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
    def __init__(self, client: EodhdClient, raw: RawZone, settings: dict):
        self.client, self.raw, self.settings = client, raw, settings
        self.failed: dict[str, dict[str, str]] = {"eod": {}, "splits": {}}
        self.known: set[str] = set()       # every code in the symbol lists, whatever its type
        self.not_ready: list[int] = []
        self.refused: dict[str, str] = {}
        self.new_years: list[str] = []
        self.volume_check_calls = 0
        self._decisions_cache: dict[tuple[str, str], list[SplitDecision]] = {}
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

    def fetch_splits(self, codes: Iterable[str], since: str) -> None:
        """The split list of each code, unless one fetched on or after `since` is held. One that
        EODHD did not have is asked for again on a later day."""
        latest, today = self.raw.latest("splits"), self.client.today().isoformat()
        pending = [c for c in sorted(codes) if c not in latest or fetched_on(latest[c]) < since
                   or (c in self.raw.files[latest[c]]["missing"] and fetched_on(latest[c]) < today)]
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

    def choose_year(self, year: int, stocks: dict[str, dict], old: dict[str, Bars]) -> None:
        bars, sessions, as_of, unlisted = self.december(year, stocks, old)
        if not bars:
            raise YearRefused(f"EODHD holds no trading for December {year - 1}: set eodhd.sample.first_year later")
        self.fetch_splits(bars, as_of)
        latest = self.raw.latest("splits")       # a list older than the volume could lack a split
        current = [code for code in bars if code in latest and fetched_on(latest[code]) >= as_of]
        splits = {code: split_ratios(text) for code, text in self.raw.texts("splits", current) if text is not None}
        left_out: dict[str, list[str]] = {}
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

        # Resolve split volume basis: use stored histories first, then fetch full histories only
        # for stocks whose place in the sample depends on the answer.
        latest_eod = self.raw.latest("eod")
        ready_codes = []
        v_min: dict[str, float] = {}
        v_max: dict[str, float] = {}
        basis: dict[str, str] = {}
        unsettled: set[str] = set()
        for code, (real, eff_sessions) in candidates.items():
            rel = _relevant_splits(real, splits[code])
            if not rel:
                v_min[code] = v_max[code] = daily_value(real, [], eff_sessions)
                basis[code] = "as_traded"
            elif not any(is_decidable(r) for _, r in rel):
                v_min[code] = v_max[code] = daily_value(real, splits[code], eff_sessions, mode="safe")
                basis[code] = "safe (small split)"
            elif self._history_ready(code, rel, as_of, latest_eod):
                ready_codes.append(code)
            else:
                v_min[code] = daily_value(real, splits[code], eff_sessions, mode="safe")
                v_max[code] = daily_value(real, splits[code], eff_sessions, mode="upper")
                basis[code] = "safe (undecided)"
                unsettled.add(code)

        if ready_codes:
            decs = self._load_decisions(ready_codes, splits)
            for code in ready_codes:
                real, eff_sessions = candidates[code]
                d = decs.get(code)
                v_min[code] = v_max[code] = daily_value(real, splits[code], eff_sessions, decisions=d)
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
                v_min[code] = v_max[code] = daily_value(real, splits[code], eff_sessions, decisions=d)
                basis[code] = _history_basis_label(real, splits[code], d)
                unsettled.discard(code)

        values = v_min
        companies = one_code_a_company(values, bars, stocks)
        self.members[str(year)] = choose(companies, self.settings)
        self.new_years.append(str(year))
        self.raw.manifest.data["sample"][str(year)] = {
            **self.settings, "stocks": len(bars), "days": sessions, "left_out": left_out,
            "placeholder_days": placeholder_days, "second_codes": len(values) - len(companies),
            "unlisted_codes": unlisted}

    def choose_years(self) -> None:
        years = [y for y in range(self.settings["first_year"], self.client.today().year + 1) if str(y) not in self.members]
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
        months = tuple(f"{y - 1}-12-" for y in years)
        old, latest = {}, self.raw.latest("eod")
        for code, text in self.raw.texts("eod", reused):
            old |= _bars((r for r in rows(text or "") if r["date"].startswith(months)), fetched_on(latest[code]), code)
        try:
            for year in years:
                try:
                    self.choose_year(year, stocks, old)
                except YearRefused as e:
                    self.refused[str(year)] = str(e)
        finally:
            if self.new_years:
                self.raw.write(f"sample/members-{self.client.today()}", ".json.gz", canonical_json(self.members))

    def fetch_members(self, refetch_before: str) -> list[str]:
        """The history and split list of every member. Returns the codes without a history."""
        codes = sorted({c for year in self.members.values() for group in year.values() for c in group})
        self.fetch_histories(codes, refetch_before)
        latest = self.raw.latest("eod")
        return [c for c in codes if c not in latest or c in self.raw.files[latest[c]]["missing"]]


def ingest_eodhd_sample(client: EodhdClient, storage: Storage, cache: Cache, settings: dict,
                        refetch_before: date | None = None) -> dict:
    """Resumable: a run that is interrupted, or stops at the day's limit, goes on where it was.
    `refetch_before` downloads again what the members' files fetched before that day hold."""
    if refetch_before and refetch_before > client.today():
        raise ValueError("the day to download again from cannot be in the future")
    raw = RawZone(storage, cache, client.today)
    work = _Sample(client, raw, settings)
    stopped, no_history = None, []
    try:
        work.choose_years()
        no_history = work.fetch_members(refetch_before.isoformat() if refetch_before else "")
    except DailyLimitReached as e:
        stopped = str(e)
    finally:
        raw.manifest.data["refused_years"] = work.refused
        raw.save()
    sizes = {y: sum(map(len, groups.values())) for y, groups in work.members.items()}
    return {"downloaded_files": raw.downloaded, "calls": client.calls, "stopped": stopped, "years": sizes,
            "new_years": work.new_years, "not_ready": work.not_ready, "no_history": no_history, "failed": work.failed,
            "refused": work.refused, "volume_check_calls": work.volume_check_calls,
            "left_out": {y: raw.manifest.data["sample"][y]["left_out"] for y in work.new_years}}
