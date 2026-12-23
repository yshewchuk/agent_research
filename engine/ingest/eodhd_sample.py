"""A yearly sample of US common stocks from EODHD, failed companies included, with the daily
history and split list of every stock that was ever in it.

The members of a year are chosen from trading in the December before it and nothing later: the
most traded by value, and a draw by a hash of the code from the other stocks trading over a set
value a day. A year is chosen once.

    1  every December weekday of the years still to choose, whole market             100 calls each
    2  the two symbol lists                                                          1 call each
    3  the history of every common stock whose ticker was reused (`XYZ_old`), which
       the whole-market files leave out, with its split list                         2 calls each
    4  the split list of every other common stock that traded in those Decembers     1 call each
    5  the history of every member                                                   1 call each

A history (steps 3 and 5) is stored only with a split list fetched on the same UTC day, so a code
whose list is of an earlier day costs 1 call more: none for step 5 when a run ends in one day.

Prices come as traded, but volume is adjusted for every later split, so without step 4 a stock
that later split many times would rank too high. A stock whose split list is missing is left
out of the ranking and reported; when that is more than a few, no member is chosen.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import date, timedelta
from typing import Iterable

from ..cache import Cache
from ..config import ConfigError
from ..storage import Storage
from ..util import canonical_json, weekdays
from .eodhd import (MAX_FAILURES, RECENT_DAYS, DailyLimitReached, EodhdClient, EodhdError, RawZone, check_csv,
                    fetched_on, rows, run_all)

DEFAULTS = {"first_year": 2008, "most_traded": 1000, "smaller": 500, "smaller_min_daily_value": 1_000_000}
BULK_CALLS = 100
CODES_A_FILE = 200
OLD_CODE = re.compile(r"_old\d*$", re.IGNORECASE)
SHARE_CLASS = re.compile(r"\b(class|cl|series|adr|ads)\b.*")
MIN_SAME_DAYS = 5            # identical days that show two codes to be one company

Bars = list[tuple[str, float, float]]     # (day, close as traded, volume)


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


def traded_value(bars: Bars, splits: list[tuple[str, float]], as_of: str) -> float:
    """Value traded over the bars, with volume put back as traded. `as_of` is the day the bars
    were fetched: they cannot be adjusted for a split after it."""
    return sum(close * volume / math.prod(r for d, r in splits if day < d <= as_of) for day, close, volume in bars)


def one_code_a_company(values: dict[str, float], bars: dict[str, Bars], listed: dict[str, dict]) -> dict[str, float]:
    """Keep the most traded code of each company. Codes belong to one company when they share the
    issuer part of a US ISIN (or a whole foreign one), the name without its share class, or every
    bar of the month: a renamed or failed company can be listed under two tickers."""
    parent = {code: code for code in values}

    def root(code: str) -> str:
        while parent[code] != code:
            code = parent[code]
        return code

    first: dict[tuple, str] = {}
    for code in sorted(values):
        isin = listed[code].get("Isin") or ""
        name = re.sub(r"[^a-z0-9]", "", SHARE_CLASS.sub("", (listed[code].get("Name") or "").lower()))
        marks = [("isin", isin[:8] if isin.startswith("US") else isin) if isin else None,
                 ("name", name) if name else None,
                 ("bars", *bars[code]) if len(bars[code]) >= MIN_SAME_DAYS else None]
        for mark in filter(None, marks):
            parent[root(code)] = root(first.setdefault(mark, code))
    kept: dict[str, str] = {}
    for code in sorted(values, key=lambda c: (-values[c], not listed[c]["active"], bool(OLD_CODE.search(c)), c)):
        kept.setdefault(root(code), code)
    return {code: values[code] for code in kept.values()}


def choose(values: dict[str, float], sessions: int, settings: dict) -> dict[str, list[str]]:
    """One year's members, from {code: value traded in the December}."""
    ranked = sorted(values, key=lambda c: (-values[c], c))
    most = ranked[: settings["most_traded"]]
    others = [c for c in ranked[len(most):] if values[c] / sessions > settings["smaller_min_daily_value"]]
    drawn = sorted(others, key=lambda c: hashlib.sha256(c.encode()).hexdigest())
    return {"most_traded": most, "smaller": drawn[: settings["smaller"]]}


def _bars(text_rows, code: str | None = None) -> dict[str, Bars]:
    """{code: bars with a price and volume}, from rows of one code or of the whole market."""
    out: dict[str, Bars] = {}
    for row in text_rows:
        try:
            close, volume = float(row["close"]), float(row["volume"])
        except ValueError:
            continue
        if 0 < close < math.inf and 0 < volume < math.inf:
            out.setdefault(code or row["code"], []).append((row["date"], close, volume))
    return out


class _Sample:
    def __init__(self, client: EodhdClient, raw: RawZone, settings: dict):
        self.client, self.raw, self.settings = client, raw, settings
        self.failed: dict[str, dict[str, str]] = {"eod": {}, "splits": {}}
        self.known: set[str] = set()       # every code in the symbol lists, whatever its type
        self.not_ready: list[int] = []
        self.new_years: list[str] = []
        saved = raw.keys("sample/members-")
        self.members: dict[str, dict] = json.loads(raw.read(saved[-1])) if saved else {}

    # downloads
    def fetch_batch(self, kind: str, codes: list[str], day: date) -> bool:
        """Fetch the history (`eod`) or split list of each code into one file named for `day`; False,
        with nothing stored, when the day ended meanwhile. Codes that keep failing are noted and left."""
        def one(code: str) -> str | None:
            what = f"{kind} of {code}"
            body = self.client.get(f"{kind}/{code}.US", what, 1, fmt="csv")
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
        """The split list of each code, unless one fetched on or after `since` is held."""
        latest = self.raw.latest("splits")
        pending = [c for c in sorted(codes) if c not in latest or fetched_on(latest[c]) < since]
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

    def fetch_december(self, year: int) -> bool:
        """The whole market on each weekday of the December before `year`; False while its last
        days may not be published yet."""
        have = {k.rsplit("/", 1)[-1][:10] for k in self.raw.keys("bulk/")} | set(self.raw.manifest.data["closed_days"])
        days = [d for d in weekdays(date(year - 1, 12, 1), date(year - 1, 12, 31)) if d.isoformat() not in have]

        def one(day: date) -> bool:
            what = f"the whole market on {day}"
            body = self.client.get("eod-bulk-last-day/US", what, BULK_CALLS, date=day.isoformat(), fmt="csv")
            text = check_csv(body or b"", "date", what)
            # For a day without trading EODHD answers with the day before, and does not say so.
            if any(row["date"] == day.isoformat() for row in rows(text)):
                self.raw.write(f"bulk/{day}_{self.client.today()}", ".csv.gz", body)
                return True
            if self.client.today() - day <= timedelta(days=RECENT_DAYS):
                return False
            if next(rows(text), None) is None:
                raise EodhdError(f"EODHD's answer for {what} is empty")
            self.raw.manifest.data["closed_days"].append(day.isoformat())
            return True

        done, failed, stopped = run_all(one, days)
        for error in [stopped, *failed.values()]:
            if error:
                raise error
        return all(done.values())

    def symbols(self, which: str) -> list[dict]:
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
        keys = self.raw.keys(f"bulk/{year - 1}-12-")
        bars: dict[str, Bars] = {}
        unlisted = set()
        for key in keys:
            day = key.rsplit("/", 1)[-1][:10]
            for code, found in _bars(r for r in rows(self.raw.read(key)) if r["date"] == day).items():
                if code in stocks:
                    bars.setdefault(code, []).extend(found[:1])
                elif code not in self.known:
                    unlisted.add(code)
        for code, found in old.items():
            found = [b for b in found if b[0].startswith(f"{year - 1}-12-")]
            if found and code not in bars:
                bars[code] = found
        return bars, len(keys), max(map(fetched_on, keys), default=""), len(unlisted)

    def choose_year(self, year: int, stocks: dict[str, dict], old: dict[str, Bars]) -> None:
        bars, sessions, as_of, unlisted = self.december(year, stocks, old)
        if not bars:
            raise EodhdError(f"EODHD holds no trading for December {year - 1}: set eodhd.sample.first_year later")
        self.fetch_splits(bars, as_of)
        latest = self.raw.latest("splits")       # a list older than the volume could lack a split
        current = [code for code in bars if code in latest and fetched_on(latest[code]) >= as_of]
        splits = {code: split_ratios(text) for code, text in self.raw.texts("splits", current) if text is not None}
        unranked = sorted(code for code in bars if splits.get(code) is None)
        if len(unranked) > max(10, len(bars) // 100):
            raise EodhdError(f"{len(unranked)} of {len(bars)} stocks trading in December {year - 1} have no usable split "
                             f"list, for example {', '.join(unranked[:5])}: no member was chosen for {year}")
        values = {code: traded_value(b, splits[code], as_of) for code, b in bars.items() if code not in unranked}
        companies = one_code_a_company(values, bars, stocks)
        self.members[str(year)] = choose(companies, sessions, self.settings)
        self.new_years.append(str(year))
        self.raw.manifest.data["sample"][str(year)] = {
            **self.settings, "stocks": len(bars), "days": sessions, "unranked": unranked,
            "second_codes": len(values) - len(companies), "unlisted_codes": unlisted}

    def choose_years(self) -> None:
        years = [y for y in range(self.settings["first_year"], self.client.today().year + 1) if str(y) not in self.members]
        self.not_ready = [y for y in years if not self.fetch_december(y)]
        years = [y for y in years if y not in self.not_ready]
        if not years:
            return
        lists = {which: self.symbols(which) for which in ("delisted", "active")}
        self.known = {s["Code"] for found in lists.values() for s in found}
        stocks = {s["Code"]: {**s, "active": which == "active"} for which, found in lists.items() for s in found
                  if s.get("Type") == "Common Stock"}
        reused = [code for code, s in stocks.items() if OLD_CODE.search(code) and not s["active"]]
        self.fetch_histories(reused)
        months = tuple(f"{y - 1}-12-" for y in years)
        old = {}
        for code, text in self.raw.texts("eod", reused):
            old |= _bars((r for r in rows(text or "") if r["date"].startswith(months)), code)
        try:
            for year in years:
                self.choose_year(year, stocks, old)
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
        raw.save()
    sizes = {y: sum(map(len, groups.values())) for y, groups in work.members.items()}
    return {"downloaded_files": raw.downloaded, "calls": client.calls, "stopped": stopped, "years": sizes,
            "new_years": work.new_years, "not_ready": work.not_ready, "no_history": no_history, "failed": work.failed,
            "unranked": {y: raw.manifest.data["sample"][y]["unranked"] for y in work.new_years
                         if raw.manifest.data["sample"][y]["unranked"]}}
