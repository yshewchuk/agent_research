"""Prices of things that are not traded here, from EODHD's end-of-day files: currencies, gold and oil.

`series.prices.codes` in config/data.yaml names the series, {name: EODHD's code}. Two kinds of code:

- a fund listed in the US (`.US`) stands in for what it holds. It closes with our funds, so a day's value is known on that
  day, like a bar;
- anything else, such as a spot rate (`.FOREX`): its day ends at another hour than ours. A day is asked for once the next
  session is over, and is readable from that session on. Rows of a weekend are left out.

Value. An index that begins at 100 on its first day from 2000 on and is chained from the daily changes of the adjusted
close, so a split or a payout is no jump. EODHD adjusts the whole history anew at each payout, and sometimes corrects
a day. An index value never changes for that: a download adds days only, each by its change from the oldest day that
it shares with the days on record (it reaches OVERLAP days back), so a corrected day is made good by the next one.

Days before 2000 are left out (FIRST_DAY): there EODHD's spot rates have gaps of months and levels that do not join on.

Impossible days. A day is left out when its value is further from the last one kept than any market of its kind has moved in
a day (FAR), unless the day before was left out too and agrees with it: then the level has changed. Only days up to the one
judged are looked at, since to leave a value out for being gone the next day would tell a signal what came next. The
largest real moves stay: 10% in a day for the won in October 2008, 8% for the pound on 2016-06-24, about 25% for USO in
March 2020. A wrong day within those bounds therefore stays as well; `research check-data` names the days whose move was undone
on the next one, for the owner to look at.
"""
from __future__ import annotations

import math
import re
from bisect import bisect_right
from datetime import date, timedelta

import pandas as pd

from .. import series as series_rules
from ..cache import Cache
from ..config import ConfigError
from ..storage import Storage
from . import daily_files
from .eodhd import EodhdClient, check_csv, rows
from .events import sessions_between

SOURCE = "prices"
VERSION = 2                 # of the rules below: raise it when one changes, and the curated zone is built again
FIRST_DAY = date(2000, 1, 1)
OVERLAP = 10                # calendar days asked for again with the new ones
FAR = {True: math.log(1.5), False: math.log(1.25)}      # listed in the US or not: a move of this size, up or down
CODE_RE = re.compile(r"^[A-Za-z0-9_\-]{1,20}\.[A-Z]{1,10}\Z")
# what the codes in the template are; another one is described by its code alone
FUND = "{}. A stand-in from its US close: an index of the fund's own daily changes in US dollars, payouts included, and not {}"
RATE = "index of how many {} one US dollar buys: it rises when the dollar gains. Spot rate, whose day ends at another hour than the US close"
WHAT = {
    "UUP.US": FUND.format("Invesco DB US Dollar Index Bullish Fund, which holds futures on the US Dollar Index", "that index itself"),
    "FXE.US": FUND.format("Invesco CurrencyShares Euro Trust, which holds euros", "the exchange rate itself"),
    "FXY.US": FUND.format("Invesco CurrencyShares Japanese Yen Trust, which holds yen", "the exchange rate itself"),
    "FXB.US": FUND.format("Invesco CurrencyShares British Pound Sterling Trust, which holds pounds", "the exchange rate itself"),
    "FXA.US": FUND.format("Invesco CurrencyShares Australian Dollar Trust, which holds Australian dollars", "the exchange rate itself"),
    "FXC.US": FUND.format("Invesco CurrencyShares Canadian Dollar Trust, which holds Canadian dollars", "the exchange rate itself"),
    "GLD.US": FUND.format("SPDR Gold Shares, which holds gold", "the gold price itself"),
    "USO.US": FUND.format("United States Oil Fund, which holds futures on crude oil", "the oil price: the fund replaces its futures as "
                          "they run out, and over long spans it has lost against that price"),
    "USDCNY.FOREX": RATE.format("Chinese yuan"), "USDKRW.FOREX": RATE.format("South Korean won"),
    "USDMXN.FOREX": RATE.format("Mexican pesos"), "USDBRL.FOREX": RATE.format("Brazilian reais"),
}
CODES = {"DOLLAR": "UUP.US", "EURO": "FXE.US", "YEN": "FXY.US", "POUND": "FXB.US", "AUD": "FXA.US", "CAD": "FXC.US",
         "GOLD": "GLD.US", "OIL": "USO.US",
         "USDCNY": "USDCNY.FOREX", "USDKRW": "USDKRW.FOREX", "USDMXN": "USDMXN.FOREX", "USDBRL": "USDBRL.FOREX"}
UNIT = "index, 100 on its first day"
KNOWN_NEXT = "the next session: its day ends at another hour than the exchange's"


def listed(code: str) -> bool:
    return code.endswith(".US")


def codes_of(settings: dict) -> dict[str, str]:
    """{series: code} of `series.prices.codes`, checked; the codes of the template where the line is absent."""
    codes = settings.get("codes") or CODES
    if not isinstance(codes, dict):
        raise ConfigError("config/data.yaml: series.prices.codes must be a mapping such as {GOLD: GLD.US}")
    for name, code in codes.items():
        try:
            series_rules.check_name(name)
        except series_rules.SeriesError as e:
            raise ConfigError(f"config/data.yaml: series.prices.codes: {e}") from None
        if not isinstance(code, str) or not CODE_RE.match(code):
            raise ConfigError(f"config/data.yaml: series.prices.codes: {name} needs a code of EODHD's with its exchange, such as GLD.US")
    return dict(codes)


def last_day(code: str, through: date) -> date:
    """The latest day whose value can be read by the close of the session `through`."""
    return through if listed(code) else sessions_between(through - timedelta(days=14), through - timedelta(days=1))[-1]


def readings(text: str, code: str) -> dict[date, float]:
    """{day: adjusted close}, in order, from FIRST_DAY on. A day without a price above zero is left out, and so is a weekend."""
    found = {}
    for row in rows(text):
        try:
            day, value = date.fromisoformat(row["date"]), float(row["adjusted_close"])
        except (KeyError, ValueError):
            continue
        if day >= FIRST_DAY and day.weekday() < 5 and math.isfinite(value) and value > 0:
            found[day] = value
    return dict(sorted(found.items()))


def ingest_prices(client: EodhdClient, storage: Storage, cache: Cache, codes: dict[str, str], through: date, today: date) -> dict:
    """Bring every code up to the session `through`. One call for each that is not there yet."""
    def fetch(code: str, before: date | None) -> tuple[str | None, date]:
        # a spot rate's row for the day of the session itself can still be moving
        end, what = through if listed(code) else through - timedelta(days=1), f"the daily history of {code}"
        since = {"from": (before - timedelta(days=OVERLAP)).isoformat()} if before else {}
        body = client.get(f"eod/{code}", what, 1, fmt="csv", to=end.isoformat(), **since)
        if body is None:
            raise daily_files.SourceError(f"EODHD has no history of {code}")
        text = check_csv(body, "adjusted_close", what)
        text = daily_files.rows_from(text, lambda day: day <= end) if "," in text else text
        days = list(readings(text, code))
        if not days or before and days[0] > before:
            raise daily_files.SourceError(f"EODHD's answer for {what} holds no prices, or none of the days on record")
        return (text, days[-1]) if before is None or days[-1] > before else (None, before)

    due = {code: last_day(code, through) for code in codes.values()}
    return daily_files.ingest(SOURCE, storage, cache, due, fetch, today, names=codes)


def chained(texts: list[str], code: str) -> tuple[dict[date, float], list[date]]:
    """({day: index value}, the days left out as impossible), from a code's downloads in order."""
    index: dict[date, float] = {}
    out: list[date] = []
    newest = last = odd = None                # the last day looked at, the last value kept, and the one just left out
    for text in texts:
        days = readings(text, code)
        shared = next((day for day in days if day in index), None)
        if not days or index and shared is None:
            continue
        scale = index[shared] / days[shared] if index else 100.0 / next(iter(days.values()))
        for day, price in days.items():
            if newest and day <= newest:
                continue
            newest, value = day, price * scale
            if last and _far(value, last, code) and (odd is None or _far(value, odd, code)):
                odd = value
                out.append(day)
            else:
                index[day] = last = value
                odd = None
    return index, out


def _far(value: float, other: float, code: str) -> bool:
    return abs(math.log(value / other)) > FAR[listed(code)]


def inputs(storage: Storage) -> list[str]:
    return daily_files.inputs(storage, SOURCE, VERSION)


def curated(storage: Storage) -> tuple[pd.DataFrame | None, dict[str, dict], list[str]]:
    """The rows of every series for `series_daily`, their catalogue entries, and what they were built from."""
    names = daily_files.read_manifest(storage, SOURCE).get("names") or {}
    texts, frames, entries = daily_files.texts(storage, SOURCE), [], {}
    found = {code: made for code in names.values() if (made := chained(texts.get(code) or [], code))[0]}
    if not found:
        return None, {}, inputs(storage)
    sessions = sessions_between(min(min(index) for index, _ in found.values()),
                                max(max(index) for index, _ in found.values()) + timedelta(days=14))
    have = set(sessions)
    for name, code in sorted(names.items()):
        index, out = found.get(code, ({}, []))
        days = [day for day in index if day in have or not listed(code)]
        if not days:
            continue
        known = days if listed(code) else [sessions[bisect_right(sessions, day)] for day in days]
        frames.append(pd.DataFrame({"ticker": name, "date": days, "known_date": known, "value": [index[day] for day in days]}))
        entries[name] = series_rules.entry(WHAT.get(code, f"EODHD's prices of {code}"), UNIT, SOURCE, days[0], days[-1],
                                           series_rules.SAME_DAY if listed(code) else KNOWN_NEXT,
                                           note="Chained from the daily changes of EODHD's adjusted close.")
        if out:
            entries[name]["left_out"] = [day.isoformat() for day in out]
    return (pd.concat(frames, ignore_index=True) if frames else None), entries, inputs(storage)
