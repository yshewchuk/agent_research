"""Days on which a foreign exchange is closed while ours is open, as counts of our trading days.

Nothing is downloaded: the holidays are those of the package exchange_calendars, as for our own exchange. For Tokyo, London and
Frankfurt (behind EFA) and Hong Kong, Seoul, Taipei and Sao Paulo (behind EEM):

    TOKYO_CLOSED.TO        sessions of ours to the next one on which Tokyo is closed, 0 on such a day
    TOKYO_CLOSED.SINCE     sessions since the last one, 0 on such a day
    TOKYO_CLOSED.LENGTH    how many of our sessions in a row that next closure lasts; during one, its whole length

Shanghai and Mumbai are left out: the package knows their holidays only through 2026.

Known in advance, or not. Exchanges publish their holidays before the year begins. Closures that came unannounced must not be
counted down to. The package keeps them for Hong Kong, Taipei and Tokyo in lists of closures that follow no rule
(`UNPLANNED`), and a new version adds new ones there, so those lists are left out as a whole, but for the days in PLANNED
that were on Hong Kong's calendar all along. SURPRISES are two more that the package has among the holidays. A day left
out counts as if the exchange had been open, before it and after it.

What remains: a government at times declares a holiday some weeks ahead (in Korea now and then, election days among them).
Such a day is counted down to from the start, so until it was declared the count says more than was known. And Taipei decides each
year which days around the New Year are closed: for a year whose list the package does not have yet, its rules stand in.
"""
from __future__ import annotations

from datetime import date
from functools import cache
from importlib.metadata import version

import numpy as np
import pandas as pd

from .. import series as series_rules
from .events import UNIT, counts, sessions_between

SOURCE = "foreign_holidays"
VERSION = 2                 # of the rules below, as in prices.py
FIRST_DAY = date(2000, 1, 1)       # the lists were checked from here on
EXCHANGES = {"TOKYO": ("XTKS", "the Tokyo exchange"), "LONDON": ("XLON", "the London exchange"), "FRANKFURT": ("XFRA", "the Frankfurt exchange"),
             "HONG_KONG": ("XHKG", "the Hong Kong exchange"), "SEOUL": ("XKRX", "the Seoul exchange"),
             "TAIPEI": ("XTAI", "the Taipei exchange"), "SAO_PAULO": ("BVMF", "the Sao Paulo exchange")}
# the package's lists of closures that follow no rule, by exchange: storms, a failed trading system
UNPLANNED = {"XTKS": "EquityTradingSystemFailure", "XHKG": "HKAdhocClosures", "XTAI": "typhoons"}
PLANNED = {"XHKG": ("2010-04-06", "2012-10-02", "2015-04-07", "2015-09-03", "2022-09-12")}
# London: the Queen's funeral. Taipei: typhoon Talim, a bank holiday in the package
SURPRISES = {"XLON": ("2022-09-19",), "XTAI": ("2005-09-01",)}
KNOWN = "in advance (exchanges publish their holidays before the year begins); usable on its own day"
NOTE = ("Closures that came unannounced, such as for a storm, are not counted. A holiday declared only weeks ahead is counted as if it had "
        "been known from the start.")


@cache
def closed_days(code: str, last: date) -> frozenset[date]:
    """The weekdays from FIRST_DAY to `last` on which an exchange was to be closed."""
    import exchange_calendars as xc

    calendar = xc.get_calendar(code, start=FIRST_DAY.isoformat(), end=last.isoformat())
    weekdays = pd.date_range(FIRST_DAY, last, freq="B")           # Tokyo opened on 4 January 2000
    unplanned = {day.isoformat() for day in _unplanned(code)} - set(PLANNED.get(code, ())) | set(SURPRISES.get(code, ()))
    return frozenset(day.date() for day in weekdays.difference(calendar.sessions) if day.date().isoformat() not in unplanned)


def _unplanned(code: str) -> list[date]:
    from importlib import import_module

    if code not in UNPLANNED:
        return []
    return [day.date() for day in getattr(import_module(f"exchange_calendars.exchange_calendar_{code.lower()}"), UNPLANNED[code])]


def lengths(closed: np.ndarray) -> np.ndarray:
    """On each session, how many closed ones there are in a row in the closure under way or else the next; NaN after the last."""
    out = np.full(len(closed), np.nan)
    edges = np.flatnonzero(np.diff(np.r_[False, closed, False]))
    for start, stop in zip(edges[-2::-2], edges[::-2]):
        out[:stop] = stop - start                                    # from the last closure back: the nearest one stays
    return out


def build(first: date, last: date) -> tuple[pd.DataFrame | None, dict[str, dict]]:
    """The rows of every series for the sessions from `first` to `last`, and their catalogue entries. Closures are
    looked for to the end of the next year, as an exchange can go half a year without one."""
    sessions = sessions_between(FIRST_DAY, date(last.year + 1, 12, 31))
    inside = np.array([first <= day <= last for day in sessions])
    frames, entries = [], {}
    for place, (code, exchange) in EXCHANGES.items():
        days = closed_days(code, sessions[-1])
        closed = np.array([day in days for day in sessions])
        to, since = counts(sessions, [day for day, c in zip(sessions, closed) if c])
        what = f"US session on which {exchange} is closed (0 on such a day)"
        for ending, values, text in (
                ("TO", to, f"trading days to the next {what}"), ("SINCE", since, f"trading days since the last {what}"),
                ("LENGTH", lengths(closed), f"how many US sessions in a row the closure of {exchange} lasts: the one under way, or else the next one")):
            keep = inside & np.isfinite(values)
            if not keep.any():
                continue
            have, name = [day for day, k in zip(sessions, keep) if k], f"{place}_CLOSED.{ending}"
            frames.append(pd.DataFrame({"ticker": name, "date": have, "known_date": have, "value": values[keep]}))
            entries[name] = series_rules.entry(text, UNIT, SOURCE, have[0], have[-1], KNOWN, note=NOTE)
    return (pd.concat(frames, ignore_index=True) if frames else None), entries


def fingerprint() -> str:
    """What the series are built from, besides the span."""
    return f"{VERSION}:{version('exchange-calendars')}"
