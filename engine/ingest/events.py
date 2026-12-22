"""Scheduled events as series: where a day stands in the calendar, counted in trading days.

Nothing is downloaded. The series are computed when the curated zone is built, from the
exchange calendar (engine/sessions.py) and from the table of scheduled days in
engine/ingest/event_dates.py:

    OPEX.TO        OPEX.SINCE         the monthly option expiry: the third Friday of the month,
                                      or the session before it when the exchange is closed
    QOPEX.TO       QOPEX.SINCE        the quarterly expiry: that of March, June, September, December
    MONTH_END.TO   MONTH_END.SINCE    the last session of the month
    QTR_END.TO     QTR_END.SINCE      the last session of the quarter
    FOMC.TO        FOMC.SINCE         a scheduled Federal Reserve decision day
    CPI.TO         CPI.SINCE          a scheduled release day of the Consumer Price Index
    JOBS.TO        JOBS.SINCE         a scheduled release day of the Employment Situation

`X.TO` on a session is the number of sessions still to come up to the next such day: 0 on the
day itself, 1 on the session before. `X.SINCE` is the number of sessions since the last one: 0
on the day itself, 1 on the session after. A day on which the exchange is closed (a jobs report
on Good Friday) counts as the next session, the first on which the market can answer it.

Each value is known on its own day: the schedules are published long before. Two limits follow
from using calendars as they turned out. An unscheduled closure of the exchange (a storm, a day
of mourning) shortens the counts on the days before it by one, which nobody knew then. And the
scheduled days are the ones in the table, so a release that was moved or cancelled still counts
on the day it had been scheduled for (event_dates.MOVED lists them).
"""
from __future__ import annotations

from datetime import date, timedelta
from functools import cache

import numpy as np
import pandas as pd

from .. import series as series_rules
from . import event_dates

SOURCE = "events"
UNIT = "trading days"
CALENDAR_KNOWN = "in advance (it is computed from the exchange calendar); usable on its own day"
TABLE_KNOWN = "in advance (the schedule is published before the year begins); usable on its own day"
CALENDAR_NOTE = ("Counted on the exchange calendar as it turned out: an unscheduled closure shortens the counts "
                 "before it by one.")
TABLE_NOTE = ("As scheduled: a release that was moved or cancelled counts on the day it had been scheduled for. "
              "Unscheduled meetings are not counted.")
CALENDAR_EVENTS = {
    "OPEX": "the monthly option expiry (the third Friday, or the session before it when the exchange is closed)",
    "QOPEX": "the quarterly option expiry (the monthly expiry of March, June, September and December)",
    "MONTH_END": "the last session of the month",
    "QTR_END": "the last session of the quarter",
}


@cache
def _sessions_of_years(first_year: int, last_year: int) -> tuple[date, ...]:
    import exchange_calendars as xc

    calendar = xc.get_calendar("XNYS", start=f"{first_year}-01-01", end=f"{last_year}-12-31")
    return tuple(d.date() for d in calendar.sessions)


def sessions_between(first: date, last: date) -> list[date]:
    """The exchange's sessions (XNYS, as in engine/sessions.py) from `first` to `last`, in order."""
    return [d for d in _sessions_of_years(first.year, last.year) if first <= d <= last]


def third_friday(year: int, month: int) -> date:
    d = date(year, month, 1)
    return d + timedelta(days=(4 - d.weekday()) % 7 + 14)


def calendar_events(kind: str, sessions: list[date]) -> list[date]:
    """The sessions that are an event of this kind, among `sessions` (which must be whole months
    for the month and quarter ends to be right: `build` pads its span)."""
    if not sessions:
        return []
    have = set(sessions)
    months = sorted({(d.year, d.month) for d in sessions})
    if kind in ("OPEX", "QOPEX"):
        out = []
        for year, month in months:
            if kind == "QOPEX" and month % 3:
                continue
            day = third_friday(year, month)
            while day not in have and day.month == month and day.day > 1:
                day -= timedelta(days=1)             # the exchange is closed: the session before
            if day in have:
                out.append(day)
        return out
    last_of = {}
    for d in sessions:
        last_of[(d.year, d.month)] = d               # sessions are in order: the last one stays
    if kind == "MONTH_END":
        return sorted(last_of.values())
    return sorted(d for (year, month), d in last_of.items() if month % 3 == 0)


def counts(sessions: list[date], events: list[date]) -> tuple[np.ndarray, np.ndarray]:
    """(to, since) for each session: sessions to the next event on or after it, and sessions since
    the last event on or before it. NaN where there is no such event. An event on a day that is
    not a session counts as the next session."""
    days = np.array(sessions, dtype="datetime64[D]").astype(np.int64)
    when = np.array(events, dtype="datetime64[D]").astype(np.int64)
    when = when[when >= days[0]] if len(days) else when      # an event before the first session is not in the span
    at = np.unique(np.searchsorted(days, when, side="left"))
    at = at[at < len(days)]
    here = np.arange(len(days))
    to = np.full(len(days), np.nan)
    since = np.full(len(days), np.nan)
    if len(at):
        nxt = np.searchsorted(at, here, side="left")
        ok = nxt < len(at)
        to[ok] = at[nxt[ok]] - here[ok]
        prev = np.searchsorted(at, here, side="right") - 1
        ok = prev >= 0
        since[ok] = here[ok] - at[prev[ok]]
    return to, since


def build(first: date, last: date) -> tuple[pd.DataFrame, dict[str, dict]]:
    """The rows of every event series for the sessions from `first` to `last`, and their
    catalogue entries. Events are found a quarter beyond each end, so the counts at the edges
    are right; a table's series has values only where the table reaches: from its first listed
    day to its last."""
    if last < first:
        raise ValueError("the last day is before the first")
    pad_first = date(first.year - 1, 10, 1) if first.month <= 3 else date(first.year, 1, 1)
    pad_last = date(last.year + 1, 3, 31) if last.month >= 10 else date(last.year, 12, 31)
    padded = sessions_between(pad_first, pad_last)
    inside = np.array([first <= d <= last for d in padded], dtype=bool)
    frames, entries = [], {}

    def add(name: str, values: np.ndarray, what: str, known: str, note: str) -> None:
        keep = inside & np.isfinite(values)
        if not keep.any():
            return
        days = [d for d, k in zip(padded, keep) if k]
        frames.append(pd.DataFrame({"ticker": name, "date": days, "known_date": days, "value": values[keep]}))
        entries[name] = series_rules.entry(what, UNIT, SOURCE, days[0], days[-1], known, note=note)

    def both(kind: str, events: list[date], what: str, known: str, note: str, table: bool = False) -> None:
        to, since = counts(padded, events)
        if table:
            # before the table's first day and after its last there are events it does not list: no
            # count is right there. Between them both counts exist.
            inside_table = np.isfinite(to) & np.isfinite(since)
            to, since = np.where(inside_table, to, np.nan), np.where(inside_table, since, np.nan)
        add(f"{kind}.TO", to, f"trading days to the next of: {what} (0 on the day itself)", known, note)
        add(f"{kind}.SINCE", since, f"trading days since the last of: {what} (0 on the day itself)", known, note)

    for kind, what in CALENDAR_EVENTS.items():
        both(kind, calendar_events(kind, padded), what, CALENDAR_KNOWN, CALENDAR_NOTE)
    for kind in event_dates.KINDS:
        both(kind, event_dates.scheduled(kind), event_dates.WHAT[kind], TABLE_KNOWN, TABLE_NOTE, table=True)
    frame = pd.concat(frames, ignore_index=True) if frames else None
    return frame, entries


def fingerprint() -> str:
    """What the event series are built from, besides the span: the table and the calendar package."""
    from importlib.metadata import version

    from ..util import canonical_json, sha256_hex

    table = {k: [d.isoformat() for d in event_dates.scheduled(k)] for k in event_dates.KINDS}
    return sha256_hex(canonical_json({"table": table, "XNYS": version("exchange-calendars")}))
