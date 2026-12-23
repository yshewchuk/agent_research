"""The US equity session shared by five-minute curation, its quality checks and paper trading."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
from functools import cache
from zoneinfo import ZoneInfo

import pandas as pd

EXCHANGE_TZ = "America/New_York"
BAR = pd.Timedelta(minutes=5)


@cache
def schedule(year: int) -> dict[date, tuple[int, int]]:
    """Regular open and close in minutes past local midnight, including early closes."""
    import exchange_calendars as xc

    calendar = xc.get_calendar("XNYS", start=f"{year}-01-01", end=f"{year}-12-31")
    hours = calendar.schedule
    opens = hours["open"].dt.tz_convert(EXCHANGE_TZ)
    closes = hours["close"].dt.tz_convert(EXCHANGE_TZ)
    return {day.date(): (o.hour * 60 + o.minute, c.hour * 60 + c.minute)
            for day, o, c in zip(hours.index, opens, closes)}


def trade_dates(starts: pd.Series) -> pd.Series:
    # Massive's overnight session starts on the preceding evening from Dec 6, 2026.
    overnight = (starts >= pd.Timestamp("2026-12-06 21:00", tz=EXCHANGE_TZ)) & (starts.dt.hour >= 21)
    return (starts + pd.to_timedelta(overnight.astype(int), unit="D")).dt.date


def regular_mask(starts: pd.Series) -> pd.Series:
    days = starts.dt.date
    bounds = {d: schedule(d.year).get(d, (0, 0)) for d in days.unique()}
    minutes = starts.dt.hour * 60 + starts.dt.minute
    return ((starts == starts.dt.tz_convert("UTC").dt.floor("5min"))
            & (minutes >= days.map({d: o for d, (o, _) in bounds.items()}))
            & (minutes < days.map({d: c for d, (_, c) in bounds.items()})))


# ---------- which sessions there are, and when each opens and closes ----------

def _time(day: date, side: int) -> datetime:
    minutes = schedule(day.year)[day][side]
    return datetime.combine(day, time(minutes // 60, minutes % 60), ZoneInfo(EXCHANGE_TZ))


def opens(day: date) -> datetime:
    return _time(day, 0)


def closes(day: date) -> datetime:
    return _time(day, 1)


def sessions_between(first: date, last: date) -> list[date]:
    """Every session from `first` to `last`, both included, in order."""
    return [d for year in range(first.year, last.year + 1) for d in sorted(schedule(year)) if first <= d <= last]


def next_session(day: date) -> date:
    """The first session after `day`."""
    return sessions_between(day + timedelta(days=1), day + timedelta(days=30))[0]


def last_completed(now: datetime) -> date:
    """The latest session whose close has passed at `now`, on early-close days too."""
    today = now.astimezone(ZoneInfo(EXCHANGE_TZ)).date()
    return [d for d in sessions_between(today - timedelta(days=30), today) if closes(d) <= now][-1]
