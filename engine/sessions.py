"""The US equity session shared by five-minute curation and its quality checks."""
from __future__ import annotations

from datetime import date
from functools import cache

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
