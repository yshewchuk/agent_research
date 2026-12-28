"""The coming sessions of the US stock exchange, as its published rules give them.

For `data.next_session` (market.py). Everything here follows from a date and the rules for holidays
and early closes, which the exchange publishes years ahead. The days that have bars are not looked at:
they would show a session that was cancelled at short notice before anyone knew. So a day of mourning, a
storm, or the days after 11 September 2001 are sessions here, and the days before them do not tell.
The three early closes that followed no rule (1997-12-26, 1999-12-31, 2003-12-26) are not marked.
tests/test_exchange_days.py holds the rules against the calendar the engine itself uses.
"""
from __future__ import annotations

from datetime import date, timedelta
from functools import cache

import numpy as np

FIRST_YEAR = 1981                       # before it there were other holidays, such as election day
MOST_AHEAD = 60                         # sessions; a few months, for which holidays are always known
COLUMNS = ("weekday", "day", "month", "left_in_month", "after_holiday", "short")


def _nth(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    return first + timedelta((weekday - first.weekday()) % 7 + 7 * (n - 1))


def _good_friday(year: int) -> date:
    """Two days before Easter Sunday (the Gregorian rule)."""
    century, moon = year // 100, year % 19
    full = (19 * moon + century - century // 4 - (century - (century + 8) // 25 + 1) // 3 + 15) % 30
    rest = (32 + 2 * (century % 4) + 2 * (year % 100 // 4) - full - year % 100 % 4) % 7
    late = (moon + 11 * full + 22 * rest) // 451
    month, day = divmod(full + rest - 7 * late + 114, 31)
    return date(year, month, day + 1) - timedelta(2)


def _observed(day: date) -> date:
    return day + timedelta({5: -1, 6: 1}.get(day.weekday(), 0))


def holidays(year: int) -> set[date]:
    out = {_nth(year, 2, 0, 3), _good_friday(year), _nth(year, 6, 0, 1) - timedelta(7), _observed(date(year, 7, 4)),
           _nth(year, 9, 0, 1), _nth(year, 11, 3, 4), _observed(date(year, 12, 25))}
    if date(year, 1, 1).weekday() != 5:                       # on a Saturday it is not made up for
        out.add(_observed(date(year, 1, 1)))
    if year >= 1998:
        out.add(_nth(year, 1, 0, 3))
    if year >= 2022:
        out.add(_observed(date(year, 6, 19)))
    return out


def short_days(year: int) -> set[date]:
    """Days that close early."""
    out, third, fifth = set(), date(year, 7, 3), date(year, 7, 5)
    if date(year, 12, 24).weekday() < 4:
        out.add(date(year, 12, 24))
    if year >= 1992:
        out.add(_nth(year, 11, 3, 4) + timedelta(1))
    if year >= 1995 and third.weekday() in (0, 1, 3) or year >= 2013 and third.weekday() == 2:
        out.add(third)
    if 1995 <= year < 2013 and fifth.weekday() == 4:
        out.add(fifth)
    return out


@cache
def _year(year: int) -> np.ndarray:
    """One row per session of a year: its day (since 1970-01-01), then COLUMNS."""
    closed, short, first = holidays(year), short_days(year), date(year, 1, 1)
    days = [d for d in (first + timedelta(n) for n in range((date(year + 1, 1, 1) - first).days))
            if d.weekday() < 5 and d not in closed]
    rows = np.array([(d.toordinal() - date(1970, 1, 1).toordinal(), d.weekday(), d.day, d.month, 0, 0, d in short) for d in days],
                    dtype=np.int64)
    for month in range(1, 13):
        mine = np.flatnonzero(rows[:, 3] == month)
        rows[mine, 4] = mine[-1] - mine
    last = first - timedelta({0: 3, 6: 2}.get(first.weekday(), 1))        # of the year before: its last weekday is always a session
    here = rows[:, 0].astype("datetime64[D]")
    rows[:, 5] = np.busday_count(np.append(np.datetime64(last, "D"), here[:-1]), here) > 1
    return rows


def coming(days: np.ndarray, ahead: int) -> dict[str, np.ndarray]:
    """For each day (whole days since 1970-01-01, in order), what is known of the `ahead`-th session after it."""
    first, last = (int(str(np.datetime64(int(days[k]), "D"))[:4]) for k in (0, -1))
    if first < FIRST_YEAR:
        raise ValueError(f"the exchange's calendar is kept from {FIRST_YEAR} on, and these bars start in {first}")
    rows = np.concatenate([_year(year) for year in range(first, last + 2)])
    found = rows[np.searchsorted(rows[:, 0], days, side="right") + ahead - 1]
    out = {name: found[:, k] for k, name in enumerate(COLUMNS, 1)}
    return {name: v == 1 if name in ("after_holiday", "short") else v for name, v in out.items()}
