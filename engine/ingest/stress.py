"""The Financial Stress Index of the US Office of Financial Research, and four of its parts.

One public file with the whole history, a row a day, no credentials. Of a later file only the days after those on record are
stored (daily_files.py), so a day keeps its value as first seen, whatever a later file says of it. A day is taken once all five
of its numbers are there.

Known date. The OFR publishes a day two business days later, so its values are readable from the second session of the stock
exchange after it.

Publication began on 2017-10-25. The OFR calculated the earlier values afterwards, each from data up to its own day.
"""
from __future__ import annotations

import csv
import io
import math
from bisect import bisect_right
from datetime import date, timedelta

import pandas as pd

from .. import series as series_rules
from ..cache import Cache
from ..storage import Storage
from . import daily_files
from .daily_files import SourceError
from .events import sessions_between

SOURCE, PREFIX = "stress", "STRESS"
PART = "fsi"
URL = "https://www.financialresearch.gov/financial-stress-index/data/fsi.csv"
PUBLISHED_FROM = "2017-10-25"
UNIT = "index points: 0 is the average level of stress, above it more"
KNOWN = "the second session after its day: the OFR publishes two business days later"
NOTE = ("Values from before publication began were calculated later, each from data up to its own day. A day keeps its value as "
        "first downloaded.")
INDEX = "OFR Financial Stress Index, daily stress in world financial markets from 33 market variables"
OF = "of the OFR Financial Stress Index: what {} add to or take from it"
# column of the file: the series, and what it is
COLUMNS = {
    "OFR FSI": ("STRESS", INDEX),
    "Credit": ("STRESS.CREDIT", "the credit part " + OF.format("credit spreads, the gaps between the yields of riskier and safer borrowers,")),
    "Funding": ("STRESS.FUNDING", "the funding part " + OF.format("measures of how easily banks and others can borrow")),
    "Safe assets": ("STRESS.SAFE", "the safe-assets part " + OF.format("the prices of assets held for safety")),
    "Emerging markets": ("STRESS.EM", "the emerging-markets part " + OF.format("the variables of emerging markets")),
}


def parse(text: str) -> dict[date, dict[str, float]]:
    """{day: {series: value}} for the days on which every series has one, in order."""
    try:
        header, *rows = [row for row in csv.reader(io.StringIO(text)) if row]
        at = {name: header.index(column) for column, (name, _) in COLUMNS.items()}
        days = {date.fromisoformat(row[0]): {name: float(row[i]) for name, i in at.items()}
                for row in rows if all(row[i].strip() for i in at.values())}
    except (ValueError, IndexError, csv.Error):
        raise SourceError("the file of the stress index is not the table expected") from None
    if header[0] != "Date" or not all(math.isfinite(v) for values in days.values() for v in values.values()):
        raise SourceError("the file of the stress index is not the table expected")
    return dict(sorted(days.items()))


def last_day(through: date) -> date:
    """The latest day whose values can be read by the close of the session `through`."""
    return sessions_between(through - timedelta(days=21), through)[-3]


def ingest_stress(client: daily_files.PublicFiles, storage: Storage, cache: Cache, settings: dict, through: date, today: date) -> dict:
    def fetch(_part: str, before: date | None) -> tuple[str | None, date]:
        text = client.get(settings.get("url") or URL, "file of the stress index", "series.stress.url")
        days = [day for day in parse(text) if before is None or day > before]
        if not days and before is None:
            raise SourceError("the file of the stress index holds no day")
        return (daily_files.rows_from(text, set(days).__contains__), days[-1]) if days else (None, before)

    return daily_files.ingest(SOURCE, storage, cache, {PART: last_day(through)}, fetch, today)


def inputs(storage: Storage) -> list[str]:
    return daily_files.inputs(storage, SOURCE)


def curated(storage: Storage) -> tuple[pd.DataFrame | None, dict[str, dict], list[str]]:
    """The rows of every series for `series_daily`, their catalogue entries, and what they were built from."""
    days: dict[date, dict[str, float]] = {}
    for text in daily_files.texts(storage, SOURCE).get(PART) or []:
        for day, values in parse(text).items():
            days.setdefault(day, values)                     # as first seen
    if not days:
        return None, {}, inputs(storage)
    first, last = min(days), max(days)
    sessions = sessions_between(first, last + timedelta(days=21))
    rows = [(name, day, sessions[bisect_right(sessions, day) + 1], value)
            for day, values in days.items() for name, value in values.items()]
    entries = {name: series_rules.entry(what, UNIT, SOURCE, first, last, KNOWN, PUBLISHED_FROM, NOTE) for name, what in COLUMNS.values()}
    return pd.DataFrame(rows, columns=["ticker", "date", "known_date", "value"]), entries, inputs(storage)
