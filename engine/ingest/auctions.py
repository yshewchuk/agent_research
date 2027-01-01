"""Auctions of US Treasury notes and bonds, as counts of trading days: AUCTION.10Y.TO, AUCTION.10Y.SINCE and so on.

Two public files, no credentials. The history of all auctions (the Treasury's Fiscal Data service) gives the day each was
announced and held; it runs months behind. The days after it come from the Treasury's tentative schedule, which is published
each quarter for the half year ahead.

By original maturity: an issue that is reopened counts with the maturity it first had. Inflation-linked and floating-rate
issues are left out.

Known date. The schedule names an auction months ahead, but the history does not say what earlier schedules named. So an
auction is known from its announcement, one to eight days before it, in all years alike: `.TO` has a value from the
announcement to the auction and none before. Both count on the exchange calendar as it turned out, as the events do (events.py).
Nothing is said of a session after the last one for which the schedule was asked for (`through` in the manifest): from a
schedule that is no longer renewed, an auction would count as announced without anybody having looked.

Days that no file covers. The history may end before the first schedule on record begins. An auction held in between is in
neither file, so there `.SINCE` has no value until the next auction that is on record, and `.TO` has none either.
"""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from bisect import bisect_left
from datetime import date, timedelta
from typing import NamedTuple
from urllib.parse import urlencode

import numpy as np
import pandas as pd

from .. import series as series_rules
from ..cache import Cache
from ..storage import Storage
from . import daily_files
from .daily_files import SourceError
from .events import UNIT, sessions_between

SOURCE, PREFIX = "auctions", "AUCTION."
VERSION = 1                 # of the rules below, as in prices.py
HISTORY_URL = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/od/auctions_query"
SCHEDULE_URL = "https://home.treasury.gov/system/files/221/Tentative-Auction-Schedule.xml"
FIRST_DAY = "2006-01-01"
FIELDS = ("announcemt_date", "auction_date", "issue_date", "security_type", "security_term", "original_security_term",
          "reopening", "inflation_index_security", "floating_rate")
QUERY = {"fields": ",".join(FIELDS), "filter": f"security_type:in:(Note,Bond),auction_date:gte:{FIRST_DAY}", "sort": "auction_date",
         "format": "json", "page[number]": 1, "page[size]": 10000}
YEARS = (2, 5, 7, 10, 30)
TERM = re.compile(r"(\d+)-Year(?: (\d+)-Month)?\Z")
TO_KNOWN = "from the day of the announcement, before the close; usable on its own day"
SINCE_KNOWN = "the same day: the auction is over before the close"
NOTE = ("Official days; an issue that is reopened counts with its original maturity, and inflation-linked and floating-rate "
        "issues are left out.")


class Auction(NamedTuple):
    years: int              # the original maturity, rounded: 30 for a bond of 29 years and 9 months
    announced: date
    held: date


def _years(term: str) -> int | None:
    found = TERM.match(term or "")
    return round(int(found[1]) + int(found[2] or 0) / 12) if found else None


def parse_history(text: str) -> tuple[list[Auction], date]:
    """(the auctions of plain notes and bonds, the last day on which any was held)."""
    try:
        doc = json.loads(text)
        pages, rows = doc["meta"]["total-pages"], doc["data"]
        held = [date.fromisoformat(r["auction_date"]) for r in rows]
        found = [Auction(years, date.fromisoformat(r["announcemt_date"]), day) for r, day in zip(rows, held)
                 if "Yes" not in (r["inflation_index_security"], r["floating_rate"]) and (years := _years(r["original_security_term"]))]
    except (ValueError, KeyError, TypeError, AttributeError):
        raise SourceError("the history of auctions is not the table expected") from None
    if pages != 1 or not found:
        raise SourceError(f"the history of auctions came in {pages} pages with {len(found)} auctions of use in the first")
    return found, max(held)


def parse_schedule(text: str) -> tuple[date, date, list[Auction]]:
    """(the first and the last day of a tentative schedule, its auctions of plain notes and bonds)."""
    try:
        if "<!DOCTYPE" in text:
            raise ValueError
        root = ET.fromstring(text.encode())
        first, last = (date.fromisoformat(root.findtext(tag).strip()) for tag in ("StartDate", "EndDate"))
        found = []
        for row in root.iter("AuctionCalendarDate"):
            kind, term, tips, floating = (row.findtext(tag) for tag in ("SecurityType", "SecurityTermWeekYear", "TIPS", "FloatingRate"))
            if kind in ("NOTE", "BOND") and (tips, floating) == ("N", "N") and (years := _years(term)):
                found.append(Auction(years, *(date.fromisoformat(row.findtext(tag).strip()) for tag in ("AnnouncementDate", "AuctionDate"))))
    except (ET.ParseError, ValueError, AttributeError, TypeError):
        raise SourceError("the schedule of auctions is not the file expected") from None
    if not found:
        raise SourceError("the schedule of auctions names no note or bond")
    return first, last, found


def ingest_auctions(client: daily_files.PublicFiles, storage: Storage, cache: Cache, settings: dict, through: date, today: date) -> dict:
    """Ask for both files once for the session `through`. One that has not changed is not stored again."""
    def fetch(part: str, _before: date | None) -> tuple[str, date]:
        address = settings.get(f"{part}_url")
        if part == "history":
            text = client.get(f"{address or HISTORY_URL}?{urlencode(QUERY)}", "history of auctions", "series.auctions.history_url")
            parse_history(text)
        else:
            text = client.get(address or SCHEDULE_URL, "schedule of auctions", "series.auctions.schedule_url")
            if (end := parse_schedule(text)[1]) < through:
                raise SourceError(f"the schedule of auctions ends on {end}")
        return text, through

    return daily_files.ingest(SOURCE, storage, cache, dict.fromkeys(("history", "schedule"), through), fetch, today)


def on_record(history: str, schedules: list[str]) -> tuple[list[Auction], list[tuple[date, date]]]:
    """(every auction, the spans of days whose auctions are all known). The history holds up to its last day; after it each
    schedule from its first day on, until a later one begins."""
    held, complete = parse_history(history)
    spans, planned = [(date.fromisoformat(FIRST_DAY), complete)], []
    for first, last, auctions in map(parse_schedule, schedules):
        planned = [a for a in planned if a.held < first] + auctions
        spans.append((first, last))
    return held + [a for a in planned if a.held > complete], spans


def counts(sessions: list[date], auctions: list[Auction], covered: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(to, since) on each session, NaN where there is none to give. `covered`: whether the auctions of each session are known."""
    to, since = np.full(len(sessions), np.nan), np.full(len(sessions), np.nan)
    unknown = np.flatnonzero(~covered)
    at = sorted({(bisect_left(sessions, a.held), bisect_left(sessions, a.announced)) for a in auctions})
    following = [held for held, _ in at[1:]] + [len(sessions)]
    for (held, announced), stop in reversed(list(zip(at, following))):           # from the last one on: the nearest stays
        first = max(announced, *(unknown[unknown <= held] + 1), 0)
        to[first:held + 1] = held - np.arange(first, held + 1)
        stop = min(stop, *unknown[unknown > held], len(sessions))
        since[held:stop] = np.arange(stop - held)
    return to, since


def inputs(storage: Storage) -> list[str]:
    return daily_files.inputs(storage, SOURCE, VERSION)


def curated(storage: Storage) -> tuple[pd.DataFrame | None, dict[str, dict], list[str]]:
    """The rows of every series for `series_daily`, their catalogue entries, and what they were built from."""
    texts = daily_files.texts(storage, SOURCE, last_of=("history",))
    if "history" not in texts:
        return None, {}, inputs(storage)
    auctions, spans = on_record(texts["history"][0], texts.get("schedule") or [])
    asked = daily_files.read_manifest(storage, SOURCE)["parts"].get("schedule")
    through = date.fromisoformat(asked["through"]) if asked else spans[0][1]
    sessions = sessions_between(date.fromisoformat(FIRST_DAY), max(through, *(a.held for a in auctions)) + timedelta(days=7))
    covered = np.array([any(first <= day <= last for first, last in spans) for day in sessions])
    shown = np.array([day <= through for day in sessions])
    frames, entries = [], {}
    for years in YEARS:
        mine = [a for a in auctions if a.years == years]
        to, since = counts(sessions, mine, covered)
        kind = f"{years}-year Treasury {'bonds' if years > 10 else 'notes'}"
        for ending, values, what, known in (
                ("TO", to, f"trading days to the next auction of {kind} (0 on the day itself), from its announcement on, usually "
                           "three to eight days ahead. Between an auction and the next announcement there is no value", TO_KNOWN),
                ("SINCE", since, f"trading days since the last auction of {kind} (0 on the day itself)", SINCE_KNOWN)):
            keep = shown & np.isfinite(values)
            if not keep.any():
                continue
            days, name = [day for day, k in zip(sessions, keep) if k], f"{PREFIX}{years}Y.{ending}"
            frames.append(pd.DataFrame({"ticker": name, "date": days, "known_date": days, "value": values[keep]}))
            entries[name] = series_rules.entry(what, UNIT, SOURCE, days[0], [day for day, s in zip(sessions, shown) if s][-1], known,
                                               note=NOTE, pauses=ending == "TO")
    return (pd.concat(frames, ignore_index=True) if frames else None), entries, inputs(storage)
