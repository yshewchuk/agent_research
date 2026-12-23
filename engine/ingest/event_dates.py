"""Scheduled days of three public events, as scheduled, with where each list was read.

- `FOMC`: the day a scheduled meeting of the Federal Open Market Committee ended, which is the
  day its decision is announced. Unscheduled meetings, conference calls and notation votes are
  left out: nobody could count the days to them. The meeting of 17-18 March 2020 was cancelled
  (the Committee met unscheduled on 15 March instead); its scheduled day is kept, because that
  is the day everyone was counting to.
- `CPI`: the release day of the Consumer Price Index, 8:30 in New York.
- `JOBS`: the release day of the Employment Situation, 8:30 in New York.

As scheduled, not as it turned out. A release that a lapse in federal funding moved or cancelled
is listed on the day it had been scheduled for, and `MOVED` says what happened instead. The
Bureau of Labor Statistics' yearly schedule pages show the day a release was finally made, so
those days were put back from the Bureau's own notices of revised dates.

The lists were read from the pages in `SOURCES` on 2026-12-22. They end with 2027, whose dates
are tentative until each is confirmed; add a year when its schedule is published. For 2027 the
Federal Reserve lists eight meetings, the seventh of which (26-27 October) it labels "Monetary
Policy Strategy Meeting"; it is kept as listed.
"""
from __future__ import annotations

from datetime import date

SOURCES = {
    "FOMC": [
        "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",                # 2021 on
        "https://www.federalreserve.gov/monetarypolicy/fomchistorical2020.htm",           # one page a year, 2007-2020
    ],
    "CPI": [
        "https://www.bls.gov/schedule/2026/home.htm",                                     # one page a year, 2007 on
        "https://www.bls.gov/schedule/news_release/cpi.htm",                              # the coming releases
        "https://www.bls.gov/bls/updated_release_schedule.htm",                           # moved in 2013
        "https://www.bls.gov/bls/2025-lapse-revised-release-dates.htm",                   # moved in 2025 and 2026
        "https://www.bls.gov/news.release/archives/cpi_09112025.htm",                     # the scheduled day of 2025-10
    ],
    "JOBS": [
        "https://www.bls.gov/schedule/2026/home.htm",
        "https://www.bls.gov/schedule/news_release/empsit.htm",
        "https://www.bls.gov/bls/updated_release_schedule.htm",
        "https://www.bls.gov/bls/2025-lapse-revised-release-dates.htm",
    ],
}

WHAT = {
    "FOMC": "a scheduled Federal Reserve decision day (the last day of a scheduled FOMC meeting)",
    "CPI": "a scheduled release day of the Consumer Price Index",
    "JOBS": "a scheduled release day of the Employment Situation (the jobs report)",
}

# month-day of each scheduled day, by year
_DAYS = {
    "FOMC": {
        2007: "01-31 03-21 05-09 06-28 08-07 09-18 10-31 12-11",
        2008: "01-30 03-18 04-30 06-25 08-05 09-16 10-29 12-16",
        2009: "01-28 03-18 04-29 06-24 08-12 09-23 11-04 12-16",
        2010: "01-27 03-16 04-28 06-23 08-10 09-21 11-03 12-14",
        2011: "01-26 03-15 04-27 06-22 08-09 09-21 11-02 12-13",
        2012: "01-25 03-13 04-25 06-20 08-01 09-13 10-24 12-12",
        2013: "01-30 03-20 05-01 06-19 07-31 09-18 10-30 12-18",
        2014: "01-29 03-19 04-30 06-18 07-30 09-17 10-29 12-17",
        2015: "01-28 03-18 04-29 06-17 07-29 09-17 10-28 12-16",
        2016: "01-27 03-16 04-27 06-15 07-27 09-21 11-02 12-14",
        2017: "02-01 03-15 05-03 06-14 07-26 09-20 11-01 12-13",
        2018: "01-31 03-21 05-02 06-13 08-01 09-26 11-08 12-19",
        2019: "01-30 03-20 05-01 06-19 07-31 09-18 10-30 12-11",
        2020: "01-29 03-18 04-29 06-10 07-29 09-16 11-05 12-16",
        2021: "01-27 03-17 04-28 06-16 07-28 09-22 11-03 12-15",
        2022: "01-26 03-16 05-04 06-15 07-27 09-21 11-02 12-14",
        2023: "02-01 03-22 05-03 06-14 07-26 09-20 11-01 12-13",
        2024: "01-31 03-20 05-01 06-12 07-31 09-18 11-07 12-18",
        2025: "01-29 03-19 05-07 06-18 07-30 09-17 10-29 12-10",
        2026: "01-28 03-18 04-29 06-17 07-29 09-16 10-28 12-09",
        2027: "01-27 03-17 04-28 06-09 07-28 09-15 10-27 11-17",
    },
    "CPI": {
        2007: "01-18 02-21 03-16 04-17 05-15 06-15 07-18 08-15 09-19 10-17 11-15 12-14",
        2008: "01-16 02-20 03-14 04-16 05-14 06-13 07-16 08-14 09-16 10-16 11-19 12-16",
        2009: "01-16 02-20 03-18 04-15 05-15 06-17 07-15 08-14 09-16 10-15 11-18 12-16",
        2010: "01-15 02-19 03-18 04-14 05-19 06-17 07-16 08-13 09-17 10-15 11-17 12-15",
        2011: "01-14 02-17 03-17 04-15 05-13 06-15 07-15 08-18 09-15 10-19 11-16 12-16",
        2012: "01-19 02-17 03-16 04-13 05-15 06-14 07-17 08-15 09-14 10-16 11-15 12-14",
        2013: "01-16 02-21 03-15 04-16 05-16 06-18 07-16 08-15 09-17 10-16 11-15 12-17",
        2014: "01-16 02-20 03-18 04-15 05-15 06-17 07-22 08-19 09-17 10-22 11-20 12-17",
        2015: "01-16 02-26 03-24 04-17 05-22 06-18 07-17 08-19 09-16 10-15 11-17 12-15",
        2016: "01-20 02-19 03-16 04-14 05-17 06-16 07-15 08-16 09-16 10-18 11-17 12-15",
        2017: "01-18 02-15 03-15 04-14 05-12 06-14 07-14 08-11 09-14 10-13 11-15 12-13",
        2018: "01-12 02-14 03-13 04-11 05-10 06-12 07-12 08-10 09-13 10-11 11-14 12-12",
        2019: "01-11 02-13 03-12 04-10 05-10 06-12 07-11 08-13 09-12 10-10 11-13 12-11",
        2020: "01-14 02-13 03-11 04-10 05-12 06-10 07-14 08-12 09-11 10-13 11-12 12-10",
        2021: "01-13 02-10 03-10 04-13 05-12 06-10 07-13 08-11 09-14 10-13 11-10 12-10",
        2022: "01-12 02-10 03-10 04-12 05-11 06-10 07-13 08-10 09-13 10-13 11-10 12-13",
        2023: "01-12 02-14 03-14 04-12 05-10 06-13 07-12 08-10 09-13 10-12 11-14 12-12",
        2024: "01-11 02-13 03-12 04-10 05-15 06-12 07-11 08-14 09-11 10-10 11-13 12-11",
        2025: "01-15 02-12 03-12 04-10 05-13 06-11 07-15 08-12 09-11 10-15 11-13 12-10",
        2026: "01-13 02-11 03-11 04-10 05-12 06-10 07-14 08-12 09-11 10-14 11-10 12-10",
        2027: "01-13 02-11 03-10 04-13 05-12 06-10 07-14 08-11 09-14 10-14 11-10 12-10",
    },
    "JOBS": {
        2007: "01-05 02-02 03-09 04-06 05-04 06-01 07-06 08-03 09-07 10-05 11-02 12-07",
        2008: "01-04 02-01 03-07 04-04 05-02 06-06 07-03 08-01 09-05 10-03 11-07 12-05",
        2009: "01-09 02-06 03-06 04-03 05-08 06-05 07-02 08-07 09-04 10-02 11-06 12-04",
        2010: "01-08 02-05 03-05 04-02 05-07 06-04 07-02 08-06 09-03 10-08 11-05 12-03",
        2011: "01-07 02-04 03-04 04-01 05-06 06-03 07-08 08-05 09-02 10-07 11-04 12-02",
        2012: "01-06 02-03 03-09 04-06 05-04 06-01 07-06 08-03 09-07 10-05 11-02 12-07",
        2013: "01-04 02-01 03-08 04-05 05-03 06-07 07-05 08-02 09-06 10-04 11-01 12-06",
        2014: "01-10 02-07 03-07 04-04 05-02 06-06 07-03 08-01 09-05 10-03 11-07 12-05",
        2015: "01-09 02-06 03-06 04-03 05-08 06-05 07-02 08-07 09-04 10-02 11-06 12-04",
        2016: "01-08 02-05 03-04 04-01 05-06 06-03 07-08 08-05 09-02 10-07 11-04 12-02",
        2017: "01-06 02-03 03-10 04-07 05-05 06-02 07-07 08-04 09-01 10-06 11-03 12-08",
        2018: "01-05 02-02 03-09 04-06 05-04 06-01 07-06 08-03 09-07 10-05 11-02 12-07",
        2019: "01-04 02-01 03-08 04-05 05-03 06-07 07-05 08-02 09-06 10-04 11-01 12-06",
        2020: "01-10 02-07 03-06 04-03 05-08 06-05 07-02 08-07 09-04 10-02 11-06 12-04",
        2021: "01-08 02-05 03-05 04-02 05-07 06-04 07-02 08-06 09-03 10-08 11-05 12-03",
        2022: "01-07 02-04 03-04 04-01 05-06 06-03 07-08 08-05 09-02 10-07 11-04 12-02",
        2023: "01-06 02-03 03-10 04-07 05-05 06-02 07-07 08-04 09-01 10-06 11-03 12-08",
        2024: "01-05 02-02 03-08 04-05 05-03 06-07 07-05 08-02 09-06 10-04 11-01 12-06",
        2025: "01-10 02-07 03-07 04-04 05-02 06-06 07-03 08-01 09-05 10-03 11-07 12-05",
        2026: "01-09 02-06 03-06 04-03 05-08 06-05 07-02 08-07 09-04 10-02 11-06 12-04",
        2027: "01-08 02-05 03-05 04-02 05-07 06-04 07-02 08-06 09-03 10-08 11-05 12-03",
    },
}

# scheduled day -> the day the release was made instead (None: it was cancelled)
MOVED = {
    "CPI": {
        "2013-10-16": "2013-10-30", "2013-11-15": "2013-11-20",
        "2025-10-15": "2025-10-24", "2025-11-13": None, "2025-12-10": "2025-12-18",
        "2026-02-11": "2026-02-13",
    },
    "JOBS": {
        "2013-10-04": "2013-10-22", "2013-11-01": "2013-11-08",
        "2025-10-03": "2025-11-20", "2025-11-07": None, "2025-12-05": "2025-12-16",
        "2026-02-06": "2026-02-11",
    },
    "FOMC": {"2020-03-18": None},
}


def scheduled(kind: str) -> list[date]:
    """The scheduled days of one kind of event, in order."""
    out = []
    for year, days in sorted(_DAYS[kind].items()):
        out.extend(date.fromisoformat(f"{year}-{md}") for md in days.split())
    if out != sorted(set(out)):
        raise ValueError(f"the scheduled days of {kind} are not in order")
    return out


KINDS = tuple(_DAYS)
