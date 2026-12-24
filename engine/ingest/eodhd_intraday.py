"""One-minute bars from EODHD, as received: UTC, with trading outside regular hours."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Iterator

from ..cache import Cache
from ..storage import Storage
from ..util import check_ticker
from .eodhd import RECENT_DAYS, DailyLimitReached, EodhdClient, EodhdError, RawZone, check_csv, rows, run_all

CALLS = 5
MAX_DAYS = 120
DAY = timedelta(days=1)


def _missing(start: date, end: date, done: list[tuple[date, date]]) -> Iterator[tuple[date, date]]:
    """The UTC days not asked for yet, in pieces of at most MAX_DAYS."""
    for first, last in sorted(done) + [(end + DAY, end + DAY)]:
        while start < first and start <= end:
            stop = min(start + (MAX_DAYS - 1) * DAY, first - DAY, end)
            yield start, stop
            start = stop + DAY
        start = max(start, last + DAY)


def _stamp(day: date) -> int:
    return int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp())


def _fetch(client: EodhdClient, ticker: str, first: date, last: date) -> bytes | None:
    """The answer, or None when it holds no bars, as before a fund's first day."""
    what = f"one-minute bars of {ticker} from {first} to {last}"
    low, high = _stamp(first), _stamp(last + DAY) - 1
    body = client.get(f"intraday/{ticker.replace('.', '-')}.US", what, CALLS, interval="1m", fmt="csv",
                      **{"from": low, "to": high})
    if body is None:
        return None
    found = False
    for row in rows(check_csv(body, "timestamp", what)):
        found = True
        if not row["timestamp"].isdigit() or not low <= int(row["timestamp"]) <= high:
            raise EodhdError(f"EODHD's answer for {what} holds a bar outside those days")
    return body if found else None


def ingest_eodhd_intraday(client: EodhdClient, storage: Storage, cache: Cache, tickers: list[str], start: date,
                          end: date) -> dict:
    """Each range is asked for once, also when it turns out empty; one that failed is asked for by the next run."""
    tickers = sorted({check_ticker(t) for t in tickers})
    if end > client.today() - RECENT_DAYS * DAY:
        raise ValueError(f"choose a last day at least {RECENT_DAYS} days ago: later bars may not be published yet")
    raw = RawZone(storage, cache, client.today)
    empty = raw.manifest.data["empty_intraday"]

    def one(piece: tuple[str, date, date]) -> None:
        ticker, first, last = piece
        body = _fetch(client, ticker, first, last)
        if body is None:
            empty.setdefault(ticker, []).append([first.isoformat(), last.isoformat()])
        else:
            raw.write(f"intraday_1m/{ticker}/{first}_{last}", ".csv.gz", body)

    pieces = []
    for ticker in tickers:
        names = [k.rsplit("/", 1)[-1].split(".")[0].split("_")[:2] for k in raw.keys(f"intraday_1m/{ticker}/")]
        held = [(date.fromisoformat(a), date.fromisoformat(b)) for a, b in names + empty.get(ticker, [])]
        pieces += [(ticker, first, last) for first, last in _missing(start, end, held)]
    try:
        done, failed, stopped = run_all(one, pieces)
    finally:
        raw.save()
    if stopped and not isinstance(stopped, DailyLimitReached):
        raise stopped
    asked, unanswered = {p[0] for p in pieces}, {p[0] for p in pieces if p not in done}
    return {"downloaded_files": raw.downloaded, "calls": client.calls, "stopped": str(stopped) if stopped else None,
            "failed_ranges": [str(e) for e in failed.values()],
            "no_bars": [t for t in tickers if t in asked - unanswered and not raw.keys(f"intraday_1m/{t}/")]}
