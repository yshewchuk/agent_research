"""Small shared helpers."""
from __future__ import annotations

import gzip
import hashlib
import json
import re
from datetime import date, timedelta
from typing import Any, Iterator

TICKER_RE = re.compile(r"^[A-Z0-9][A-Z0-9.\-]{0,11}$")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def gzip_bytes(data: bytes) -> bytes:
    """Deterministic gzip (no timestamp), so identical input gives identical bytes."""
    return gzip.compress(data, compresslevel=6, mtime=0)


def canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def pretty_json(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, indent=2) + "\n").encode("utf-8")


def parse_date(value: Any) -> date:
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def weekdays(start: date, end: date) -> Iterator[date]:
    d = start
    while d <= end:
        if d.weekday() < 5:
            yield d
        d += timedelta(days=1)


def check_ticker(ticker: str) -> str:
    if not isinstance(ticker, str) or not TICKER_RE.match(ticker):
        raise ValueError(f"invalid ticker symbol: {ticker!r}")
    return ticker
