"""Quality checks on the curated fund tables, and on the series that are read and never held."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .curated import empty_frame, read_parquet_bytes
from .sessions import BAR, regular_mask, schedule, sessions_between
from .storage import Storage

HARD = ("duplicate_rows", "non_positive_prices", "series_known_before_date", "series_duplicate_days")
SPIKE = 0.04                # a day's move in a price series (ingest/prices.py), in logs, that is named if the next day undid it


@dataclass
class Report:
    findings: dict[str, list[str]] = field(default_factory=dict)
    summary: dict[str, int] = field(default_factory=dict)

    @property
    def hard_errors(self) -> int:
        return sum(len(self.findings.get(k, [])) for k in HARD)

    def add(self, check: str, items: list[str]) -> None:
        self.findings[check] = items


def _s(v) -> str:
    return v.isoformat() if hasattr(v, "isoformat") else str(v)


def _joined(a: date, b: date) -> bool:
    """Whether no session of the exchange lies between two days."""
    return not sessions_between(a + timedelta(days=1), b - timedelta(days=1))


def run_checks(bars: pd.DataFrame, splits: pd.DataFrame, dividends: pd.DataFrame, jump_threshold: float) -> Report:
    r = Report()
    r.summary = {"tickers": int(bars["ticker"].nunique()), "bar_rows": len(bars), "split_rows": len(splits),
                 "dividend_rows": len(dividends)}

    # duplicates
    dups = []
    for name, df, cols in (("bars_daily", bars, ["ticker", "date"]), ("splits", splits, list(splits.columns)),
                           ("dividends", dividends, list(dividends.columns))):
        if len(df):
            d = df[df.duplicated(cols, keep=False)]
            dups += [f"{name}: {len(g)} rows share {dict(zip(cols[:2], map(_s, k)))}"
                     for k, g in d.groupby(cols[:2] if name == "bars_daily" else cols, dropna=False)][:1000]
    r.add("duplicate_rows", dups)

    # prices
    px = ["open", "high", "low", "close"]
    bad = bars[(bars[px] <= 0).any(axis=1)] if len(bars) else bars
    r.add("non_positive_prices", [f"{x.ticker} {_s(x.date)}: o={x.open} h={x.high} l={x.low} c={x.close}"
                                  for x in bad.itertuples()])

    # missing days against the union of dates across tickers, inside each ticker's own span
    union = sorted(set(bars["date"]))
    missing = []
    for t, g in bars.groupby("ticker"):
        have = set(g["date"])
        lo, hi = min(have), max(have)
        gone = [d for d in union if lo <= d <= hi and d not in have]
        if gone:
            missing.append(f"{t}: {len(gone)} days missing, e.g. {', '.join(_s(d) for d in gone[:5])}")
    r.add("missing_trading_days", missing)

    # zero volume
    zero = bars[bars["volume"].fillna(0) == 0] if len(bars) else bars
    r.add("zero_volume", [f"{t}: {len(g)} days with zero or missing volume, first {_s(g['date'].min())}"
                          for t, g in zero.groupby("ticker")])

    # price jumps without a split on that date
    split_dates = {(x.ticker, x.known_date) for x in splits.itertuples()}
    jumps = []
    for t, g in bars.sort_values(["ticker", "date"]).groupby("ticker"):
        g = g[g["close"] > 0]
        chg = g["close"].pct_change()
        for d, c in zip(g["date"][chg.abs() > jump_threshold], chg[chg.abs() > jump_threshold]):
            if (t, d) not in split_dates:
                jumps.append(f"{t} {_s(d)}: close changed {c:+.1%} with no split on that date")
    r.add("price_jumps_without_split", jumps)

    # dividends
    r.add("non_positive_dividends", [f"{x.ticker} {_s(x.known_date)}: amount {x.cash_amount}"
                                     for x in dividends.itertuples() if not (x.cash_amount > 0)])
    spans = {t: (g["date"].min(), g["date"].max(), set(g["date"])) for t, g in bars.groupby("ticker")}
    nomatch = []
    for x in dividends.itertuples():
        if x.ticker in spans:
            lo, hi, have = spans[x.ticker]
            if lo <= x.known_date <= hi and x.known_date not in have:
                nomatch.append(f"{x.ticker} {_s(x.known_date)}: ex-dividend date has no bar")
    r.add("dividend_date_without_bar", nomatch)
    return r


def _differences(actual, daily, price_tolerance, volume_tolerance) -> list[str]:
    differences = []
    for name in ("open", "high", "low", "close", "volume"):
        a, b = getattr(actual, name), getattr(daily, name)
        limit = abs(b) * volume_tolerance if name == "volume" else price_tolerance
        if not math.isclose(a, b, rel_tol=0, abs_tol=limit + 1e-10):
            differences.append(f"{name} {a:g} vs {b:g}")
    return differences


def _check_month(r: Report, bars: pd.DataFrame, info: dict, daily: dict,
                 price_tolerance: float, volume_tolerance: float) -> None:
    # Recheck the clock independently of the stored flag. Report extended bars
    # even when they were left out of the Parquet file at build time.
    outside = r.findings["intraday_outside_session"]
    for ticker, excluded in info["excluded"].items():
        outside.append(f"{ticker}: {excluded['count']} excluded, first {excluded['first']}")
    valid = (regular_mask(bars.bar_start) & (bars.bar_end == bars.bar_start + BAR)
             & (bars.bar_start.dt.date == bars.date)) if len(bars) else bars.regular_session
    for ticker, group in bars[~valid].groupby("ticker"):
        outside.append(f"{ticker}: {len(group)} retained, first {group.bar_start.min().isoformat()}")

    regular = bars[valid].sort_values("bar_start")
    groups = regular.groupby(["ticker", "date"])
    # Daily volume can include extended trading. Sum all retained volume, but
    # never use extended prices for the regular day's open, high, low or close.
    totals = groups.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"))
    totals["volume"] = bars.groupby(["ticker", "date"])["volume"].sum(min_count=1)
    for row in totals.itertuples():
        if row.Index in daily:
            changes = _differences(row, daily[row.Index], price_tolerance, volume_tolerance)
            if changes:
                ticker, day = row.Index
                r.findings["intraday_daily_mismatch"].append(f"{ticker} {day}: " + ", ".join(changes))

    minutes = regular.bar_start.dt.hour * 60 + regular.bar_start.dt.minute
    observed = minutes.groupby([regular.ticker, regular.date]).agg(set).to_dict()
    for ticker, ranges in info["coverage"].items():
        for first, last in ranges:
            day, stop = date.fromisoformat(first), date.fromisoformat(last)
            while day <= stop:
                hours = schedule(day.year).get(day)
                if hours:
                    expected = range(*hours, 5)
                    have = observed.get((ticker, day), set())
                    if len(have) < len(expected):
                        missing = [m for m in expected if m not in have]
                        times = ", ".join(f"{m // 60:02d}:{m % 60:02d}" for m in missing[:5])
                        r.findings["intraday_short_sessions"].append(
                            f"{ticker} {day}: {len(have)} of {len(expected)} regular bars")
                        r.findings["intraday_gaps"].append(f"{ticker} {day}: {len(missing)} missing, first {times}")
                day += timedelta(days=1)


def check_intraday(r: Report, storage: Storage, index: dict, daily: pd.DataFrame,
                   price_tolerance: float = 0.01, volume_tolerance: float = 0.01) -> None:
    """Check one built month at a time. Missing bars can be genuine, so these are warnings."""
    if not index.get("intraday"):
        return
    if any(not math.isfinite(v) or v < 0 for v in (price_tolerance, volume_tolerance)):
        raise ValueError("intraday tolerances must be finite and non-negative")
    for name in INTRADAY_TITLES:
        r.add(name, [])
    r.summary["bars_5m"] = 0
    reference = {(row.ticker, row.date): row for row in daily.itertuples()}
    files = {e["partition"]: (e["key"], e.get("sha256")) for e in index["files"] if e["dataset"] == "bars_5m"}
    for part, info in sorted(index["intraday"].items()):
        bars = read_parquet_bytes(storage.get(*files[part])) if part in files else empty_frame("bars_5m")
        r.summary["bars_5m"] += len(bars)
        _check_month(r, bars, info, reference, price_tolerance, volume_tolerance)


def check_series(r: Report, series: pd.DataFrame, catalogue: dict, max_gap_days: int = 7) -> None:
    """Checks on `series_daily`, added to the report (engine/series.py). A value known before
    the day it describes, or two rows for one day, cannot be right and are hard errors. A gap
    (more than `max_gap_days` calendar days between two values, or more than 5 day numbers), a
    value outside the plausible range its catalogue entry gives, and a series without a
    catalogue entry are for the owner to explain."""
    for name in SERIES_TITLES:
        r.add(name, [])
    r.summary["series"] = int(series["ticker"].nunique()) if len(series) else 0
    r.summary["series_rows"] = len(series)
    if not len(series):
        r.findings["series_not_in_catalogue"] = [f"{name}: a catalogue entry and no rows" for name in sorted(catalogue)]
        return
    early = series[series["known_date"] < series["date"]]
    r.findings["series_known_before_date"] = [
        f"{t}: {len(g)} values known before their day, first {_s(g['date'].min())}" for t, g in early.groupby("ticker")]
    dups = series[series.duplicated(["ticker", "date"], keep=False)]
    r.findings["series_duplicate_days"] = [f"{t}: {len(g)} rows share a day, first {_s(g['date'].min())}"
                                           for t, g in dups.groupby("ticker")]
    for name, g in series.sort_values(["ticker", "date"]).groupby("ticker"):
        entry = catalogue.get(name)
        if entry is None:
            r.findings["series_not_in_catalogue"].append(f"{name}: {len(g)} rows and no catalogue entry")
            entry = {}                   # the checks that need no entry still run
        days = list(g["date"])
        numbered = not hasattr(days[0], "isoformat")
        limit = 5 if numbered else max_gap_days
        gaps = [(a, b) for a, b in zip(days, days[1:]) if (b - a if numbered else (b - a).days) > limit]
        if gaps and not entry.get("pauses"):
            a, b = gaps[0]
            r.findings["series_gaps"].append(f"{name}: {len(gaps)} gaps of more than {limit} days, first from "
                                             f"{_s(a)} to {_s(b)}")
        bounds = entry.get("plausible")
        values = g["value"]
        if entry.get("source") == "prices":                       # what its own rule cannot tell from a real move
            move = np.log(values.to_numpy(dtype=float))
            move = move[1:] - move[:-1]
            undone = np.flatnonzero((np.abs(move[:-1]) > SPIKE) & (np.abs(move[:-1] + move[1:]) < np.abs(move[:-1]) / 4))
            undone = [i for i in undone if _joined(days[i], days[i + 1]) and _joined(days[i + 1], days[i + 2])]
            if undone:
                r.findings["series_undone_moves"].append(f"{name}: {len(undone)} days, " + ", ".join(_s(days[i + 1]) for i in undone[:3])
                                                         + (" ..." if len(undone) > 3 else ""))
        bad = g[~values.map(math.isfinite)]
        if isinstance(bounds, list) and len(bounds) == 2:
            bad = g[~values.between(bounds[0], bounds[1])]
        if len(bad):
            where = f"outside {bounds[0]} to {bounds[1]}" if isinstance(bounds, list) and len(bounds) == 2 else "not finite"
            r.findings["series_implausible_values"].append(
                f"{name}: {len(bad)} values {where}, first {_s(bad['date'].iloc[0])} ({bad['value'].iloc[0]:g})")
    for name, entry in sorted(catalogue.items()):
        if days := entry.get("left_out"):
            r.findings["series_left_out"].append(f"{name}: {len(days)} days, " + ", ".join(days[:3])
                                                 + (" ..." if len(days) > 3 else ""))
    for name in sorted(set(catalogue) - set(series["ticker"])):
        r.findings["series_not_in_catalogue"].append(f"{name}: a catalogue entry and no rows")


TITLES = {
    "duplicate_rows": "Duplicate rows (hard error)",
    "non_positive_prices": "Non-positive prices (hard error)",
    "missing_trading_days": "Missing trading days (to explain)",
    "zero_volume": "Zero volume (to explain)",
    "price_jumps_without_split": "Price jumps with no split on that date (to explain)",
    "non_positive_dividends": "Dividends with non-positive amounts (to explain)",
    "dividend_date_without_bar": "Dividend ex-dates with no bar (to explain)",
}

SERIES_TITLES = {
    "series_known_before_date": "Series values known before the day they describe (hard error)",
    "series_duplicate_days": "Series with two rows for one day (hard error)",
    "series_gaps": "Gaps in a series (to explain)",
    "series_implausible_values": "Series values outside their plausible range (to explain)",
    "series_undone_moves": "Days on which a price series moved more than 4% and the next day undid it (to explain)",
    "series_left_out": "Readings left out of a series as errors (for information)",
    "series_not_in_catalogue": "Series and catalogue that do not match (to explain)",
}

INTRADAY_TITLES = {
    "intraday_short_sessions": "Sessions with too few regular bars",
    "intraday_outside_session": "Bars outside the regular session",
    "intraday_gaps": "Missing five-minute windows by fund (New York time)",
    "intraday_daily_mismatch": "Differences from daily bars (regular prices and all retained volume vs daily)",
}


def write_report(report: Report, reports_dir: Path, label: str, max_items: int = 25) -> Path:
    reports_dir.mkdir(exist_ok=True)
    lines = [f"# Data quality report: {label}", "", f"Hard errors: {report.hard_errors}", "",
             "Rows: " + ", ".join(f"{k}={v}" for k, v in report.summary.items()), ""]
    for k, title in (TITLES | SERIES_TITLES | INTRADAY_TITLES).items():
        if (k in INTRADAY_TITLES or k in SERIES_TITLES) and k not in report.findings:
            continue
        if k == "intraday_short_sessions":
            lines += ["## Five-minute bars", ""]
        if k == "series_known_before_date":
            lines += ["## Series (read, never held)", ""]
        items = report.findings.get(k, [])
        level = "###" if k in INTRADAY_TITLES or k in SERIES_TITLES else "##"
        lines.append(f"{level} {title}: {len(items)}")
        lines += [f"- {i}" for i in items[:max_items]]
        if len(items) > max_items:
            lines.append(f"- ... and {len(items) - max_items} more (see the JSON report)")
        lines.append("")
    path = reports_dir / f"data_quality_{label}.md"
    path.write_text("\n".join(lines))
    (reports_dir / f"data_quality_{label}.json").write_text(
        json.dumps({"hard_errors": report.hard_errors, "summary": report.summary, "findings": report.findings}, indent=2))
    return path
