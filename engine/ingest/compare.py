"""Compare two sources of fund data (Massive and Yahoo) over a common span.

Both sources are read straight from their services into memory and compared; nothing is written
to the lake. For each fund the comparison covers the adjusted daily returns (total return, built
by the same code every tool uses), the closes as traded, and the split and dividend events.

Only events dated inside the span are compared, on both sides: Massive lists every split and
dividend in a fund's life, Yahoo only those in the span asked for. Each side's dividends are
summed per ex-dividend day first, since one source may list a regular and a special payout on
the same day as two records and the other as their sum.

Each fund gets one of three verdicts: "ok", "ok with warnings" (dividend mismatches within the
allowance; they are listed) or "DIFFERS". The command exits non-zero only for DIFFERS.

Tolerances (a fund DIFFERS when any is exceeded):
    return_diff      0.001   a day "differs" when the two daily total returns differ by more than
                             0.1 percentage point
    max_return_days  5       more such days than this
    close_diff       0.005   a day's closes as traded "differ" when they are more than 0.5% apart
    max_close_days   5       more such days than this
    max_missing_days 3       more days with a bar on one side only (both sides counted)
    splits                   any split in the span that does not match: same day, same ratio
    dividends_per_10y 2      more dividend mismatches than 2 per ten years compared (scaled with
                             the span from the first to the last day compared). A dividend
                             mismatches when it is on one side only, or when the day's totals are
                             apart by more than 0.0005 and more than 1% of the larger. Mismatches
                             within the allowance are warnings. A missing dividend also moves
                             that day's return, so the daily-return tolerance catches many of
                             them anyway.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from ..sandbox.market import build_market
from .massive import MassiveClient
from .yahoo import YahooClient, chart_frames


@dataclass(frozen=True)
class Tolerances:
    return_diff: float = 0.001
    max_return_days: int = 5
    close_diff: float = 0.005
    max_close_days: int = 5
    max_missing_days: int = 3
    dividend_abs: float = 0.0005
    dividend_rel: float = 0.01
    split_rel: float = 1e-6
    dividends_per_10y: float = 2.0


TOLERANCES = Tolerances()
Frames = tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]   # bars, splits, dividends


def massive_frames(client: MassiveClient, ticker: str, start: date, end: date) -> Frames:
    """One fund's bars over the span and all its splits and dividends, from Massive, in memory."""
    from ..curated import _reference_frame, bars_frame
    from .funds import _fetch_bars, _fetch_reference

    rows = [r for p in _fetch_bars(client, ticker, start, end) for r in (p.get("results") or [])]
    events = {kind: [r for p in _fetch_reference(client, kind, ticker) for r in (p.get("results") or [])]
              for kind in ("splits", "dividends")}
    return (bars_frame(rows, None, ticker=ticker), _in_span(_reference_frame("splits", events["splits"]), "known_date",
                                                            start, end),
            _in_span(_reference_frame("dividends", events["dividends"]), "known_date", start, end))


def yahoo_frames(client: YahooClient, ticker: str, start: date, end: date, today: date) -> Frames:
    """One fund's bars through `end` and its splits and dividends, from Yahoo, in memory. The
    request runs to the day after tomorrow, for the reason given in engine.ingest.yahoo."""
    return chart_frames(client.chart(ticker, start, today + timedelta(days=2)), ticker, through=end)


def _as_day(value) -> date | None:
    """A day from a date, a timestamp or an ISO string; None when there is none."""
    if value is None:
        return None
    try:
        ts = pd.Timestamp(value)
    except (ValueError, TypeError):
        return None
    return None if pd.isna(ts) else ts.date()


def _in_span(frame: pd.DataFrame, column: str, start: date, end: date) -> pd.DataFrame:
    """The rows dated inside [start, end], with the day column as plain dates. Undated rows are dropped."""
    if not len(frame):
        return frame
    days = [_as_day(v) for v in frame[column]]
    keep = [d is not None and start <= d <= end for d in days]
    out = frame[keep].copy()
    out[column] = [d for d, k in zip(days, keep) if k]
    return out


def _closes(frames: Frames, start: date, end: date) -> tuple[pd.Series, pd.Series]:
    """(adjusted close, close as traded) by day, over the span."""
    bars, splits, dividends = (_in_span(frames[0], "date", start, end), _in_span(frames[1], "known_date", start, end),
                               _in_span(frames[2], "known_date", start, end))
    bars = bars[pd.to_numeric(bars["close"], errors="coerce") > 0] if len(bars) else bars
    if not len(bars):
        empty = pd.Series(dtype=float)
        return empty, empty
    market = build_market(bars, splits, dividends)
    sym = market.symbols[0]
    days = [np.datetime64(int(k), "D").astype(object) for k in market.keys]
    return (pd.Series(market.column(sym, "close"), index=days),
            pd.Series(market.column(sym, "raw_close"), index=days))


class Split(tuple):
    """(split_from, split_to) as numbers; compared by price ratio, printed as from:to."""

    @property
    def ratio(self) -> float:
        f, t = self
        return f / t if np.isfinite(f) and np.isfinite(t) and t > 0 else float("nan")

    def __format__(self, spec) -> str:
        f, t = self
        return f"{f:g}:{t:g}" if np.isfinite(f) and np.isfinite(t) else "ratio not given"


def _number(value) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return x


def _split_list(frame: pd.DataFrame) -> list[tuple[date, Split]]:
    """Splits by day: (day, Split(from, to)); two splits on one day are combined."""
    by_day: dict[date, Split] = {}
    for d, f, t in zip(frame["known_date"], frame["split_from"], frame["split_to"]):
        f, t = _number(f), _number(t)
        if d in by_day:
            f, t = by_day[d][0] * f, by_day[d][1] * t
        by_day[d] = Split((f, t))
    return sorted(by_day.items())


def _dividend_list(frame: pd.DataFrame) -> list[tuple[date, float]]:
    """Dividends summed per ex-dividend day."""
    by_day: dict[date, float] = {}
    for d, a in zip(frame["known_date"], frame["cash_amount"]):
        a = _number(a)
        if np.isfinite(a):
            by_day[d] = by_day.get(d, 0.0) + a
    return sorted(by_day.items())


def _same_split(a: Split, b: Split, rel: float) -> bool:
    x, y = a.ratio, b.ratio
    return bool(np.isfinite(x) and np.isfinite(y) and abs(x - y) <= rel * max(x, y))


def compare_fund(ticker: str, massive: Frames, yahoo: Frames, start: date, end: date,
                 tol: Tolerances | None = None) -> dict:
    """The comparison of one fund over [start, end], with a verdict and the reasons for it."""
    tol = tol or TOLERANCES
    m_adj, m_raw = _closes(massive, start, end)
    y_adj, y_raw = _closes(yahoo, start, end)
    common = sorted(set(m_adj.index) & set(y_adj.index))
    out = {"ticker": ticker, "days_compared": len(common),
           "missing_in_massive": sorted(set(y_adj.index) - set(m_adj.index)),
           "missing_in_yahoo": sorted(set(m_adj.index) - set(y_adj.index))}

    if len(common) >= 2:
        mr = m_adj[common].to_numpy()
        yr = y_adj[common].to_numpy()
        diff = np.abs((mr[1:] / mr[:-1]) - (yr[1:] / yr[:-1]))
        big = [(common[i + 1], float(diff[i])) for i in np.flatnonzero(diff > tol.return_diff)]
        out.update(return_diff_max=float(diff.max()), return_diff_median=float(np.median(diff)), return_days=big)
    else:
        out.update(return_diff_max=float("nan"), return_diff_median=float("nan"), return_days=[])
    if common:
        mc, yc = m_raw[common].to_numpy(), y_raw[common].to_numpy()
        rel = np.abs(mc - yc) / np.maximum(np.abs(mc), np.abs(yc))
        out.update(close_diff_max=float(rel.max()),
                   close_days=[(common[i], float(mc[i]), float(yc[i])) for i in np.flatnonzero(rel > tol.close_diff)])
    else:
        out.update(close_diff_max=float("nan"), close_days=[])

    ms = _split_list(_in_span(massive[1], "known_date", start, end))
    ys = _split_list(_in_span(yahoo[1], "known_date", start, end))
    out["splits"] = (len(ms), len(ys))
    out["split_mismatches"] = _mismatches(ms, ys, lambda a, b: _same_split(a, b, tol.split_rel))
    md = _dividend_list(_in_span(massive[2], "known_date", start, end))
    yd = _dividend_list(_in_span(yahoo[2], "known_date", start, end))
    out["dividends"] = (len(md), len(yd))
    out["dividend_mismatches"] = _mismatches(
        md, yd, lambda a, b: abs(a - b) <= max(tol.dividend_abs, tol.dividend_rel * max(abs(a), abs(b))))

    years = (common[-1] - common[0]).days / 365.25 if len(common) >= 2 else 0.0
    out["dividend_allowance"] = tol.dividends_per_10y * years / 10.0

    reasons, warnings = [], []
    if len(common) < 2:
        reasons.append("fewer than two days in common")
    missing = len(out["missing_in_massive"]) + len(out["missing_in_yahoo"])
    if missing > tol.max_missing_days:
        reasons.append(f"{missing} days on one side only (more than {tol.max_missing_days})")
    if len(out["return_days"]) > tol.max_return_days:
        reasons.append(f"{len(out['return_days'])} days with daily returns more than {tol.return_diff:.2%} apart "
                       f"(more than {tol.max_return_days})")
    if len(out["close_days"]) > tol.max_close_days:
        reasons.append(f"{len(out['close_days'])} days with closes more than {tol.close_diff:.1%} apart "
                       f"(more than {tol.max_close_days})")
    if out["split_mismatches"]:
        reasons.append(f"{len(out['split_mismatches'])} split(s) do not match")
    n_div = len(out["dividend_mismatches"])
    if n_div > out["dividend_allowance"]:
        reasons.append(f"{n_div} dividend(s) do not match (more than the {out['dividend_allowance']:.1f} allowed "
                       f"for {years:.1f} years compared)")
    elif n_div:
        warnings.append(f"{n_div} dividend(s) do not match (within the {out['dividend_allowance']:.1f} allowed "
                        f"for {years:.1f} years compared)")
    out["ok"] = not reasons
    out["reasons"] = reasons
    out["warnings"] = warnings
    out["verdict"] = "DIFFERS" if reasons else ("ok with warnings" if warnings else "ok")
    return out


def _mismatches(a: list[tuple[date, float]], b: list[tuple[date, float]], same) -> list[tuple]:
    """Events on one side only, or on the same day with different values: (day, massive, yahoo)."""
    left, right = dict(a), dict(b)
    out = []
    for d in sorted(set(left) | set(right)):
        x, y = left.get(d), right.get(d)
        if x is None or y is None or not same(x, y):
            out.append((d, x, y))
    return out


def _pct(x: float) -> str:
    return "n/a" if not np.isfinite(x) else f"{x:.4%}"


def format_result(r: dict, listed: int = 5) -> str:
    """A short table for one fund, with the first few differences listed."""
    lines = [f"{r['ticker']}: {r['verdict']}",
             f"  days compared         {r['days_compared']}",
             f"  missing in Massive    {len(r['missing_in_massive'])}",
             f"  missing in Yahoo      {len(r['missing_in_yahoo'])}",
             f"  daily return diff     largest {_pct(r['return_diff_max'])}, typical (median) "
             f"{_pct(r['return_diff_median'])}, days over tolerance {len(r['return_days'])}",
             f"  close as traded diff  largest {_pct(r['close_diff_max'])}, days over tolerance {len(r['close_days'])}",
             f"  splits                Massive {r['splits'][0]}, Yahoo {r['splits'][1]}, "
             f"mismatched {len(r['split_mismatches'])}",
             f"  dividends             Massive {r['dividends'][0]}, Yahoo {r['dividends'][1]}, "
             f"mismatched {len(r['dividend_mismatches'])} (allowed {r['dividend_allowance']:.1f})"]
    for label, items in (("missing in Massive", r["missing_in_massive"]), ("missing in Yahoo", r["missing_in_yahoo"])):
        if items:
            lines.append(f"    {label}: " + ", ".join(d.isoformat() for d in items[:listed])
                         + (" ..." if len(items) > listed else ""))
    for d, diff in r["return_days"][:listed]:
        lines.append(f"    return {d.isoformat()}: apart by {diff:.4%}")
    for d, m, y in r["close_days"][:listed]:
        lines.append(f"    close {d.isoformat()}: Massive {m:g}, Yahoo {y:g}")
    for name, key in (("split", "split_mismatches"), ("dividend", "dividend_mismatches")):
        for d, m, y in r[key][:listed]:
            lines.append(f"    {name} {d.isoformat()}: Massive {'none' if m is None else f'{m:g}'}, "
                         f"Yahoo {'none' if y is None else f'{y:g}'}")
    for reason in r["reasons"]:
        lines.append(f"  reason: {reason}")
    for warning in r["warnings"]:
        lines.append(f"  warning: {warning}")
    return "\n".join(lines)


def tolerance_text(tol: Tolerances | None = None) -> str:
    tol = tol or TOLERANCES
    return (f"Tolerances: daily returns apart by more than {tol.return_diff:.2%} on more than {tol.max_return_days} "
            f"days; closes as traded apart by more than {tol.close_diff:.1%} on more than {tol.max_close_days} days; "
            f"more than {tol.max_missing_days} days on one side only; any split in the span that does not match; "
            f"more than {tol.dividends_per_10y:g} dividend mismatches per ten years compared (a day's dividend totals "
            f"on one side only, or apart by more than {tol.dividend_abs:g} and {tol.dividend_rel:.0%}); fewer are "
            "warnings. Only events inside the span are compared; dividends are summed per day.")
