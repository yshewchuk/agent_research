"""Quality checks on the curated fund tables."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

HARD = ("duplicate_rows", "non_positive_prices")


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


TITLES = {
    "duplicate_rows": "Duplicate rows (hard error)",
    "non_positive_prices": "Non-positive prices (hard error)",
    "missing_trading_days": "Missing trading days (to explain)",
    "zero_volume": "Zero volume (to explain)",
    "price_jumps_without_split": "Price jumps with no split on that date (to explain)",
    "non_positive_dividends": "Dividends with non-positive amounts (to explain)",
    "dividend_date_without_bar": "Dividend ex-dates with no bar (to explain)",
}


def write_report(report: Report, reports_dir: Path, label: str, max_items: int = 25) -> Path:
    reports_dir.mkdir(exist_ok=True)
    lines = [f"# Data quality report: {label}", "", f"Hard errors: {report.hard_errors}", "",
             "Rows: " + ", ".join(f"{k}={v}" for k, v in report.summary.items()), ""]
    for k, title in TITLES.items():
        items = report.findings.get(k, [])
        lines.append(f"## {title}: {len(items)}")
        lines += [f"- {i}" for i in items[:max_items]]
        if len(items) > max_items:
            lines.append(f"- ... and {len(items) - max_items} more (see the JSON report)")
        lines.append("")
    path = reports_dir / f"data_quality_{label}.md"
    path.write_text("\n".join(lines))
    (reports_dir / f"data_quality_{label}.json").write_text(
        json.dumps({"hard_errors": report.hard_errors, "summary": report.summary, "findings": report.findings}, indent=2))
    return path
