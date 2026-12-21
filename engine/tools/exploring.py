"""explore and chart: for forming ideas. Each call is logged and counts as one trial (a call
that fails after its code has run counts one too; see `common.trials_counted`)."""
from __future__ import annotations

import os

import numpy as np

from ..charting import ChartError, render_chart
from ..runner import MAX_SERIES, MAX_TEXT
from ..runs import RunContext
from ..sandbox.market import FIELDS
from .common import Rejected, Reply, checked_code, flag, only, text


def explore(ctx: RunContext, args: dict) -> Reply:
    """Input: {"code": text of `explore(data)`}.

    Output: {"table": {"columns": [...], "index": [...], "rows": [[...], ...]}}: at most 400
    cells, each a number, true/false, null or a string of at most 40 characters.
    """
    only(args, "code")
    code = checked_code(ctx, args, "explore")
    run = ctx.submitted.run("explore", code, ctx.data, tag=ctx.run_id)
    if not run.ok:
        return Reply(status="error", error=run.error)
    return Reply(result={"table": run.payload["table"]}, trials=1)


def _named_pairs(ctx: RunContext, pairs) -> list[tuple[str, np.ndarray]]:
    if not isinstance(pairs, list) or not 1 <= len(pairs) <= MAX_SERIES:
        raise Rejected("input", f"series must be a list of 1 to {MAX_SERIES} objects such as "
                                '{"symbol": "...", "field": "close"}')
    market, out = ctx.market, []
    for p in pairs:
        if not isinstance(p, dict) or set(p) - {"symbol", "field"}:
            raise Rejected("input", 'each series is an object with "symbol" and, optionally, "field"')
        symbol, field = p.get("symbol"), p.get("field", "close")
        if symbol not in market.symbols:
            raise Rejected("input", f"unknown symbol {str(symbol)[:MAX_TEXT]!r}; list_universe gives the symbols")
        if field not in FIELDS:
            raise Rejected("input", f"unknown field {str(field)[:MAX_TEXT]!r}; list_universe gives the fields")
        out.append((f"{symbol} {field}", market.column(symbol, field).copy()))
    return out


def _ratio(value, count: int) -> tuple[int, int] | None:
    if value is None or value is False:
        return None
    pair = [0, 1] if value is True else value
    if (not isinstance(pair, list) or len(pair) != 2 or any(isinstance(i, bool) or not isinstance(i, int) for i in pair)
            or not all(0 <= i < count for i in pair) or pair[0] == pair[1]):
        raise Rejected("input", "ratio must be true (first series over second) or the positions of two different "
                                "series, counted from 0, such as [0, 1]")
    return pair[0], pair[1]


def _new_chart_file(ctx: RunContext):
    """Reserve the next free chart name for the run."""
    folder = ctx.charts_dir
    folder.mkdir(parents=True, exist_ok=True)
    n = len(list(folder.glob("chart-*.png"))) + 1
    while True:
        path = folder / f"chart-{n:04d}.png"
        try:
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
            return path
        except FileExistsError:
            n += 1


def chart(ctx: RunContext, args: dict) -> Reply:
    """Input: either {"series": [{"symbol": S, "field": F}, ...]} (1 to 6; field defaults to
    "close") or {"code": text of `chart(data)` returning named Series}; and optionally
    "rebase" (true: each series starts at 100), "log" (true: log value axis), "ratio" (true or
    [i, j]: a panel below with series i over series j), "title", "bars" (only the last N bars).

    Output: {"path": the PNG file, "width", "height" (pixels), "series": [{name, points,
    first_day, last_day}], "options"}. The picture is drawn by the engine; no values come back.
    """
    only(args, "series", "code", "rebase", "log", "ratio", "title", "bars")
    if ("series" in args) == ("code" in args):
        raise Rejected("input", "give either series (symbol and field pairs) or code (a chart(data) function), not both")
    rebase, log = flag(args, "rebase"), flag(args, "log")
    title = text(args, "title", 80, required=False)
    bars = args.get("bars")
    if bars is not None and (isinstance(bars, bool) or not isinstance(bars, int) or bars < 2):
        raise Rejected("input", "bars must be a whole number of at least 2")
    market = ctx.market
    if "code" in args:
        code = checked_code(ctx, args, "chart")
        run = ctx.submitted.run("chart", code, ctx.data, tag=ctx.run_id)
        if not run.ok:
            return Reply(status="error", error=run.error)
        named = [(name, run.arrays[f"series_{i}"]) for i, name in enumerate(run.payload["names"])]
    else:
        named = _named_pairs(ctx, args["series"])
    ratio = _ratio(args.get("ratio"), len(named))
    keys = market.keys
    start = max(0, len(keys) - bars) if bars else 0
    named = [(name, values[start:]) for name, values in named]
    path = _new_chart_file(ctx)
    try:
        size = render_chart(path, keys[start:], market.calendar, named, rebase=rebase, log=log, ratio=ratio, title=title)
    except ChartError as e:
        path.unlink(missing_ok=True)
        return Reply(status="error", error={"type": "NothingToPlot", "message": str(e), "line": None})
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    summary = []
    for name, values in named:
        have = np.flatnonzero(np.isfinite(values))
        summary.append({"name": name, "points": int(len(have)),
                        "first_day": market.label(start + int(have[0])) if len(have) else None,
                        "last_day": market.label(start + int(have[-1])) if len(have) else None})
    options = {"rebase": rebase, "log": log, "ratio": list(ratio) if ratio else None, "bars": bars, "title": title}
    return Reply(result={"path": str(path), "width": size["width"], "height": size["height"], "series": summary,
                         "options": options},
                 trials=1, record={"chart": str(path.relative_to(ctx.inst.reports_dir)), "options": options})
