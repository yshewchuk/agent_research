"""explore and chart: for forming ideas. Each call is logged and counts as one trial (a call
that fails after its code has run counts one too; see `common.trials_counted`). The table an
`explore` call returns is kept in the ledger beside its trial line, so a search can be reviewed
from the ledger alone.

Both may read the run's series (engine/series.py) and the numbers this run made with `stock_group`
with `data.ref(name)`; the trial line records which ones the code names or asked for, under `series`. A
job is given the series its code names. Code that puts a name together from parts asks for one it was
not given: the engine then hands it over and runs the code again (`run_code`), all in one call and one
trial."""
from __future__ import annotations

import ast
import os
import re

import numpy as np

from ..charting import ChartError, render_chart
from ..groups import columns
from ..runner import MAX_SERIES, MAX_TEXT, series_named
from ..runs import RunContext
from ..sandbox.market import A_FUND, FIELDS
from ..sandbox.tables import CUT
from ..series import MORE
from ..sim.declared import SIGNAL_ID
from .common import Inputs, Rejected, Reply, static_check
from .signals import values_of
from .stock_groups import definitions, saved

MAX_SIGNALS_READ = 10
MAX_RUNS = 3               # times one call runs its code, when that asks for series it was not given
# a signal's id as code writes it; one that ranks a group is read as "sig-0001:AAA", a fund at a
# time, and the fund may be filled in when the code runs
SIGNAL_READ = re.compile(rf"({SIGNAL_ID.pattern})(?::\S*)?")
BARS_ARE = ("five-minute bars of the regular session, labelled by bar end (New York time); data.clock() gives each "
            "bar's start, session and place in the session")


def signals_named(code: str) -> list[str]:
    """The registered signals a piece of code names, as text written out in it (such as
    data.signal("sig-0001")). Only those are recomputed and given to it."""
    found = []
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            read = SIGNAL_READ.fullmatch(node.value)
            if read and read[1] not in found:
                found.append(read[1])
    return found


def data_for(ctx: RunContext, code: str):
    """The run's tables, with the values of the registered signals and of the run's own
    `stock_group` numbers that the code names."""
    ids = signals_named(code)
    if len(ids) > MAX_SIGNALS_READ:
        raise Rejected("input", f"the code names {len(ids)} signals; at most {MAX_SIGNALS_READ} can be read at once")
    if ids and ctx.interval == "5m" and ctx.role == "developer":
        from .strategies import check_confirmed
        check_confirmed(ctx, ids)
    data = ctx.signal_data({"stock_groups": definitions(ctx, code=code)})
    return data.with_signals(columns(values_of(ctx, ids))) if ids else data


def run_code(ctx: RunContext, entry: str, code: str):
    """(the result, the series it read for the trial log). A run in which the code asked for series it
    had not been given has no result, whatever the code did, and is repeated with them. The made-up numbers
    it got for them can end it before it asks for the rest, so the last run is given every series the run
    offers, and the log gets those it read."""
    asked: list[str] = []
    series_record(ctx, code)
    data = data_for(ctx, code)
    for left in reversed(range(MAX_RUNS)):
        also = asked if left else ctx.series_names
        run = ctx.submitted.run(entry, code, data, tag=ctx.run_id, also=also)
        more = [name for name in run.asked if name in ctx.series_names and name not in asked]
        if not more or not left:
            return run, series_record(ctx, code, [*asked, *(name for name in run.read if name in also)])
        asked += more
        series_record(ctx, code, asked)


def _left_out(call: str = "", shown: int = 0, of: int = 0, made: int = 0, asked: int = 0, values: int = 0,
              table: str | None = None) -> str:
    if not call:
        return (f"{'the table' if table is None else f'table {table!r}'} shows its first {shown} of {of} rows, in the order the code gave "
                "them (not the strongest), as many as fit")
    if values:
        return (f"study.{call} took the first {values} of {of} values, each with all its funds, the most one call may take; "
                "tried and luck cover those. Ask for the others in another call")
    if asked:
        return (f"study.{call} made the first {made} of {asked} comparisons, the most one call may make; "
                "tried and luck cover those. Ask for the others in another call")
    return (f"study.{call} shows the strongest {shown} of {of} rows, as many as fit; tried and luck cover everything it "
            "worked out")


def explore(ctx: RunContext, args: dict) -> Reply:
    """Input: {"code": text of `explore(data)`}.

    Output: {"table": {"columns": [...], "index": [...], "rows": [[...], ...]}}: at most 400
    cells, each a number, true/false, null or a string of at most 40 characters. A dict that holds
    several tables gives {"tables": {name: table, ...}} instead (engine/sandbox/tables.py). When `study`
    had more than fits, `left_out` says in a line for each call what is not there, and in one for each table of
    the code's own that was a little too large that only its first rows are. The same is
    kept in the ledger, outputs/<run id>/<trial id>.json.
    """
    inp = Inputs(args, "code")
    code = inp.code("explore")
    inp.check()
    static_check(ctx, code, reads_later=True)
    run, record = run_code(ctx, "explore", code)
    if not run.ok:
        return Reply(status="error", error=run.error, record=record)
    result = dict(run.payload)                 # "table", or "tables" by name
    if "left_out" in result:
        result["left_out"] = [_left_out(**said) for said in result.pop("left_out")]
    shown = list(result["tables"].values()) if "tables" in result else [result["table"]]
    if any(isinstance(v, str) and len(v) == MAX_TEXT and v.endswith(CUT)
           for t in shown for row in (t["columns"], t["index"], *t["rows"]) for v in row):
        result["cut"] = f"text of more than {MAX_TEXT} characters ends in {CUT}; shorten it in the code to see all of it"
    if ctx.interval == "5m":
        result["bars_are"] = BARS_ARE
    return Reply(result=result, trials=1, output=result, record=record)


def series_record(ctx: RunContext, code: str, also: list[str] | tuple = ()) -> dict:
    """For the trial log: the series a piece of code names or asked for besides, if any ({"series":
    [...]} or {}). Kept for `common.call` too, which logs them when the call fails in a way that carries
    no record."""
    named = series_named(code, [*ctx.series_names, *saved(ctx)])
    names = ctx.cache["series_named"] = list(dict.fromkeys([*named, *also]))
    return {"series": names} if names else {}


def _named_pairs(ctx: RunContext, pairs) -> list[tuple[str, np.ndarray]]:
    if not isinstance(pairs, list) or not 1 <= len(pairs) <= MAX_SERIES:
        raise Rejected("input", f"series must be a list of 1 to {MAX_SERIES} objects such as "
                                '{"symbol": "...", "field": "close"}')
    refs = [p["ref"] for p in pairs if isinstance(p, dict) and isinstance(p.get("ref"), str)]
    frozen = definitions(ctx, names=refs) if refs else {}
    market, out = ctx.signal_data({"stock_groups": frozen}).market(), []
    if frozen:
        ctx.cache["series_named"] = refs
    for p in pairs:
        if isinstance(p, dict) and set(p) == {"ref"}:
            # one of the run's series, as code would read it with data.ref(name)
            if p["ref"] not in market.reference:
                raise Rejected("input", f"unknown series {str(p['ref'])[:MAX_TEXT]!r}; list_universe gives the "
                                        "series this run may read")
            out.append((p["ref"], market.reference[p["ref"]].copy()))
            continue
        if not isinstance(p, dict) or set(p) - {"symbol", "field"}:
            raise Rejected("input", 'each series is an object with "symbol" and, optionally, "field", or with "ref" '
                                    "(the name of a series from list_universe)")
        symbol, field = p.get("symbol"), p.get("field", "close")
        if symbol not in market.symbols:
            if isinstance(symbol, str) and symbol in FIELDS:
                raise Rejected("input", f'{symbol} is a field, not a fund; send {{"symbol": {A_FUND}, "field": "{symbol}"}}')
            raise Rejected("input", f"unknown symbol {str(symbol)[:MAX_TEXT]!r}; list_universe gives the symbols")
        if field not in FIELDS:
            raise Rejected("input", f"unknown field {str(field)[:MAX_TEXT]!r}; list_universe gives the fields")
        out.append((f"{symbol} {field}", market.column(symbol, field).copy()))
    return out


RATIO_RULE = ("ratio must be true (first series over second) or the positions of two different series, counted "
              "from 0, such as [0, 1]")


def _ratio_pair(value) -> tuple[int, int] | None:
    """The two positions asked for, from the input alone."""
    if value is None or value is False:
        return None
    pair = [0, 1] if value is True else value
    if (not isinstance(pair, list) or len(pair) != 2 or any(isinstance(i, bool) or not isinstance(i, int) for i in pair)
            or min(pair) < 0 or pair[0] == pair[1]):
        raise Rejected("input", RATIO_RULE)
    return pair[0], pair[1]


def _ratio_positions(pair: tuple[int, int] | None, count: int) -> tuple[int, int] | None:
    """The same, once the number of series is known."""
    if pair is not None and max(pair) >= count:
        raise Rejected("input", f"{RATIO_RULE}; there {'is' if count == 1 else 'are'} {count} series")
    return pair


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
    "close"; {"ref": NAME} plots one of the run's series instead of a fund's field) or
    {"code": text of `chart(data)` returning named Series}; and optionally
    "rebase" (true: each series starts at 100), "log" (true: log value axis), "ratio" (true or
    [i, j]: a panel below with series i over series j), "title", "bars" (only the last N bars). In a run with the setting
    `more_series` also "panels" (true: each series in a panel of its own, not with "rebase" or "ratio").

    Output: {"path": the PNG file, "width", "height" (pixels), "series": [{name, points,
    first_day, last_day}], "options"}. The picture is drawn by the engine; no values come back.
    """
    extra = ("panels",) if MORE in ctx.settings else ()
    inp = Inputs(args, "series", "code", "rebase", "log", "ratio", "title", "bars", *extra)
    if ("series" in args) == ("code" in args):
        inp.problem("give either series (symbol and field pairs) or code (a chart(data) function), not both")
    rebase, log, panels = inp.flag("rebase"), inp.flag("log"), bool(extra) and inp.flag("panels")
    title = inp.text("title", 80, required=False)
    bars = args.get("bars")
    if bars is not None and (isinstance(bars, bool) or not isinstance(bars, int) or bars < 2):
        inp.problem("bars must be a whole number of at least 2")
    ratio = inp.take(_ratio_pair, args.get("ratio"))
    if panels and (rebase or ratio):
        inp.problem("panels gives each series an axis of its own, so it goes without rebase and ratio")
    code = named = None
    if "code" in args and "series" not in args:
        code = inp.code("chart")
    elif "series" in args and "code" not in args:
        named = inp.take(_named_pairs, ctx, args["series"])
        if named is not None:
            inp.take(_ratio_positions, ratio, len(named))
    inp.check()
    market = ctx.market
    read = {}
    if code is not None:
        static_check(ctx, code, reads_later=True)
        run, read = run_code(ctx, "chart", code)
        if not run.ok:
            return Reply(status="error", error=run.error, record=read)
        named = [(name, run.arrays[f"series_{i}"]) for i, name in enumerate(run.payload["names"])]
        # how many series the code returns is known only now; a ratio that names one it did not
        # return is refused here, after the code has run (so the call counts a trial)
        _ratio_positions(ratio, len(named))
    keys = market.keys
    start = max(0, len(keys) - bars) if bars else 0
    named = [(name, values[start:]) for name, values in named]
    path = _new_chart_file(ctx)
    try:
        size = render_chart(path, keys[start:], market.calendar, named, rebase=rebase, log=log, ratio=ratio, title=title,
                            minutes=market.clock is not None, panels=panels)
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
    options = {"rebase": rebase, "log": log, "ratio": list(ratio) if ratio else None, "bars": bars, "title": title,
               **({"panels": panels} if extra else {})}
    result = {"path": str(path), "width": size["width"], "height": size["height"], "series": summary,
              "options": options}
    if ctx.interval == "5m":
        result["bars_are"] = BARS_ARE
    return Reply(result=result,
                 trials=1, record={"chart": str(path.relative_to(ctx.inst.reports_dir)), "options": options, **read})
