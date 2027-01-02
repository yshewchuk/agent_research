"""One finder trial defines a daily series. The trial is also its run-local handle.
Registration copies the definition onto the card, independent of the originating run.
"""
from __future__ import annotations

import re

import numpy as np

from .. import stock_groups
from .. import stock_ranking as measuring
from ..runner import series_named, text_constants
from ..sandbox.stock_groups import COMBINE, FIELDS, MAX_CODE, MAX_HISTORY, Program
from ..series import SAME_DAY
from ..stock_table import PARTS, REASONS
from ..storage import open_storage
from .common import Inputs, Rejected, Reply, static_check
from .kept_values import KeptGroups

DESCRIPTION = (
    "Define one number per day from stocks. Give two functions, each with one return expression. "
    "select(s) returns a boolean array and value(s) a numeric array, both days by stocks. "
    "For weighted_mean return a pair of arrays (values, positive weights) from value(s). "
    "Choose how to combine the selected finite values. share_positive gives the fraction above zero. "
    "std uses the population standard deviation. In both functions rank(x) gives each stock's place among all of that "
    "day's members, from 0 for the lowest x to 1 for the highest. list_universe gives the columns, operations and minimum. "
    "The following example shows the form.\n"
    "def select(s): return s.low + 17 > s.high / 3\n"
    "def value(s): return s.open * 7 - s.close / 11\n"
    'Returns a summary and ref. Read the number with data.ref("ID"), the literal ID written out, in the code of '
    'explore, chart and test_signal, or plot it in chart with {"series": [{"ref": "ID"}]}. '
    'Each version run counts one trial.'
)
REF = re.compile(r"SG\.[0-9A-F]{20}(\.\d+\.\w+)?")            # as engine/stock_groups.py's `name_of` writes it
SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["code", "combine"],
    "properties": {
        "code": {"type": "string", "maxLength": MAX_CODE, "description": "Both functions as Python expressions."},
        "combine": {"type": "string", "enum": list(COMBINE)},
    },
}
EXPRESSIONS = ("Use arithmetic, comparisons, &, |, ~, abs, log, sqrt, finite, minimum, maximum, "
               "where(condition, yes, no). lag(x, n) goes back n sessions. mean, std, min and max "
               "take (x, n) over n complete sessions ending today within each stock. Use positive "
               f"whole numbers totalling at most {MAX_HISTORY} along each path. No indexing or imports.")
RANK = (" rank(x) compares a day's members that have a finite x, whether or not select keeps them, and is missing for "
        "other stocks. Ties share their average. The rank of an earlier day is among the members of that day.")


def interface(ctx):
    return {
        "columns": list(FIELDS),
        "rows": ("s.column holds observations by day and stock. Only members of that year's sample count. "
                 "Earlier observations can supply history even before membership or during a year out. "
                 "s.is_member gives membership on each observed day. Columns are shuffled. "
                 "Prices are as traded, volume in shares, returns in fractions. Dates are days since the Unix epoch. "
                 "sessions_since counts sessions since the previous observation. Missing numbers are NaN. "
                 "Flagged rows have all three returns missing. Empty text means no label."),
        "sample_part": PARTS[1:], "flag_reason": REASONS[1:],
        "expressions": EXPRESSIONS + RANK,
        "minimum": ctx.settings["stock_group_minimum"],
        "missing": ("A day below the minimum contributors is missing. Weighted means also need that many "
                    "effective contributors, computed as (sum of weights)² / sum of squared weights."),
        "known": SAME_DAY,
        "saved_refs": [ref for ref, t in saved(ctx).items() if t["tool"] == "stock_group"],
    }


def saved(ctx):
    """{ref: its trial}. Only successful trials from this finder run can supply a new reference: one from stock_group, and from
    rank_stocks those of the daily returns of the best stocks by its score (`of_a_score`)."""
    if not (ctx.record.get("stock_groups") or ctx.record.get("stock_ranking")):
        return {}
    found = {}
    for t in ctx.ledger.trials(ctx.run_id):
        if t["status"] == "ok" and t["tool"] == "stock_group":
            found[t["ref"]] = t
        elif t["status"] == "ok" and t["tool"] == "rank_stocks":
            found.update(dict.fromkeys((ref for refs in of_a_score(t["ref"], t["outcomes"]).values() for ref in refs), t))
    return found


def of_a_score(ref: str, outcomes: list[str]) -> dict[int, list[str]]:
    """{sessions held: the refs of the best stocks and of all}, for the sessions of these outcomes."""
    return {h: [f"{ref}.{h}.{which}" for which in measuring.SERIES] for h in sorted({measuring.spec(o)[1] for o in outcomes})}


def definition_of(ref: str, trial: dict, code: str) -> dict:
    if trial["tool"] == "stock_group":
        return {"code": code, "combine": trial["combine"], "minimum": trial["minimum"]}
    _, _, held, stocks = ref.split(".")
    return {"code": code, "rules": trial["rules"], "sessions_held": int(held), "stocks": stocks}


def definitions(ctx, code=None, names=()):
    """The run's own numbers that this code reads, or that `names` lists, by ref. A ref written in
    the code that this run did not make is refused before the code runs."""
    trials = saved(ctx)
    if code is not None:
        names = series_named(code, trials)
        unknown = sorted(c for c in text_constants(code) if REF.fullmatch(c) and c not in trials)
        if unknown:
            tools = [name for name, on in (("stock_group", "stock_groups"), ("rank_stocks", "stock_ranking")) if ctx.record.get(on)]
            if tools:
                raise Rejected("input", f"no {' or '.join(tools)} call of this run returned {unknown[0]!r}; list_universe gives the "
                                        f"refs this run can read, under {' and '.join(f'{t}.saved_refs' for t in tools)}")
    return {name: definition_of(name, t, ctx.ledger.read_code(t["code_sha256"])) for name in names if (t := trials.get(name))}


def stock_group(ctx, args):
    inp = Inputs(args, "code", "combine")
    code = inp.code("select", "(s) and value(s)")
    if code and len(code) > MAX_CODE:
        inp.problem(f"code is longer than {MAX_CODE} characters")
    combine = inp.text("combine", 32)
    if combine not in COMBINE:
        inp.problem("choose a combination from " + ", ".join(COMBINE))
    inp.check()
    static_check(ctx, code)
    try:
        Program(code, combine)
    except ValueError as e:
        raise Rejected("static", str(e)) from None
    except (SyntaxError, OverflowError, RecursionError):
        raise Rejected("static", "use smaller array expressions") from None

    minimum = ctx.settings["stock_group_minimum"]
    definition = {"code": code, "combine": combine, "minimum": minimum}
    record = {"combine": combine, "minimum": minimum}
    kept = KeptGroups(ctx, ctx.market.keys)
    try:
        daily, flagged, _, screen = stock_groups.compute(
            open_storage(ctx.inst), ctx.record["measured_with"]["store_index_sha256"], ctx.submitted,
            ctx.run_id, ctx.market.keys, definition, ctx.settings["lookahead_bands"])
    except stock_groups.GroupError as e:
        return Reply(status="error", error={"type": "StockGroupError", "message": str(e), "line": None},
                     record=record, code=code)
    kept.write(definition, daily)             # for the calls that read it
    name = stock_groups.name_of(definition)
    have = daily[np.isfinite(daily)]
    with np.errstate(all="ignore"):
        summary = {"days": len(have), "missing_days": len(daily) - len(have),
                   "mean": float(have.mean()) if len(have) else None,
                   "std": float(have.std()) if len(have) else None}
    result = {"ref": name, "summary": summary, "minimum": minimum, "known": SAME_DAY,
              "flagged_rows_masked": f"<{minimum}" if 0 < flagged < minimum else flagged}
    return Reply(result=result, trials=1, code=code, record=dict(record, ref=name, lookahead=screen), output=result)
