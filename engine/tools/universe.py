"""list_universe: what a run may work with."""
from __future__ import annotations

import json

import numpy as np

from ..outcomes import outcome_menu
from ..runner import MAX_CELLS, MAX_SERIES, MAX_TEXT
from ..runs import RunContext
from ..sandbox import ta
from ..sandbox.market import FIELD_NOTES, FIELDS
from ..staticcheck import ALLOWED_IMPORTS
from .common import MAX_CODE_BYTES, MAX_FREE_FORM, Inputs, Reply

DISGUISE_NOTE = ("This store is disguised: symbols are made-up names, prices and volumes are scaled by hidden "
                 "constants, and days are numbers (one per trading day, no weekends or holidays) instead of "
                 "calendar dates. Nothing here can be matched to a real fund, price level or date.")
REAL_NOTE = "This store holds real market data: symbols are tickers and days are calendar dates."


def tradeable_symbols(ctx: RunContext) -> dict[str, bool]:
    """Which symbols may be traded. In a disguised store the answer is worked out through the
    instance's private mapping, and only the made-up names leave this function."""
    tradeable = set(ctx.inst.universe["tradeable"])
    if ctx.store == "curated":
        return {s: s in tradeable for s in ctx.market.symbols}
    f = ctx.inst.secrets_dir / f"{ctx.store}_mapping.json"
    if not f.is_file():
        return {}
    funds = json.loads(f.read_text()).get("funds", {})
    return {v["name"]: real in tradeable for real, v in funds.items()}


def list_universe(ctx: RunContext, args: dict) -> Reply:
    """Input: {}.

    Output: store_kind ("real" or "disguised") and a plain statement of what that means;
    symbols [{symbol, tradeable (true, false, or null when not known), first_day, last_day,
    bars}]; fields [{field, what}]; days {first, last, count, labels}; cap; outcome_menu;
    interface (how submitted code reaches data); limits; counting (how trials are counted).
    """
    Inputs(args).check()
    market = ctx.market
    tradeable = tradeable_symbols(ctx)
    symbols = []
    for s in market.symbols:
        have = np.flatnonzero(np.isfinite(market.column(s, "raw_close")))
        symbols.append({"symbol": s, "tradeable": tradeable.get(s),
                        "first_day": market.label(int(have[0])) if len(have) else None,
                        "last_day": market.label(int(have[-1])) if len(have) else None,
                        "bars": int(len(have))})
    limits = ctx.runner.config.limits
    result = {
        "store_kind": ctx.store_kind,
        "store_note": REAL_NOTE if ctx.store_kind == "real" else DISGUISE_NOTE,
        "symbols": symbols,
        "fields": [{"field": f, "what": FIELD_NOTES[f]} for f in FIELDS],
        "days": {"first": market.label(0), "last": market.label(len(market) - 1), "count": len(market),
                 "labels": "calendar dates (YYYY-MM-DD)" if market.calendar else "day numbers"},
        "cap": ctx.cap,
        "outcome_menu": outcome_menu(ctx.settings["max_horizon"]),
        "interface": {
            "functions": {"explore": "explore(data) -> a small table (DataFrame, Series or dict)",
                          "chart": "chart(data) -> named Series: a dict of name to Series, or a DataFrame",
                          "signal": "signal(data) -> a Series with one value per bar, indexed by data.days; or a "
                                    "pair (Series, dict of named numbers), the dict being the free-form result"},
            "data": {"symbols": "list of symbols", "fields": "list of fields", "days": "day labels up to now",
                     "now": "the label of the current bar", "store_kind": "'real' or 'disguised'",
                     "series(symbol, field='close', bars=None)": "Series of the last `bars` values up to now",
                     "price(symbol, field='close', back=0)": "one value, `back` bars ago",
                     "frame(field='close', symbols=None, bars=None)": "one column per symbol"},
            "ta": list(ta.__all__),
            "also_available": ["np", "pd", "math"],
            "imports_allowed": list(ALLOWED_IMPORTS),
            "not_allowed": "other imports; fixed dates or day numbers written into the code; reading files; "
                           "any value for a bar that depends on later bars",
        },
        "limits": {
            "code_bytes": MAX_CODE_BYTES,
            "explore": {"max_cells": MAX_CELLS, "max_text_length": MAX_TEXT},
            "chart": {"max_series": MAX_SERIES},
            "test_signal": {"max_free_form_values": MAX_FREE_FORM, "max_horizon": ctx.settings["max_horizon"]},
            "register_signal": {"duplicate_threshold": ctx.settings["duplicate_threshold"]},
            "per_job": {"wall_seconds": limits.wall_seconds, "cpu_seconds": limits.cpu_seconds,
                        "memory_mb": limits.memory_mb, "output_total_mb": limits.output_total_mb,
                        "output_files": limits.output_files},
        },
        "counting": "test_signal counts 1 trial plus 1 per free-form value; explore and chart count 1 each. A call "
                    "that fails or is rejected after its code has run on the data also counts 1: an error raised "
                    "by the code, a time, processor, memory or output limit, output that is refused, more than "
                    f"{MAX_FREE_FORM} free-form values, or a look-ahead rejection (in test_signal or "
                    "register_signal). A call refused before any code runs (bad input, the static check) counts "
                    "0. Every call is logged.",
    }
    return Reply(result=result)
