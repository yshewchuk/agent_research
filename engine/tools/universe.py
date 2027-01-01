"""list_universe: what a run may work with."""
from __future__ import annotations

import json
from collections import Counter

import numpy as np

from ..confirmation import holds_back, may_read
from ..outcomes import MAX_GROUP, MIN_GROUP, fills_note, outcome_menu
from ..runner import MAX_CELLS, MAX_SERIES, MAX_TEXT
from ..runs import RunContext
from ..sandbox import study
from ..sandbox.market import FIELD_NOTES, FIELDS
from ..sources import engine_web
from ..staticcheck import ALLOWED_IMPORTS
from . import how_strong
from .common import MAX_CODE_BYTES, MAX_FREE_FORM, Inputs, Reply
from .library import study_section, ta_section
from .records import signal_rule

DISGUISE_NOTE = ("This store is disguised: symbols are made-up names, prices and volumes are scaled by hidden "
                 "constants, and days are numbers (one per trading day, no weekends or holidays) instead of "
                 "calendar dates. Nothing here can be matched to a real fund, price level or date.")
REAL_NOTE = "This store holds real market data: symbols are tickers and days are calendar dates."
LONG_TEXT = 60               # characters: a longer text that several series share is given once, under `texts`


def store_names(ctx: RunContext) -> dict[str, str]:
    """{fund name in the instance's configuration: its name in this store}, for the funds the
    store holds. In the real store the two are the same. In a disguised or noise store they are
    translated through the instance's private mapping; only the made-up names leave here."""
    return names_in_store(ctx.inst, ctx.store, ctx.market.symbols)


def names_in_store(inst, store: str, store_symbols) -> dict[str, str]:
    """store_names for a store whose symbols are `store_symbols`."""
    symbols = set(store_symbols)
    if store in ("curated", "intraday"):          # real tickers: the five-minute track reads the real store
        return {s: s for s in store_symbols}
    return {real: name for real, name in disguise_names(inst, store).items() if name in symbols}


def disguise_names(inst, store: str) -> dict[str, str]:
    """The private mapping alone. Reading it needs no market data."""
    f = inst.secrets_dir / f"{store}_mapping.json"
    if not f.is_file():
        return {}
    funds = json.loads(f.read_text()).get("funds", {})
    return {real: v["name"] for real, v in funds.items() if isinstance(v, dict) and isinstance(v.get("name"), str)}


def tradeable_symbols(ctx: RunContext, tradeable: list[str] | None = None) -> dict[str, bool]:
    """Which symbols may be traded: the configuration's tradeable list (or `tradeable`, as a run
    froze it), in the store's own names. A symbol the mapping does not cover is left out."""
    allowed = set(ctx.inst.universe["tradeable"] if tradeable is None else tradeable)
    return {name: real in allowed for real, name in store_names(ctx).items()}


def _symbols(ctx: RunContext, tradeable: dict) -> list[dict]:
    market, out = ctx.market, []
    for s in market.symbols:
        have = np.flatnonzero(np.isfinite(market.column(s, "raw_close")))
        row = {"symbol": s, "tradeable": tradeable.get(s),
               "first_day": market.label(int(have[0])) if len(have) else None,
               "last_day": market.label(int(have[-1])) if len(have) else None,
               "bars": len(have)}
        if market.clock is not None:
            # how much of the schedule the fund fills, from its first bar on: a thin fund misses
            # bars, and nothing is filled in for them
            scheduled = len(market) - int(have[0]) if len(have) else 0
            row["sessions"] = len(np.unique(market.clock["session"][have]))
            row["share_of_scheduled_bars"] = round(len(have) / scheduled, 4) if scheduled else None
        out.append(row)
    return out


def _fields(ctx: RunContext) -> list[dict]:
    """The fields of a bar, and what the store's own data lacks: a field without one value, for every
    fund or for some, and one with a value on only part of the bars that have a close."""
    if "fields" not in ctx.cache:
        market, out = ctx.market, []
        bars = {s: np.isfinite(market.column(s, "raw_close")) for s in market.symbols}
        bars = {s: have for s, have in bars.items() if have.any()}
        for f in FIELDS:
            row = {"field": f, "what": FIELD_NOTES[f]}
            share = {s: float(np.isfinite(market.column(s, f))[have].mean()) for s, have in bars.items()}
            none = [s for s, part in share.items() if part == 0]
            thin = {s: round(part, 3) for s, part in share.items() if 0 < part < WELL_FILLED}
            if share and len(none) == len(share):
                row["empty"] = "no fund in this store has a value for this field: reading it gives NaN on every bar"
            elif none:
                row["empty_for"] = none
            if thin:
                row["share_of_bars_with_a_value"] = thin
            out.append(row)
        ctx.cache["fields"] = out
    return ctx.cache["fields"]


WELL_FILLED = 0.99         # a field with a value on fewer of a fund's bars than this says so
FREE_REFUSAL = ("A call refused for how it was written, before anything ran (check `input`, `static` or `declarations`, "
                "or a `schedule` that cannot be read), uses up no tool call and no trial: correct it and send it again. "
                "Every other call uses one tool call, refused or not, except request_tool.")


def _session_limits(ctx: RunContext) -> dict:
    """What the whole session may use, from the settings the tool server and the launcher enforce."""
    from ..agents.settings import load_agents_config, load_budget
    budget = load_budget(ctx.inst)
    more = {} if budget.max_usd is None else {"usd": budget.max_usd}
    if engine_web(ctx.record):
        agents = load_agents_config(ctx.inst)
        more.update(web_searches=agents.web_searches, web_pages=agents.web_pages)
    return {"tool_calls": budget.max_tool_calls, "trials": budget.max_trials, "minutes": budget.max_minutes,
            "turns": ctx.record.get("max_turns") or budget.max_turns, **more,
            "note": "for the whole session; each reply's `budget` says how many calls and trials are left"}


def _study_limits(ctx: RunContext) -> dict:
    return {"comparisons_per_call": study._most(len(ctx.market), ctx.interval == "5m"),
            "periods": study.MAX_PERIODS,
            "columns_over_several_funds": study.MAX_COLUMNS, "equal_parts_of_a_value": study.MAX_PARTS, "values_taken_together_by_level": study.MAX_LEVELLED}


def _per_job(ctx: RunContext) -> dict:
    limits = ctx.runner.config.limits
    return {"wall_seconds": limits.wall_seconds, "cpu_seconds": limits.cpu_seconds, "memory_mb": limits.memory_mb,
            "output_total_mb": limits.output_total_mb, "output_files": limits.output_files}


def _finder_limits(ctx: RunContext) -> dict:
    """Every limit a finder can meet, from the constants that enforce them."""
    from .beyond import MAX_BEYOND
    from .exploring import MAX_SIGNALS_READ
    from .records import MAX_REQUESTS
    from .signals import MAX_SOURCE_LENGTH, MAX_SOURCES
    test = {"max_free_form_values": MAX_FREE_FORM, "max_beyond": MAX_BEYOND}
    if ctx.interval != "5m":
        test.update(max_horizon=ctx.settings["max_horizon"], funds_in_a_group=[MIN_GROUP, MAX_GROUP])
    return {
        "session": _session_limits(ctx),
        "code_bytes": MAX_CODE_BYTES,
        "signals_per_code": MAX_SIGNALS_READ,
        "explore": {"max_cells": MAX_CELLS, "max_text_length": MAX_TEXT},
        "study": _study_limits(ctx),
        "chart": {"max_series": MAX_SERIES},
        "test_signal": test,
        "register_signal": {"duplicate_threshold": ctx.settings["duplicate_threshold"],
                            "min_independent_windows": ctx.settings["min_independent_windows"],
                            "max_sources": MAX_SOURCES, "max_source_length": MAX_SOURCE_LENGTH},
        "request_tool": {"max_requests": MAX_REQUESTS},
        "per_job": _per_job(ctx),
    }


READ_A_SIGNAL = ("a registered signal's values up to now, as a Series; name it by its id "
                 "written out in the code, such as data.signal(\"sig-0001\")")
DATA_INTERFACE = {
    "symbols": "list of symbols", "fields": "list of fields", "days": "day labels up to now",
    "now": "the label of the current bar", "store_kind": "'real' or 'disguised'",
    "series(symbol, field='close', bars=None)": "Series of the last `bars` values up to now",
    "price(symbol, field='close', back=0)": "one value, `back` bars ago",
    "frame(field='close', symbols=None, bars=None)": "one column per symbol",
    "signal(signal_id, bars=None)": READ_A_SIGNAL + ". One that ranks a group (its outcome names `symbols`) is read "
                                                    "one fund at a time, as data.signal(\"sig-0001:AAA\")",
    "ref(name, bars=None)": "a series that is read and never held (see `series`), as a Series indexed like "
                            "data.days: each value on the first bar on or after the day it became known, NaN where "
                            "nothing new became known; in a signal, name it written out in full, such as data.ref(\"VIX\")",
    "ref_names": "the series this code was given",
}
# where days are dates (engine/sandbox/exchange_days.py): on a disguised store it would give them away
NEXT_SESSION = {
    "next_session(k=1, bars=None)": "what is known at each bar of the k-th session after it, from the exchange's published "
                                    "rules, as a DataFrame: weekday (0 for Monday), day, month, left_in_month (sessions of "
                                    "that month after it), after_holiday, short (closes early)",
}
# what the data object adds on five-minute bars (engine/sandbox/market.py, IntradayView)
INTRADAY_INTERFACE = {
    "signal(signal_id, bars=None)": READ_A_SIGNAL,          # no signal ranks a group there
    "days": "the bars' labels up to now: each bar's END, New York time (10:05 labels the 10:00-10:05 bar)",
    "now": "the end of the current bar",
    "interval": "'5m'",
    "clock(bars=None)": "DataFrame indexed like data.days: bar_start (New York time), session (the date), "
                        "bars_since_open (1 for the first bar of a session), bars_to_close (0 for the last; 77 after "
                        "the first bar of a full session, 41 on a 13:00 close)",
    "series, price, frame, signal": "as on daily bars, counted in five-minute bars",
    "ref(name, bars=None)": "a daily series joined by session: a value is first there in the session after the day "
                            "it became known, and holds for every bar of that session; a count of days to an event is therefore "
                            "the one of the session before (1 on the event's own day)",
}


def _data_interface(ctx: RunContext) -> dict:
    return {**DATA_INTERFACE, **(NEXT_SESSION if ctx.market.calendar else {})}


def _told_once(entries: list[dict]) -> tuple[list[dict], dict[str, str]]:
    """The entries, and the long texts several of them share: in `known` and `note` such a text is
    replaced by its name in the second result. A source says the same of all its series, and Claude
    Code cuts a reply off at about 50,000 characters."""
    keys = ("known", "note")
    count = Counter(e[k] for e in entries for k in keys if len(e.get(k) or "") > LONG_TEXT)
    names = {text: f"text {i}" for i, text in enumerate((t for t, n in count.items() if n > 1), 1)}
    told = [{k: names.get(v, v) if k in keys else v for k, v in e.items()} for e in entries]
    return told, {name: text for text, name in names.items()}


def series_section(ctx: RunContext) -> dict:
    """What list_universe says about series: those the run may read, each with what it is, its
    unit, its source, its first day, when its values become known and when publication began;
    those it may not, with the reason; and how they are read. Decided when the run started.
    A long text that several series share is given once, under `texts`, and named in each."""
    from ..series import HOW_TO_READ
    chosen = ctx.series
    offered, texts = _told_once(chosen.get("offered") or [])
    out = {"offered": offered, **({"texts": texts} if texts else {}), "not_offered": chosen.get("not_offered") or [],
           "how": HOW_TO_READ,
           "histories": "Each series has its own first day; nothing is cut to the shortest. A signal's usable bars "
                        "begin where the youngest series it reads begins. published_from, where given, is the day "
                        "publication began: earlier values were calculated afterwards and nobody saw them then."}
    floor = ctx.settings["min_independent_windows"]
    if floor and ctx.role == "finder":
        out["registration_floor"] = (f"a signal needs at least {floor} independent windows (outcome windows that do "
                                     "not overlap) in this run's data to be registered")
    return out


def _developer_universe(ctx: RunContext) -> dict:
    """What a strategy developer works with: the same data, the account, and the strategy form."""
    from .strategies import MAX_GRID_POINTS, MAX_GRID_VALUES, account
    from .exploring import MAX_SIGNALS_READ
    from ..sim.funds import inverse_in_store
    _inputs, local = account(ctx)
    market, sim, limits = ctx.market, ctx.simulator, ctx.runner.config.limits
    names = store_names(ctx)
    tradeable = {s: s in local["tradeable"] for s in market.symbols}
    costs = sim["costs"]
    return {
        "store_kind": ctx.store_kind,
        "store_note": REAL_NOTE if ctx.store_kind == "real" else DISGUISE_NOTE,
        "symbols": _symbols(ctx, tradeable),
        "fields": _fields(ctx),
        "days": {"first": market.label(0), "last": market.label(len(market) - 1), "count": len(market),
                 "labels": "calendar dates (YYYY-MM-DD)" if market.calendar else "day numbers"},
        "cap": ctx.cap,
        "series": series_section(ctx),
        "account": {
            "starting_cash": local["starting_cash"], "benchmark_fund": local["benchmark_fund"],
            "long_only": True, "margin": False, "whole_shares": True,
            "max_orders_per_week": local["max_orders_per_week"],
            "fills": "decisions are made after a bar's close and filled at the next bar's open",
            "costs": {"commission_per_order": costs["commission_per_order"],
                      "commission_per_share": costs["commission_per_share"],
                      "spread_bps": costs["spread_bps"], "slippage_bps": costs["slippage_bps"],
                      "spread_bps_by_fund": {s: v for r, v in costs["spread_bps_by_fund"].items()
                                             if (s := store_names(ctx).get(r))}},
            "idle_cash": (f"earns the daily total return of {local['cash_fund']}" if local["cash_fund"] in market.symbols
                          else f"earns a flat {sim['cash_rate_flat_annual']:.4%} a year"),
            "inverse_of": inverse_in_store(sim.get("inverse_of") or {}, names),
            "funds_a_strategy_may_hold": (
                "only the funds named in the outcomes of the signals it reads, the inverse funds of those funds "
                "(inverse_of: {inverse fund: the fund it is the inverse of}), and cash"
                if ctx.settings["strategy_funds_from_signals"] else "any tradeable fund"),
        },
        "interface": {
            "strategy": "PARAMS = {name: number, ...} and optionally SIGNALS = [\"sig-0001\", ...] at the top level, "
                        "and decide(data, state, params) -> {fund: weight} or None (None keeps the holdings)",
            "measured_from": "a strategy is measured from the first day on which every signal it reads has a value "
                             "and every fund it may hold has a price; nothing earlier counts, for it or its benchmarks. "
                             "Optionally STAND_INS = {\"sig-0002\": \"sig-0001\"} beside SIGNALS, both listed "
                             "there: sig-0001 is read while sig-0002 has no value, and the measurement starts where "
                             "each signal or its stand-in has one",
            "data": _data_interface(ctx),
            "state": {"shares": "{fund: whole shares}", "cash": "cash", "equity": "cash plus holdings at the close",
                      "weights": "{fund: share of equity}",
                      "position(fund)": "None for a fund not held now; otherwise entry_price (the average price paid, "
                                        "spread included), bars_held (1 at the close of the bar it was bought on), "
                                        "highest_close, lowest_close and return_since_entry, all since the position "
                                        "was opened. The prices are on the scale of data.price(fund), the adjusted "
                                        "close, so splits and dividends do not disturb a comparison with it; the raw_ "
                                        "fields are on another scale. Buying more moves entry_price, selling a part "
                                        "moves nothing, and buying after everything was sold starts afresh",
                      "bars_since_sold(fund)": "1 at the close of the bar on which the last share was sold; None for a "
                                               "fund that is held now or was never held",
                      "signal(signal_id)": "a registered signal named in SIGNALS, as a Series up to now; for one "
                                           "that ranks a group, one fund's values, such as "
                                           "state.signal(\"sig-0001:AAA\"), with \"sig-0001\" in SIGNALS"},
            "explore_and_chart": "explore(data) -> a small table, or a dict of named tables; chart(data) -> named Series. Both may read "
                                 "registered signals with data.signal(\"sig-0001\") and series with "
                                 "data.ref(name). decide() reads no series itself: a strategy reaches one through "
                                 "a signal that reads it",
            "ta": ta_section(),
            "study": study_section(menu=False),
            "also_available": ["np", "pd", "math"],
            "imports_allowed": list(ALLOWED_IMPORTS),
            "not_allowed": "other imports; particular dates, years or day numbers written into the code (a rule that comes "
                           "round every year is fine, such as a month or a day of the month); reading files; "
                           "numbers in the code that are not declared in PARAMS (they block submission)",
        },
        "research": {"walk_forward_train_bars": ctx.settings["walk_forward_train_bars"],
                     "walk_forward_test_bars": ctx.settings["walk_forward_test_bars"],
                     "walk_forward_gap": ctx.settings["walk_forward_gap"],
                     "max_strategies_per_signal": ctx.settings["max_strategies_per_signal"],
                     "signals_a_strategy_may_read": (f"{may_read(rule)}: see `strength` and `confirmation` in search_ledger"
                                                     if (rule := signal_rule(ctx)) and holds_back(ctx.settings) else
                                                     "confirmed signals only: see each card's confirmation in "
                                                     "search_ledger" if holds_back(ctx.settings)
                                                     else "any registered signal of this store")},
        "limits": {
            "session": _session_limits(ctx),
            "code_bytes": MAX_CODE_BYTES,
            "grid": {"max_points": MAX_GRID_POINTS, "max_values_per_parameter": MAX_GRID_VALUES},
            "signals_per_code": MAX_SIGNALS_READ,
            "per_decision_seconds": limits.decision_seconds, "per_simulation_seconds": limits.simulation_seconds,
            "memory_mb": limits.memory_mb,
            "explore": {"max_cells": MAX_CELLS, "max_text_length": MAX_TEXT}, "chart": {"max_series": MAX_SERIES},
            "study": _study_limits(ctx),
        },
        "counting": "explore, chart and check_constraints count 1 trial each. run_research_backtest counts 1 per "
                    "parameter setting it is asked to try: 1 for the declared values alone, or the number of "
                    "distinct points of the grid, also when it fails after its code has run. Any other call that fails "
                    "after the code has run counts 1. A call refused "
                    "before any code runs counts 0, and so do list_universe, search_ledger, submit_strategy and "
                    "decline. " + FREE_REFUSAL + " Every call is logged.",
    }


def list_universe(ctx: RunContext, args: dict) -> Reply:
    """Input: {}.

    Output: store_kind ("real" or "disguised") and a plain statement of what that means;
    symbols [{symbol, tradeable (true, false, or null when not known), first_day, last_day,
    bars}]; fields [{field, what}]; days {first, last, count, labels}; cap; series {offered
    [{name, what, unit, source, first_day, known, published_from}], not_offered [{name, reason}],
    how}: the series that can be read and never held (engine/series.py); outcome_menu;
    interface (how submitted code reaches data); limits; counting (how trials are counted).
    A developer's run gets, in place of the outcome menu, its account (starting cash, benchmark
    fund, rules, costs, idle cash) and research settings, and the strategy form.
    """
    Inputs(args).check()
    market = ctx.market
    if ctx.interval == "5m":
        return Reply(result=_intraday_universe(ctx))
    if ctx.role == "evaluator":
        return Reply(result=_for_evaluator(_developer_universe(ctx)))
    if ctx.role == "developer":
        return Reply(result=_developer_universe(ctx))
    symbols = _symbols(ctx, tradeable_symbols(ctx))
    result = {
        "store_kind": ctx.store_kind,
        "store_note": REAL_NOTE if ctx.store_kind == "real" else DISGUISE_NOTE,
        "symbols": symbols,
        "fields": _fields(ctx),
        "days": {"first": market.label(0), "last": market.label(len(market) - 1), "count": len(market),
                 "labels": "calendar dates (YYYY-MM-DD)" if market.calendar else "day numbers"},
        "cap": ctx.cap,
        "series": series_section(ctx),
        "outcome_menu": outcome_menu(ctx.settings["max_horizon"]),
        "interface": {
            "functions": {"explore": "explore(data) -> a small table (DataFrame, Series or dict), or a dict of "
                                     "named tables",
                          "chart": "chart(data) -> named Series: a dict of name to Series, or a DataFrame",
                          "signal": "signal(data) -> a Series with one value per bar, indexed by data.days; or a "
                                    "pair (Series, dict of named numbers), the dict being the free-form result. For "
                                    "the outcome forward_group_return, a DataFrame in place of the Series, with "
                                    "exactly one column per fund of outcome.symbols"},
            "data": _data_interface(ctx),
            "ta": ta_section(),
            "study": study_section(),
            "also_available": ["np", "pd", "math"],
            "imports_allowed": list(ALLOWED_IMPORTS),
            "not_allowed": "other imports; particular dates, years or day numbers written into the code (a rule that comes "
                           "round every year is fine, such as a month or a day of the month); reading files; "
                           "any value for a bar that depends on later bars",
        },
        "limits": _finder_limits(ctx),
        "counting": "test_signal counts 1 trial plus 1 per free-form value; explore and chart count 1 each. A call "
                    "that fails or is rejected after its code has run on the data also counts 1: an error raised "
                    "by the code, a time, processor, memory or output limit, output that is refused, more than "
                    f"{MAX_FREE_FORM} free-form values, or a look-ahead rejection (in test_signal or "
                    "register_signal). A call refused before any code runs counts 0 trials. " + FREE_REFUSAL
                    + " Every call is logged.",
    }
    if ctx.record.get("stock_groups"):
        from .stock_groups import interface
        result["stock_group"] = interface(ctx)
        result["counting"] += " stock_group counts one trial each time the code runs."
    if ctx.record.get("stock_ranking"):
        from .stock_ranking import interface as ranking
        result["rank_stocks"] = ranking(ctx)
        result["counting"] += " rank_stocks counts one trial for each outcome."
    return Reply(result=result)


def _for_evaluator(view: dict) -> dict:
    """A developer's view for an evaluator, who studies nothing and is told of the gates."""
    view["interface"].pop("explore_and_chart")
    view["interface"].pop("study")
    view["limits"].pop("study")
    view["gates"] = ("The six gates run in order with fixed thresholds. They check account fit, audit, "
                     "stress, screen, evidence and finally the one-time holdout, and judge the claim the "
                     "strategy makes and no other. "
                     "Only the owner's settings can permit a holdout release.")
    view["counting"] = "Every evaluator call is logged and counts zero trials."
    return view


def _intraday_universe(ctx: RunContext) -> dict:
    """Describe the same clock to both roles, with each role's own account or outcomes."""
    from ..intraday import BARS_NOTE
    market = ctx.market
    blocks = ctx.record.get("blocks") or {}
    sessions = market.clock["session"]
    _days, bars_per_session = np.unique(sessions, return_counts=True)
    interface = _data_interface(ctx)
    interface.update(INTRADAY_INTERFACE)
    bars = {"interval": "5m", "what": BARS_NOTE,
            "sessions": len(bars_per_session), "short_sessions": int((bars_per_session < 78).sum())}
    if ctx.role == "developer":
        return _intraday_developer(ctx, bars, interface)
    if ctx.role == "evaluator":
        return _for_evaluator(_intraday_developer(ctx, bars, interface))
    return {
        "store_kind": ctx.store_kind,
        "store_note": "Symbols identify funds and bar ends use calendar dates and New York time.",
        "track": "intraday",
        "bars": bars,
        "symbols": _symbols(ctx, tradeable_symbols(ctx)),
        "fields": _fields(ctx),
        "days": {"first": market.label(0), "last": market.label(len(market) - 1), "count": len(market),
                 "labels": "bar end times, New York time (YYYY-MM-DD HH:MM)"},
        "cap": ctx.cap,
        "series": series_section(ctx),
        "blocks": {"yours": blocks.get("discovery"),
                   "signal_test": ("each signal you register is measured once on the five-minute bars from "
                                   f"{(blocks.get('signal_test') or ['?', '?'])[0]} to "
                                   f"{(blocks.get('signal_test') or ['?', '?'])[1]}; you are not shown the result")},
        "outcome_menu": outcome_menu(interval="5m", placement_bars=ctx.placement_bars),
        "interface": {
            "functions": {"explore": "explore(data) -> a small table (DataFrame, Series or dict), or a dict of "
                                     "named tables",
                          "chart": "chart(data) -> named Series: a dict of name to Series, or a DataFrame",
                          "signal": "signal(data) -> a Series with one value per bar, indexed by data.days; or a "
                                    "pair (Series, dict of named numbers). Return NaN at bars you make no forecast "
                                    "at: only finite forecasts are measured"},
            "data": interface,
            "ta": ta_section("5m"),
            "study": study_section("5m"),
            "also_available": ["np", "pd", "math"],
            "imports_allowed": list(ALLOWED_IMPORTS),
            "not_allowed": "other imports; particular dates or years written into the code (a rule that comes round every "
                           "year is fine, such as a month or a day of the month); reading files; any value for a bar "
                           "that depends on later bars, including later bars of the same session",
        },
        "measurements": "as on daily bars, except that whole sessions are the unit where independence matters: the "
                        "90% range resamples blocks of whole sessions, independent_observations counts outcome "
                        "windows that share no session, and stability is by calendar year (years with at least 10 "
                        "usable sessions). The range of high_low.mean_difference resamples whole sessions too",
        "limits": _finder_limits(ctx),
        "counting": "as on daily bars: test_signal counts 1 trial plus 1 per free-form value; explore and chart "
                    "count 1 each; a call that fails or is rejected after its code has run counts 1; a call refused "
                    "before any code runs counts 0. " + FREE_REFUSAL + " Every call is logged.",
    }


def _intraday_developer(ctx, bars, data):
    from .intraday import MAX_DECISIONS
    view = _developer_universe(ctx)
    settings = ctx.intraday_settings
    view.update(track="intraday", bars=bars, blocks=ctx.record["blocks"],
                store_note="Symbols identify funds and bar ends use calendar dates and New York time.")
    view["days"]["labels"] = "scheduled five-minute bar ends in New York time"
    account = view["account"]
    account.update(placement_bars=settings["placement_bars"], week="any five consecutive trading sessions",
                   fills="Size at the decision bar end. Fill at the next open after placement_bars additional "
                         "bars. Pending orders cannot be changed. Missing opens cancel orders. Late orders "
                         "carry to the next session open unless FLAT, when they expire.")
    costs = account["costs"]
    for key in ("open_spread_bars", "open_spread_multiplier"):
        costs[key] = ctx.simulator["costs"][key]
    costs["timing"] = ("Per side, multiply the fund's half spread by open_spread_multiplier during the first "
                       "open_spread_bars of a session, then add slippage and commissions. These are assumptions.")
    account["idle_cash"] += " (credited once per session at the open using the previous completed session)"
    interface = view["interface"]
    interface.update(data=data, ta=ta_section("5m"), study=study_section("5m", menu=False))
    rule = signal_rule(ctx)
    interface["state"]["signal(signal_id)"] = f"declared {'' if rule else 'confirmed '}signal as a Series through the current bar"
    interface["schedule"] = (
        'Declare DECISIONS = "every" or a literal list of up to 78 bar ends. Use "open+N" (1..78), '
        '"close-N" (0..77), "close" or "HH:MM" New York time. Absent times are skipped and collisions '
        'give one call. Optional FLAT = True requires zero holdings at each close. Default False.')
    interface["measured_from"] = interface["measured_from"].replace("first day on which", "first bar by which")
    interface["signal_outcomes"] = ("on a signal's card, " + fills_note(ctx.placement_bars) + ". A card measured another way "
                                    "says so under measured_under")
    view["research"] = {**settings, "max_strategies_per_signal": ctx.settings["max_strategies_per_signal"],
                        "signals_a_strategy_may_read": f"{may_read(rule)}: those search_ledger lists" if rule else
                                                       "only confirmed five-minute signals from search_ledger",
                        "walk_forward": "Expanding training includes the gap in its length but excludes it from "
                                        "fitting. Each test starts from cash. Returns are measured in sessions."}
    view["limits"].update(max_decisions_per_backtest=MAX_DECISIONS, parallel_simulations=ctx.runner.config.parallel,
                          decision_count="Full run, training per grid point, tests, neighbours and three stresses"
                                         + (f", then the runs behind {how_strong.FROM_HERE} if they still fit"
                                            if ctx.settings.get(how_strong.STRENGTH) else ""))
    return view
