"""The tool server: one run's tools, offered to an agent over MCP on stdin and stdout.

    research tool-server --run RUN --instance DIR
    python -m engine.agents.toolserver --run RUN --instance DIR

The run and the instance are fixed when the server starts, and the role is read from the run's
record. The server offers the tools of that role and nothing else, and no tool input can name
another run, role, store or instance: the inputs have no such field, and the engine refuses
fields it does not know.

Every call goes to `engine.tools.call_tool`, which runs the tool and writes the call to the
run's trial log (a `request_tool` call to the ledger's tool requests instead). The reply is that call's one JSON document as text, with two changes:

- anything that would tell the agent where it is has been removed: the chart's file path (the
  picture is attached as an image instead), the engine's own failure messages, and any
  occurrence of the instance's, the repository's or the runner's paths;
- `budget` says how many tool calls and trials the run has left, and how many minutes the session.

The budget is enforced here and not left to the agent. `per_run.max_tool_calls` and
`per_run.max_trials` come from the instance's config/budgets.yaml, and what has been used
comes from the ledger, so restarting the server does not reset anything. Once either is used
up, the tools that spend trials (explore, chart, test_signal, check_constraints,
run_research_backtest) are rejected with check `budget`; the tools that close a run or only
read still answer, and so does request_tool, which uses up neither. A rejected call is written to
the trial log like any other. The same happens when the session's time for new work is over (session_time.py).
A call that is still running then is answered with that refusal at once, so that the agent can hand in. Its work
goes on unseen until it is done, and is then logged like any other, or until the session ends. Only an evaluation
is waited for.

Standard output carries the protocol and nothing else. Everything the server has to say for
itself goes to standard error.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import ctypes
import json
import logging
import os
import re
import sys
import threading
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import anyio
import anyio.to_thread
import mcp_types as types
import pyarrow
from mcp.server.lowlevel.server import Server
from mcp.server.stdio import stdio_server

from .. import __version__
from ..charting import load_matplotlib
from ..config import Instance
from ..confirmation import CONFIRMED, UNCONFIRMED
from ..gates.claims import CLAIMS as STRATEGY_CLAIMS
from ..intraday import TRACK
from ..ledger import Ledger
from ..outcomes import (CLAIMS, ENTRIES, GROUP_KIND, INTRADAY_MAX_HORIZON, MAX_GROUP, MIN_GROUP, NEXT_OPEN,
                        OUTCOME_KINDS, WINDOWS)
from ..runner import MAX_CELLS, MAX_SERIES, MAX_TEXT
from ..sandbox.study import MAX_BEYOND as MAX_STUDY_BEYOND
from ..sandbox.study import MAX_PERIODS, MAX_TRIED, MAX_TRIED_INTRADAY
from ..series import MORE
from ..sources import ENGINE_WEB_TOOLS, MAX_QUOTE, MAX_TITLE, MAX_URL, ORIGINS, engine_web, has_web
from ..sources import MAX_SOURCES as MAX_WEB_SOURCES
from ..tools import MAX_FREE_FORM, call_tool, rank_stocks, reports, stock_groups, summaries, time_shift, tools_for, web
from ..tools.beyond import MAX_BEYOND
from ..tools.common import MAX_CODE_BYTES, json_safe, submitted_code
from ..tools.exploring import MAX_SIGNALS_READ
from ..tools.how_strong import BESIDE_A_TEST, IN_A_BACKTEST, ON_RECORD
from ..tools.how_strong import STRENGTH as STRENGTH_SHOWN
from ..tools.records import GROUPS, MAX_REQUEST_LENGTH, MAX_REQUESTS, UNUSED
from ..tools.redaction import Scrubber
from ..tools.review import CATEGORIES
from ..tools.signals import MAX_CORRECTION, MAX_CORRECTIONS, MAX_SOURCE_LENGTH, MAX_SOURCES
from ..tools.strategies import MAX_IDEA_LENGTH, MAX_IDEAS, MAX_TRIES
from ..tools.what_it_did import SETTING as DETAILS
from . import ROLE_TOOLS, SERVER_NAME, AgentError, strength_texts
from .session_time import CUT_OFF, HANDING_IN, SessionTime
from .settings import Budget, load_budget

log = logging.getLogger("research.toolserver")

# refused once the budget is used up
SPENDING_TOOLS = ("stock_group", "rank_stocks", "explore", "chart", "test_signal", "check_constraints", "run_research_backtest", "evaluate")
TIME = "time"                                             # what is used up when the session's time for new work is over
ENGINE_FAILURES = ("EngineError", "RunnerError")          # error types whose text is the engine's, not the code's
MAX_PARALLEL_CALLS = 4
M_TRIM_THRESHOLD, M_MMAP_THRESHOLD = -1, -3               # malloc.h
# Claude Code shows a session only the first 2,000 characters of a reply longer than 50,000, and saves the rest to a file
# that these sessions cannot read. A tool may ask for more in its definition; 500,000 is the most that is granted.
WHOLE_REPLIES = {"anthropic/maxResultSizeChars": 500_000}
LARGE_BLOCK = 1 << 20                                     # bytes
KEPT_IN_A_CALL = 32 << 20                                 # bytes, for each of the C library's pools

ENGINE_FAILURE_MESSAGE = ("The engine could not carry out this call. The fault is on the engine's side, not in "
                          "what you sent. Try the call once more; if it fails again, work without it and say so "
                          "in your final report.")
BUDGET_MESSAGES = {
    "evaluator": ("This run's budget is used up ({what}). No more evaluations can start. "
                  "Report which submissions remain unfinished."),
    "finder": ("This run's budget is used up ({what}), so explore, chart and test_signal no longer run. "
               "Finish now: register what held up with register_signal, or report that nothing did with "
               "report_nothing_found, and then write your final report."),
    "developer": ("This run's budget is used up ({what}), so explore, chart, check_constraints and "
                  "run_research_backtest no longer run. Finish now: submit a strategy you have already backtested "
                  "with submit_strategy, or close the assignment with decline, and then write your final report."),
}
BUDGET_MESSAGE = BUDGET_MESSAGES["finder"]


# ---------- what the agent is told about each tool ----------

def _object(properties: dict, required: tuple[str, ...] = ()) -> dict:
    return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}


def _text(description: str, limit: int) -> dict:
    """A text field with the engine's limit on its length. The engine is what enforces the limit;
    a test keeps the numbers written here equal to the engine's."""
    return {"type": "string", "maxLength": limit, "description": f"{description} At most {limit} characters."}


_CODE_NOTE = ("The code receives `data` and the indicator library `ta`, with `np`, `pd` and `math` already "
              "there; list_universe says exactly what each offers and what is not allowed. Nothing else is "
              "installed, so the few pandas methods that need another library fail: for the rank correlation "
              "of two Series, write `a.rank().corr(b.rank())`, not `a.corr(b, method='spearman')`.")
_CODE_NOTE += (f" At most {MAX_CODE_BYTES} bytes of code, and in explore and chart at most {MAX_SIGNALS_READ} registered "
               "signals in one piece of it.")
_FREE = "A call refused for how it is written, before anything runs, uses up no trial and no tool call."
_STUDY_NOTE = ("Here the code also receives `study`, which works out how values relate to what came after them: "
               "over many values and funds at once, beyond the baseline or columns of yours (`beyond`), by level of a "
               "value or of two together, inside and outside a state, around an event, by period, and gives any "
               "outcome and the engine's baseline for it. "
               f"A call may make up to {MAX_TRIED} comparisons (fewer on a long history) and split the history into up to {MAX_PERIODS} periods. "
               "A table of `study` too large for the reply keeps its strongest rows, one of your own that is a little too "
               "large its first, and `left_out` says how many are missing. "
               "list_universe gives every call.")


def _study_example(outcome: str) -> str:
    """Placeholders only: raw prices of two made-up funds stand in for any values."""
    return ("def explore(data):\n"
            "    values = {'x': data.series('AAA'), 'y': data.series('BBB')}\n"
            f"    return study.screen(data, values, {outcome})\n\n")

_LEDGER = (
    "Lists what has already been recorded for this data: signals, reports that nothing was found, strategies and "
    "declines. Use it before you start, so you do not repeat work. Costs no trials.\n\n"
    "Send nothing to list everything: counts by fund and kind of outcome, then a short row for each item, newest first. "
    "If some are left, send what `next` holds. `group`, `fund`, `outcome_kind` (such as forward_return) and `query` "
    "narrow the list together. Send `id` for one item's full card.")

TOOL_SPECS: dict[str, dict] = {
    "list_universe": {
        "description": (
            "Describes what this run can work with. Call it first; it takes no input and costs no trials.\n\n"
            "It returns: whether the data is real or disguised, and what that means; the symbols, each with its "
            "first and last day, its number of bars and whether it can be traded; the fields a bar has; the range "
            "of days; the outcome menu (the kinds of later outcome a signal can be tested against, the horizons "
            "allowed, and the simple baseline predictor each kind is compared with); `series`, the data beyond bars "
            "this run may read with `data.ref(\"NAME\")`, if any; `interface`, which is the "
            "reference for the code you send to the other tools (the `data` object, the functions in `ta`, what "
            "may be imported and what is not allowed); `limits`, every limit a session can meet, on calls, trials, time, "
            "code, tables and texts; and `counting`, which says how calls and trials are counted. A field that holds no "
            "values in this store says so."),
        "schema": _object({}),
    },
    "search_ledger": {
        "description": (
            f"{_LEDGER} A shorter list has more columns. A signal's card may have `unseen`: it was also measured on a "
            "later stretch of data that its finder never saw. A strategy developer is shown those measurements in full; "
            "a finder is shown only that they exist."),
        "schema": _object({"group": {"type": "string", "enum": list(GROUPS.values())},
                           "fund": {"type": "string"},
                           "outcome_kind": {"type": "string"},
                           "query": _text("In a title or outcome, or a name a formula reads.", 100),
                           "after": {"type": "string"},
                           "id": _text("Such as sig-0001.", 40)}),
    },
    "explore": {
        "description": (
            "Runs a function you write on the data and returns a small table. It is for looking around before "
            "you commit to a formula: how funds move together, how a ratio or a spread behaves, summary numbers "
            "by period.\n\n"
            "Send `code`: the text of a Python function `explore(data)` that returns a DataFrame, a Series or a "
            "dict. For example:\n\n"
            "def explore(data):\n"
            "    returns = data.frame('close').pct_change()\n"
            "    return returns.corr().round(2)\n\n"
            f"{_STUDY_NOTE} With placeholders for the values:\n\n"
            + _study_example("{'kind': 'forward_return', 'symbol': data.symbols, 'horizon': 5}") +
            f"{_CODE_NOTE} A registered signal's values are read with `data.signal(\"sig-0001\")`, the id "
            "written out in the code (`data.signal(\"sig-0001:AAA\")` for one fund of a signal that ranks a "
            "group), and a series that list_universe offers with `data.ref(\"NAME\")`.\n\n"
            f"The reply holds `table` with `columns` and `rows`, each row beginning with its label: at most {MAX_CELLS} cells, "
            f"each a number, true or false, null, or text of at most {MAX_TEXT} characters. A dict of tables gives `tables` "
            "instead, each under its name, with the cells counted together. Data rows never come back, so "
            "summarise inside the function. Each call counts 1 trial, and so does a call whose code fails "
            f"after it has started to run. {_FREE}"),
        "schema": _object({"code": {"type": "string", "description": "Text of a Python function explore(data)."}},
                          ("code",)),
    },
    "chart": {
        "description": (
            "Draws a line chart and shows you the picture. Nothing but the picture and a short description of "
            "each series comes back; no values.\n\n"
            "Either send `series`, a list of stored series to plot, such as "
            '[{"symbol": "AAA"}, {"symbol": "BBB", "field": "volume"}] (the field is "close" unless you say '
            f"otherwise, and {{\"ref\": \"NAME\"}} plots a series that list_universe offers; at most {MAX_SERIES} "
            "in all), or send `code`, the text of a Python function `chart(data)` "
            f"that returns up to {MAX_SERIES} named Series as a dict or a DataFrame. For example:\n\n"
            "def chart(data):\n"
            "    spread = np.log(data.series('AAA') / data.series('BBB'))\n"
            "    return {'log ratio': spread, '60-bar mean': ta.sma(spread, 60)}\n\n"
            f"{_CODE_NOTE} `study` is there too, as in explore; `study.outcome` and `study.baseline` give Series to plot.\n\n"
            "Options: `rebase` (true: every series starts at 100, which makes series of different size "
            "comparable), `log` (true: a log value axis), `ratio` (true: a second panel with the first series "
            "divided by the second, or two positions counted from 0, such as [0, 2]), `title`, and `bars` (plot "
            "only the last N bars). All series share one value axis.\n\n"
            f"Each call counts 1 trial, and so does a call whose code fails after it has started to run. {_FREE}"),
        "schema": _object({
            "series": {"type": "array", "minItems": 1, "maxItems": MAX_SERIES,
                       "description": "Stored series to plot. Give this or `code`, not both.",
                       "items": _object({"symbol": {"type": "string"},
                                         "field": {"type": "string", "description": 'Defaults to "close".'},
                                         "ref": {"type": "string", "description": "A series from list_universe, "
                                                 "instead of a symbol."}})},
            "code": {"type": "string", "description": "Text of a Python function chart(data). Give this or `series`, not both."},
            "rebase": {"type": "boolean"},
            "log": {"type": "boolean"},
            "ratio": {"anyOf": [{"type": "boolean"},
                                {"type": "array", "items": {"type": "integer", "minimum": 0}, "minItems": 2, "maxItems": 2}],
                      "description": "true for first over second, or the positions of two series."},
            "title": _text("Optional title drawn above the chart.", 80),
            "bars": {"type": "integer", "minimum": 2, "description": "Plot only the last N bars."},
        }),
    },
    "test_signal": {
        "description": (
            "Tests a signal: a formula computed from past data, against a later outcome you choose from the "
            "menu.\n\n"
            "Send `code`: the text of a Python function `signal(data)` that returns a Series with one value per "
            "bar, indexed by `data.days`. The value for a bar may use that bar and earlier bars only. For "
            "example:\n\n"
            "def signal(data):\n"
            "    return ta.zscore(data.series('AAA'), 20)\n\n"
            f"{_CODE_NOTE}\n\n"
            'Send `outcome` as well, such as {"kind": "forward_return", "symbol": "AAA", "horizon": 5}; a '
            "forward_relative_return also needs `symbol_b`. On five-minute bars the outcome also names a "
            '`window`, such as {"kind": "forward_return", "symbol": "AAA", "window": "to_close"}. The kinds, '
            "windows and horizons allowed are in list_universe's outcome menu. `note` is optional: a line for the record about why you tried this.\n\n"
            'The outcome {"kind": "forward_group_return", "symbols": ["AAA", "BBB", "CCC", "DDD", "EEE"], '
            '"horizon": 5} is about a group of funds. `signal(data)` then returns a DataFrame indexed by '
            "`data.days` with one column per fund of `symbols`, and what is measured is whether, each day, the order "
            "of the values across the funds agrees with the order of the funds' later returns.\n\n"
            "The function may instead return a pair: the Series and a dict of named numbers of your own, which "
            f"comes back as `free_form`. Each of those numbers counts as one more trial, and there may be at most "
            f"{MAX_FREE_FORM}.\n\n"
            "Before anything is measured the code is run again on the same data and on history cut short at "
            "several points. If any past value changes, it used later bars or is not repeatable, and the call "
            "is rejected with check `look_ahead`.\n\n"
            "The reply's `measurements` are the same set for every signal. `rank_correlation` is the Spearman "
            "correlation between the signal and the outcome over the `usable_bars`, and "
            "`rank_correlation_range_90` its 5th to 95th percentile under resampling; a range that includes 0 "
            "is weak evidence. `independent_observations` counts outcome windows that do not overlap. `baseline` compares the signal with the simple predictor "
            "for that kind of outcome on the same bars: `difference` is the signal's correlation minus the "
            "baseline's with their signs, `abs_difference` is the same on their absolute values and is the one "
            "to read for strength, and `partial_rank_correlation` and `partial_rank_correlation_range_90` are what the "
            "signal still explains once the baseline is taken out, with its 90% range. `quintiles` gives the mean outcome "
            "for the lowest to the highest fifth of signal values. `turnover` says how fast the signal changes. `stability` "
            "gives `rank_correlation` and `partial_rank_correlation` period by period, with how many periods were measured "
            "and how many have the same sign as the whole. `registered` "
            "compares the signal with those already registered, each on its `shared_bars`. `coverage` counts missing values. Signal values "
            "are never returned.\n\n"
            "For a group the same names are measured day by day. `rank_correlation` is the mean over the days of "
            "the rank correlation across the funds, `usable_bars` counts days, and the range resamples whole days. "
            "`funds` gives what each fund contributes, which adds up to `rank_correlation`, and "
            "`without_largest_contributor` measures the group again without the fund that contributes most: when "
            "nothing is left there, the result is about one fund. `baseline` measures two simple rankings of the "
            "same funds on the same days, by `trailing_return` and by `trailing_volatility`, each with "
            "`rank_correlation_with_signal`, how much the signal's order repeats it. `partial_rank_correlation` "
            "and its range are what the signal adds once a fund's place in both is allowed for; a range that "
            "includes 0 means it has not been shown to add anything. `registered` compares the signal with "
            "registered signals that rank at least half of the same funds. A group claims the order only.\n\n"
            "Five more fields come with every test of one fund or one pair and count no trials. `high_low` describes "
            "the outcome where the signal is high (its highest fifth) and where it is low (its lowest fifth; for a signal with two values, "
            "the two): the mean, the median, the spread, the mean of the lowest and of the highest 5% of "
            "outcomes, and the mean once the best 5% of days are left out. `mean_difference` is high minus low, with "
            "its 90% range; no range means that one side rests on too few separate stretches to tell. For return "
            "outcomes, `delay` repeats the result for later entries with the exit left where it is: at the next open "
            "(`opens_waited` 0) and 1, 2 and 5 opens after it, on the bars that can have them all. An entry that comes "
            "after the exit for most bars has no result. The entries are the same for everyone and nothing is chosen "
            "among them. A group has `delay` too. `path` gives the average worst "
            "drop and best gain within the window beside what the volatility known at the time implies; "
            "`beyond_volatility` is what is left between high and low. A drop and a gain that both grow are a wider "
            "range and not a worse one. `smallest_effect` gives a rank correlation and a mean difference large enough "
            "for a test of this many windows to confirm about four times in five or more, on your bars and, from "
            "their number alone, on the bars held back from you. A signal of volatility or volume is confirmed on what it "
            "adds: set its `partial_rank_correlation` against that figure, and expect one that size to be confirmed about half "
            "the time.\n\n"
            "For a return, one fund, one pair or a group, `move_size` gives in basis points the average outcome and how far the "
            "mean outcome lies from it where the signal is high and where it is low.\n\n"
            "For a return outcome of one fund or one pair you may declare what you claim, as `claim` inside "
            "`outcome`: `order` (the default: higher values come before higher outcomes, judged by `rank_correlation`) or `payoff` (the mean "
            "outcome differs between high and low, judged by `high_low.mean_difference`). Any bars held back "
            "from you are judged on the claimed statistic only. The claim is fixed at the test: registering "
            "cannot change it, and a test under the other claim is a new trial.\n\n"
            "A call counts 1 trial plus 1 for each free-form value. A call that is rejected or fails after "
            f"its code has started to run counts 1. {_FREE} The reply's `trial_id` is what register_signal takes."),
        "schema": _object({
            "code": {"type": "string", "description": "Text of a Python function signal(data)."},
            "outcome": _object({
                "kind": {"type": "string", "enum": [*OUTCOME_KINDS, GROUP_KIND]},
                "symbol": {"type": "string", "description": "The fund. Every kind but forward_group_return needs it."},
                "symbols": {"type": "array", "items": {"type": "string"}, "minItems": MIN_GROUP, "maxItems": MAX_GROUP,
                            "description": "Only for forward_group_return, in place of symbol: the funds to rank."},
                "symbol_b": {"type": "string", "description": "Only for forward_relative_return: the second symbol."},
                "horizon": {"type": "integer", "minimum": 1, "description": "In bars."},
                "window": {"type": "string", "enum": list(WINDOWS),
                           "description": "Five-minute bars only: bars (with horizon), to_close or overnight."},
                "claim": {"type": "string", "enum": list(CLAIMS),
                          "description": "Return outcomes only: order (default) or payoff."},
            }, ("kind",)),
            "note": _text("Optional line for the record.", 500),
            "beyond": {"type": "array", "minItems": 1, "maxItems": MAX_BEYOND, "items": {"type": "string"},
                       "description": "What to take out beside the baseline: signal ids (sig-0001:AAA for one fund of a group "
                                      "signal), offered series, or one second formula as code. The reply's `beyond` says what "
                                      "is left. No extra trial. To take out several formulas at once, use `beyond` of study.screen, study.lags or "
                                      f"study.nearby in explore: it takes up to {MAX_STUDY_BEYOND} columns for an outcome, your own and "
                                      "\"baseline\" if you name it."},
            "short": {"type": "boolean", "description": "true: only the main figures and every warning. The record keeps everything."},
        }, ("code", "outcome")),
    },
    "register_signal": {
        "description": (
            "Records a signal you have tested as a signal card, which is how your work reaches the people who "
            "build on it. Register a signal only when you would defend it.\n\n"
            "Send `trial_id`: the id of a test_signal call of this run that came back with status ok. The "
            "engine takes the code, the outcome with its claim, and the measurements from that trial itself; you cannot supply "
            "them. Send `title` (one line), `predicts` (what it predicts, over which horizon, in a sentence or "
            "two) and `reason` (why the relationship should exist and keep existing). `sources` (a list of "
            f"at most {MAX_SOURCES} texts of up to {MAX_SOURCE_LENGTH} characters) and `notes` (working notes for whoever continues) are optional.\n\n"
            "Before the card is written the look-ahead check is repeated with more cut-off points; if it "
            "fails, the registration is rejected and that counts 1 trial. Otherwise registering counts no "
            "trials. The reply gives the `signal_id`, the number of trials behind the signal, and `status`: "
            "`registered`; `duplicate` when the signal's values are too close to those of one already registered for the "
            "same prediction (the same kind of outcome, funds and horizon), in which case `duplicate_of` names it; or `registered_unchecked` when some registered signals could "
            "not be recomputed for the comparison, which `not_compared_with` then lists. `most_similar` is the closest signal of "
            "all, whatever it predicts. The claim is chosen once: "
            "a signal, or a near-copy of it, that is already registered for the same outcome under the other claim is "
            "rejected with check `claim`, which counts 1 trial.\n\n"
            "Your data may end before the strategy developer's. If it does, the engine then also runs the code on "
            "the longer history, and on it cut short at several points. If any value changes, the code used later "
            "data: the registration is rejected with check `read_later_data`, which counts 1 trial. Otherwise the engine "
            "measures the signal on that later stretch and records the result on the card; the reply's `unseen` "
            "gives only the stretch's number of bars. You are never shown the result."),
        "schema": _object({
            "trial_id": _text("trial_id of a passing test_signal call of this run.", 120),
            "title": _text("One short line.", 120),
            "predicts": _text("What it predicts and over which horizon.", 500),
            "reason": _text("Why the relationship should exist.", 2000),
            "sources": {"type": "array", "maxItems": MAX_SOURCES, "items": _text("A source.", MAX_SOURCE_LENGTH)},
            "notes": _text("Optional working notes.", 4000),
        }, ("trial_id", "title", "predicts", "reason")),
    },
    "correct_signal": {
        "description": (
            "Adds a short correction to the card of a signal this run registered, for something you learned later or got wrong "
            "in words. Whoever reads the card sees it after your first text, which stays. The code, outcome and "
            f"measurements cannot change. At most {MAX_CORRECTIONS} a card. It counts no trial."),
        "schema": _object({
            "signal_id": _text("A signal this run registered.", 60),
            "correction": _text("What a reader should know.", MAX_CORRECTION),
        }, ("signal_id", "correction")),
    },
    "report_nothing_found": {
        "description": (
            "Closes the assignment with the finding that nothing held up. This is a proper result, and the "
            "right one whenever no signal you tested is one you would defend. Use it instead of registering "
            "something weak. Do not use it if you registered a signal.\n\n"
            "Send `summary` (one line), `reasons` (why nothing held up) and `tried` (what you looked at and "
            "tested, so that nobody repeats it). Costs no trials. After it, explore, chart, test_signal and "
            "register_signal no longer run for this run."),
        "schema": _object({
            "summary": _text("One short line.", 120),
            "reasons": _text("Why nothing held up.", 4000),
            "tried": _text("What was looked at and tested.", 4000),
        }, ("summary", "reasons")),
    },
}


_STRATEGY_CODE = ("Text of a strategy: PARAMS = {...} and, if it reads registered signals, SIGNALS = [...] at the "
                  "top level, and a function decide(data, state, params).")
_STRATEGY_NOTE = (
    "A strategy is text with, at the top level, `PARAMS`: a dict of parameter names to numbers, written out as "
    "literals; `SIGNALS` (optional): a list of the registered signal ids it reads; `STAND_INS` (optional): for a "
    "signal that starts late, the listed signal read while it has no value, such as {\"sig-0002\": \"sig-0001\"}; "
    "and a function "
    "`decide(data, state, params)`. It is called after each bar's close and returns the target weights, such as "
    "{\"QRS\": 0.6, \"TUV\": 0.3}, filled at the next open in whole shares, or None to keep the holdings. "
    "`data` is the same interface as in explore, up to the current bar; `state` has `shares`, `cash`, `equity`, "
    "`weights` and `state.signal(\"sig-0001\")`, or `state.signal(\"sig-0001:AAA\")` for one fund of a signal that "
    "ranks a group. `state.position(\"AAA\")` gives what the account paid for a fund it holds, for how many bars it "
    "has held it, the highest and lowest close since and the return since entry, and is None for a fund not held; "
    "`state.bars_since_sold(\"AAA\")` counts from the last sale. `params` is PARAMS, or the grid point being tried. "
    "Weights must "
    "not be negative and must not add up to more than 1. Every other number the code needs belongs in PARAMS.")

_MEASURED = (
    "A strategy is measured from the first day on which every signal it reads, or the signal's stand-in, has a "
    "value and every fund it may hold has a price, held or not. The reply gives that day as `measured_from`, with "
    "what set it in `last_to_start`; every result starts there from cash, and the evaluator measures from the same day. A strategy with no such day is refused with "
    "check `measured_period` before its code runs.")

_BUILDS_ON = (
    "Where signals are confirmed, a strategy may read confirmed signals only; one that declares an unconfirmed "
    "signal is refused before anything runs, with check `signals`. Where the account says so, a strategy may "
    "hold only the funds named in the outcomes of the signals it reads, the inverse funds of those funds that "
    "list_universe names, and cash: a weight for any other fund on any day is a breach of the rule "
    "`fund_not_named_by_signals`.")
_IDEAS = (f"`ideas` is optional: a list of at most {MAX_IDEAS} short texts, each a relationship you think a "
          "signal finder should test, such as a signal that may predict a fund its card does not name. They are "
          "kept for the people who set the next assignments, and no tool shows them again.")

# what the two tools say of an order that is not filled, on either track (engine/tools/missed_orders.py)
_IF_MISSED = {
    "check_constraints": " For a permitted strategy `missed_orders` says whether it still keeps to the rules when an order now and then is "
                         "not filled and the old position is still held: how many such runs there were, how many broke off, and the first "
                         "day, rule and detail.",
    "submit_strategy": " Before it is recorded the strategy is run a few times with an order now and then not filled, which can take half a "
                       "minute or more. If it breaks a rule there, nothing is recorded yet and the reply says where: correct it, or hand in "
                       "the same code again to have it recorded as it is.",
}

_CLAIM = {"type": "string", "enum": list(STRATEGY_CLAIMS),
          "description": "What the strategy is for: `return` (the default), `lower_risk`, `steady_growth` or "
                         "`falling_markets`."}
_TRIES = _text("Optional: one short line in your own words on what this version tries, such as its entry, exit and size. "
               "It is kept in the record, where later sessions see it beside the figures.", MAX_TRIES)
_MAX_RISK = {"type": "number", "exclusiveMinimum": 0, "maximum": 1,
             "description": "Optional: the most the strategy will risk, as a share of the account."}

TOOL_SPECS.update({
    "check_constraints": {
        "description": (
            "Runs a strategy with its declared parameters over this run's data and says whether "
            "every decision is allowed in the account: long only, no margin, whole shares, tradeable funds only, "
            "and at most the weekly number of orders list_universe gives.\n\n"
            f"{_STRATEGY_NOTE}\n\n"
            f"{_BUILDS_ON}\n\n"
            f"{_MEASURED}\n\n"
            "The reply's `permitted` is true, or false with `breach`: the first day a rule was broken, the rule "
            "and what happened." + _IF_MISSED["check_constraints"] + " Counts 1 trial once the code has run."),
        "schema": _object({"code": {"type": "string", "description": _STRATEGY_CODE}}, ("code",)),
    },
    "run_research_backtest": {
        "description": (
            "Backtests a strategy on this run's data, as the account would trade it, with costs.\n\n"
            f"{_STRATEGY_NOTE}\n\n"
            "Send `code`, and optionally `grid`: values to try for some declared parameters, such as "
            '{"window": [20, 50, 100]}. The reply holds the full-period statistics with the declared values, '
            "and year by year; the same for four benchmarks (buy and hold of the benchmark fund; a fixed mix "
            "holding the strategy's average weights, so that sitting in cash is not counted as an edge; a "
            "moving-average rule; a volatility target); a walk-forward test, in which each test block uses the "
            "grid point with the best Sharpe ratio on the data before it (with a gap), and the test blocks "
            "chained together, with each block and the chain beside the fixed mix over the same bars "
            "(`beside_fixed_mix`); the full-period results when each parameter is moved a little either way; the "
            "numbers in the code that are not declared; and how many simulations were run. The walk-forward "
            "and nearby results say more about whether a strategy will hold up than the best full-period "
            "number does.\n\n"
            f"{_MEASURED} The benchmarks start on that day too, and the walk-forward windows are counted from "
            "it; when too few bars are left for the first training window the backtest is refused with check "
            "`walk_forward`.\n\n"
            "`claim` says what the strategy is for: `return`, more return than the fixed mix (the default), or "
            "`lower_risk`, clearly smaller losses than that mix for little or no lost return; `steady_growth`, "
            "beating cash in most 12-month stretches, more dependably than that mix or a plain mix of stocks and bonds; "
            "`falling_markets`, earning while the benchmark fund falls. Choose it from the "
            "idea before you see results; all four are worth having.\n\n"
            "For `return`, `breaks_even_at_cost_multiple` estimates how many times the assumed spread and slippage "
            "erase the edge over the fixed mix, with commissions unchanged. The search adds no trials and reports "
            "the annual edge at zero, one and two times those costs.\n\n"
            "`max_risk` is optional: the most the strategy will risk, as a share of the account, such as 0.15. Maximum risk is "
            "what the account would lose if every holding had a terrible day at once; the outlook gives it for every "
            "strategy. High risk is not a fault. A strategy that states a limit is held to it.\n\n"
            "The reply ends with `outlook`: how the evaluator will measure the full-period result with the declared "
            "values, worked out by its own code from this run's data alone (it reads nothing later and counts no "
            "trial). `figures`: what the strategy earns and what it loses beside the fixed mix, whatever "
            "the claim, how dependably it beats cash and how it does while the benchmark fund falls. `maximum_risk`: "
            "what a terrible day in every holding at once would cost. `edge`: the daily return over the fixed mix at the strategy's own average weights, per year, "
            "its yearly volatility, its t-statistic, the block length and the holding period. `screen`: the fixed "
            "level the t-statistic must reach, and whether it does; no trial count enters it; for `lower_risk`, "
            "each rule of that claim: swings on falling days smaller by a set share and clearly so, no more yearly "
            "return given up than that is worth, within part of the margin of error, "
            "the worst fall, and doing better than holding less of the mix; for `steady_growth` and `falling_markets`, "
            "each rule of theirs. `evidence`: the "
            "length in bars of the holdout (the unseen data the evaluator will use), the bar there, the share of "
            "resampled holdouts in which part of the edge (`edge_share`, a quarter by default) reaches it, or in "
            "which part of the smaller losses (`reduction_share`) passes every rule of that claim, the share "
            "required, the position changes expected there against the minimum, and roughly the length that would "
            "be enough; for `steady_growth` and `falling_markets` the part is `kept_share`, of `kept_of`. `family_tests`: the holdout tests already used by strategies that share a signal with this "
            "one, the most a family gets, how many are left, and the holdout bar for the next test. "
            "`expected_result`: weak at the screen, unlikely to show in the holdout, no test left in the family, or on to "
            "the holdout, if the other checks find nothing. Only a fault keeps a strategy out. A part that cannot be worked out says "
            "why.\n\n"
            "`overlap` sets the strategy beside the recorded ones, over the days they share: for the closest few the "
            "correlation of the daily edge over each one's own fixed mix, that of the daily returns, and how much of what they hold is "
            "the same. `left` is its yearly edge, with the t, before and after the edges of the closest are taken out. "
            "Strategies that hold different funds can still be near copies in their results.\n\n"
            "Counts 1 trial for each distinct parameter setting asked for: 1 with no grid, or the number of "
            "grid points. A strategy that breaks an account rule with its declared values is rejected with "
            "check `constraints`. " + _BUILDS_ON + " A strategy that holds such a fund in any of the backtest's "
            "simulations is rejected with check `funds`. submit_strategy takes only code that has come through "
            "this tool."),
        "schema": _object({
            "code": {"type": "string", "description": _STRATEGY_CODE},
            "grid": {"type": "object", "description": "Optional: declared parameter name -> list of values to try.",
                     "additionalProperties": {"type": "array", "items": {"type": "number"}, "minItems": 1}},
            "claim": _CLAIM,
            "max_risk": _MAX_RISK,
            "tries": _TRIES,
        }, ("code",)),
    },
    "submit_strategy": {
        "description": (
            "Submits a strategy for evaluation on data you have not seen. The spec is frozen: the code, its "
            "declared parameters, the signals it reads, the development results and the trials behind it.\n\n"
            "Send `code`, exactly as it was run by a successful run_research_backtest of this run, `title` (one "
            "line), `description` (what it does) and `rationale` (why it should work, and why the walk-forward "
            "and nearby results support it), and `claim` if it is not `return` and `max_risk` if you state one, the same "
            "as in that backtest. Both are frozen too: a strategy makes one claim and gets one test. "
            "It is refused, naming what is missing, if the code fails the "
            "static check, has not had a successful backtest in this run, or holds numbers not declared in "
            "PARAMS; and, naming the signal or the fund, if it reads an unconfirmed signal or holds a fund its "
            "signals' cards do not name." + _IF_MISSED["submit_strategy"] + " " + _IDEAS + " Costs no trials."),
        "schema": _object({
            "code": {"type": "string", "description": "The strategy, exactly as backtested."},
            "title": _text("One short line.", 120),
            "description": _text("What the strategy does.", 2000),
            "rationale": _text("Why it should work.", 4000),
            "claim": _CLAIM,
            "max_risk": _MAX_RISK,
            "ideas": {"type": "array", "maxItems": MAX_IDEAS,
                      "items": _text("One relationship for a finder to test.", MAX_IDEA_LENGTH)},
        }, ("code", "title", "description", "rationale")),
    },
    "decline": {
        "description": (
            "Closes the assignment with no strategy: the signals were considered and none is worth submitting. "
            "This is a proper result, and the right one whenever nothing you tested would hold up.\n\n"
            "Send `signal_ids` (the registered signals you considered), `reasons` (why no strategy) and "
            "`tried` (what you tried, so that nobody repeats it). " + _IDEAS + " Costs no trials. After it, "
            "explore, chart, check_constraints, run_research_backtest and submit_strategy no longer run for this "
            "run."),
        "schema": _object({
            "signal_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 20},
            "reasons": _text("Why no strategy.", 4000),
            "tried": _text("What was tried.", 4000),
            "ideas": {"type": "array", "maxItems": MAX_IDEAS,
                      "items": _text("One relationship for a finder to test.", MAX_IDEA_LENGTH)},
        }, ("signal_ids", "reasons", "tried")),
    },
})


_STRATEGY_ID = _text("The submitted strategy id.", 40)
TOOL_SPECS.update({
    "list_submissions": {
        "description": "List the submissions awaiting a verdict in this assignment, oldest first. "
                       "Earlier evaluations show only the verdict, the failure category and the names of the weaknesses.",
        "schema": _object({}),
    },
    "read_submission": {
        "description": "Read the frozen code, parameters, description, rationale, claim, trial counts and the code "
                       "and claims of every signal it uses. No backtest results are included.",
        "schema": _object({"strategy_id": _STRATEGY_ID}, ("strategy_id",)),
    },
    "review_code": {
        "description": "Record or replace a finding before evaluate. Reject only with a category and evidence. "
                       "For each quote give the source (strategy or a signal id), exact whole lines including "
                       "indentation, and why they matter. For clean, omit category and record any doubts in notes.",
        "schema": _object({
            "strategy_id": _STRATEGY_ID,
            "finding": {"type": "string", "enum": ["clean", "reject"]},
            "category": {"type": "string", "enum": list(CATEGORIES)},
            "evidence": {"type": "array", "maxItems": 10, "items": _object({
                "source": _text("strategy or a signal id.", 40),
                "quote": _text("One or more consecutive lines of code.", 4000),
                "why": _text("Explain what the quoted code does and why it matters.", 1000),
            }, ("source", "quote", "why"))},
            "notes": _text("Additional observations or doubts.", 4000),
        }, ("strategy_id", "finding")),
    },
    "evaluate": {
        "description": "After review_code, call once per strategy. A rejection stops here. A clean finding runs "
                       "the fixed gates. Only the owner's settings can allow the one-time holdout. Returns the "
                       "verdict, failure category, weaknesses, the claim judged, what the strategy earns and loses beside its fixed "
                       "mix (`figures`), its maximum risk and the report of the gates. Counts zero trials.",
        "schema": _object({"strategy_id": _STRATEGY_ID}, ("strategy_id",)),
    },
    "nothing_to_evaluate": {
        "description": "Close an empty assignment after list_submissions finds nothing awaiting review.",
        "schema": _object({}),
    },
})

# every role is told the same, on every store
TOOL_SPECS["request_tool"] = {
    "description": (
        "Ask for something these tools do not give you and that would make you more effective: a measurement, a data "
        "field, a view, a way to express a rule, a clearer reply. The owner of the system reads every request and "
        "decides what gets built.\n\n"
        "Send `need`: what you want, as exactly as you can, with what would go in and what would come back. Send "
        "`why`: what it would let you find or do that you cannot now. `title` is optional, one short line. Ask for one "
        f"thing per call; a session can record {MAX_REQUESTS}, and one past that is refused.\n\n"
        "It runs nothing, costs no trials and uses up no tool calls, and it still answers when the budget is used up "
        "and after the assignment is closed. The reply is the same every time: the request is recorded, and what you "
        "asked for will not appear in this session, so carry on with what you have. A request is not a result and does "
        "not close an assignment."),
    "schema": _object({
        "need": _text("What you want, and how it would work.", MAX_REQUEST_LENGTH),
        "why": _text("What it would let you find or do.", MAX_REQUEST_LENGTH),
        "title": _text("Optional: one short line.", 120),
    }, ("need", "why")),
}

# where a role is told something different about a tool it shares with another role
ROLE_DESCRIPTIONS: dict[tuple[str, str], str] = {
    ("evaluator", "list_universe"): "Read the account rules, costs, strategy interface and six fixed gates.",
    ("developer", "search_ledger"): (
        f"{_LEDGER} A shorter list also has the `strategies` built on each signal. A signal's card may have `unseen`: how "
        "it measured on a later stretch of data that its finder never saw. Where signals are "
        "measured there, each signal also has `confirmation`: `confirmed` when the 90% range of its result "
        "on that stretch lies wholly on the side its finder's data points to, otherwise `unconfirmed` with a reason. "
        "The result is the rank correlation or, when the outcome says `claim: payoff`, `high_low.mean_difference`, the "
        "mean outcome where the signal is high minus the mean where it is low. For volatility and volume it is what the signal "
        "adds: the rank correlation left once the baseline is taken out. `unseen.judged` gives the ordinary "
        "`result`, `result_less_lean`, which places the values of that stretch among the finder's bars instead of "
        "among themselves (and, for volatility and volume, takes out averages of the recent past of every length), the "
        "difference as `lean`, and the `range_90` that decides. Where a card has no "
        "`judged` (an older one, or a signal that ranks a group), the range among its `unseen` measurements decides, "
        "or the latest of `unseen.rechecks` where it has them. "
        "Among the measurements of a return, `move_size` and `trading_cost` give the size of the move and the cost of a round "
        "trip in basis points, and `delay` what is left of the result when it is entered later. "
        "A strategy may read confirmed signals only."),
    ("developer", "list_universe"): (
        "Describes what this run can work with. Call it first; it takes no input and costs no trials.\n\n"
        "It returns: whether the data is real or disguised, and what that means; the symbols, each with its first "
        "and last day, its number of bars and whether it can be traded; the fields a bar has; the range of days; "
        "`account`: the starting cash, the benchmark fund, the rules (long only, no margin, whole shares, orders "
        "per week), the costs and what idle cash earns; `interface`, the reference for strategy code and for the "
        "code explore and chart take; `research`: the walk-forward settings; `limits`; and `counting`, which says "
        "how trials are counted."),
}


# A five-minute finder has the same tools and limits. Keep the daily descriptions and
# schemas intact, including when both kinds of run share the process.
INTRADAY_DESCRIPTIONS = {
    "list_universe": (
        "Call this first with no input. It gives the funds, any series beyond bars, fields, coverage, session counts, block dates, "
        "outcome windows, baseline, Python interface and every limit a session can meet. A field that holds no values "
        "says so. first_day and last_day are bar ends in "
        "New York time. days.count counts scheduled five-minute bars. Costs no trials."),
    "search_ledger": (
        "Earlier work on this track: counts, then rows, newest first. The fields combine. Send what `next` holds for "
        "items left, `id` for a full card. You never see the signal-test result. No trials."),
    "explore": (
        "Send a Python function explore(data) returning a small DataFrame, Series or dict. Summarise inside "
        "the function. Never return a table of every bar. The reply gives columns and rows, each row "
        f"beginning with its label, for at most {MAX_CELLS} cells. Each cell can "
        f"be a number, true or false, null, or text up to {MAX_TEXT} characters. A dict of tables comes back as `tables`, each under its name. To read the schedule, try\n\n"
        "def explore(data):\n"
        "    return {'sessions': data.clock()['session'].nunique()}\n\n"
        f"{_STUDY_NOTE.replace(f'{MAX_TRIED} comparisons (fewer on a long history)', f'{MAX_TRIED_INTRADAY} comparisons')} With placeholders for the values:\n\n"
        + _study_example("{'kind': 'forward_return', 'symbol': data.symbols, 'window': 'to_close'}") +
        "Use data.signal with a literal signal id to read a registered signal, and data.ref(\"NAME\") to "
        "read a series that list_universe offers. A daily value is there from the next session "
        f"on. Costs one trial once code runs. {_FREE} "
        + _CODE_NOTE),
    "chart": (
        f"Plot up to {MAX_SERIES} series. Send a list of symbol and optional field (default close) in series, "
        "or a Python function chart(data) returning a dict of named Series or a DataFrame in code. In the list "
        "{\"ref\": \"NAME\"} plots a series that list_universe offers. Use "
        "data.signal with a literal signal id to read a registered signal. The code receives `study` as in explore; "
        "study.outcome and study.baseline give Series to plot. "
        "All series share an axis. "
        "Use bars for the last N five-minute slots, rebase to start each series at 100, log for a logarithmic "
        "axis and ratio for a second panel. Returns a picture and short descriptions. Costs one trial, "
        f"including a failure after code runs. {_FREE} " + _CODE_NOTE),
    "test_signal": (
        "Send a Python function signal(data) returning a Series indexed by data.days, one value per five-minute "
        "bar end. Use only completed bars up to that point, and any series list_universe offers, read with "
        "data.ref(\"NAME\"). Return NaN where you make no forecast. The engine "
        "repeats the calculation on shortened histories and rejects changing values as look_ahead. "
        "You may return the Series and a dict of named numbers together. A test costs one trial plus one per "
        f"extra number (at most {MAX_FREE_FORM}). Failure after code runs costs one. {_FREE} " + _CODE_NOTE + "\n\n"
        "Choose an outcome from list_universe. Give kind, symbol, window and, for forward_relative_return, "
        "symbol_b. Only bars takes a horizon. The reply gives trial_id for registration and measurements. "
        "rank_correlation is Spearman correlation on usable bars. Its 90% range resamples whole sessions "
        "in blocks. "
        "A return runs between two prices an order placed by hand can get, as the menu says. For a move that is quick, "
        f"\"entry\": \"{NEXT_OPEN}\" in the outcome starts it at the very next open instead. The entry is part of what you "
        "predict and is checked later as you tested it; a test with the other entry is a new trial. A range including zero is weak evidence. independent_observations counts windows sharing "
        "no session. stability gives rank_correlation and partial_rank_correlation by year. baseline compares with a "
        "simple forecast that knows the time of day and, for volatility and volume, how recent bars have run. "
        "abs_difference compares strengths, and partial_rank_correlation and partial_rank_correlation_range_90 measure "
        "what remains after allowing for the baseline, with its 90% range. See also quintiles, turnover, coverage and comparisons "
        "with registered signals, each on its shared_bars. Signal values stay private.\n\n"
        "Five more fields count no trials. high_low gives the outcome's mean, median, spread, lowest and highest 5% "
        "and mean without the best 5% of sessions, where the signal is high (highest fifth) and low (lowest fifth, or "
        "the two values of a two-valued signal), and mean_difference, high minus low, with its 90% range. No range "
        "means one side rests on too few separate stretches. For returns, delay repeats the result for "
        "later entries with the exit left where it is: at the very next open (opens_waited 0), 1, 2 and 5 opens after it "
        "and at the one an order placed by hand gets (by_hand). An entry that comes after the exit for most bars has no "
        "result. Nothing is chosen among them. needs_fast_action is true when the effect is there at the very next open "
        "and gone by hand; it is kept on the card for the developer and refuses nothing. path gives the average worst drop and best gain beside what volatility known at the time "
        "implies. smallest_effect gives an effect large enough to be confirmed about four times in five or more, on "
        "your sessions and on the number held back. A signal of volatility or volume is confirmed on what it adds: set "
        "its partial_rank_correlation against that figure. For returns, move_size gives in basis points the average "
        "outcome and how far the mean outcome lies from it where the signal is high and where it is low.\n\n"
        "A return outcome may carry claim: order (default, judged by rank_correlation) or payoff (judged by "
        "high_low.mean_difference). The signal-test block is judged on that statistic only. The claim is fixed at "
        "the test, and a test under the other claim is a new trial."),
    "register_signal": (
        "Give the trial_id of a successful test_signal in this run, a title, what it predicts and the reason. "
        f"You may add sources (at most {MAX_SOURCES} texts of up to {MAX_SOURCE_LENGTH} characters) and notes. "
        "The engine takes the code, outcome with its claim, and measurements from the trial. "
        "It repeats the look-ahead check more densely and on longer history. Changed values can lead to "
        "look_ahead or read_later_data rejection, costing one trial. Success costs none. The reply gives "
        "signal_id, trials behind it, needs_fast_action for a return, and status (registered, duplicate with duplicate_of "
        "when its values are too close to a signal with the same outcome, or registered_unchecked "
        "with not_compared_with). The claim is chosen once: a signal, or a near-copy of it, already registered for "
        "the same outcome under the other claim is rejected with check claim, costing one trial. Each signal is measured once on the signal-test block. unseen gives the "
        "block dates only. You never see the result."),
}


_SCHEDULE = ("Send strategy code with literal PARAMS, SIGNALS and DECISIONS, optional FLAT and STAND_INS, "
             "and decide(data, state, params). See list_universe for the schedule forms and account rules. "
             "Only confirmed signals on this track may be read. Measurement starts at the first bar by which "
             "each signal or stand-in has had a value and each fund you may hold has had a price.")

# added to the two tools' descriptions in a run whose settings have `backtest_details` (engine/tools/what_it_did.py)
_DETAILS = {
    "check_constraints": " For a permitted strategy `did` counts its orders and the decisions that gave a fund a weight, and "
                         "warns when it does nothing.",
    "run_research_backtest": " `what_it_did` says what the full-period run really did: for each fund its orders, how long and "
                             "how much of it was held, its costs and its part of the edge, and one plain line when something "
                             "looks like a fault of execution.",
}
# added to the chart tool in a run whose settings have `more_series`
_PANELS = (" `panels` (true) gives every series a panel and a value axis of its own instead, one below the other over the same "
           "days, in the order given and the first the tallest. It goes without `rebase` and `ratio`, and `log` then holds for the "
           "panels whose values are all above zero.")
# what search_ledger offers a developer beyond the list, on either track
_TRIED = (" Send `versions_of` with a signal's id for the versions of a strategy that were backtested with it, in any session: the "
          "funds held, the parameters with the values tried, the other signals read, the development figures and whether it was "
          "submitted. That is a record of what was run: a version rules out only itself. `not_used_in` lists the confirmed signals "
          "that no recorded strategy reads (`strategies`) or that no backtest has read (`backtests`); a decline does not count "
          "as use. `declines` names those that considered a signal. `since` with any item's id lists the signals registered after it.")

DEVELOPER_INTRADAY = {
    "list_universe": "Begin here. Read the five-minute bars, blocks, placement delay, costs, order limit, "
                     "schedule forms, libraries and simulation limits. No trials.",
    "search_ledger": "Confirmed signals and earlier work on this track: counts, then rows, newest first. The fields "
                     "combine. Send what `next` holds for items left, `id` for a full card. needs_fast_action means "
                     "the effect is there at the very next open and gone at the first price an order placed by hand gets; "
                     "delay shows both. trading_cost sets a round trip beside move_size. No trials.",
    "explore": INTRADAY_DESCRIPTIONS["explore"] + " Only confirmed signals may be read.",
    "chart": INTRADAY_DESCRIPTIONS["chart"] + " Only confirmed signals may be read.",
    "check_constraints": _SCHEDULE + " Returns permitted and the first breach, including the rolling five-session "
                         "order limit and the promise to finish flat." + _IF_MISSED["check_constraints"]
                         + " Counts one trial once code runs.",
    "run_research_backtest": _SCHEDULE + " Optionally give grid mapping parameter names to lists of values. "
        "Each walk-forward test uses the best training Sharpe and starts from cash. Returns full and yearly "
        "results, manual order times, buy and hold, a cost-free time-of-day mix, walk-forward beside that mix, neighbours and "
        "stress at immediate and delayed fills, doubled costs and without the five best sessions. Outlook gives "
        "session edge and its t-statistic; the evaluator's other checks run after submission. Counts one trial per distinct "
        "grid point or one without a grid, even on failure once code runs. Stress adds no trials.",
    "submit_strategy": "Send exact code from a successful backtest with all numbers declared, title, description "
                       "and rationale. Freezes schedule, FLAT, bar interval and placement delay. The evaluator "
                       "checks it afterwards." + _IF_MISSED["submit_strategy"] + " " + _IDEAS + " No trials.",
}


# what register_signal and submit_strategy ask as well in a session with web access (engine/sources.py)
_ORIGIN = (
    " This session can read the web, so say where the idea came from, as `origin`: `own_idea`; `web_source` when a page you "
    "opened gave you the idea or a part of it, such as its formula, a setting or the fund to try, also when you have changed or improved it since; or `known_work` for published work "
    "that you recognise from memory and have opened no page about in this session, named in `known_work`. Once you have opened one, the idea is a "
    "`web_source` with that page, also when you knew the work before. For each page send an entry in `web_sources`: its `url` as you opened it, its `title`, "
    "`published`, the date the page gives (its latest update when it names one; leave it out when it gives none), and "
    "`date_quote`, the words that show it. When the page says which years of data its result rests on, send them as `data_from` and `data_to` "
    "with the words that show them as `data_quote`. Copy the words exactly as WebFetch returned them: they are looked up in its "
    "replies in this session.")
# the same with the engine's own tools, and what the date of a video is
_ENGINE_ORIGIN = _ORIGIN.replace(
    "leave it out when it gives none)", "for a video the day it was posted; leave it out when it gives none)").replace(
    "as WebFetch returned them: they are looked up in its replies", "as read_page returned them: they are looked up in its replies")
_ORIGIN_FIELDS = {
    "origin": {"type": "string", "enum": list(ORIGINS), "description": "Where the idea came from."},
    "known_work": _text("For known_work: which published work.", MAX_TITLE),
    "no_page_about_it": {"type": "boolean", "description": "For known_work, when the reply has named the pages you opened: true when none of them "
                                                           "is about this work. Leave it out until you are asked."},
    "web_sources": {"type": "array", "maxItems": MAX_WEB_SOURCES, "description": "For web_source: the pages the idea came from.",
                    "items": _object({
                        "url": _text("The address you opened.", MAX_URL),
                        "title": _text("The page's title.", MAX_TITLE),
                        "published": {"type": "string", "description": "The date the page gives: YYYY-MM-DD, YYYY-MM or YYYY."},
                        "date_quote": _text("The page's words that show this date.", MAX_QUOTE),
                        "data_from": {"type": "integer", "description": "First year of the data behind its result."},
                        "data_to": {"type": "integer", "description": "Last year of that data."},
                        "data_quote": _text("The page's words that show these years.", MAX_QUOTE),
                    }, ("url", "title"))},
}


_SOME_RUNS_ONLY = {"stock_group": (stock_groups.DESCRIPTION, stock_groups.SCHEMA),
                   "rank_stocks": (rank_stocks.DESCRIPTION, rank_stocks.SCHEMA), **web.SPECS,
                   reports.TOOL: (reports.DESCRIPTION, reports.SCHEMA)}


def _by_strength(schema, least: float):
    """The schema with its descriptions in the wording for signals chosen by strength."""
    if isinstance(schema, dict):
        return {k: _by_strength(v, least) for k, v in schema.items()}
    return strength_texts.by_strength(schema, least) if isinstance(schema, str) else schema


def tool_definitions(role: str, store: str | None = None, record: dict | None = None) -> list[types.Tool]:
    definitions, rule = [], (record or {}).get("signal_rule") if role == "developer" else None
    settings = ((record or {}).get("measured_with") or {}).get("settings") or {}
    in_short = reports.on(record, role)
    for name in tools_for(role, record):
        if name in _SOME_RUNS_ONLY:
            description, schema = _SOME_RUNS_ONLY[name]
            description += reports.IN_SHORT.get(name, "") if in_short else ""
            definitions.append(types.Tool(name=name, description=description, input_schema=schema, _meta=WHOLE_REPLIES))
            continue
        description = ROLE_DESCRIPTIONS.get((role, name), TOOL_SPECS[name]["description"])
        schema = TOOL_SPECS[name]["schema"]
        if store == TRACK and role == "developer":
            description = DEVELOPER_INTRADAY.get(name, description)
            if name in ("check_constraints", "run_research_backtest"):
                schema = deepcopy(schema)
                schema["properties"]["code"]["description"] = _SCHEDULE
                for field in ("claim", "max_risk"):          # measured on daily bars only so far
                    schema["properties"].pop(field, None)
            elif name == "submit_strategy":
                schema = deepcopy(schema)
                for field in ("claim", "max_risk"):
                    del schema["properties"][field]
            elif name == "decline":
                description += " If no confirmed signals were available, send an empty signal_ids list."
                schema = deepcopy(schema)
                schema["properties"]["signal_ids"]["minItems"] = 0
        if name == "search_ledger" and role == "developer":
            description += _TRIED
            schema = deepcopy(schema)
            schema["properties"].update(versions_of=_text("A signal's id: what was backtested with it.", 40),
                                        not_used_in={"type": "string", "enum": list(UNUSED)}, since={"type": "string"})
            if store != TRACK:                       # that track lists only what a strategy may read
                schema["properties"]["confirmation"] = {"type": "string", "enum": [CONFIRMED, UNCONFIRMED]}
            if rule:
                schema["properties"]["order"] = {"type": "string", "enum": ["strength"]}
        if role == "developer" and name in _DETAILS and settings.get(DETAILS):
            description += _DETAILS[name]
        if store == TRACK and role == "finder":
            description = INTRADAY_DESCRIPTIONS.get(name, description)
            if name == "test_signal":
                schema = deepcopy(schema)
                fields = schema["properties"]["outcome"]["properties"]
                # the group outcome is for daily bars only
                schema["properties"]["outcome"]["required"] = ["kind", "symbol"]
                fields["kind"]["enum"] = list(OUTCOME_KINDS)
                fields["symbol"] = {"type": "string"}
                del fields["symbols"]
                fields["horizon"].update(maximum=INTRADAY_MAX_HORIZON,
                                         description="Number of five-minute bars. Required only for bars.")
                fields["entry"] = {"type": "string", "enum": list(ENTRIES),
                                   "description": "Return outcomes only: by_hand (default) or next_open."}
                fields["window"]["description"] = ("bars (default), to_close or overnight. "
                                                   "Volume has no overnight window.")
            elif name == "register_signal":
                schema = deepcopy(schema)
                schema["properties"]["predicts"] = _text("What it predicts and over which window.", 500)
        if name == "run_research_backtest" and settings.get(time_shift.SETTING):
            description += time_shift.OFFERED if store != TRACK else time_shift.SESSIONS_OFFERED
            schema = deepcopy(schema)
            schema["properties"]["time_shift"] = time_shift.FIELD
        if name == "chart" and settings.get(MORE):
            description += _PANELS
            schema = deepcopy(schema)
            schema["properties"]["panels"] = {"type": "boolean"}
        if role == "developer" and settings.get(STRENGTH_SHOWN):
            description += {"run_research_backtest": IN_A_BACKTEST, "search_ledger": ON_RECORD}.get(name, "")
        if role == "finder" and name == "test_signal" and "held_up" in (record or {}):
            description += BESIDE_A_TEST
        if name == "register_signal" and (record or {}).get("stock_ranking"):
            description += rank_stocks.REGISTER_NOTE
            schema = deepcopy(schema)
            schema["properties"]["outcome"] = rank_stocks.OUTCOME_FIELD
        if rule:                                         # signals are chosen by strength in this run
            description = strength_texts.by_strength(description, rule["least_strength"])
            schema = _by_strength(schema, rule["least_strength"])
        if has_web(record or {}) and name in ("register_signal", "submit_strategy"):
            description += _ENGINE_ORIGIN if engine_web(record) else _ORIGIN
            schema = deepcopy(schema)
            schema["properties"].update(_ORIGIN_FIELDS)
            schema["required"] = [*schema["required"], "origin"]
        if in_short and name in reports.IN_SHORT:
            description += reports.IN_SHORT[name]
            if "short" in schema["properties"]:
                schema = deepcopy(schema)
                del schema["properties"]["short"]
        definitions.append(types.Tool(name=name, description=description, input_schema=schema, _meta=WHOLE_REPLIES))
    return definitions


# ---------- one run's tools ----------

_FIELD_START = re.compile(r'<parameter name="([A-Za-z_][A-Za-z0-9_]{0,40})"')


def run_together(args, carried_out: bool) -> str | None:
    """A model sometimes closes a long text field with the wrong mark, and the fields after it
    arrive inside that text and not as fields of their own. The engine then says a field is
    missing, which the agent, having written it, cannot make sense of. Returns a sentence that
    says what happened, or None when the input shows no sign of it."""
    if not isinstance(args, dict):
        return None
    for key, value in args.items():
        found = _FIELD_START.search(value) if isinstance(value, str) else None
        if found:
            lost = found.group(1)
            return (f"The text sent as `{str(key)[:40]}` contains the start of another field, `{lost}`: the two ran "
                    f"together when the call was written, so `{lost}` did not arrive as a field of its own. "
                    + ("The call was carried out with the text as it arrived."
                       if carried_out else "Send the call again with each field separate."))
    return None


def _with_labels(table: dict) -> dict:
    """A table as the agent reads it. Each row begins with its label: in a list of their own the labels
    have to be counted off against the rows, and one name may stand on many of them."""
    return {"columns": ["row", *table["columns"]], "rows": [[label, *row] for label, row in zip(table["index"], table["rows"])]}


@dataclass
class ToolReply:
    document: dict
    image: bytes | None = None       # a chart's PNG
    failed: bool = False             # the server could not make the call at all

    def text(self) -> str:
        return json.dumps(self.document, ensure_ascii=False)


class ToolSession:
    """The tools of one run, with its budget. Safe to call from several threads at once."""

    def __init__(self, inst: Instance, run_id: str):
        self.inst, self.run_id = inst, run_id
        self.ledger = Ledger(inst.ledger_dir)
        record = self.ledger.read_run(run_id)
        if record.get("status") != "open":
            raise AgentError(f"run {run_id} has ended")
        self.role = record.get("role")
        if self.role not in ROLE_TOOLS:
            raise AgentError(f"no tools are defined for role {self.role!r}")
        self.record = record
        self.tool_names = tools_for(self.role, record)
        self.budget: Budget = load_budget(inst)
        self.time = SessionTime.of(inst.reports_dir / "runs" / run_id)
        self.scrubber = Scrubber(inst)
        self.reports = reports.Reports(inst, run_id) if reports.on(record) else None
        if self.reports is not None:
            with contextlib.suppress(OSError):                   # tried again before one is kept
                self.reports.hold()
        self.cut_off = False                   # whether a call was given up when the time was over
        self._lock = threading.Lock()
        self._in_flight = 0                    # spending calls admitted and not yet logged
        self._charts = threading.Lock()        # one drawing at a time

    # ----- the budget -----

    def remaining(self) -> dict:
        totals = self.ledger.run_totals(self.run_id)
        return {"calls_left": max(0, self.budget.max_tool_calls - totals["calls"]),
                "trials_left": max(0, self.budget.max_trials - totals["trials"]),
                **({"minutes_left": self.time.minutes_left()} if self.time else {})}

    def _used_up(self, what: str) -> str:
        return self.time.over_message(self.role) if what == TIME else BUDGET_MESSAGES[self.role].format(what=what)

    def _spending_calls(self) -> list[dict]:
        return [t for t in self.ledger.trials(self.run_id) if t["tool"] in SPENDING_TOOLS]

    def time_for(self, name: str) -> float | None:
        """How many seconds the agent waits for a call of this tool at most; None: as long as it takes. An evaluation
        is not cut off: it can be started only once, and its result is itself what is handed in."""
        return self.time.left() if self.time and name in SPENDING_TOOLS and name not in HANDING_IN and not self.time.over() else None

    def _admit(self) -> str | None:
        """Reserve room for one spending call. Returns what is used up, or None when admitted.
        Calls still running are counted as one call and one trial each, so several calls sent
        at once cannot all slip under the limit together. The last call admitted may still take
        the trial count past the limit, since one test_signal call can count more than one."""
        if self.time and self.time.over():
            return TIME
        with self._lock:
            left = self.remaining()
            if left["calls_left"] - self._in_flight <= 0:
                return "tool calls"
            if self.role != "evaluator" and left["trials_left"] - self._in_flight <= 0:
                return "trials"
            self._in_flight += 1
            return None

    def _budget_rejection(self, name: str, args, what: str, before: str = "") -> dict:
        rejection = {"check": "budget", "message": before + self._used_up(what)}
        entry = {"role": self.role, "tool": name, "store": self.record.get("store"), "cap": self.record.get("cap"),
                 "outcome": None, "status": "rejected", "trials": 0, "code_ran": False, "signal_id": None,
                 "measurements": None, "seconds": 0.0, "rejection": rejection}
        logged = self.ledger.append_trial(self.run_id, json_safe(entry), submitted_code(args))
        totals = self.ledger.run_totals(self.run_id)
        return {"tool": name, "run": self.run_id, "trial_id": logged["id"], "status": "rejected", "trials": 0,
                "rejection": rejection, "run_totals": {"calls": totals["calls"], "trials": totals["trials"]}}

    # ----- one call -----

    def call(self, name: str, args, cut_off: bool = False) -> ToolReply:
        """`cut_off`: the same call has been running until the time was over, and this is its answer."""
        if name not in self.tool_names:
            if self.role == "evaluator":
                return self._failure("unknown", f"unknown tool, choose from {', '.join(self.tool_names)}")
            return self._failure(name, f"there is no tool {str(name)[:60]!r}; the tools are: {', '.join(self.tool_names)}")
        spending = name in SPENDING_TOOLS
        image = None
        try:
            used_up = self._admit() if spending and not cut_off else None
            if cut_off:
                self.cut_off = True
                doc = self._budget_rejection(name, args, TIME, CUT_OFF)
            elif used_up:
                doc = self._budget_rejection(name, args, used_up)
            else:
                try:
                    if name == "chart":
                        load_matplotlib()
                        with self._charts:
                            doc = call_tool(self.inst, self.run_id, name, args)
                            image = self._take_picture(doc)
                    else:
                        doc = call_tool(self.inst, self.run_id, name, args)
                finally:
                    if spending:
                        with self._lock:
                            self._in_flight -= 1
            # A hint repeats names from the incoming text, bypassing the evaluator's redaction.
            hint = None if self.role == "evaluator" else run_together(args, doc.get("status") == "ok")
            if hint:
                doc["hint"] = hint
            if self.time and name in HANDING_IN and doc.get("status") == "ok":
                self.time.handed_in(name)
            doc = self._for_the_agent(doc, args)
        except Exception:  # noqa: BLE001 - whatever went wrong, the agent gets a plain reply and the log gets the rest
            log.exception("tool %s failed outside the engine's own handling", name)
            return self._failure(name, ENGINE_FAILURE_MESSAGE)
        return ToolReply(doc, image)

    def _take_picture(self, doc: dict) -> bytes | None:
        """Take the file path out of a chart's reply and return the picture itself."""
        result = doc.get("result") if doc.get("status") == "ok" else None
        if not isinstance(result, dict):
            return None
        path = result.pop("path", None)
        try:
            file = Path(str(path)).resolve()
            if self.inst.reports_dir.resolve() not in file.parents:
                raise OSError("the chart is not inside the instance's reports")
            data = file.read_bytes()
        except OSError:
            log.exception("could not read the chart of %s", doc.get("trial_id"))
            result["picture"] = "the chart was drawn but could not be attached"
            return None
        result["picture"] = "attached"
        return data

    def _in_short(self, doc: dict, args) -> None:
        """Put the summary of a long result in its place and keep the whole, just as it would have been sent, as a report (tools/reports.py).
        Where that fails the agent gets the whole."""
        order = doc.pop("order", None)
        if self.reports is None or doc.get("status") != "ok":
            return
        if doc.get("tool") in SPENDING_TOOLS and self.time and self.time.over():
            return                           # the agent is no longer waiting for it, and would not know of the report
        try:
            if made := summaries.summary(doc["tool"], doc["result"], args, order):
                doc["result"] = self.reports.keep(doc["tool"], doc["result"], made.sections, made.content, made.left_out)
        except Exception:  # noqa: BLE001 - the result itself is sound
            log.exception("no summary of %s could be given", doc.get("trial_id") or doc.get("tool"))

    def _for_the_agent(self, doc: dict, args=None) -> dict:
        error = doc.get("error")
        if isinstance(error, dict) and error.get("type") in ENGINE_FAILURES:
            log.error("engine failure in %s (%s): %s", doc.get("tool"), doc.get("trial_id"), error.get("message"))
            doc["error"] = {"type": "EngineFailure", "message": ENGINE_FAILURE_MESSAGE, "line": None}
        if isinstance(result := doc.get("result"), dict):
            result.pop("path", None)
            if doc.get("tool") == "explore":
                result.update({"table": _with_labels(result["table"])} if "table" in result else
                              {"tables": {name: _with_labels(t) for name, t in result["tables"].items()}})
        # public_reply has already cleaned successful evaluator replies. A
        # second pass can alter frozen code or an id the next call needs.
        # What a page says holds nothing of ours, and its words are looked up later as they stand. A report was cleaned before it was kept.
        if doc.get("status") != "ok" or self.role != "evaluator" and doc.get("tool") not in (*ENGINE_WEB_TOOLS, reports.TOOL):
            doc = self.scrubber.clean(doc)
        self._in_short(doc, args)
        left = self.remaining()
        over = self.time is not None and self.time.over()
        used_up = over or left["calls_left"] == 0 or left["trials_left"] == 0
        if used_up:
            left["note"] = self._used_up(TIME if over else "tool calls" if left["calls_left"] == 0 else "trials")
        if self.time and not over:
            said = [self.time.notice(self.role, self._spending_calls)]
            if doc.get("tool") in SPENDING_TOOLS and not used_up:
                said.append(self.time.may_not_finish(doc["tool"], self._spending_calls))
            if any(said):
                left["time_note"] = " ".join(filter(None, said))
        doc["budget"] = left
        return doc

    def _failure(self, name: str, message: str) -> ToolReply:
        doc = {"tool": str(name)[:60], "run": self.run_id, "status": "error", "trials": 0,
               "error": {"type": "EngineFailure", "message": message, "line": None}}
        with contextlib.suppress(Exception):
            doc["budget"] = self.remaining()
        return ToolReply(self.scrubber.clean(doc), failed=True)


# ---------- serving ----------

def build_server(session: ToolSession) -> Server:
    tools = tool_definitions(session.role, session.record["store"], session.record)
    limiter = anyio.CapacityLimiter(MAX_PARALLEL_CALLS)

    async def on_list_tools(ctx, params) -> types.ListToolsResult:
        return types.ListToolsResult(tools=tools)

    def carry_out(name: str, args) -> ToolReply:
        try:
            return session.call(name, args)
        finally:
            give_small_blocks_back()

    async def on_call_tool(ctx, params: types.CallToolRequestParams) -> types.CallToolResult:
        args, reply = params.arguments if params.arguments is not None else {}, None
        wait = session.time_for(params.name)
        with anyio.move_on_after(wait):
            reply = await anyio.to_thread.run_sync(carry_out, params.name, args, limiter=limiter, abandon_on_cancel=wait is not None)
        if reply is None:                            # the time is over, and the agent needs what is left of it to hand in
            reply = await anyio.to_thread.run_sync(partial(session.call, params.name, args, cut_off=True), limiter=limiter)
        content: list = [types.TextContent(type="text", text=reply.text())]
        if reply.image is not None:
            content.append(types.ImageContent(type="image", data=base64.b64encode(reply.image).decode("ascii"),
                                              mime_type="image/png"))
        return types.CallToolResult(content=content, is_error=reply.failed)

    return Server(SERVER_NAME, version=__version__, on_list_tools=on_list_tools, on_call_tool=on_call_tool)


async def serve(session: ToolSession) -> None:
    server = build_server(session)
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


def give_memory_back() -> None:
    """Have large blocks of memory returned to the system as soon as they are freed. A call on five-minute
    bars works through hundreds of MB; left alone, the C library learns from the first of them to keep
    such blocks for reuse, one set for each thread, and Arrow keeps its own. Smaller blocks are kept until
    the call ends: a measurement asks for the same ones thousands of times."""
    pyarrow.set_memory_pool(pyarrow.system_memory_pool())
    with contextlib.suppress(OSError, AttributeError):           # another C library: only the size differs
        libc = ctypes.CDLL("libc.so.6")
        libc.mallopt(M_MMAP_THRESHOLD, LARGE_BLOCK)
        libc.mallopt(M_TRIM_THRESHOLD, KEPT_IN_A_CALL)


def give_small_blocks_back() -> None:
    """Return what the C library has kept of the smaller blocks a call has freed."""
    with contextlib.suppress(OSError, AttributeError):
        ctypes.CDLL("libc.so.6").malloc_trim(0)


def run_server(instance: str, run_id: str) -> int:
    """Serve one run's tools on stdin and stdout until the client goes away."""
    give_memory_back()
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    try:
        # nothing may reach standard output before the protocol does, whatever a library prints
        with contextlib.redirect_stdout(sys.stderr):
            session = ToolSession(Instance(instance), run_id)
    except Exception as e:  # noqa: BLE001 - one line on stderr, never a traceback on the protocol channel
        print(f"error: the tool server could not start: {e}", file=sys.stderr)
        return 2
    log.info("serving the %s tools of %s: %s", session.role, run_id, ", ".join(session.tool_names))
    anyio.run(serve, session)
    if session.cut_off:
        os._exit(0)                                  # the session is over, and the work of a call given up does not hold it up
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="research tool-server", description="Offer one run's tools over MCP on stdio.")
    ap.add_argument("--run", required=True, metavar="RUN")
    ap.add_argument("--instance", required=True, metavar="DIR")
    args = ap.parse_args(argv)
    return run_server(args.instance, args.run)


if __name__ == "__main__":
    sys.exit(main())
