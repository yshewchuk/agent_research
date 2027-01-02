"""The summaries of the long replies, for runs with `reply_reports`. The full result is kept beside each as a report (reports.py).

A summary is worked out from the full result, after everything else has been done to it, and from nothing else. So no figure in one is
missing in the report, and no session is shown in one what its full reply would have kept from it.

**What speaks against a result never stands in the report alone.** That does not rest on a list of warnings, which the next warning
would not be on. `said` goes through the whole result with a list of the words that may be left out, such as the names of plain figures, and
gives back everything else, with the place it stands at: a name it does not know, a text where a figure belongs, a count of failures
above 0, and every `false`, since that is how a check that was not passed reads. It all goes into the summary under `to_note`.
Someone who adds a warning to a tool has nothing to do here. Someone who adds a plain figure puts its name on the list.
"""
from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

from ..gates.claims import FALLING, LOWER_RISK, RETURN, STEADY
from ..payoff import in_short
from . import beside_mix, intraday, outlook, overlap, records, signals, strategies, sweep, time_shift, what_it_did
from .beside_mix import short
from .how_strong import AGAIN, FROM_HERE
from .reports import size

GENERAL = "general"                # the section of what is too small for one of its own
SMALL = 400                        # characters
MORE = "to_note"                   # where a summary has what `said` found


# ---------- what a summary may leave out ----------

def _nothing(value) -> bool:
    return value is None or isinstance(value, (str, list, tuple, dict)) and not value


def said(full, words: Mapping, at: str = "") -> dict:
    """{place: what stands there} for all of `full` that `words` does not let a summary leave out. `words`: for a name None where its plain
    figures and days may be left out, wherever it stands; a mapping where other words hold below it; or a function that gives what has to be said of
    its value."""
    out: dict = {}
    if isinstance(full, Mapping):
        for key, value in full.items():
            place = f"{at}.{key}" if at else str(key)
            rule = words.get(key) if key in words else _whole
            if rule is None or isinstance(rule, Mapping):
                out |= said(value, words if rule is None else rule, place)
            elif isinstance(found := rule(value), _Each):
                for name, part in found.parts.items():
                    out |= said(part, words, f"{place}.{name}")
            elif not _nothing(found):
                out[place] = found
    elif isinstance(full, (list, tuple)):
        for i, value in enumerate(full):
            out |= said(value, words, f"{at}[{i}]")
    elif full is False or isinstance(full, str) and full and not _DAY.fullmatch(full):
        out[at] = full
    return out


def _whole(value):
    return value


_DAY = re.compile(r"\d{4}-\d\d-\d\d( \d\d:\d\d)?|\d{1,6}( \d\d:\d\d)?")


@dataclass(frozen=True)
class _Each:
    """Parts under names that come from the data, such as years and funds."""
    parts: Mapping


def each(value):
    return _Each(value) if isinstance(value, Mapping) else value


def shown(_value):
    """For what the summary has in a place of its own, and for names, which say nothing for or against."""


def if_any(value):
    """A count of something that went wrong."""
    return None if value in (0, None) else value


def text(*known: str, but: Sequence[str] = ()) -> Callable:
    """Of a text, what is not one of those known. `but`: what of them has to be said too. `{}` in a known text stands for a word."""
    patterns = [re.compile(r"[^ ]+".join(map(re.escape, re.split(r"\{\w*\}", one)))) for one in sorted(known, key=len, reverse=True)]

    def rule(value):
        if not isinstance(value, str):
            return value
        kept = [one for one in but if one in value]
        for pattern in patterns:
            value = pattern.sub("", value)
        return " ".join(filter(None, (*kept, value.strip()))) or None
    return rule


def columns(*known: str) -> Callable:
    """Of a table's columns, those that are not known."""
    return lambda value: [name for name in value if name not in known] if isinstance(value, (list, tuple)) else value


def rules(value):
    """Each rule of a check that was not passed, with its figures."""
    if not isinstance(value, Mapping):
        return value
    return {name: rule for name, rule in value.items() if not isinstance(rule, Mapping) or said(rule, {**RULE, "rule": shown})}


def _words(names: str) -> dict:
    return dict.fromkeys(names.split())


RULE = _words("""passed t level bar returns block_bars months block_months yearly_return mix_yearly_return holding_less_share holding_less_return
    steadiness mix_steadiness plain_steadiness days_in_declines downside_change downside_swings mix_downside_swings downside_t return_difference
    return_difference_range_90 return_may_be_given_up return_slack worst_fall mix_worst_fall over_holding_less share_beating_cash mix_share_beating_cash
    plain_share_beating_cash worst_stretch plain_worst_stretch over_mix over_mix_t over_plain over_plain_t declines declines_beating_cash above_cash
    above_cash_t beyond_mix beyond_mix_t outside""")
STATISTICS = _words("""total_return annualised_return annualised_volatility sharpe max_drawdown average_invested orders turnover cost sessions
    sessions_with_holdings max_orders_per_week intraday_max_drawdown placement_bars""") | {"missed_orders": if_any, "flat_breaches": if_any}
NOTES = text(strategies.MEASURED_NOTE, strategies.MEASURED_NOTE_SESSIONS, sweep.NOTE, sweep.NOTE_CLAIM, beside_mix.NOTE, beside_mix.NOTE_BY_YEAR,
             intraday.BESIDE_NOTE, intraday.OUTLOOK_NOTE, overlap.NOTE, outlook.NOTE, outlook.FIGURES, outlook.RISK, what_it_did.NOTE,
             what_it_did.SESSIONS, what_it_did.FALLS, time_shift.NOTE, time_shift.SESSIONS_NOTE,
             but=(*sweep.CAUTIONS, intraday.OUTLOOK_NOTE.partition(". ")[2]))
# of a table, the rows are figures under columns that are known
SWEEP = _words("settings beat_fixed_mix share_beating_fixed_mix") | {
    "note": NOTES, "failed": if_any, "columns": columns(*sweep.COLUMNS), "full_period": shown, "walk_forward": shown, "middle_setting": shown,
    "best_setting": shown, "each_setting": {"columns": shown, "rows": shown, "settings_without_a_row": if_any}}
# the names in a backtest's result, in every section
BACKTEST = STATISTICS | RULE | _words("""
    bars sessions first_day last_day measured_from day bar starting_cash
    full_period what_it_did edge_from_cash_interest first_position bars_after_start longest_in_cash days most_orders_in_five_days sessions_held_overnight
    manual_orders days_per_five_sessions max_days_in_five_sessions benchmarks buy_and_hold fixed_mix moving_average volatility_target time_of_day
    walk_forward train_bars test_bars gap train_sessions test_sessions gap_sessions blocks test_first_day test_last_day train_last_day train_sharpe test
    chained claim_figures annual_edge edge_ratio annual_edge_volatility block_sessions
    nearby_parameters value stats stress immediate two_bars_later double_costs without_best_five edge longest_holding_sessions
    simulations grid_points grid_points_tried trials_counted overlap compared left shared_days annual_edge_left t_left
    outlook figures strategy difference yearly_return_range_90 edge_t steady worst_months most_invested
    maximum_risk highest usual average return_per_highest highest_day declared within_declared holding_period_bars screen passes
    evidence holdout_bars prior_holdout_runs holdout_runs_including_this holdout_bar edge_share reduction_share kept_share share threshold edge_shows
    claim_shows holdout_bars_needed searched_up_to_bars samples expected_position_changes min_position_changes development_fill_rate
    holdout_bars_needed_for_position_changes enough_position_changes family_tests used limit holdout_bar_next_test
    time_shift own orders_a_year measured_to delayed versions result range_90 left_range_90""") | {
    "note": NOTES, "by_year": each, "sweep": SWEEP,
    "beside_fixed_mix": RULE | _words("annual_edge block_sessions claim_figures") | {
        "note": NOTES, "mix_weights": each, "columns": columns(*beside_mix.COLUMNS), "rows": shown, "claim": shown,
        "by_year": {"columns": columns("year", "edge", *beside_mix.BY_YEAR.values()), "rows": shown}},
    "columns": columns(*what_it_did.COLUMNS, *what_it_did.DECLINE_COLUMNS, *overlap.COLUMNS), "rows": shown, "removed": shown,
    "rules": rules, "failed": if_any, "params": each, "parameters": shown, "grid": each, "fair_benchmark_weights": each,
    "share_of_days_by_funds_held_at_once": each, "parameter": shown, "last_to_start": shown, "claim": shown, "max_risk": shown, "signals": shown,
    "stand_ins": shown, "benchmark_fund": shown, "benchmark": shown, "interval": shown, "schedule": {"decisions": shown, "flat": shown}, "decision_times_new_york": shown,
    "fill_times_new_york": shown, "taken_out": shown, "kept_of": shown, "holdout_bars_needed_is": shown, "measure": shown, "late": shown,
    "breaks_even_at_cost_multiple": shown, "annual_edge_at_cost_multiple": shown, "break_even_note": shown,       # in the summary whole
    "expected_result": shown, FROM_HERE: shown, "answer": shown}


# ---------- a backtest ----------

# the claim's figures in each of the summary's tables: names of `claim_figures`, and under `outlook.figures`
CLAIMED = {RETURN: ("annual_edge", "t"), LOWER_RISK: ("downside_change", "downside_t", "return_difference"),
           STEADY: ("over_mix", "over_plain", "share_beating_cash", "worst_stretch"), FALLING: ("declines", "above_cash", "beyond_mix", "outside")}
# how far a setting carries the claim, the larger the better: what the stress checks call its size (engine/gates/jobs.py)
SIZE = {RETURN: lambda n: n["annual_edge"], LOWER_RISK: lambda n: -n["downside_change"], STEADY: lambda n: min(n["over_mix"], n["over_plain"]),
        FALLING: lambda n: n["beyond_mix"]}
NOT_RUN = "not part of this backtest"
LEFT_OUT_OF_A_BACKTEST = (
    "This is a summary. Only the report has each year's returns, the other benchmarks, what each fund did, the training windows, every nearby setting, the "
    "steps behind the outlook, and how each figure is measured.")


def _some(part, *names, **renamed) -> dict:
    part = part or {}
    return {new: short(part[name], name) for new, name in (*zip(names, names), *renamed.items()) if name in part}


def _setting(value):
    """A parameter's value without the last digits of its sum: 0.3 for 0.30000000000000004."""
    return float(f"{value:.6g}") if isinstance(value, float) else value


def _table(names: Sequence[str], rows: Iterable[Sequence]) -> dict:
    return {"columns": list(names), "rows": list(rows)}


def _account(part) -> dict:
    return _some(part, "sharpe", "orders", "average_invested", yearly_return="annualised_return", worst_fall="max_drawdown")


def _beside_the_mix(full: Mapping, claim: str) -> dict:
    """The strategy and its fixed mix, and the claim's own figures of the one beyond the other."""
    figures, edge, mixes = (full.get("outlook") or {}).get("figures") or {}, (full.get("outlook") or {}).get("edge") or {}, full.get("benchmarks") or {}
    out = {"strategy": _account(full.get("full_period")),
           **{name: _account(mixes[of]) for name, of in (("fixed_mix", "fixed_mix"), ("time_of_day_mix", "time_of_day")) if of in mixes}}
    beyond = _some(figures.get("difference"), "yearly_return", "yearly_return_range_90")
    if claim == LOWER_RISK:
        beyond |= _some(figures.get("difference"), "downside_swings", "downside_t", "return_may_be_given_up", "over_holding_less")
    elif claim == STEADY:
        beyond |= _some(figures.get("steady"), "over_mix", "over_mix_t", "over_plain", "over_plain_t", "share_beating_cash", "mix_share_beating_cash",
                        "plain_share_beating_cash", "worst_stretch", "plain_worst_stretch")
    elif claim == FALLING:
        beyond |= _some(figures.get("declines"), "declines", "declines_beating_cash", "above_cash", "above_cash_t", "beyond_mix", "beyond_mix_t", "outside")
    return {**out, "beyond_the_mix": {**_some(edge, "annual_edge", "t"), **beyond}}


def _settings(found: Mapping, claim: str) -> dict:
    """One row for each setting of the grid."""
    if "each_setting" not in found:
        return {}
    each_one = found["each_setting"]
    drop = () if claim == RETURN else ("yearly_edge", "edge_t", *(n for n in beside_mix.SHOWN[claim] if n not in (*CLAIMED[claim], "worst_fall")), "steadiness")
    at = [i for i, name in enumerate(each_one["columns"]) if name not in drop]

    def line(row):
        return [_setting(row[i]) for i in at]
    return {**_table(line(each_one["columns"]), map(line, each_one["rows"])), "beat_fixed_mix": f"{found['beat_fixed_mix']} of {found['settings']}",
            "middle_setting": line(found["middle_setting"])}


def _nearby(rows: Sequence[Mapping], claim: str) -> dict:
    """The worst and the middle of the nearby settings that ran, by the claim's own figures, or by the Sharpe ratio on a card from before
    they were kept."""
    kept = any(row.get("claim_figures") for row in rows)

    def size_of(row) -> float:
        try:
            return float(SIZE[claim](row["claim_figures"]) if kept else row["stats"]["sharpe"])
        except (KeyError, TypeError):
            return float("-inf")
    ran = sorted((row for row in rows if row.get("stats")), key=size_of)
    broke = [f"{row['parameter']} {_setting(row['value'])}" for row in rows if not row.get("stats")]
    out = {"settings": len(rows), **({"broke_a_rule": broke} if broke else {})}
    if not ran:
        return out
    of_claim = CLAIMED[claim] if kept else ("sharpe",)

    def line(row):
        figures = (row.get("claim_figures") or {}) if kept else {"sharpe": short(row["stats"]["sharpe"])}
        return [f"{row['parameter']} {_setting(row['value'])}", *(figures.get(name) for name in of_claim),
                short(row["stats"]["annualised_return"]), short(row["stats"]["max_drawdown"])]
    if (lacking := sum(size_of(row) == float("-inf") for row in ran)):
        out["without_figures"] = lacking
    return {**out, "columns": ["setting", *of_claim, "yearly_return", "worst_fall"], "worst": line(ran[0]), "middle": line(ran[(len(ran) - 1) // 2])}


def _costs_and_fills(full: Mapping, claim: str) -> dict:
    """The edge at other costs and with late fills, where the backtest has run them."""
    out = {name: short(full[name]) if name != "annual_edge_at_cost_multiple" else {k: short(v) for k, v in full[name].items()} for name in (
        "annual_edge_at_cost_multiple", "breaks_even_at_cost_multiple", "break_even_note") if name in full}
    if stress := full.get("stress"):                          # five-minute bars
        for name in ("double_costs", "immediate", "two_bars_later"):
            out[name] = _some((stress.get(name) or {}).get("edge"), "annual_edge", "t") if "breach" not in (stress.get(name) or {}) else "broke a rule"
        return {**out, "without_best_five_sessions": _some(stress.get("without_best_five"), "annual_edge")}
    again = (full.get(FROM_HERE) or {}).get(AGAIN)
    if again is None:
        return {**out, **({} if claim == RETURN else {"dearer_costs": NOT_RUN}), "late_fill": NOT_RUN}
    return {**out, **again}


def _by_period(walk: Mapping) -> dict:
    """The walk-forward test, a row for each block and the chained one."""
    beside, blocks = walk.get("beside_fixed_mix") or {}, walk.get("blocks") or []
    chosen = [[_setting(v) for v in block["params"].values()] for block in blocks] if walk.get("grid") else None
    if "rows" in beside:
        names = ("first_day", "bars", "yearly_return", "mix_yearly_return", "worst_fall", "annual_edge")
        at = [beside["columns"].index(name) for name in names]
        rows = [[row[i] for i in at] for row in beside["rows"]]
    else:
        names = ("first_day", "yearly_return", "worst_fall")
        rows = [[block["test_first_day"], *(short(block["test"][k]) for k in ("annualised_return", "max_drawdown"))] for block in blocks]
        rows += [[beside_mix.CHAINED, *(short(walk["chained"][k]) for k in ("annualised_return", "max_drawdown"))]] if walk.get("chained") else []
    if chosen:
        names, rows = (*names, "chosen_setting"), [[*row, pick] for row, pick in zip(rows, [*chosen, None])]
    return {**_table(names, rows), "chained_claim_figures": {k: v for k, v in (beside.get("claim_figures") or {}).items() if k != "claim"},
            **({"chosen_setting": f"the values of {', '.join(blocks[0]['params'])}"} if chosen else {}),
            **({"edge_by_year": beside["by_year"]} if "by_year" in beside else {})}


def _closest(found: Mapping) -> dict:
    """The recorded strategies that did most alike."""
    if "rows" not in found:
        return {}
    at = [found["columns"].index(name) for name in ("strategy_id", "title", "edge_correlation", "holdings_overlap")]
    return {"compared": found["compared"], **_table([found["columns"][i] for i in at], ([row[i] for i in at] for row in found["rows"])),
            **_some(found.get("left"), "annual_edge_left", "t_left")}


def of_backtest(full: Mapping) -> dict:
    """Also of the one on a strategy's card, which has fewer sections."""
    claim, view = full.get("claim") or RETURN, full.get("outlook") or {}
    measured, tests = full.get("measured_from") or {}, view.get("family_tests") or {}
    out = {
        "claim": claim, **({"max_risk": full["max_risk"]} if full.get("max_risk") is not None else {}),
        "parameters": full.get("parameters"), "signals": full.get("signals"), **({"stand_ins": full["stand_ins"]} if full.get("stand_ins") else {}),
        "measured": {"first_day": measured.get("day"), "last_day": full.get("last_day"), "set_by": measured.get("last_to_start"),
                     **({"sessions": measured["sessions"]} if "sessions" in measured else {"bars": measured.get("bars")})},
        **_beside_the_mix(full, claim),
        "settings": _settings(full.get("sweep") or {}, claim), "nearby_settings": _nearby(full.get("nearby_parameters") or [], claim),
        "costs_and_fills": _costs_and_fills(full, claim), "by_period": _by_period(full.get("walk_forward") or {}), "closest_strategies": _closest(full.get("overlap") or {}),
        "maximum_risk": _some(view.get("maximum_risk"), "highest", "highest_day"),
        "outlook": {**({"screen": _some(view["screen"], "t", "level", "passes")} if "screen" in view else {}), **(view.get("expected_result") or {}),
                    **({"family_tests_left": f"{tests['left']} of {tests['limit']}"} if tests else {})},
        FROM_HERE: {k: v for k, v in (full.get(FROM_HERE) or {}).items() if k != AGAIN},
        "time_shift": {"answer": full["time_shift"]["answer"]} if "answer" in (full.get("time_shift") or {}) else {},
        "trials_counted": full.get("trials_counted"), MORE: said(full, BACKTEST)}
    return {name: part for name, part in out.items() if not _nothing(part)}


# ---------- what there is to work with ----------

LEFT_OUT_OF_THE_UNIVERSE = (
    "This is a summary: it names everything there is. What each series is, its unit, first day and notes stand only in the sections `series.`, the arguments and "
    "results of ta and study in `interface.ta` and `interface.study`. Open what you mean to use before you write code with it.")
BASELINES = " The baseline that each kind of outcome is compared with is described in `general`."
ENTRY = ("name", "source", "known", "what", "unit", "first_day", "published_from", "note", "calculated_afterwards")     # of a series; anything else is said
OTHERS = "others"                  # series without a source
EXAMPLE = 50                       # characters of what a family's first series is


def _gathered(items: Iterable[Mapping], name: str, names: str) -> list[dict]:
    """Items that differ in their name alone, as one with all the names."""
    found: dict[str, dict] = {}
    for item in items:
        rest = {k: v for k, v in item.items() if k != name}
        found.setdefault(repr(rest), {**rest, names: []})[names].append(item[name])
    return list(found.values())


def _funds(symbols: Sequence[Mapping]) -> list[dict]:
    """The symbols by what else is said of them, and the first day of those that begin later than the first of them."""
    first = min((s["first_day"] for s in symbols), default=None)
    out = _gathered(({k: v for k, v in s.items() if k not in ("first_day", "bars")} for s in symbols), "symbol", "symbols")
    later = {s["symbol"]: s["first_day"] for s in symbols if s["first_day"] != first}
    for some in out:
        some.update(first_day=first, **({"first_day_later": those} if (those := {s: later[s] for s in some["symbols"] if s in later}) else {}))
    return out


def named(names: Sequence[str]) -> str:
    """Names of a family in few words: where each of some beginnings has the same endings, those and the endings."""
    endings: dict[str, list[str]] = defaultdict(list)
    for name in names:
        head, dot, tail = name.rpartition(".")
        endings[head if dot else name].append(tail if dot else "")
    alike = {tuple(tails) for tails in endings.values()}
    if len(alike) == 1 and len(endings) > 1 and len(tails := alike.pop()) > 1:
        return f"{', '.join(endings)}, each with {' and '.join(f'.{tail}' for tail in tails)}"
    return ", ".join(names)


def _when(known) -> str:
    """When a value is known, without the reason why."""
    return re.sub(r" ?\([^()]*\)", "", known or "").partition(": ")[0]


def _begun(what: str) -> str:
    """The beginning of a description, whole words."""
    what = re.sub(r" ?\([^()]*\)", "", what)
    return what if len(what) <= EXAMPLE else what[:EXAMPLE].rsplit(" ", 1)[0] + " ..."


def _family(source: str, entries: Sequence[Mapping], texts: Mapping) -> dict:
    """One family of series: every name, when its values are known, and what the first one is."""
    known: dict[str, list[str]] = defaultdict(list)
    for entry in entries:
        known[_when(texts.get(entry.get("known"), entry.get("known")))].append(entry["name"])
    out = {"family": source, **({"names": named([e["name"] for e in entries]), "known": next(iter(known))} if len(known) == 1 else
                                {"names_by_when_known": [{"known": when, "names": named(names)} for when, names in known.items()]}),
           "for_example": f"{entries[0]['name']}: {_begun(entries[0]['what'])}"}
    later: dict[str, list[str]] = defaultdict(list)
    for entry in entries:
        if entry.get("calculated_afterwards"):       # `histories` says what that means
            later[entry.get("published_from")].append(entry["name"])
    if later:
        out["published_from"] = {day: ", ".join(names) for day, names in later.items()}
    if odd := {entry["name"]: rest for entry in entries if (rest := {k: v for k, v in entry.items() if k not in ENTRY and not _nothing(v)})}:
        out[MORE] = odd
    return out


def _families(offered: Sequence[Mapping]) -> dict[str, list[int]]:
    found: dict[str, list[int]] = defaultdict(list)
    for i, entry in enumerate(offered):
        found[entry.get("source") or OTHERS].append(i)
    return found


# descriptions that the summary gives up to a mark, because the rest is about finer points or stands elsewhere in it too
UP_TO = {"ref(name, bars=None)": "; in a signal", "next_session(k=1, bars=None)": ", as a DataFrame", "position(fund)": ". ", "signal_outcomes": ". "}
ABOUT = {"ta": ". An argument", "study": ". values:"}


def _shorter(part: Mapping, up_to: Mapping = UP_TO) -> dict:
    return {k: v.partition(mark)[0] + " ..." if (mark := up_to.get(k)) and isinstance(v, str) and mark in v else v for k, v in part.items()}


STUDY_IN_THE_REPORT = ("outcome", "reading", "pairs", "across_funds", "groups", "pools", "several_funds")


def _by_name(functions: Iterable[str]) -> str:
    return ", ".join(one.partition("(")[0] for one in functions)


def _functions(groups: Mapping) -> dict:
    """ta: every function by name."""
    return {group: _by_name(each_one) if isinstance(each_one, Mapping) else each_one for group, each_one in _shorter(groups, {"about": ABOUT["ta"]}).items()}


def _study(found: Mapping) -> dict:
    out = {k: _by_name(v) if k in ("functions", "kinds") and isinstance(v, Mapping) else v
           for k, v in _shorter(found, {"about": ABOUT["study"]}).items() if k not in STUDY_IN_THE_REPORT}
    return {**out, "also_in_the_report": ", ".join(k for k in STUDY_IN_THE_REPORT if k in found)}


def _interface(found: Mapping) -> dict:
    of = {"ta": _functions, "study": _study, "data": _shorter, "state": _shorter}
    return {k: of[k](v) if k in of and isinstance(v, Mapping) else v for k, v in _shorter(found).items()}


def of_universe(full: Mapping) -> dict:
    """The whole with its four long parts in few words. What is not one of them stays as it is."""
    out = dict(full)
    if full.get("symbols"):
        out["symbols"] = _funds(full["symbols"])
    if full.get("fields"):
        out["fields"] = _gathered(full["fields"], "field", "fields")
    if (found := full.get("series") or {}).get("offered"):
        texts, offered = found.get("texts") or {}, found["offered"]
        out["series"] = {"families": [_family(source, [offered[i] for i in places], texts) for source, places in _families(offered).items()],
                         **{k: v for k, v in found.items() if k not in ("offered", "texts")}}
    if (menu := full.get("outcome_menu") or {}).get("kinds"):
        out["outcome_menu"] = {**menu, "kinds": [{k: v for k, v in kind.items() if k != "baseline"} for kind in menu["kinds"]]}
    if full.get("interface"):
        out["interface"] = _interface(full["interface"])
    return out


# ---------- a test of a signal, and earlier work ----------

LEFT_OUT_OF_A_TEST = (
    "This is a summary. Only the report has the years one by one, the outcome by fifths of the signal's values, the spread and the extremes on each side, the "
    "paths after high and low values, the smallest effect that these bars could show, and every registered signal it was compared with.")
LEFT_OUT_OF_A_CARD = "This is the card in short. Only the report has every figure of its measurements or its backtest, the years one by one among them."
LEFT_OUT_OF_A_LIST = (
    "This is a short list. Only the report has the figures of each item on this page, and how many signals there are on each fund.")
OTHER_SIGNAL = dict.fromkeys("signal_id title rank_correlation shared_bars share_of_this share_of_other same_outcome shared_funds".split(), shown)
MEASURED = _words("""bars usable_bars usable_sessions sessions days independent_observations rank_correlation rank_correlation_range_90 bootstrap samples block_length
    baseline signal_rank_correlation difference abs_difference partial_rank_correlation partial_rank_correlation_range_90 rank_correlation_with_signal
    quintiles mean_outcome counts top_minus_bottom turnover rank_autocorrelation_lag1 quintile_change_share stability periods periods_measured periods_same_sign
    partial_periods_measured partial_periods_same_sign minimum_sessions registered compared partial_usable_bars coverage first_usable_bar signal_missing
    outcome_missing high_low high low separate_windows mean median spread lowest_5_percent_mean highest_5_percent_mean mean_without_best_5_percent_of_days
    mean_difference mean_difference_range_90 delay entered opens_waited bars_that_can_enter path worst_drop worst_drop_implied best_gain best_gain_implied
    beyond_volatility worst_drop_range_90 best_gain_range_90 smallest_effect your_bars held_back_bars windows""") | {
    "block_unit": shown, "period": shown, "by_hand": shown, "exit": text("the same for every entry"),
    "funds": {"symbol": shown, "days": shown, "contribution": shown}, "rank_correlations": OTHER_SIGNAL, "most_similar": OTHER_SIGNAL, "same_outcome_signals": shown,
    # in the summary, under their own names
    "claim": shown, "closest_same_outcome": shown, "could_not_recompute": shown, "signal_non_finite": shown, "needs_fast_action": shown, "beyond": shown,
    "without_largest_contributor": shown, "move_size": shown, "trading_cost": shown}


def _measurements(found):
    """Measurements in short, with what else of them has to be said. Those of a ranking of stocks are short already."""
    if not isinstance(found, Mapping) or not {"baseline", "stability", "coverage"} <= set(found):
        return found
    return {**in_short(found), **{k: found[k] for k in ("move_size", "trading_cost") if k in found},
            **({MORE: more} if (more := said(found, MEASURED)) else {})}


def of_test(full: Mapping) -> dict:
    """A test_signal reply: the outcome is what the caller sent, and the rest of what is left out is in the report."""
    asked = dict.fromkeys(("kind", "symbol", "symbol_b", "symbols", "horizon", "window", "entry", "claim"), shown)
    known = {"bars_are": text(signals.SESSION_BARS), "outcome": asked, "baseline": shown, "bars": shown}
    out = {"measurements": _measurements(full.get("measurements"))} | {k: v for k, v in full.items() if k not in (*known, "measurements")}
    return {**out, **({MORE: more} if (more := said({k: v for k, v in full.items() if k in known}, known)) else {})}


def of_card(full: Mapping) -> dict:
    """An item's card: every text on it, and its figures in short."""
    item = dict(full["item"])
    if "measurements" in item:
        item["measurements"] = _measurements(item["measurements"])
    if isinstance(unseen := item.get("unseen"), Mapping) and "measurements" in unseen:
        item["unseen"] = {**unseen, "measurements": _measurements(unseen["measurements"])}
    if isinstance(development := item.get("development"), Mapping):
        item["development"] = of_backtest(development)
    return {**full, "item": item}


SENT_WHOLE = 5_000                 # characters of a list or card under which it is not shortened
MOST_IN_A_LIST = 11_000            # of a short list
NOT_IN_THE_LIST = ("rank_correlation", "partial_rank_correlation", "usable_bars", "usable_sessions", "mean_difference", "strength_range_90", "strategies",
                   "sharpe", "walk_forward_sharpe", "annualised_return", "max_drawdown", "expected_range_90")


def of_list(full: Mapping, order: Sequence[str], asked: Mapping) -> dict:
    """A page of the ledger with the short columns. `order`: the ids on the page, in the order of `after`. Where the short rows do not all
    fit either, the page ends sooner, and `next` goes on from there."""
    out = {k: v for k, v in full.items() if k not in ("signals_by_fund", *records.GROUPS.values(), "left", "next", "detail")}
    tables, rows = {}, {}
    for group in records.GROUPS.values():
        found = full[group]
        by_kind = found["rows"] if isinstance(found["rows"], Mapping) else {None: found["rows"]}
        at = [i for i, name in enumerate(found["columns"]) if name not in NOT_IN_THE_LIST and any(not _nothing(row[i]) for of in by_kind.values() for row in of)]
        tables[group] = {"columns": [found["columns"][i] for i in at], "rows": {} if isinstance(found["rows"], Mapping) else []}
        rows |= {row[0]: (group, kind, [row[i] for i in at]) for kind, of in by_kind.items() for row in of}
    room, listed = MOST_IN_A_LIST - size({**out, **tables}), 0
    for ident in order:
        group, kind, row = rows[ident]
        room -= size(row) + 2
        if room < 0 and listed:
            break
        (tables[group]["rows"] if kind is None else tables[group]["rows"].setdefault(kind, [])).append(row)
        listed += 1
    out |= {group: table for group, table in tables.items() if table["rows"]}
    if left := full["left"] + len(order) - listed:
        out |= {"left": left, "next": {**{k: v for k, v in asked.items() if k != "after" and not _nothing(v)}, "after": order[listed - 1]}}
    more = (records.NEXT_BY_STRENGTH if "order" in asked else records.NEXT) if left else ""
    return {**out, "detail": f"{records.PREDICTS} Send an id for one item's card{more}"}


# ---------- each tool's summary and sections ----------

def sections_of(document: Mapping, opened: Sequence[str] = (), at: Sequence = ()) -> dict[str, list[list]]:
    """{section: the paths of its parts}: one for each part of some size, those of `opened` part by part, and one for all that is small."""
    out: dict[str, list[list]] = {}
    small: list[list] = []
    for key, value in document.items():
        path, name = [*at, key], ".".join(str(k) for k in (*at, key))
        if name in opened and isinstance(value, Mapping) and value:
            inner = sections_of(value, opened, path)
            out |= {f"{name}.{GENERAL}" if part == GENERAL else part: paths for part, paths in inner.items()}
        elif size(value) < SMALL:
            small.append(path)
        else:
            out[name] = [path]
    return {**out, **({GENERAL: small} if small else {})}


def _universe_sections(full: Mapping) -> dict[str, list[list]]:
    """A section for each family of series, with the texts that it refers to, for each part of the interface, and for the rest, which the
    summary has nearly whole."""
    found = full.get("series") or {}
    offered, texts = found.get("offered") or [], found.get("texts") or {}
    out = {}
    for source, places in _families(offered).items():
        named_there = {offered[i].get(k) for i in places for k in ("known", "note")}
        out[f"series.{source}"] = [*(["series", "offered", i] for i in places), *(["series", "texts", name] for name in texts if name in named_there)]
    used = {path[2] for paths in out.values() for path in paths if path[1] == "texts"}
    general = [[k] for k in full if k not in ("series", "interface")] + [
        ["series", k] for k in found if not (offered and k in ("offered", "texts"))] + [["series", "texts", name] for name in texts if offered and name not in used]
    parts = sections_of({"interface": full["interface"]}, ("interface",)) if "interface" in full else {}
    return {**out, **parts, GENERAL: [*parts.pop(GENERAL, []), *general]}


@dataclass(frozen=True)
class Summary:
    content: dict
    sections: Mapping[str, Sequence[Sequence]]
    left_out: str


def summary(tool: str, full: Mapping, asked: Mapping, order: Sequence[str] | None = None) -> Summary | None:
    """The summary of a tool's result, and the sections of the report behind it. None for a reply that is sent as it is."""
    if tool == "run_research_backtest":
        return Summary(of_backtest(full), sections_of(full, ("walk_forward",)), LEFT_OUT_OF_A_BACKTEST)
    if tool == "list_universe":
        return Summary(of_universe(full), _universe_sections(full), LEFT_OUT_OF_THE_UNIVERSE + (BASELINES if "outcome_menu" in full else ""))
    if tool == "test_signal":
        return Summary(of_test(full), sections_of(full, ("measurements",)), LEFT_OUT_OF_A_TEST)
    if tool == "search_ledger" and size(full) < SENT_WHOLE:
        return None
    if tool == "search_ledger" and "item" in full:
        return Summary(of_card(full), sections_of(full, ("item", "item.development")), LEFT_OUT_OF_A_CARD)
    if tool == "search_ledger" and order is not None:
        return Summary(of_list(full, order, asked), sections_of(full), LEFT_OUT_OF_A_LIST)
    return None
