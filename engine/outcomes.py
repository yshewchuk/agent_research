"""The outcome menu for `test_signal`, and the simple baseline predictor for each outcome.

A signal's value for bar t is computed after the close of bar t. An outcome for bar t is
measured over the bars that follow, for a horizon of h bars. The engine computes outcomes
from the run's capped data; a bar whose outcome window would pass the end of that data has
no outcome (NaN), so nothing after the cap can enter a measurement.

The rule every outcome obeys: an outcome holds nothing that is already known at bar t. It is
made only of what happens after t (prices and volumes of later bars, and returns from one bar
to the next). An outcome that divided by a trailing average, say, would be predictable from
that average by arithmetic alone, and any signal built from it would look as if it had found
something. What is known at t belongs in the baseline, where the measurements account for it.

With o = adjusted open, c = adjusted close, v = split-adjusted volume, and
r[u] = ln(c[u] / c[u-1]):

    forward_return           o[t+1+h] / o[t+1] - 1     (fill at the next open, hold h bars)
    forward_relative_return  the same for symbol A, minus the same for symbol B
    forward_volatility       sqrt(252) * sample standard deviation of r[t+1] .. r[t+h];
                             for h = 1, sqrt(252) * |r[t+1]|
    forward_downside_volatility
                             sqrt(252) * sqrt(mean(d[t+1]^2 .. d[t+h]^2)) with d = min(r, 0): the
                             falls only, rises counting as zero. A window with no falling bar is 0
    forward_volume           mean(v[t+1] .. v[t+h])

    forward_group_return     forward_return of every fund of a named group (daily bars only): one
                             value per fund per bar, measured day by day by engine/groups.py

Baselines (what a signal is compared with), all known at the close of bar t:

    return kinds   trailing return over h bars: c[t] / c[t-h] - 1  (A minus B for the relative kind)
    volatility     a forecast from recent moves: several averages, short to long, mixed with weights
                   that rest on earlier bars alone (engine/yardstick.py). For
                   forward_downside_volatility too: moves both ways, not the falls only
    volume         the same from recent volume

Volume and volatility persist, so their baselines are strong predictors. That is the point of
them: the partial rank correlation shows what a signal adds once the baseline is removed.

Definitions. What is measured has changed twice, and a card keeps what it was measured with. A trial
and a card store it as `measured_by`; one without it was measured under definition 1:

    1   five-minute returns ran from the open right after the signal's bar to a close or an open,
        whether or not an order could have filled there; the baselines of volatility and volume were
        one trailing average (daily: 20 bars) or the mean of the last 20 sessions (five-minute)
    2   five-minute returns run between two fills of the simulator (engine/sandbox/fills.py), with
        the `placement_bars` stored beside it; volatility and volume are compared with the forecast
        above. Daily returns and every volatility and volume outcome are as they were
    3   a five-minute return may name its `entry`: "by_hand" (the default) is definition 2, and
        "next_open" starts at the very next open. `delay` keeps the exit and moves the entry only
        (engine/payoff.py), where it moved the whole window before. Everything else is as it was

The outcome's key says nothing about the definition: two cards that predict the same thing are
compared as such whichever they were measured under.

A return outcome also carries the finder's claim, declared before the test: "order" (higher values
come before higher outcomes: the rank correlation, the default) or "payoff" (the mean outcome where
the signal is high differs from the mean where it is low, engine/payoff.py). It says which statistic
the held-back bars must confirm and changes nothing in the outcome itself. The entry is another matter:
it is part of what is predicted, and two cards that differ in it have different targets.

Five-minute bars (a market with a schedule, engine/intraday.py) have their own menu: the same
kinds, each over a `window`, and a baseline that knows the time of day. See `intraday_values`
and docs/measurements.md ("Five-minute bars").
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace

import numpy as np

from . import yardstick
from .sandbox import fills
from .sandbox.market import MarketData

OUTCOME_KINDS = ("forward_return", "forward_relative_return", "forward_volatility", "forward_downside_volatility",
                 "forward_volume")
RETURN_KINDS = ("forward_return", "forward_relative_return")
CLAIMS = ("order", "payoff")
FIRST_DEFINITION, DEFINITION = 1, 3        # what is measured (see the module text): the oldest, and today's
FIXED_EXIT = 3                             # the first definition whose `delay` keeps the exit
BY_HAND, NEXT_OPEN = "by_hand", "next_open"
ENTRIES = (BY_HAND, NEXT_OPEN)             # where a five-minute return starts
CLAIM_NOTES = {
    "order": "higher signal values come before higher outcomes (or before lower ones): the rank correlation. This is "
             "the default",
    "payoff": "the mean outcome where the signal is high differs from the mean where it is low: high_low.mean_difference. "
              "For return outcomes only",
}
GROUP_KIND = "forward_group_return"
# The smallest group whose ranking still says something with one fund missing or left out. On made-up
# markets with a faint effect in every fund (rank correlation 0.05) four funds confirm it 86% of
# the time and three 64%. See docs/measurements.md ("Groups of funds").
MIN_GROUP = 5
MAX_GROUP = 30
# A long window, unlike the one-fund baseline's 20 bars: it says which fund is the riskier one
# well enough that a ranking by risk, however it is computed, adds nothing to it.
GROUP_VOLATILITY_BARS = 120
DEFAULT_MAX_HORIZON = 20
PERIODS_PER_YEAR = 252
BASELINE_VOLATILITY_BARS = 20
BASELINE_VOLUME_BARS = 20

OUTCOME_NOTES = {
    "forward_return": "return of `symbol` from the open of the next bar to the open `horizon` bars after that",
    "forward_relative_return": "forward_return of `symbol` minus forward_return of `symbol_b`",
    "forward_volatility": "annualised volatility of `symbol`'s daily log returns over the next `horizon` bars",
    "forward_downside_volatility": "annualised root mean square of `symbol`'s daily log returns over the next `horizon` "
                                   "bars, with rises counted as zero; 0 when no bar falls",
    "forward_volume": "mean volume of `symbol` over the next `horizon` bars (split-adjusted; nothing from the "
                      "current bar or earlier is in it)",
}
GROUP_NOTE = (f"each day, how the order of the signal's values across the {MIN_GROUP} to {MAX_GROUP} funds in `symbols` "
              "compares with the order of their later returns (forward_return of each fund). signal(data) returns a "
              "DataFrame with one column per fund of `symbols`. A fund and its inverse cannot both be in it. It claims "
              "the order only")
GROUP_BASELINE = (f"trailing return over the horizon, and trailing {GROUP_VOLATILITY_BARS}-bar realised volatility, each "
                  "ranked across the group")
RECENT_PAST = ("a forecast from {what} so far: averages over several lengths, short to long, mixed with weights worked "
               "out only from earlier bars. A formula that only says that things go on as they have been adds nothing to it")
BASELINE_NAMES = {
    "forward_return": "trailing return over the horizon",
    "forward_relative_return": "trailing relative return over the horizon",
    "forward_volatility": RECENT_PAST.format(what="the fund's volatility"),
    "forward_downside_volatility": RECENT_PAST.format(what="the fund's volatility (moves both ways)"),
    "forward_volume": RECENT_PAST.format(what="the fund's volume"),
}
FIRST_BASELINE_NAMES = {**BASELINE_NAMES, "forward_volatility": "trailing 20-bar realised volatility",
                        "forward_downside_volatility": "trailing 20-bar realised volatility",
                        "forward_volume": "trailing mean volume over the last 20 bars"}


# ---------- five-minute bars ----------

WINDOWS = ("bars", "to_close", "overnight")
INTRADAY_MAX_HORIZON = 78          # bars: one full regular session
SAME_SLOT_SESSIONS = 20            # the baseline: the same outcome at the same time of day, this many sessions back
SAME_SLOT_MINIMUM = 10             # ... of which at least this many must have one
WINDOW_NOTES = {
    "bars": "the next `horizon` bars; the window runs on across the close into the next session (and over a weekend) "
            "when it reaches it",
    "to_close": "what is left of this session",
    "overnight": "from the end of this session to the next session's first regular open",
}
INTRADAY_NOTES = {
    ("forward_return", "bars"): "return of `symbol` from the first open at which an order decided at this bar fills to "
                                "the open `horizon` bars after it",
    ("forward_return", "to_close"): "return of `symbol` from the first open at which an order decided at this bar fills "
                                    "to the last open at which an order can fill in this session",
    ("forward_return", "overnight"): "return of `symbol` from the last open at which an order can fill in this session "
                                     "to the next session's first open (a dividend going ex that morning is in it)",
    ("forward_volatility", "bars"): "square root of the sum of squared bar-to-bar log returns of the closes over "
                                    "the next `horizon` bars (not annualised)",
    ("forward_volatility", "to_close"): "the same over the bars left in this session",
    ("forward_volatility", "overnight"): "absolute log change from this session's last close to the next session's "
                                         "first open",
    ("forward_downside_volatility", "bars"): "square root of the sum of squared bar-to-bar log returns of the closes "
                                             "over the next `horizon` bars, with rises counted as zero; 0 when no "
                                             "bar falls",
    ("forward_downside_volatility", "to_close"): "the same over the bars left in this session",
    ("forward_downside_volatility", "overnight"): "size of the log fall from this session's last close to the next "
                                                  "session's first open; 0 when it does not fall",
    ("forward_volume", "bars"): "mean split-adjusted volume of the next `horizon` bars",
    ("forward_volume", "to_close"): "mean split-adjusted volume of the bars left in this session",
}
INTRADAY_BASELINE = ("the same outcome at the same time of day (bars since the open), averaged over the previous "
                     f"{SAME_SLOT_SESSIONS} sessions where it was known by this bar")
INTRADAY_DOWNSIDE_BASELINE = INTRADAY_BASELINE.replace("the same outcome", "forward_volatility over the same window", 1)
INTRADAY_RECENT_PAST = ("a forecast from {what} so far: what is usual at this time of day, how the latest bars and today "
                        "as a whole have run against what is usual for them, and the last sessions at this time of day, "
                        "mixed with weights worked out only from earlier bars. A formula that only says that things go "
                        "on as they have been adds nothing to it")
INTRADAY_BASELINE_NAMES = {
    "forward_return": INTRADAY_BASELINE,
    "forward_relative_return": INTRADAY_BASELINE,
    "forward_volatility": INTRADAY_RECENT_PAST.format(what="the fund's volatility"),
    "forward_downside_volatility": INTRADAY_RECENT_PAST.format(what="the fund's volatility (moves both ways)"),
    "forward_volume": INTRADAY_RECENT_PAST.format(what="the fund's volume"),
}


def fills_note(placement_bars: int) -> str:
    """How a return's entry and exit are found, for the menu, in plain words."""
    d = placement_bars
    placing = "at once" if d == 0 else f"over the next {'bar' if d == 1 else f'{d} bars'}"
    return ("a return runs between two prices an order placed by hand can get. An order is decided when a bar has ended, "
            f"is placed {placing}, and fills at the open that follows: one decided at 10:00 fills at "
            f"{10 + 5 * d // 60}:{5 * d % 60:02d}. One still being placed at the close fills at the next session's first "
            "open. The last open of a session is that of its last bar, and an exit is decided only once the entry has filled")


def entry_notes(placement_bars: int) -> dict:
    """The choices of `entry`, for the menu."""
    return {BY_HAND: "the default: the first price an order placed by hand can get, as `fills` says",
            NEXT_OPEN: "the very next open after the signal's bar: a signal at 10:00 starts there. For a move that is quick. "
                       "An order placed by hand comes later, and `delay` in the reply shows what is left for it. A horizon "
                       f"of 1 is allowed. {_late(0)}",
            "about": "return outcomes only, as `entry` inside the outcome. It is part of what you predict: a test with the other "
                     "entry is a new trial, and the later check uses the entry you tested"}


def _late(placement_bars: int) -> str:
    late, latest = placement_bars + 1 + fills.shortest_hold(placement_bars), placement_bars + 1
    return (f"With to_close the last {late} bars of a session have no return, with overnight the last "
            f"{'one' if latest == 1 else latest}")


def no_entry_note(placement_bars: int) -> str:
    """The bars from which a return's window cannot be entered, for the menu."""
    late, latest = placement_bars + 1 + fills.shortest_hold(placement_bars), placement_bars + 1
    return (f"a bar from which the window can no longer be entered has no return: with to_close the last {late} bars of a "
            f"session, with overnight the last {'one' if latest == 1 else latest}. A signal known only then has nothing to "
            "be tested on over that window")


@dataclass(frozen=True)
class OutcomeSpec:
    kind: str
    symbol: str
    horizon: int | None
    symbol_b: str | None = None
    window: str | None = None          # five-minute bars only: one of WINDOWS
    claim: str = "order"               # one of CLAIMS; "payoff" for RETURN_KINDS only
    definition: int = DEFINITION       # what is measured (see the module text); not part of what is predicted
    placement_bars: int = fills.DEFAULT_PLACEMENT_BARS      # five-minute returns: how long an order takes to place by hand
    entry: str = BY_HAND               # five-minute returns: one of ENTRIES

    @property
    def wait(self) -> int:
        """Whole bars between the signal's bar and the one a five-minute return is entered at."""
        return 0 if self.entry == NEXT_OPEN else self.placement_bars

    def key(self) -> str:
        """Identifies the outcome: two signals target the same thing exactly when their keys
        are equal. It is a JSON list (kind, symbol, the second symbol if there is one, horizon),
        such as `["forward_relative_return","AAA","BBB",20]`, so no character in a symbol can
        make two outcomes look alike. (Joined with "-" and ":", the pair A-B and C had the same
        key as the pair A and B-C.)"""
        parts = [self.kind, self.symbol] + ([self.symbol_b] if self.symbol_b else []) + [self.horizon]
        if self.window is not None:        # five-minute bars: the window too, as in ["forward_return","AAA",null,"to_close"]
            parts.append(self.window)
        if self.entry != BY_HAND:
            parts.append({"entry": self.entry})
        if self.claim != "order":          # an object, which no symbol, horizon or window can look like
            parts.append({"claim": self.claim})
        return json.dumps(parts, ensure_ascii=False, separators=(",", ":"))

    def as_dict(self) -> dict:
        d = {"kind": self.kind, "symbol": self.symbol}
        if self.window is not None:
            d["window"] = self.window
        if self.horizon is not None:
            d["horizon"] = self.horizon
        if self.symbol_b:
            d["symbol_b"] = self.symbol_b
        if self.entry != BY_HAND:
            d["entry"] = self.entry
        if self.claim != "order":
            d["claim"] = self.claim
        return d


def target_of(key: str | None) -> str | None:
    """An outcome key without its claim: what the signal predicts, however it is confirmed."""
    try:
        parts = json.loads(key)
    except (TypeError, ValueError):
        return key
    if isinstance(parts, list) and parts and isinstance(parts[-1], dict) and "claim" in parts[-1]:
        return json.dumps(parts[:-1], ensure_ascii=False, separators=(",", ":"))
    return key


def measured_by(spec: "OutcomeSpec | GroupSpec", interval: str = "1d") -> dict:
    """What a trial and a card store beside the outcome, so that it can be measured again exactly so."""
    if isinstance(spec, GroupSpec):
        return {"definition": DEFINITION}
    placement = {"placement_bars": spec.placement_bars} if interval == "5m" else {}
    return {"definition": spec.definition, **placement}


def stored_outcome(record: dict, symbols: list[str], max_horizon: int, interval: str = "1d") -> "OutcomeSpec | GroupSpec":
    """The outcome of a stored trial or card, under the definition it was measured with. One stored
    before definitions were numbered was measured with the first."""
    by = record.get("measured_by") or {"definition": FIRST_DEFINITION}
    if by.get("definition") not in range(FIRST_DEFINITION, DEFINITION + 1):
        raise ValueError("it was measured under a definition this version of the engine does not know")
    return parse_outcome(record.get("outcome"), symbols, max_horizon, interval, definition=by["definition"],
                         placement_bars=by.get("placement_bars", fills.DEFAULT_PLACEMENT_BARS))


def definition_note(card: dict, interval: str, placement_bars: int) -> str | None:
    """What a reader of a card that was measured another way than this run measures should know, or None."""
    kind = (card.get("outcome") or {}).get("kind")
    by = card.get("measured_by") or {}
    definition, notes = by.get("definition", FIRST_DEFINITION), []
    if definition == FIRST_DEFINITION and kind in RETURN_KINDS and interval == "5m":
        notes.append("an earlier definition: the return was measured from the open right after the signal's bar, before an "
                     "order placed by hand can fill, so part of it was over by then")
    elif definition == FIRST_DEFINITION and kind in OUTCOME_KINDS and kind not in RETURN_KINDS:
        notes.append("an earlier definition: the baseline was one plain average of the recent past, which is easier to add "
                     "to than the forecast used now")
    elif kind in RETURN_KINDS and interval == "5m":
        own = by.get("placement_bars", placement_bars)
        if own != placement_bars:
            notes.append(f"another placement delay: orders took {own} bar(s) to place, and take {placement_bars} in this run")
    if definition < FIXED_EXIT and (card.get("measurements") or {}).get("delay"):
        notes.append("its delay moved the whole window, exit included; today the exit stays where it is")
    return "; ".join(notes) or None


def _claim(doc: dict, problems: list[str]) -> str:
    claim = doc.get("claim", "order")
    if claim not in CLAIMS:
        problems.append(f"outcome.claim must be one of: {', '.join(CLAIMS)}")
    elif claim != "order" and doc.get("kind") in OUTCOME_KINDS and doc.get("kind") not in RETURN_KINDS:
        problems.append(f"outcome.claim '{claim}' is only for return outcomes: {', '.join(RETURN_KINDS)}")
    return claim


def _entry(doc: dict, problems: list[str], interval: str) -> str:
    entry = doc.get("entry", BY_HAND)
    if entry not in ENTRIES:
        problems.append(f"outcome.entry must be one of: {', '.join(ENTRIES)}")
    elif "entry" in doc and interval != "5m":
        problems.append("outcome.entry is for five-minute returns: on daily bars every return starts at the next open")
    elif entry != BY_HAND and doc.get("kind") in OUTCOME_KINDS and doc.get("kind") not in RETURN_KINDS:
        problems.append(f"outcome.entry is only for return outcomes: {', '.join(RETURN_KINDS)}")
    return entry


@dataclass(frozen=True)
class GroupSpec:
    """An outcome with one value per fund per bar: the later return of each fund of a group. The
    funds are kept in sorted order, so naming them in another order is the same outcome; the
    values of a group signal have one column per fund in this order wherever the engine holds
    them."""
    symbols: tuple[str, ...]
    horizon: int
    kind: str = GROUP_KIND

    def key(self) -> str:
        return json.dumps([self.kind, list(self.symbols), self.horizon], ensure_ascii=False, separators=(",", ":"))

    def as_dict(self) -> dict:
        return {"kind": self.kind, "symbols": list(self.symbols), "horizon": self.horizon}


def group_of(outcome) -> tuple[str, ...] | None:
    """The funds a trial's or a card's outcome ranks, in column order, or None for an outcome
    of one fund or one pair."""
    if not isinstance(outcome, dict) or outcome.get("kind") != GROUP_KIND:
        return None
    return tuple(outcome["symbols"])


def _parse_group(doc: dict, symbols: list[str], max_horizon: int, interval: str) -> GroupSpec:
    if interval == "5m":
        raise ValueError(f"{GROUP_KIND} is measured on daily bars only; on five-minute bars choose an outcome of one "
                         "fund or one pair")
    problems = []
    horizon, funds = doc.get("horizon"), doc.get("symbols")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or not 1 <= horizon <= max_horizon:
        problems.append(f"outcome.horizon must be a whole number of bars from 1 to {max_horizon}")
    if not isinstance(funds, list) or not all(isinstance(s, str) for s in funds):
        problems.append(f"{GROUP_KIND} needs outcome.symbols: a list of the {MIN_GROUP} to {MAX_GROUP} funds to rank")
    else:
        unknown = sorted({s[:40] for s in funds if s not in symbols})
        if unknown:
            problems.append(f"outcome.symbols names funds that are not in list_universe: {', '.join(unknown[:10])}")
        if len(set(funds)) != len(funds):
            problems.append("outcome.symbols names a fund more than once")
        if not MIN_GROUP <= len(funds) <= MAX_GROUP:
            problems.append(f"outcome.symbols must name {MIN_GROUP} to {MAX_GROUP} funds; it names {len(funds)}")
    if doc.get("claim", "order") != "order":
        problems.append(f"outcome.claim must be order, or left out, for {GROUP_KIND}: a ranking claims an order and "
                        "nothing else")
    other = sorted(str(k)[:40] for k in set(doc) - {"kind", "symbols", "horizon", "claim"})
    if other:
        problems.append(f"{GROUP_KIND} does not take outcome field(s): {', '.join(other[:10])}")
    if problems:
        raise ValueError("; ".join(problems))
    return GroupSpec(tuple(sorted(funds)), horizon)


def parse_outcome(doc, symbols: list[str], max_horizon: int = DEFAULT_MAX_HORIZON, interval: str = "1d", *,
                  definition: int = DEFINITION,
                  placement_bars: int = fills.DEFAULT_PLACEMENT_BARS) -> OutcomeSpec | GroupSpec:
    """Validate an outcome choice. Raises ValueError with a message for the caller that names
    everything wrong with it, not only the first thing. On five-minute bars (`interval` "5m")
    the outcome also names a window, and the horizon is in five-minute bars. A stored outcome is
    read with `stored_outcome`, which gives the definition it was measured under."""
    if isinstance(doc, dict) and doc.get("kind") == GROUP_KIND:
        return _parse_group(doc, symbols, max_horizon, interval)
    if interval == "5m":
        return _parse_intraday(doc, symbols, definition, placement_bars)
    if not isinstance(doc, dict):
        raise ValueError("outcome is required: an object such as "
                         "{\"kind\": \"forward_return\", \"symbol\": \"...\", \"horizon\": 5}")
    problems = []
    kind = doc.get("kind")
    if kind not in OUTCOME_KINDS:
        problems.append(f"outcome.kind must be one of: {', '.join((*OUTCOME_KINDS, GROUP_KIND))}")
    horizon = doc.get("horizon")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or not 1 <= horizon <= max_horizon:
        problems.append(f"outcome.horizon must be a whole number of bars from 1 to {max_horizon}")
    symbol = doc.get("symbol")
    if symbol not in symbols:
        problems.append("outcome.symbol must be one of the symbols from list_universe")
    symbol_b = doc.get("symbol_b")
    if kind == "forward_relative_return":
        if symbol_b not in symbols or symbol_b == symbol:
            problems.append("forward_relative_return needs outcome.symbol_b: a second, different symbol")
    elif symbol_b is not None and kind in OUTCOME_KINDS:
        problems.append("outcome.symbol_b is only used with forward_relative_return")
    claim = _claim(doc, problems)
    _entry(doc, problems, interval)
    unknown = sorted(str(k)[:40] for k in set(doc) - {"kind", "symbol", "symbol_b", "horizon", "claim", "entry"})
    if unknown:
        problems.append(f"outcome has unknown field(s): {', '.join(unknown[:10])}")
    if problems:
        raise ValueError("; ".join(problems))
    return OutcomeSpec(kind, symbol, horizon, symbol_b if kind == "forward_relative_return" else None, claim=claim,
                       definition=definition)


def _parse_intraday(doc, symbols: list[str], definition: int, placement_bars: int) -> OutcomeSpec:
    if not isinstance(doc, dict):
        raise ValueError("outcome is required: an object such as {\"kind\": \"forward_return\", \"symbol\": \"...\", "
                         "\"window\": \"to_close\"} or {..., \"window\": \"bars\", \"horizon\": 6}")
    problems = []
    kind = doc.get("kind")
    if kind not in OUTCOME_KINDS:
        problems.append(f"outcome.kind must be one of: {', '.join(OUTCOME_KINDS)}")
    window = doc.get("window", "bars")
    if window not in WINDOWS:
        problems.append(f"outcome.window must be one of: {', '.join(WINDOWS)}")
    elif kind == "forward_volume" and window == "overnight":
        problems.append("forward_volume has no overnight window: no regular-session volume trades between the close "
                        "and the next open")
    entry = _entry(doc, problems, "5m")
    wait = 0 if entry == NEXT_OPEN else placement_bars
    horizon = doc.get("horizon")
    if window == "bars":
        if isinstance(horizon, bool) or not isinstance(horizon, int) or not 1 <= horizon <= INTRADAY_MAX_HORIZON:
            problems.append(f"outcome.horizon must be a whole number of five-minute bars from 1 to "
                            f"{INTRADAY_MAX_HORIZON} with the window 'bars'")
        elif kind in RETURN_KINDS and horizon < _least(definition, wait):
            problems.append(f"outcome.horizon must be {_least(definition, wait)} or more for a return: the order "
                            "that leaves can be placed only once the one that enters has filled. With "
                            f"\"entry\": \"{NEXT_OPEN}\" it may be 1")
    elif horizon is not None and window in WINDOWS:
        problems.append(f"outcome.horizon is only used with the window 'bars'; the window '{window}' sets its own end")
    symbol = doc.get("symbol")
    if symbol not in symbols:
        problems.append("outcome.symbol must be one of the symbols from list_universe")
    symbol_b = doc.get("symbol_b")
    if kind == "forward_relative_return":
        if symbol_b not in symbols or symbol_b == symbol:
            problems.append("forward_relative_return needs outcome.symbol_b: a second, different symbol")
    elif symbol_b is not None and kind in OUTCOME_KINDS:
        problems.append("outcome.symbol_b is only used with forward_relative_return")
    claim = _claim(doc, problems)
    unknown = sorted(str(k)[:40] for k in set(doc) - {"kind", "symbol", "symbol_b", "horizon", "window", "claim", "entry"})
    if unknown:
        problems.append(f"outcome has unknown field(s): {', '.join(unknown[:10])}")
    if problems:
        raise ValueError("; ".join(problems))
    return OutcomeSpec(kind, symbol, horizon if window == "bars" else None,
                       symbol_b if kind == "forward_relative_return" else None, window, claim, definition, placement_bars, entry)


def _least(definition: int, placement_bars: int) -> int:
    """The shortest horizon of a five-minute return."""
    return 1 if definition == FIRST_DEFINITION else fills.shortest_hold(placement_bars)


def baseline_name(spec: OutcomeSpec | GroupSpec) -> str:
    if isinstance(spec, GroupSpec):
        return GROUP_BASELINE
    if spec.definition != FIRST_DEFINITION:
        return (BASELINE_NAMES if spec.window is None else INTRADAY_BASELINE_NAMES)[spec.kind]
    if spec.window is not None and spec.kind == "forward_downside_volatility":
        return INTRADAY_DOWNSIDE_BASELINE
    return INTRADAY_BASELINE if spec.window is not None else FIRST_BASELINE_NAMES[spec.kind]


def outcome_menu(max_horizon: int = DEFAULT_MAX_HORIZON, interval: str = "1d",
                 placement_bars: int = fills.DEFAULT_PLACEMENT_BARS) -> dict:
    if interval == "5m":
        kinds = []
        for k in OUTCOME_KINDS:
            base = "forward_return" if k == "forward_relative_return" else k
            windows = {w: INTRADAY_NOTES[(base, w)] for w in WINDOWS if (base, w) in INTRADAY_NOTES}
            if k == "forward_relative_return":
                windows = {w: f"{t}, minus the same for `symbol_b`" for w, t in windows.items()}
            kinds.append({"kind": k, "windows": windows, "baseline": INTRADAY_BASELINE_NAMES[k]})
        return {
            "kinds": kinds,
            "windows": WINDOW_NOTES,
            "claims": CLAIM_NOTES,
            "horizon": {"min": 1, "min_for_a_return": _least(DEFINITION, placement_bars), "max": INTRADAY_MAX_HORIZON,
                        "unit": "five-minute bars", "only_with_window": "bars"},
            "timing": "a signal value for a bar is computed once that bar has ended. Volatility and volume are measured "
                      "from the next bar on: they say what happens, and nothing has to be bought for that. A return "
                      "starts where an order placed by hand can fill, unless you choose the very next open (`entry`)",
            "fills": fills_note(placement_bars),
            "entry": entry_notes(placement_bars),
            "no_entry": no_entry_note(placement_bars),
            "missing": "a return has no outcome when its entry or exit price is missing (it reads only the two opens); "
                       "volatility and volume have none when any bar inside the window is missing; "
                       "a window that runs past the end of the data has none; nothing is filled in",
            "example": {"kind": "forward_return", "symbol": "...", "window": "to_close"},
        }
    return {
        "kinds": [{"kind": k, "what": OUTCOME_NOTES[k], "baseline": BASELINE_NAMES[k]} for k in OUTCOME_KINDS]
        + [{"kind": GROUP_KIND, "what": GROUP_NOTE, "baseline": GROUP_BASELINE}],
        "horizon": {"min": 1, "max": int(max_horizon), "unit": "bars"},
        "claims": CLAIM_NOTES,
        "timing": "a signal value for a bar is computed after that bar's close; outcomes start at the next bar",
    }


# ---------- arithmetic on one symbol's full history ----------

def _windows(x: np.ndarray, size: int) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(x, size)


def _log_returns(close: np.ndarray) -> np.ndarray:
    r = np.full(len(close), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        r[1:] = np.log(close[1:] / close[:-1])
    return r


def _trailing_mean(x: np.ndarray, size: int) -> np.ndarray:
    """mean(x[t-size+1] .. x[t]) at t; NaN until the window is full."""
    out = np.full(len(x), np.nan)
    if len(x) >= size:
        out[size - 1:] = _windows(x, size).mean(axis=1)
    return out


def _forward_mean(x: np.ndarray, h: int) -> np.ndarray:
    """mean(x[t+1] .. x[t+h]) at t; NaN where the window passes the end."""
    out = np.full(len(x), np.nan)
    if len(x) > h:
        out[: len(x) - h] = _windows(x[1:], h).mean(axis=1)
    return out


def forward_return(open_: np.ndarray, h: int) -> np.ndarray:
    n = len(open_)
    out = np.full(n, np.nan)
    if n > h + 1:
        with np.errstate(divide="ignore", invalid="ignore"):
            out[: n - h - 1] = open_[h + 1:] / open_[1: n - h] - 1.0
    return out


def forward_volatility(close: np.ndarray, h: int) -> np.ndarray:
    n = len(close)
    r = _log_returns(close)
    out = np.full(n, np.nan)
    if n > h:
        w = _windows(r[1:], h)                      # row t holds r[t+1] .. r[t+h]
        out[: n - h] = np.abs(w[:, 0]) if h == 1 else w.std(axis=1, ddof=1)
    return out * np.sqrt(PERIODS_PER_YEAR)


def forward_downside_volatility(close: np.ndarray, h: int) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan)
    if n > h:
        falls = np.minimum(_log_returns(close)[1:], 0.0)
        out[: n - h] = np.sqrt((_windows(falls, h) ** 2).mean(axis=1))
    return out * np.sqrt(PERIODS_PER_YEAR)


def forward_volume(volume: np.ndarray, h: int) -> np.ndarray:
    """mean(v[t+1] .. v[t+h]) at t: later bars only. It is not divided by trailing volume, which
    is known at t and would make the outcome predictable from itself."""
    return _forward_mean(volume, h)


def trailing_return(close: np.ndarray, h: int) -> np.ndarray:
    out = np.full(len(close), np.nan)
    if len(close) > h:
        with np.errstate(divide="ignore", invalid="ignore"):
            out[h:] = close[h:] / close[:-h] - 1.0
    return out


def trailing_volatility(close: np.ndarray, bars: int = BASELINE_VOLATILITY_BARS) -> np.ndarray:
    r = _log_returns(close)
    out = np.full(len(close), np.nan)
    if len(close) > bars:
        out[bars:] = _windows(r[1:], bars).std(axis=1, ddof=1)   # row i holds r[i+1] .. r[i+bars], so t = i + bars
    return out * np.sqrt(PERIODS_PER_YEAR)


def trailing_volume(volume: np.ndarray, bars: int = BASELINE_VOLUME_BARS) -> np.ndarray:
    """mean(v[t-bars+1] .. v[t]) at t."""
    return _trailing_mean(volume, bars)


# ---------- on a market ----------

def outcome_values(market: MarketData, spec: OutcomeSpec) -> np.ndarray:
    """One outcome per bar of the market; NaN where there is none."""
    if market.clock is not None:
        return intraday_values(market, spec)[0]
    h = spec.horizon
    if spec.kind == "forward_return":
        return forward_return(market.column(spec.symbol, "open"), h)
    if spec.kind == "forward_relative_return":
        return (forward_return(market.column(spec.symbol, "open"), h)
                - forward_return(market.column(spec.symbol_b, "open"), h))
    if spec.kind == "forward_volatility":
        return forward_volatility(market.column(spec.symbol, "close"), h)
    if spec.kind == "forward_downside_volatility":
        return forward_downside_volatility(market.column(spec.symbol, "close"), h)
    if spec.kind == "forward_volume":
        return forward_volume(market.column(spec.symbol, "volume"), h)
    raise ValueError(f"unknown outcome kind {spec.kind!r}")


def baseline_values(market: MarketData, spec: OutcomeSpec, close: np.ndarray | None = None) -> np.ndarray:
    """The baseline predictor for an outcome, one value per bar, known at that bar's close.
    `close` (five-minute bars, one fund) stands in for the fund's closes."""
    if spec.definition != FIRST_DEFINITION and spec.kind not in RETURN_KINDS:
        return _recent_past(market, spec, close)
    if market.clock is not None:
        if spec.kind == "forward_downside_volatility":
            spec = replace(spec, kind="forward_volatility")
        values, ends = intraday_values(market, spec, close)
        return same_slot_baseline(values, ends, market.clock["since_open"])
    h = spec.horizon
    if spec.kind == "forward_return":
        return trailing_return(market.column(spec.symbol, "close"), h)
    if spec.kind == "forward_relative_return":
        return (trailing_return(market.column(spec.symbol, "close"), h)
                - trailing_return(market.column(spec.symbol_b, "close"), h))
    if spec.kind in ("forward_volatility", "forward_downside_volatility"):
        return trailing_volatility(market.column(spec.symbol, "close"))
    if spec.kind == "forward_volume":
        return trailing_volume(market.column(spec.symbol, "volume"))
    raise ValueError(f"unknown outcome kind {spec.kind!r}")


def _recent_past(market: MarketData, spec: OutcomeSpec, close: np.ndarray | None = None) -> np.ndarray:
    """The yardstick of volatility and volume (engine/yardstick.py). For downside volatility it is
    made of moves both ways, which say more about the falls to come than past falls do, with the
    weights that forecast the falls best. A normal market's falls are 1/sqrt(2) of its volatility."""
    down = spec.kind == "forward_downside_volatility"
    whole = replace(spec, kind="forward_volatility") if down else spec
    if spec.kind == "forward_volume":
        size = market.column(spec.symbol, "volume")
    else:
        size = _log_returns(market.column(spec.symbol, "close") if close is None else close)
    if market.clock is None:
        ends = np.arange(len(market)) + spec.horizon
        target = outcome_values(market, spec)
        if spec.kind == "forward_volume":
            return yardstick.daily_volume(size, target, ends)
        return (yardstick.daily_volatility(size, target * np.sqrt(2.0), ends) / np.sqrt(2.0) if down
                else yardstick.daily_volatility(size, target, ends))
    since_open = market.clock["since_open"]
    level, ends = intraday_values(market, whole, close)
    last_sessions = same_slot_baseline(level, ends, since_open)
    if not down:
        return yardstick.five_minute(np.abs(size), level, level, ends, since_open, last_sessions)
    target = intraday_values(market, spec, close)[0] * np.sqrt(2.0)
    return yardstick.five_minute(np.abs(size), target, level, ends, since_open, last_sessions) / np.sqrt(2.0)


# ---------- five-minute bars ----------
#
# Bar t has ended when its signal value is computed. With o, c, v the adjusted open, close and
# volume of each scheduled bar (NaN where the fund did not trade), L the last bar of t's session
# and r[u] = ln(c[u] / c[u-1]) (NaN unless both closes exist):
#
#   returns                       o[leave] / o[enter] - 1, both fills of an order (engine/sandbox/fills.py).
#                                 With the default of one bar to place it, away from the close:
#                                   bars      o[t+2+h] / o[t+2] - 1
#                                   to_close  o[L] / o[t+2] - 1         none at a session's last 4 bars
#                                   overnight o[L+1] / o[L] - 1         none at a session's last 2 bars
#                                 With the entry "next_open" it is the same with no bar to place it.
#   window "bars", horizon h      volatility  sqrt(r[t+1]^2 + ... + r[t+h]^2)
#                                 volume      mean(v[t+1] .. v[t+h])
#   window "to_close" (t < L)     volatility  sqrt(r[t+1]^2 + ... + r[L]^2)
#                                 volume      mean(v[t+1] .. v[L])
#   window "overnight"            volatility  |ln(o[L+1] / c[L])|    (L+1: the next session's first bar)
#   forward_downside_volatility   the volatility of each window with min(r, 0) in place of r
#
# Volatility and volume start right after bar t. They are forecasts of what happens, read by a
# strategy that sizes or stands aside, and have no price to be entered at.
#
# Definition 1 measured returns from o[t+1]: to o[t+1+h], to c[L] (t < L), or overnight from c[L] to
# o[L+1]. Cards measured under it are measured again the same way.
#
# Positions count scheduled bars, so "h bars later" means the same for every fund and a window
# that reaches the close carries on at the next session's first bar, over a weekend if need be.
# Any missing price, return or volume in a window leaves that bar without an outcome, and so does
# a window that runs past the last bar of the data (the run's cap, or the end of the signal-test
# block): nothing is filled forward. c[L] is the last five-minute close of the session, the last
# trade before the closing auction; the official close, which a market-on-close order gets, is
# published after the session and is not used.


def _sum_over(x: np.ndarray, first: np.ndarray, last: np.ndarray) -> np.ndarray:
    """x[first] + ... + x[last] for each pair (inclusive), NaN if any is NaN or the range is empty
    or runs outside x."""
    n = len(x)
    ok = (first <= last) & (first >= 0) & (last < n)
    filled = np.where(np.isfinite(x), x, 0.0)
    total = np.concatenate(([0.0], np.cumsum(filled)))
    gaps = np.concatenate(([0], np.cumsum(~np.isfinite(x))))
    a, b = np.clip(first, 0, n), np.clip(last + 1, 0, n)
    out = np.where(ok & (gaps[b] - gaps[a] == 0), total[b] - total[a], np.nan)
    return out


def _at(x: np.ndarray, idx: np.ndarray) -> np.ndarray:
    ok = (idx >= 0) & (idx < len(x))
    out = np.full(len(idx), np.nan)
    out[ok] = x[idx[ok]]
    return out


def return_window(market: MarketData, spec: OutcomeSpec) -> tuple[np.ndarray, np.ndarray]:
    """The bars at whose opens a five-minute return is entered and left; -1 where it cannot be."""
    return fills.window(spec.window, market.clock["to_close"], spec.horizon, spec.wait)


def _intraday_one(market: MarketData, spec: OutcomeSpec, symbol: str, close: np.ndarray | None = None) -> np.ndarray:
    n, kind, window, h = len(market), spec.kind, spec.window, spec.horizon
    t = np.arange(n)
    last = t + market.clock["to_close"]                 # the last bar of each bar's session
    if kind in RETURN_KINDS and spec.definition != FIRST_DEFINITION:
        enter, leave = return_window(market, spec)
        with np.errstate(divide="ignore", invalid="ignore"):
            return _at(market.column(symbol, "open"), leave) / _at(market.column(symbol, "open"), enter) - 1.0
    o, c = market.column(symbol, "open"), market.column(symbol, "close") if close is None else close
    with np.errstate(divide="ignore", invalid="ignore"):
        if kind in RETURN_KINDS:
            if window == "bars":
                return _at(o, t + 1 + h) / _at(o, t + 1) - 1.0
            if window == "to_close":
                return np.where(t < last, _at(c, last) / _at(o, t + 1) - 1.0, np.nan)
            return _at(o, last + 1) / _at(c, last) - 1.0
        if kind in ("forward_volatility", "forward_downside_volatility"):
            falls = kind == "forward_downside_volatility"
            if window == "overnight":
                gap = np.log(_at(o, last + 1) / _at(c, last))
                return np.abs(np.minimum(gap, 0.0) if falls else gap)
            r = np.full(n, np.nan)
            r[1:] = np.log(c[1:] / c[:-1])
            if falls:
                r = np.minimum(r, 0.0)
            stop = t + h if window == "bars" else np.where(t < last, last, -1)
            return np.sqrt(_sum_over(r * r, t + 1, stop))
        if kind == "forward_volume":
            v = market.column(symbol, "volume")
            stop = t + h if window == "bars" else np.where(t < last, last, -1)
            return _sum_over(v, t + 1, stop) / (stop - t)
    raise ValueError(f"unknown outcome kind {kind!r}")


def outcome_ends(market: MarketData, spec: OutcomeSpec) -> np.ndarray:
    """The last bar each five-minute outcome reads (its exit), by position: what must have ended
    before the outcome is known."""
    t = np.arange(len(market))
    last = t + market.clock["to_close"]
    if spec.kind in RETURN_KINDS and spec.definition != FIRST_DEFINITION:
        leave = return_window(market, spec)[1]
        return np.where(leave < 0, t, leave)             # where there is no outcome, nothing has to end
    if spec.window == "bars":
        return t + 1 + spec.horizon if spec.kind in RETURN_KINDS else t + spec.horizon
    if spec.window == "to_close":
        return last
    return last + 1


def intraday_values(market: MarketData, spec: OutcomeSpec,
                    close: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """A five-minute outcome per bar (NaN where there is none), and the position of the last bar
    each one reads."""
    values = _intraday_one(market, spec, spec.symbol, close)
    if spec.kind == "forward_relative_return":
        values = values - _intraday_one(market, spec, spec.symbol_b)
    return values, outcome_ends(market, spec)


def same_slot_baseline(values: np.ndarray, ends: np.ndarray, since_open: np.ndarray,
                       sessions: int = SAME_SLOT_SESSIONS, minimum: int = SAME_SLOT_MINIMUM) -> np.ndarray:
    """At bar t: the mean of the outcome at the same slot (bars since the open) of the previous
    `sessions` sessions that have that slot, using only those whose window had ended by bar t
    (a long window from yesterday may still be open), and only when at least `minimum` of them
    have an outcome. Nothing of bar t's own window is in it."""
    out = np.full(len(values), np.nan)
    for slot in np.unique(since_open):
        idx = np.flatnonzero(since_open == slot)
        if len(idx) < 2:
            continue
        pad = np.full(sessions, np.nan)
        y = _windows(np.concatenate((pad, values[idx])), sessions)[:len(idx)]       # row j: entries j-20 .. j-1
        e = _windows(np.concatenate((np.full(sessions, np.iinfo(np.int64).max), ends[idx])), sessions)[:len(idx)]
        ok = np.isfinite(y) & (e <= idx[:, None])
        count = ok.sum(axis=1)
        total = np.where(ok, y, 0.0).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[idx] = np.where(count >= minimum, total / count, np.nan)
    return out


def session_spans(market: MarketData, spec: OutcomeSpec) -> tuple[np.ndarray, np.ndarray]:
    """Per bar of a five-minute market: the ordinal of its session (0 for the first session of
    the market) and of the session of the last bar its outcome reads."""
    _days, sessions = np.unique(market.clock["session"], return_inverse=True)
    sessions = sessions.astype(np.int64)
    ends = np.clip(outcome_ends(market, spec), 0, len(market) - 1)
    return sessions, sessions[ends]


def time_units(market: MarketData, spec: OutcomeSpec, start: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """For bars `start` onwards: each bar's unit of time, counted from the first, and how many
    units its outcome's window spans. A unit is a bar, or a session on five-minute bars."""
    if market.clock is None:
        return np.arange(len(market) - start), np.full(len(market) - start, spec.horizon)
    first, last = (a[start:] for a in session_spans(market, spec))
    return first - first[0], last - first + 1
