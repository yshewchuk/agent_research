"""What list_universe says about the two libraries submitted code is given: `ta` (engine/sandbox/ta.py)
and `study` (engine/sandbox/study.py).

Each function's line stands beside the function itself, so what an agent reads and what the code does
are changed together. The lines say what is computed. They never say what a figure is good for, who
uses it or what length is usual: that would steer every search to the same few ideas."""
from __future__ import annotations

from ..outcomes import GROUP_KIND, OUTCOME_KINDS, OUTCOME_NOTES
from ..sandbox import later, study, ta

TA_ABOUT = ("ta.NAME(...): values known at each bar, from that bar and earlier ones, NaN until the window is full. An "
            "argument is a Series, or a frame with a column per fund, and then so is the result; `frame` is always a "
            "frame of funds. `state` is True or False per bar, such as s > 0. n is a number of bars. A function with "
            "several results gives a DataFrame with the columns named")
STUDY_ABOUT = ("study.NAME(...), in explore and chart only: how values relate to what came after them. Each but outcome "
               "and baseline returns a small table to return from explore. values: a Series, a frame, or a dict of names "
               "to either")
STUDY_READING = (f"tried is how many comparisons the call made. luck: with nothing there, all of them stay below their luck "
                 f"in about 95 of 100 histories. note marks few cases (under {study.FEW_CASES} separate windows), few "
                 f"spells or events (under {study.FEW_SPELLS}) and few swings (a value too slow for this history to "
                 "judge). periods splits the history into that many consecutive stretches")
STUDY_GROUPS = (f'screen, levels and states also take {{"kind": "{GROUP_KIND}", "symbols": [...], "horizon": 5}} (horizon may be a '
                "list). values is then a frame with a column per fund of symbols, or a dict of names to such frames. The funds "
                "are ranked against each other within each day, as test_signal does, and a day is one observation. levels: a "
                "number of equal parts cuts each day's ranking; mean is what the funds of a level did, averaged over days, "
                "difference the same less what the whole group did that day, and above_group the share of days on which that "
                "is above zero. states: one condition per day, and value is needed")
STUDY_POOLS = ("pool=True in screen, levels and states measures one formula in each of several funds: symbol is a list of funds, "
               "and values (and state) a frame with a column per fund, a dict of names to such frames, or a Series that is the "
               "same for every fund. The line pool is all of them together, and one line for each fund follows; "
               "pool=\"only\" gives the first alone. For the pool, rank_correlation is the average of the funds' own, "
               "weighted by bars; equal parts are cut from each fund's own values; and difference is taken within each fund")
STUDY_SEVERAL = ("In these tables independent is the number of outcome windows that do not overlap; in a pool, funds that move "
                 f"together count as fewer. mean_luck is the luck of mean. At most {study.MAX_COLUMNS} columns (a value in one fund, "
                 "for each outcome and period, and in a pool for each level) are worked through in one call")
STUDY_DAILY_ONLY = f"{GROUP_KIND} and pool work on daily bars only: here each fund is measured apart"


def ta_section(interval: str = "1d") -> dict:
    """The functions of `ta` by family: {family: {call: what it computes}}. The functions for sessions
    are shown on five-minute bars only."""
    families = {f: dict(calls) for f, calls in ta.CATALOGUE.items() if interval == "5m" or f != ta.INTRADAY_FAMILY}
    return {"about": TA_ABOUT, **families}


def study_section(interval: str = "1d", menu: bool = True) -> dict:
    """The functions of `study`. menu: the reply also holds the outcome menu, so the kinds of outcome
    need not be described again."""
    example = '{"kind": "forward_return", "symbol": "...", ' + ('"window": "to_close"}' if interval == "5m" else
                                                               '"horizon": 5}')
    outcome = (f"outcome: an object such as {example}" + (", as test_signal takes it" if menu else "")
               + (f" (for {GROUP_KIND} see groups)" if menu and interval != "5m" else "")
               + "; kind, symbol, horizon and window may be lists (symbol: data.symbols is every fund). Or a Series, frame "
               "or dict of your own (except for baseline, which takes an outcome object from the menu)")
    several = ({"several_funds": STUDY_DAILY_ONLY} if interval == "5m" else
               {"groups": STUDY_GROUPS, "pools": STUDY_POOLS, "several_funds": STUDY_SEVERAL})
    out = {"about": STUDY_ABOUT, "outcome": outcome, "reading": STUDY_READING, "functions": dict(study.CATALOGUE), **several}
    if not menu:
        out["kinds"] = {k: OUTCOME_NOTES[k] for k in OUTCOME_KINDS if k in later.KINDS}
    return out
