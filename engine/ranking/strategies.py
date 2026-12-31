"""`research strategies rank`: the owner's list of what each strategy is expected to earn from here, one for each job.

Owner only and read-only: no agent tool shows it, no gate reads it and it decides nothing. strategy_model.py has the
formula, strategy_evidence.py what is read and why the years of a final test stay unread, docs/ranking-strategies.md the
explanation for the owner. A developer session can be shown the figure of a strategy, without its place and without
anything of the unseen years (for_developers.py).
"""
from __future__ import annotations

import math
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields

from ..config import ConfigError, Instance
from ..evaluation import evaluation_config
from ..gates import CLAIMS, FALLING, LOWER_RISK, RETURN, STEADY
from ..gates.whole_day import SPREADS
from ..ledger import Ledger
from ..paper import Account, accounts
from ..similar import HOLDING_OVERLAP, _groups, _replay
from .evidence import Entry
from .kept_runs import holdings_and_worst_day
from .listing import _line, strengths_alone
from .model import RETURN as RETURNS
from .model import family
from .strategy_evidence import (DEAR, LATE, NEAR, RISK_APART, Strategy, add_paper, add_test, as_one, development_findings,
                                development_side, final_test, new_days_are_safe, read)
from .strategy_model import PARTS, RANGE, Expected, Settings, expected, together

SETTING = "strategy_ranking"     # in config/data.yaml
LIMITS = ("worst_day", "worst_fall", "orders_a_year")
# the gates that an older evaluation can have stopped before, in words
GATE_WORDS = {"stress": "dearer costs, late fills and nearby settings", "screen": "how clear its result is", "evidence": "what the unseen years can show"}
JOBS = {RETURN: "Return: more than the fixed mix at its own average holdings",
        LOWER_RISK: "Lower risk: smaller swings than that mix, for little or no return given up",
        STEADY: "Steady growth: a steadier gain over cash than either mix",
        FALLING: "Falling markets: gains while the market falls, beyond that mix"}
# what an opened test showed, in the measure of the job (strategy_evidence)
BEYOND = {RETURN: "a year beyond the fixed mix", LOWER_RISK: "a year of growth beyond the fixed mix",
          STEADY: "a year for being steadier than the harder mix", FALLING: "a year beyond the fixed mix, in the declines"}
# Forecasts can be told from nothing once their unseen years add up to this much, in standard errors squared: a one-sided
# test at 5% then finds them right in 8 of 10 cases, if they are right
ENOUGH = (1.6449 + 0.8416) ** 2


@dataclass
class Row:
    """One place in the list: a strategy, or near-copies as one."""
    strategy: Strategy
    expected: Expected
    share: float = 0.0           # of the money, were it split by expected result inside the job


@dataclass
class Listing:
    store: str
    settings: Settings
    jobs: dict[str, list[Row]]   # the best first
    apart: list[tuple[Strategy, list[str]]]      # beyond a limit of the owner, and which
    unranked: dict[str, str]     # no fault was found, but they cannot be placed, and why
    faults: int                  # strategies that an evaluation found a fault in
    waiting: int                 # strategies without an evaluation
    failed: dict[str, str]       # could not be run again: their near-copies and worst day are not known
    replayed: bool
    paper_out: dict[str, str]    # paper accounts left out, and why
    new_days: bool               # whether the signals' new days count
    closed: int                  # strategies in the jobs whose final test is not opened
    trust: tuple[float, float, float, float] | None              # `trusted`


def settings_of(inst: Instance) -> Settings:
    raw = inst.data_settings.get(SETTING) or {}
    known = {f.name for f in fields(Settings)}
    if not isinstance(raw, Mapping) or (unknown := set(raw) - known):
        raise ConfigError(f"{SETTING} in config/data.yaml takes {', '.join(sorted(known))}"
                          + (f", not {', '.join(sorted(map(str, unknown)))}" if isinstance(raw, Mapping) else ""))
    out = {}
    for name, value in raw.items():
        if value is None and name in LIMITS:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < math.inf:
            raise ConfigError(f"{name} under {SETTING} in config/data.yaml must be a number of 0 or more")
        out[name] = float(value)
    found = Settings(**out)
    if found.return_weight <= 0 or found.development_year + min(found.caution, found.risk_caution) <= 0:
        raise ConfigError(f"under {SETTING} in config/data.yaml return_weight must be above 0, and so must development_year or both cautions")
    return found


# ---------- the expected result ----------

def expect(s: Strategy, settings: Settings, unseen: bool = True) -> Expected:
    """The return and the risk, each by the formula, added up. Only what the job asks for was picked by."""
    total, spread = dict.fromkeys(PARTS, 0.0), 0.0
    for name, side in s.sides.items():
        picked_by = name == ("risk" if s.claim == LOWER_RISK else "return")
        found = expected(side.development, side.test if unseen else (0.0, 0.0), side.paper if unseen else (0.0, 0.0), side.noise,
                         s.tries if picked_by else 1, s.strength.get(name, 0.0), settings,
                         settings.risk_caution if name == "risk" else settings.caution)
        total = {part: total[part] + found.parts[part] for part in PARTS}
        spread += found.error ** 2
    return Expected(sum(total.values()), math.sqrt(spread), total)


def figure_of(settings: Settings, evaluation, subject) -> float | None:
    """The figure that the list would order a strategy of the evaluator's calibration by, from its development side alone.
    None where a fault, or a missing figure, leaves it no place."""
    record = {"claim": subject.claim, "report": evaluation.as_dict(), "figures": evaluation.figures, "thresholds": evaluation.settings,
              "subject": {"trials": {"total": subject.trials}}}
    if development_findings(record).faults:
        return None
    try:
        return expect(read({"strategy_id": "", "claim": subject.claim}, development_side(record), settings.return_weight), settings).expected
    except ValueError:
        return None


def one_more_year(s: Strategy, settings: Settings) -> float:
    """How far one unseen year usually moves the expected result."""
    moved = 0.0
    for name, side in s.sides.items():
        below = settings.development_year * side.development[0] + side.test[0] + side.paper[0] + (
            settings.risk_caution if name == "risk" else settings.caution)
        moved += side.noise ** 2 * (1 / below + 1) / (below + 1) ** 2
    return math.sqrt(moved)


def beyond(s: Strategy, settings: Settings) -> list[str]:
    """Which of the owner's limits it breaks. A figure that is not known breaks its limit: nothing shows that it keeps it."""
    out = []
    for limit, value, words in ((settings.worst_day, None if s.day is None else -s.day, "worst day"),
                                (settings.worst_fall, s.fall, "worst fall")):
        if limit is not None and (value is None or value > limit):
            out.append(f"{words} {'not known' if value is None else f'{-value:.1%}'}, limit {-limit:.1%}")
    if settings.orders_a_year is not None and (s.orders is None or s.orders > settings.orders_a_year):
        out.append(f"{'orders not known' if s.orders is None else f'{s.orders:.0f} orders a year'}, limit {settings.orders_a_year:g}")
    return out


def ordered(strategies: Sequence[Strategy], settings: Settings) -> list[Row]:
    rows = sorted((Row(s, expect(s, settings)) for s in strategies), key=lambda r: (-r.expected.expected, r.strategy.strategy_id))
    whole = sum(max(r.expected.expected, 0.0) for r in rows)
    for r in rows:
        r.share = max(r.expected.expected, 0.0) / whole if whole else 0.0
    return rows


def trusted(strategies: Sequence[Strategy], settings: Settings) -> tuple[float, float, float, float] | None:
    """(what the unseen years add up to, how much of the forecast came true, the ends of its 90% range).

    Each strategy with unseen years is forecast without them, in units of its own noise. Strategies that share a signal
    rise and fall together, so they count as one: their averages, over the longest stretch among them."""
    seen, families = [s for s in strategies if s.unseen_years > 0], []
    for s in seen:
        mine = [f for f in families if s.signals and f[0] & s.signals]
        families = [f for f in families if f not in mine] + [(s.signals.union(*(f[0] for f in mine)), [s, *(x for f in mine for x in f[1])])]
    size = agreed = 0.0
    for _, members in families:
        told, came, years = [], [], []
        for s in members:
            noise = math.sqrt(sum(side.noise ** 2 for side in s.sides.values()))
            if noise <= 0:
                continue
            told.append(expect(s, settings, unseen=False).expected / noise)
            came.append(sum((side.test[0] * side.test[1] + side.paper[0] * side.paper[1]) / (side.test[0] + side.paper[0])
                            for side in s.sides.values() if side.test[0] + side.paper[0] > 0) / noise)
            years.append(s.unseen_years)
        if told:
            forecast, result = sum(told) / len(told), sum(came) / len(came)
            size += max(years) * forecast ** 2
            agreed += max(years) * forecast * result
    if size <= 0:
        return None
    half = RANGE / math.sqrt(size)
    return size, agreed / size, agreed / size - half, agreed / size + half


def figures_count(trust: tuple[float, float, float, float] | None) -> bool:
    """The stated rule: enough unseen results to tell right forecasts from empty ones, and they came out right."""
    return trust is not None and trust[0] >= ENOUGH and 0 < trust[2] <= 1 <= trust[3]


# ---------- the list ----------

def support(inst: Instance, store: str, cards_only: bool, parallel: int, new_days: bool, cap) -> dict[str, tuple[str, str, float]]:
    """{signal id: (its first near-copy's number, "return" or "risk", expected strength in t a year)}, from the signals that
    were measured on no later day than `cap`: a later one was measured on the sealed years of a strategy with that cap."""
    return by_signal(strengths_alone(inst, store, cards_only, parallel, new_days, through=cap))


def by_signal(entries: Iterable[Entry]) -> dict[str, tuple[str, str, float]]:
    return {card["signal_id"]: (e.signal_id, "return" if family(e.pair.kind) == RETURNS else "risk", e.strength.expected)
            for e in entries for card in e.cards}


def add_support(s: Strategy, signals: Mapping[str, tuple[str, str, float]]) -> None:
    """Signals about returns start the return higher, those about volatility or volume the risk. Near-copies count once."""
    mine = {signals[sid] for sid in s.spec.get("signals") or [] if sid in signals}
    s.signals = frozenset(first for first, _, _ in mine)
    s.strength = {name: together(strength for _, kind, strength in mine if kind == name) for name in s.sides}


def strategy_list(inst: Instance, store: str = "curated", cards_only: bool = False, parallel: int = 1,
                  only: Collection[str] | None = None) -> Listing:
    """cards_only: run nothing. Near-copies and worst days are then not known, and the signals are ranked by their cards.
    only: read these strategies and no others. With cards_only no figure of a strategy rests on another strategy."""
    settings, ledger = settings_of(inst), Ledger(inst.ledger_dir)
    evaluations: dict[str, dict] = {}
    for e in ledger.evaluations():
        if e.get("report") is not None:                          # none where a test stopped with an error: the one before stands
            evaluations[e.get("strategy_id")] = e
    found, unranked, faults, waiting = {}, {}, 0, 0
    for spec in ledger.strategies():
        if spec.get("store") != store or (only is not None and spec["strategy_id"] not in only):
            continue
        sid, evaluation = spec["strategy_id"], evaluations.get(spec["strategy_id"])
        if not evaluation or evaluation.get("checksum") != spec["checksum"]:
            waiting += 1
            continue
        side, held = development_side(evaluation), development_findings(evaluation)
        try:
            test = final_test(ledger, spec, evaluation)
            if held.faults or test and test["faults"]:
                faults += 1
                continue
            if held.stopped:
                raise ValueError(f"the machine stopped its evaluation, so evaluate it again: research evaluate --strategy {sid} --no-holdout")
            s = read(spec, side, settings.return_weight)
            s.weaknesses, s.missing = held.words, held.missing
            s.whole_day = (evaluation.get("whole_day") or {}).get("development") or {}
            add_test(s, side, test, settings.return_weight)
            found[sid] = s
        except (ValueError, KeyError, TypeError) as e:
            unranked[sid] = str(e) if isinstance(e, ValueError) else "its record lacks a figure"
    signals, safe = {}, True
    if found:
        ours = {c["signal_id"] for c in ledger.signals() if c.get("store") == store}
        safe = new_days_are_safe([row for row in ledger.new_days() if row["signal_id"] in ours], evaluation_config(inst, store)[1])
        signals = {cap: support(inst, store, cards_only, parallel, safe, cap) for cap in {s.spec["seen_through"] for s in found.values()}}
    runs, failed = {}, {}
    if found and not cards_only:
        runs, failed = _replay(inst, ledger, {sid: s.spec for sid, s in found.items()}, store, True, holdings_and_worst_day, parallel)
    for sid, s in found.items():
        add_support(s, signals[s.spec["seen_through"]])
        if sid in runs:
            s.day = runs[sid][1]
    paper_out = {}
    for account in (a for some in accounts(ledger, only) for a in some):
        sid = account.spec["strategy_id"] if isinstance(account, Account) else account.strategy_id
        if sid not in found:
            continue
        try:
            if not isinstance(account, Account):
                paper_out[sid] = account.text
            else:
                add_paper(found[sid], account, development_side(evaluations[sid]), settings.return_weight)
        except (ValueError, KeyError, TypeError) as e:
            paper_out[sid] = str(e) if isinstance(e, ValueError) else "its paper record lacks a figure"
    return listed(store, list(found.values()), settings, {sid: run[0] for sid, run in runs.items()}, unranked=unranked,
                  faults=faults, waiting=waiting, failed=failed, replayed=not cards_only, paper_out=paper_out, new_days=safe)


def listed(store: str, strategies: Sequence[Strategy], settings: Settings, holdings: Mapping, **more) -> Listing:
    apart = [(s, why) for s in strategies if (why := beyond(s, settings))]
    out = {s.strategy_id for s, _ in apart}
    jobs, single = {}, []
    for claim in CLAIMS:
        mine = {s.strategy_id: s for s in strategies if s.claim == claim and s.strategy_id not in out}
        groups = [ids for ids, _ in _groups({sid: holdings[sid] for sid in mine if sid in holdings}, True, HOLDING_OVERLAP)]
        ones = [as_one([mine[sid] for sid in ids]) for ids in [*groups, *([sid] for sid in mine if sid not in holdings)]]
        single += ones
        if ones:
            jobs[claim] = ordered(ones, settings)
    closed = sum(s.test == "not opened" for s in strategies if s.strategy_id not in out)
    return Listing(store=store, settings=settings, jobs=jobs, apart=apart, closed=closed, trust=trusted(single, settings), **more)


# ---------- the page ----------

def _points(x: float) -> str:
    return f"{x * 100:+.1f}"


def _stretch(years: float) -> str:
    return f"{years:.1f} years" if years >= 1 else f"{years * 12:.0f} months"


def _head(r: Listing) -> Iterator[str]:
    placed = sum(len(rows) for rows in r.jobs.values())
    count = sum(1 + len(row.strategy.copies) for rows in r.jobs.values() for row in rows)
    yield (f"Strategies of the {r.store} store by what is expected of them from here: {count} without a fault, {placed} with "
           "near-copies counted once. For you only: no agent sees this list, and it decides nothing.")
    yield ""
    if figures_count(r.trust):
        size, slope, low, high = r.trust
        yield (f"The figures may be read as what they say. On the unseen years so far the strategies did {slope:.1f} times what this list "
               f"forecast without them (90% range {low:.1f} to {high:.1f}).")
    else:
        yield "ONLY THE ORDER IS TO BE TRUSTED, not the figures: too little is known of what happens to such strategies later."
        if r.trust is None:
            yield "  Nothing unseen has been counted yet."
        elif r.trust[0] < ENOUGH:
            years = sum(row.strategy.unseen_years for rows in r.jobs.values() for row in rows)
            yield (f"  The unseen years so far, {_stretch(years)} over all strategies, hold {r.trust[0] / ENOUGH:.0%} of what it takes to tell "
                   "right forecasts from empty ones.")
        else:
            _, slope, low, high = r.trust
            yield (f"  On the unseen years so far the strategies did {slope:.1f} times what this list forecast without them (90% range "
                   f"{low:.1f} to {high:.1f}), which does not bear the figures out.")
        yield ("  The rule: the figures count once the unseen years would show right forecasts in 8 of 10 cases, and do show them, with "
               "strategies that share a signal counted as one.")
    yield ""
    yield ("Each figure is a yearly return beyond the comparison of the job, after costs, in percentage points. The range says where the "
           "true one lies 9 times in 10, if the settings are right. The parts on the line below a figure add up to it:")
    s = r.settings
    yield (f"  development   the weakest of its results there: as built, at dearer costs, filled one bar late, and the median of its nearby "
           f"settings; a year of it counts {s.development_year:g} of an unseen one")
    yield "  picked        taken off, because the best of many tries looks good by luck"
    yield "  its signals   the start they give it before its own years count"
    yield "  final test, paper   what came later, once it may be read"
    if any(claim in RISK_APART for claim in r.jobs):
        yield (f"For return and lower risk the figure holds what the strategy's swings are worth: smaller ones than the mix's are worth "
               f"some return, larger ones cost some. Return counts {s.return_weight:g} times as much as risk.")
    yield ("Weaknesses are what the checks before the final test held against a strategy. Those that say something of its result count in the "
           "figure through the weakest result. Unseen years too short to show an edge take nothing off.")
    yield ""


def _why(s: Strategy, e: Expected) -> str:
    names = {"development": "development", "picked": "picked", "support": "its signals", "test": "final test", "paper": "paper"}
    shown = [f"{names[p]} {_points(e.parts[p])}" for p in PARTS if p not in ("test", "paper") or e.parts[p]]
    return "From " + ", ".join(shown) + "."


def _listed(words: Sequence[str]) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def _change(s: Strategy, settings: Settings) -> str:
    move = f"a year of it usually moves the figure by {one_more_year(s, settings) * 100:.1f} points"
    if s.unseen_years <= 0:
        return f"nothing unseen yet: {move}"
    return f"more unseen days, of which it has {_stretch(s.unseen_years)}: {move}"


def _whole_day(s: Strategy) -> str:
    """A five-minute strategy beside its average holding spread over the whole day. It is no part of the figure or the order."""
    if not s.whole_day:
        return "Beside its holding spread over the whole day: its evaluation is older than this comparison"
    said = [f"{_points(found['annual_edge'])} a year beyond it {what}, {_points(found['time_of_day_brought'])} of that from its choice of the time of day"
            for name, what in SPREADS.items() if (found := s.whole_day.get(name))]
    return f"Beside its holding spread over the whole day, on development and not counted: {'; '.join(said)}"


def _strategy(place: int, row: Row, settings: Settings) -> Iterator[str]:
    s, e = row.strategy, row.expected
    main = s.sides["return"]
    yield (f"{place:4d}.  {_points(e.expected)} a year (range {_points(e.low)} to {_points(e.high)})  {s.strategy_id}  | "
           f"{_line(s.spec.get('title'))}")
    yield f"         {_why(s, e)}"
    paper = _stretch(main.paper[0]) if main.paper[0] else "none"
    test = (_stretch(main.test[0]) + (f" ({s.test})" if s.copies else "")) if main.test[0] else s.test
    yield f"         Years: {main.development[0]:.1f} on development, final test {test}, paper {paper}."
    if main.test[0]:
        swings = f"; its swings there were worth {_points(s.sides['risk'].test[1])}" if "risk" in s.sides and s.sides["risk"].test[0] else ""
        yield f"         Final test: {_points(main.test[1])} {BEYOND[s.claim]}, over {_stretch(main.test[0])}{swings}."
    yield f"         Weaknesses: {', '.join(s.weaknesses) or 'none'}."
    if s.missing:
        yield (f"         An older evaluation stopped before {_listed([GATE_WORDS[g] for g in s.missing])}, so more may count against it. A new one "
               f"adds that, and ends a paper account that follows it: research evaluate --strategy {s.strategy_id} --no-holdout")
    lowest = None if s.copies else min(s.versions, key=s.versions.get)
    words = {**{name: name for name in s.versions}, NEAR: f"the median of {s.settings} nearby settings"}
    rest = [f"{_points(v)} {words[name]}" for name, v in s.versions.items() if name != lowest]
    if s.copies:                                  # each copy counts by its own weakest result, which need not be the same version
        weakest = main.development[1] + (s.sides["risk"].development[1] if s.claim == LOWER_RISK else 0)
        text = f"Development: {_points(weakest)} a year, the average of each copy's weakest result; averages of the copies: {', '.join(rest)}"
    else:
        text = f"Development: {_points(s.versions[lowest])} a year {words[lowest]}" + (f", the weakest result; {', '.join(rest)}" if rest else "")
    if gone := [name for name in (DEAR, LATE, NEAR) if name not in s.versions]:
        text += f". Not known: {', '.join(gone)}"
    if s.claim == LOWER_RISK:
        text += ". Each holds what its swings beside the mix's are worth"
        text += " (counted as 0 where an older record does not hold them)" if s.older else ""
    elif "risk" in s.sides:
        text += f". Its swings beside the mix's are worth {_points(s.sides['risk'].development[1])}"
        text += " (counted as 0 where an older record does not hold them)" if s.older else ""
    yield f"         {text}."
    day = "not known" if s.day is None else f"{s.day:.1%}"
    fall = "not known" if s.fall is None else f"{-s.fall:.1%}"
    trades = "how much it trades is not known" if s.orders is None or s.turnover is None else (
        f"{s.orders:.0f} orders a year, {s.turnover:.1f} times the account traded")
    yield f"         Worst fall {fall}, worst day {day}; {trades}."
    for each in (s, *s.copies) if s.spec.get("interval") == "5m" else ():
        yield f"         {f'{each.strategy_id}: ' if s.copies else ''}{_whole_day(each)}."
    yield f"         What would change it most: {_change(s, settings)}."
    if s.copies:
        yield f"         Counted once with its near-copies, by their average: {', '.join(c.strategy_id for c in s.copies)}."
    yield f"         Share of the money, were it split by expected result: {row.share:.0%}."


def _left_out(r: Listing) -> str:
    return ", ".join(f"{n} {words}" for n, words in ((r.faults, "with a fault"), (r.waiting, "without an evaluation")) if n)


def report(r: Listing) -> Iterator[str]:
    if not r.jobs and not r.apart and not r.unranked:
        yield f"No strategy of the {r.store} store can be ranked{f': {left}' if (left := _left_out(r)) else ''}."
        return
    yield from _head(r)
    for claim, rows in r.jobs.items():
        yield JOBS[claim]
        for place, row in enumerate(rows, 1):
            yield from _strategy(place, row, r.settings)
        yield ""
    if r.jobs:
        yield ("The shares only illustrate how far apart the strategies stand. They are not advice: they know nothing of how the "
               "strategies move together.")
    if r.apart:
        yield "Beyond a limit of yours, so not ranked:"
        yield from (f"  {s.strategy_id}  {'; '.join(why)}  | {_line(s.spec.get('title'))}" for s, why in r.apart)
    if r.unranked:
        yield "Without a fault, but not ranked:"
        yield from (f"  {sid}: {_line(why)}" for sid, why in sorted(r.unranked.items()))
    if left := _left_out(r):
        yield f"Not listed: {left}."
    if r.closed:
        yield f"The final tests of {r.closed} of the listed strategies are not opened. Nothing of those years was read."
    if not r.new_days:
        yield ("The signals' new days (research signals new-days) are left out: without a holdout_last_day in config/evaluation.yaml that "
               "lies before them, they may fall inside a final test still to come.")
    if r.paper_out:
        yield "Paper accounts left out:"
        yield from (f"  {sid}: {_line(why)}" for sid, why in sorted(r.paper_out.items()))
    if not r.replayed:
        yield "Nothing was run again: near-copies and worst days are not known."
    elif r.failed:
        yield "Could not be run again, so near-copies among them may be missed and their worst day is not known:"
        yield from (f"  {sid}: {_line(why)}" for sid, why in sorted(r.failed.items()))
