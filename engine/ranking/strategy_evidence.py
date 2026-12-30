"""What the record says of each strategy: its development result, its weaknesses, its final test where that was opened, and
its paper account.

THE DEVELOPMENT RESULT is the weakest of up to four, the same for every strategy: as built, at the dearer costs, filled one
bar late, and the median of its nearby settings. An older evaluation can lack some of them: then it is the weakest of
those on record, and `missing` says so.

THE SEALED YEARS. The days after a strategy's cap are held back for its final test. They are read here in one place only,
`final_test`, and only once the ledger holds the release of that very strategy's test. Until then `development_side`
gives what comes from the days up to the cap, and nothing else of an evaluation counts: not its verdict, which a test
decides, and not its last gate. The strategies are run again only on their run's own capped copy (engine/similar.py).
Their signals are ranked beside those that were measured on no later day than the strategy's cap, and their new days
count only where `new_days_are_safe`.

What is measured is what the evaluator compares for the job (engine/gates), as a yearly return, but for lower risk:

    return            the return over the fixed mix at the strategy's own average holdings
    lower risk        the yearly log growth over that mix's (`growth_over`), where the evaluator compares compounded
                      yearly returns; what its smaller swings are worth is the risk's part
    steady growth     how much steadier than the harder of the two mixes, times the strategy's own yearly volatility
    falling markets   the growth over the fixed mix in the declines, spread over all years. Unseen days count by the
                      declines in them: a stretch without one says nothing about it

For return and lower risk, what the strategy's swings are worth beside the mix's comes on top (strategy_model.worth). The
other two already hold their risk.
"""
from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from ..evaluation import NO_TESTS
from ..gates import FALLING, GATES, LOWER_RISK, NOT_FINISHED, RETURN, STEADY, Reading, claim_of
from ..gates import read as findings
from ..gates.declines import decline_days
from ..gates.findings import NO_TESTS_LEFT
from ..gates.tested import faults, read_verdict
from ..ledger import Ledger
from ..paper import FAIR_MIX, Account
from ..paper_page import growth
from ..util import parse_date
from .strategy_model import RANGE, worth

YEAR = 252
NONE = (0.0, 0.0)                # no years, no result
RISK_APART = (RETURN, LOWER_RISK)                # jobs whose measure leaves the risk out
BUILT, DEAR, LATE, NEAR = "as built", "at the dearer costs", "filled one bar late", "median of its nearby settings"


@dataclass(frozen=True)
class Side:
    """The return or the risk of one strategy. Stretches are (years, yearly result)."""
    noise: float                 # how far one year's result lies from the next
    development: tuple[float, float]
    test: tuple[float, float] = NONE
    paper: tuple[float, float] = NONE

    def __post_init__(self):
        if not all(math.isfinite(x) for x in (self.noise, *self.development, *self.test, *self.paper)):
            raise ValueError("a figure of the evaluation is missing")


@dataclass
class Strategy:
    spec: dict
    claim: str
    sides: dict[str, Side]       # "return", and "risk" where it is judged apart
    submitted: float             # the development result of the settings that were handed in
    versions: dict[str, float]   # what `development` is the weakest of: BUILT, DEAR, LATE and NEAR, where they are on record
    settings: int                # how many nearby settings are on record
    tries: float
    weaknesses: list[str] = field(default_factory=list)           # in a few words each
    missing: tuple[str, ...] = ()                                 # the gates that an older evaluation never reached
    fall: float | None = None    # the worst on every day that may be read
    day: float | None = None
    orders: float | None = None  # a year
    turnover: float | None = None                # times the account, a year
    test: str = "not opened"
    strength: dict[str, float] = field(default_factory=dict)      # of its signals together, for each side
    signals: frozenset = frozenset()             # their places among the ranked signals, near-copies as one
    copies: list["Strategy"] = field(default_factory=list)
    older: bool = False          # an evaluation from before `figures` holds no swings: what they are worth counts as 0
    whole_day: dict = field(default_factory=dict)                 # five-minute bars: development beside its holding spread over the day; not counted

    @property
    def strategy_id(self) -> str:
        return self.spec["strategy_id"]

    @property
    def unseen_years(self) -> float:
        return max(s.test[0] + s.paper[0] for s in self.sides.values())


# ---------- the sealed years ----------

def development_side(evaluation: Mapping) -> dict:
    """What an evaluation says of the days up to the cap. Whatever a final test left in it is not passed on."""
    gates = [g for g in (evaluation.get("report") or {}).get("gates") or [] if g["name"] in GATES[:-1]]
    return {"gates": {g["name"]: g for g in gates}, "figures": (evaluation.get("figures") or {}).get("development"),
            "tries": ((evaluation.get("subject") or {}).get("trials") or {}).get("total"),
            "bars_per_year": (evaluation.get("thresholds") or {}).get("bars_per_year", YEAR),
            "dear": ((evaluation.get("thresholds") or {}).get("stress") or {}).get("cost_pass_multiple", 2)}


def development_findings(evaluation: Mapping) -> Reading:
    """The faults and weaknesses of the days up to the cap. The last gate is not looked at, but where the record says beside
    it that the family had no test left, for then none was run."""
    report = evaluation.get("report") or {}
    if not report.get("gates"):                                  # turned down before any gate ran
        return findings(evaluation)
    none_left = evaluation.get("failure_category") == NO_TESTS or any(w["check"] == NO_TESTS_LEFT for w in evaluation.get("weaknesses") or [])
    gates = [g for g in report["gates"] if g["name"] != GATES[-1] or none_left]
    return findings({"claim": claim_of(evaluation), "thresholds": evaluation.get("thresholds"),
                     "report": {"gates": gates, **{k: report[k] for k in ("settings", "stopped") if k in report}}})


def final_test(ledger: Ledger, spec: Mapping, evaluation: Mapping) -> dict | None:
    """What the final test said: None until the ledger records the release of this strategy's test. Raises ValueError where
    an older record lacks the figure of its job, so that an opened test never passes for one that is not opened."""
    release = ledger.holdout_release(spec["checksum"])
    if (release is None or release.get("strategy_id") != spec["strategy_id"]
            or evaluation.get("checksum") != spec["checksum"]):
        return None
    if found := faults(evaluation):
        return {"figures": None, "bars": None, "faults": found}
    gate = next((g for g in (evaluation.get("report") or {}).get("gates") or [] if g["name"] == GATES[-1]), {})
    figures = _older_test(claim_of(spec), gate) if evaluation.get("figures") is None else evaluation["figures"].get("holdout")
    return {"figures": figures, "bars": (gate.get("numbers") or {}).get("bars"), "faults": [],
            "stopped": read_verdict(evaluation)[0] == NOT_FINISHED}


def _older_test(claim: str, gate: Mapping) -> dict:
    """The figures of a final test in an evaluation from before `figures` was kept (engine/gates, up to 23 December 2026).

    Its one check held the return over the fixed mix: the mean daily difference to a mix at the average holdings of
    development, times the days of a year. That is `annual_edge` of today's figures, to the last digit, and so is the
    worst fall. The swings are not there, for development neither, so nothing is counted for the risk. What that leaves
    out is `worth` of them: with a mix that earns 8% a year and swings a fifth smaller or larger than the mix's, 0.8
    points a year."""
    found = next((c.get("numbers") or {} for c in gate.get("checks") or [] if c["name"] == "edge_t"), {})
    numbers = gate.get("numbers") or {}
    if claim != RETURN or found.get("annual_edge") is None or not numbers.get("bars"):
        raise ValueError("its final test was opened, but its older record does not hold the figure for this job")
    return {"difference": {"annual_edge": found["annual_edge"], "edge_t": found.get("t"), "downside_swings": None, "downside_t": None},
            "strategy": {"worst_fall": numbers.get("max_drawdown")}}


def new_days_are_safe(rows: Sequence[Mapping], last_day) -> bool:
    """Whether what `research signals new-days` kept of the signals lies after every final test still to come. Without
    `holdout_last_day` a test runs to the store's last day, those days among them. A row of a signal that could not be
    measured holds no day and no result, so it says nothing against it and is passed over."""
    first_days = [parse_date(row["first_day"]) for row in rows if row.get("first_day") is not None]
    return not first_days or (last_day is not None and not isinstance(last_day, int) and min(first_days) > parse_date(last_day))


# ---------- figures of an evaluation ----------

def _over(value, t) -> float:
    """The standard error behind a value and its t."""
    return abs(value / t) if t else math.nan


def growth_over(own: float | None, mix: float | None) -> float:
    """The yearly log growth of a strategy over its mix's, from their compounded yearly returns: the sum of the daily ones
    over the years. Lower risk is measured in it on every path. A compounded year is none for the paper account, whose
    first days it would raise to a full year."""
    if own is None or mix is None:
        raise ValueError("its record lacks the yearly return of the strategy or of its mix, so its growth over the mix is not known")
    if min(own, mix) <= -1:
        raise ValueError("its account or the mix's lost everything (-100% or less), which leaves no growth to compare")
    return math.log1p(own) - math.log1p(mix)


def _main(claim: str, found: Mapping, years: float, volatility: float | None) -> tuple[float, float]:
    """(yearly result, its standard error) of one stretch, by the job's own measure."""
    d = found["difference"]
    if claim == LOWER_RISK:
        own, mix = ((found.get(k) or {}).get("yearly_return") for k in ("strategy", "fixed_mix"))
        growth_ = growth_over(own, mix)
        low, high = (growth_over(mix + end, mix) for end in d["yearly_return_range_90"])
        return growth_, (high - low) / 2 / RANGE
    if claim == STEADY:
        gain, t = min((found["steady"][k], found["steady"][f"{k}_t"]) for k in ("over_mix", "over_plain"))
        return gain * volatility, _over(gain, t) * volatility
    if claim == FALLING:
        gain, t = found["declines"]["beyond_mix"], found["declines"]["beyond_mix_t"]
        return gain / years, _over(gain, t) / years
    return d["annual_edge"], _over(d["annual_edge"], d["edge_t"])


def _risk(found: Mapping, mix_return: float, weight: float) -> tuple[float, float]:
    """(what the swings beside the mix's are worth a year, its standard error). Every stretch is priced at the mix's
    yearly return on development, so that a good or bad year of the market does not pass for a calmer strategy."""
    change, t = found["difference"]["downside_swings"], found["difference"]["downside_t"]
    if change is None or not t or change <= -1 or mix_return <= 0:
        return NONE
    error = _over(math.log1p(change), t)
    return worth(change, mix_return, weight), mix_return * (1 + change) ** (1 / weight) / weight * error


def _at_settings(claim: str, rows: Sequence[Mapping], years: float, volatility: float | None,
                 mix_return: float) -> list[tuple[float, float | None] | None]:
    """(result, change of the swings or None) of each row of the stress checks, and None for a run that broke off. For lower
    risk they record the difference in yearly return alone, which is set on the mix of the submitted settings, whose own
    mix is much the same."""
    out = []
    for row in rows:
        if claim == STEADY and row.get("over_mix") is not None and row.get("over_plain") is not None:
            out.append((min(row["over_mix"], row["over_plain"]) * volatility, None))
        elif claim == FALLING and row.get("beyond_mix") is not None:
            out.append((row["beyond_mix"] / years, None))
        elif claim == LOWER_RISK and row.get("return_difference") is not None:
            out.append((growth_over(mix_return + row["return_difference"], mix_return), row.get("downside_change")))
        elif claim == RETURN and row.get("annual_edge") is not None:
            out.append((row["annual_edge"], None))
        else:
            out.append(None)
    return out


def _median(found: Sequence[tuple[float, float] | None], known: Sequence[tuple[float, float]]) -> tuple[float, float]:
    """The (return, risk) in the middle, by their sum; of an even number the average of the two in the middle. A setting that
    broke off earned nothing at best, and is put no higher than the weakest that is known."""
    lowest = min([(0.0, 0.0), *(x for x in found if x is not None), *known], key=sum)
    row = sorted((lowest if x is None else x for x in found), key=sum)
    middle = row[(len(row) - 1) // 2:len(row) // 2 + 1]
    return tuple(statistics.fmean(part) for part in zip(*middle))


def _near_backtest(claim: str, development: Mapping, base: float) -> list[tuple[float, float | None]]:
    """The settings of the developer's backtest, where no evaluation holds them. It keeps their plain returns only, so
    each is set `base` and how far its return, or for steady growth its steadiness, lies from the submitted one's."""
    full = development.get("full_period") or {}
    name, times = ("sharpe", full.get("annualised_volatility")) if claim == STEADY else ("annualised_return", 1.0)
    if claim == FALLING or full.get(name) is None or times is None:
        return []
    found = [row["stats"][name] for row in development.get("nearby_parameters") or []
             if "breach" not in row and (row.get("stats") or {}).get(name) is not None]
    return [(base + (growth_over(x, full[name]) if claim == LOWER_RISK else (x - full[name]) * times), None) for x in found]


def _checks(side: Mapping, name: str, rows: str) -> list[dict]:
    checks = (side["gates"].get("stress") or {}).get("checks") or []
    return [r for c in checks if c["name"] == name for r in (c.get("numbers") or {}).get(rows) or []]


def _late(side: Mapping) -> list[Mapping]:
    """The run filled one bar late: the check's own figures, or on five-minute bars the first of its delays."""
    found = [c.get("numbers") or {} for c in (side["gates"].get("stress") or {}).get("checks") or [] if c["name"] == "late_fills"]
    return [row for numbers in found for row in numbers.get("delays", [numbers])][:1]


def tries_of(spec: Mapping) -> int:
    """What the spec says was tried: by its session, and by those that found its signals."""
    trials = spec.get("trials") or {}
    behind = [b.get("trials", 0) for b in (trials.get("signals") or {}).values() if b]
    return max(1, int((trials.get("run") or {}).get("trials") or 0) + sum(behind))


def read(spec: dict, side: Mapping, weight: float) -> Strategy:
    """A strategy from its development side alone. Raises ValueError where a figure its job needs is not there."""
    claim, found, development = claim_of(spec), side["figures"], spec.get("development") or {}
    older = found is None
    full = development.get("full_period") or {}
    try:
        numbers = (side["gates"].get("audit") or {}).get("numbers") or {}
        edge = numbers.get("edge") or {}
        years = (numbers.get("bars") or edge.get("returns") or development["bars"]) / side["bars_per_year"]
        if found is None and claim == RETURN:                    # before evaluations held the figures of every job
            found = {"difference": {"annual_edge": edge["annual_edge"], "edge_t": edge["t"], "downside_swings": None, "downside_t": None}}
        volatility = full.get("annualised_volatility")
        base, error = _main(claim, found, years, volatility)
        mix_return = (found.get("fixed_mix") or {}).get("yearly_return") or 0.0
        calm, off = _risk(found, mix_return, weight) if claim in RISK_APART else NONE

        def at(rows):
            """(return, risk) of each run. One that kept no figure of its swings has those of the strategy as built."""
            return [x and (x[0], calm if x[1] is None else worth(x[1], mix_return, weight)) for x in rows]

        def stressed(rows):
            return at(_at_settings(claim, rows, years, volatility, mix_return))

        near = [r for r in _checks(side, "nearby_parameters", "neighbours") if r.get("permitted")]
        near = stressed(near) if "stress" in side["gates"] else at(_near_backtest(claim, development, base))
        versions = {BUILT: (base, calm)}
        for name, rows in ((DEAR, stressed(r for r in _checks(side, "costs", "runs") if r.get("multiple") == side.get("dear", 2))),
                           (LATE, stressed(_late(side)))):
            if rows and rows[0] is not None:
                versions[name] = rows[0]
        if near:
            versions[NEAR] = _median(near, list(versions.values()))
        weakest = min(versions.values(), key=sum)
        sides = {"return": Side(error * math.sqrt(years), (years, weakest[0]))}
        if claim in RISK_APART:
            sides["risk"] = Side(off * math.sqrt(years), (years, weakest[1]))
    except (KeyError, TypeError, IndexError, ZeroDivisionError) as e:
        raise ValueError("its record lacks the figures its job is measured by") from e
    # what the swings are worth is the same in every version of a return strategy, and said apart
    shown = {name: sum(x) if claim == LOWER_RISK else x[0] for name, x in versions.items()}
    return Strategy(spec, claim, sides, base, shown, len(near), side.get("tries") or tries_of(spec),
                    fall=(found.get("strategy") or {}).get("worst_fall", full.get("max_drawdown")),
                    orders=None if full.get("orders") is None else full["orders"] / years,
                    turnover=None if full.get("turnover") is None else full["turnover"] / years, older=older)


def add_test(s: Strategy, side: Mapping, test: Mapping | None, weight: float) -> None:
    """Count the final test, once it may be read (`final_test`)."""
    if test is None:
        return
    s.test = "opened"
    found, bars = test["figures"], test["bars"]
    if not found or not bars:
        s.test = "opened, but the machine stopped it" if test.get("stopped") else "opened, without a result"
        return
    years, development = bars / side["bars_per_year"], side["figures"] or {}
    if s.claim == FALLING:
        # as many years as development had for so many days of decline
        years *= (found["declines"]["days_in_declines"] or 0.0) / development["declines"]["days_in_declines"]
    if years <= 0 or (s.claim == STEADY and found["steady"]["over_mix"] is None):
        s.test = "opened, too short for this job to say anything"
    else:
        full = (s.spec.get("development") or {}).get("full_period") or {}
        try:
            result = _main(s.claim, found, years, full.get("annualised_volatility"))[0]
        except ValueError as e:                                  # not left out: a test that lost everything must not go unseen
            raise ValueError(f"in its final test, {e}") from e
        s.sides["return"] = _with(s.sides["return"], test=(years, result))
    if "risk" in s.sides and found["difference"]["downside_swings"] is not None:
        mix_return = (development.get("fixed_mix") or {}).get("yearly_return") or 0.0
        s.sides["risk"] = _with(s.sides["risk"], test=(years, worth(found["difference"]["downside_swings"], mix_return, weight)))
    s.fall = max(s.fall or 0.0, found["strategy"]["worst_fall"] or 0.0)


def _with(side: Side, **stretch) -> Side:
    return Side(**{**side.__dict__, **stretch})


# ---------- the paper account ----------

def _swings(returns: np.ndarray) -> float:
    return math.sqrt(float((np.minimum(returns, 0.0) ** 2).mean()))


def add_paper(s: Strategy, account: Account, side: Mapping, weight: float) -> None:
    """Count every recorded day of one paper account, against the fixed mix it is followed beside. A steady-growth
    strategy is set against that mix only: the account follows no plain mix."""
    days = account.record.days
    if not days:
        return
    cash = account.record.account["simulator"]["starting_cash"]
    entries = [d["comparisons"].get(FAIR_MIX) for d in days]
    if any(e is None for e in entries):
        raise ValueError("its paper record has no fixed mix beside it")
    own, mix = (growth(e, cash)[0] - 1 for e in (days, entries))
    if s.claim == LOWER_RISK:
        growth_over(own.min(), mix.min())                        # raises where a day lost everything
    years, development = len(days) / side["bars_per_year"], side["figures"] or {}
    if s.claim == RETURN:
        result = (own - mix).sum() / years
    elif s.claim == STEADY:
        rate = np.array([d["cash_return"] for d in days])
        size = mix.std() and own.std() / mix.std()               # the mix at the strategy's own volatility
        result = ((own - rate) - size * (mix - rate)).sum() / years
    else:
        ahead = np.log1p(own) - np.log1p(mix)
        if s.claim == FALLING:
            limits = account.evaluation["thresholds"][FALLING]
            market = growth([d["comparisons"]["buy_and_hold"] for d in days], cash)[0] - 1
            inside = decline_days(market[None], limits["min_fall"], limits["rise_to_end"])[0] > 0
            years, ahead = years * inside.mean() / development["declines"]["days_in_declines"], ahead[inside]
        result = ahead.sum() / years if years else 0.0
    if years:
        s.sides["return"] = _with(s.sides["return"], paper=_joined(s.sides["return"].paper, (years, float(result))))
    if "risk" in s.sides and (beside := _swings(mix)) > 0:
        mix_return = (development.get("fixed_mix") or {}).get("yearly_return") or 0.0
        calm = worth(_swings(own) / beside - 1, mix_return, weight)
        s.sides["risk"] = _with(s.sides["risk"], paper=_joined(s.sides["risk"].paper, (len(days) / side["bars_per_year"], calm)))
    path = np.concatenate([[1.0], np.cumprod(1 + own)])
    s.fall = max(s.fall or 0.0, float(np.max(1 - path / np.maximum.accumulate(path))))
    if s.day is not None:
        s.day = min(s.day, float(own.min()))


def _joined(*stretches: tuple[float, float]) -> tuple[float, float]:
    """Stretches as one: every year counts the same."""
    years = sum(y for y, _ in stretches)
    return (years, sum(y * r for y, r in stretches) / years) if years else NONE


# ---------- near-copies ----------

def as_one(members: Sequence[Strategy]) -> Strategy:
    """Near-copies as one strategy under the name of the first: the average of what each shows, never the best, and the
    largest number of tries. Their unseen days are much the same days, so those are averaged too and not added up."""
    if len(members) == 1:
        return members[0]

    def middle(values):
        known = [v for v in values if v is not None]
        return statistics.fmean(known) if known else None

    sides = {}
    for name in members[0].sides:
        some = [m.sides[name] for m in members]
        sides[name] = Side(middle(x.noise for x in some), *(
            (middle(y for y, _ in have), _joined(*have)[1]) if (have := [st for x in some if (st := getattr(x, part))[0] > 0]) else NONE
            for part in ("development", "test", "paper")))
    first, opened = members[0], [m for m in members if m.test != "not opened"]
    versions = {name: middle(m.versions.get(name) for m in members) for name in (BUILT, DEAR, LATE, NEAR) if any(name in m.versions for m in members)}
    return Strategy(first.spec, first.claim, sides, middle(m.submitted for m in members), versions, sum(m.settings for m in members),
                    max(m.tries for m in members), list(dict.fromkeys(w for m in members for w in m.weaknesses)),
                    tuple(dict.fromkeys(g for m in members for g in m.missing)),
                    max((m.fall for m in members if m.fall is not None), default=None),
                    min((m.day for m in members if m.day is not None), default=None),
                    middle(m.orders for m in members), middle(m.turnover for m in members),
                    f"{opened[0].test} for {', '.join(m.strategy_id for m in opened)} only" if opened else "not opened",
                    {name: middle(m.strength.get(name) for m in members) for name in first.strength},
                    frozenset().union(*(m.signals for m in members)), list(members[1:]), any(m.older for m in members),
                    first.whole_day)
