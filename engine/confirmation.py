"""Whether a registered signal is confirmed on the bars its finder never saw.

A store that holds bars back from finders (`finder_unseen_bars` above 0 in config/research.yaml)
measures each signal on those bars when it is registered: the card's `unseen` block (see
docs/measurements.md, "The unseen stretch"). The signal is **confirmed** when that block has
measurements and the 90% range of its result there lies wholly on the same side of zero as the
rank correlation on the finder's own bars. Otherwise it is **unconfirmed**, for one of three
reasons: the range includes zero, it lies on the opposite side, or the measurement is
unavailable.

Which range depends on when the card was judged. The `judged` block beside the measurements holds
the range of the rule it was judged by (engine/heldback.py): rule 2 for returns, rule 3 for
volatility and volume. A card registered before that block existed has none, and
keeps the range of its ordinary measurement and so its status, until the owner re-checks it
(engine/recheck.py): the latest re-check, kept beside the card, then decides. A signal that ranks a
group of funds has no such block either: its own range (engine/groups.py) is the rule for it.

Volatility and volume mostly go on as they were, so a signal of either is judged by rule 3 on what it
says beyond the baseline (`baseline.partial_rank_correlation`), on the side of the finder's own. A card
judged by an earlier rule was judged on its plain rank correlation and keeps its status until re-checked.

That is a claim about **order**, the default. A signal tested under `"claim": "payoff"` is judged by
the same rule on the statistic it claimed and no other: the mean outcome where it is high minus the
mean where it is low (`high_low`, engine/payoff.py). The claim is part of the outcome, fixed at the
test.

A signal whose idea came from a web page has a `discount` in its `unseen` block when the page can have seen
some of those bars (engine/sources.py). Whichever range decides is then moved towards zero by that many
standard errors first, for every claim and kind of signal and for a re-check too.

`confirmation` derives the status from the card alone. `register_signal` records its result on
the card; a card registered before the status existed gets it from the same function, so no
card is rewritten.

In a store that holds nothing back there is no confirmation, and every registered signal can be
used. In one that does, a strategy may read confirmed signals only: `check_constraints`,
`run_research_backtest` and `submit_strategy` refuse any other, and the evaluation rejects it
with the failure category UNCONFIRMED_SIGNAL.

With `strategy_signals: strength` in config/research.yaml it may also read a signal whose expected
strength reaches `least_strength`. The strengths are worked out once when a developer's session starts
(engine/ranking/for_sessions.py) and kept in its record as `signal_rule`. A submitted strategy keeps its
signals' part of that rule, with the status each one then had, and is judged by it ever after. `usable`
decides in every place, by whichever rule it is given.

What an agent is shown is the status and the reason's fixed phrase, never a number: a finder
sees neither (it must not learn how its signals did there), the evaluator sees both, and the
developer sees both beside the `unseen` block it is shown in full anyway.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

from .outcomes import group_of

CONFIRMED, UNCONFIRMED = "confirmed", "unconfirmed"
RANGE_INCLUDES_ZERO = "range includes zero"
OPPOSITE_SIGN = "opposite sign"
UNAVAILABLE = "measurement unavailable"
DISCOUNTED = "range includes zero once discounted for the years its web source had seen"
REASONS = (RANGE_INCLUDES_ZERO, OPPOSITE_SIGN, UNAVAILABLE, DISCOUNTED)
# not a measurement's result: the held-back measurement ends after the cap of the run (or the
# strategy) asking, so it is not looked at there
LATER_CAP = "its held-back measurement lies after this run's cap"
UNCONFIRMED_SIGNAL = "unconfirmed_signal"       # the evaluation's failure category
ADDED = "baseline.partial_rank_correlation"     # what rule 3 judges: a signal of volatility or volume, beyond the baseline
STANDARD_ERRORS = 1.6449         # from the middle of a 90% range to each end
# `strategy_signals` in config/research.yaml: CONFIRMED, as when the line is absent, or this
STRENGTH = "strength"
# the share of signals with nothing behind them that chance confirms, as measured on made-up daily
# markets (docs/measurements.md, "Confirmation"): by the rule in force, and by the ordinary range
# that decides a card from before it, for each claim
CHANCE_SHARE = 0.05
CHANCE_SHARE_BEFORE = {"order": 0.10, "payoff": 0.06}


def _number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def claim_of(card: Mapping) -> str:
    """What the signal was tested to claim (engine/outcomes.py, CLAIMS): "payoff" where its
    outcome says so, else "order", which every card without a claim makes."""
    outcome = card.get("outcome")
    return "payoff" if isinstance(outcome, Mapping) and outcome.get("claim") == "payoff" else "order"


def judged_by(card: Mapping) -> Mapping | None:
    """What decides the card: the `judged` block (engine/heldback.py) of its latest re-check, else
    of its registration. None for a card from before that rule: its ordinary range decides."""
    rechecks, unseen = card.get("rechecks"), card.get("unseen")
    block = rechecks[-1].get("judged") if rechecks else unseen.get("judged") if isinstance(unseen, Mapping) else None
    return block if isinstance(block, Mapping) else None


def discount_of(card: Mapping) -> Mapping | None:
    """What is taken off the card's held-back result because of the web source of its idea, or None."""
    unseen = card.get("unseen")
    found = unseen.get("discount") if isinstance(unseen, Mapping) else None
    return found if isinstance(found, Mapping) else None


def _discounted(low: float, high: float, centre: float | None, d: float) -> tuple[float, float]:
    """The range moved towards zero by `d` of its standard errors, and never past it. `centre` is the result that the
    range was made around, where it is known: a range cut off at a correlation of 1 no longer shows it."""
    centre = (low + high) / 2 if centre is None else centre
    error = max(high - centre, centre - low) / STANDARD_ERRORS
    step = math.copysign(min(d * error, abs(centre)), centre)
    return low - step, high - step


def judged_beyond(card: Mapping) -> bool:
    """Whether the status in force rests on what the signal says beyond the baseline (rule 3)."""
    return (judged_by(card) or {}).get("statistic") == ADDED


def confirmation(card: Mapping) -> dict | None:
    """{"status": "confirmed" or "unconfirmed", "reason": None or one of REASONS} from the
    card's own measurements, or None for a card with no `unseen` block (registered in a run that
    held nothing back)."""
    if "unseen" not in card:
        return None
    unseen = card.get("unseen")
    later = unseen.get("measurements") if isinstance(unseen, Mapping) else None
    own = card.get("measurements")
    judged = judged_by(card)
    if claim_of(card) == "payoff":
        own, later = (m.get("high_low") if isinstance(m, Mapping) else None for m in (own, later))
        statistic = "mean_difference"
    else:
        statistic = "rank_correlation"
    found = _number(own.get(statistic)) if isinstance(own, Mapping) else None
    if judged_beyond(card):
        found = _number(judged.get("finder_result"))      # beyond today's baseline, which an older card was not measured with
    if judged is not None:
        span = judged.get("range_90")
    else:
        span = later.get(f"{statistic}_range_90") if isinstance(later, Mapping) else None
    if (found is None or found == 0 or not isinstance(span, (list, tuple)) or len(span) != 2
            or any(_number(v) is None for v in span)):
        return {"status": UNCONFIRMED, "reason": UNAVAILABLE}
    low, high = sorted(float(v) for v in span)
    if (found > 0 and low > 0) or (found < 0 and high < 0):
        if taken := discount_of(card):
            centre = later.get(statistic) if judged is None else judged.get("result_less_lean")
            low, high = _discounted(low, high, _number(centre), float(taken["d"]))
            if low <= 0 <= high:
                return {"status": UNCONFIRMED, "reason": DISCOUNTED}
        return {"status": CONFIRMED, "reason": None}
    if (found > 0 and high < 0) or (found < 0 and low > 0):
        return {"status": UNCONFIRMED, "reason": OPPOSITE_SIGN}
    return {"status": UNCONFIRMED, "reason": RANGE_INCLUDES_ZERO}


def at_registration(card: Mapping) -> dict | None:
    """The status the card was registered with, whatever a re-check says since."""
    return confirmation({k: v for k, v in card.items() if k != "rechecks"})


def status_text(found: Mapping | None) -> str | None:
    if found is None:
        return None
    return found["status"] + (f" ({found['reason']})" if found.get("reason") else "")


def history_text(card: Mapping) -> str | None:
    """The status in force and, where a re-check changed it, the one at registration."""
    now, first = confirmation(card), at_registration(card)
    if now == first:
        return status_text(now)
    return f"{status_text(now)} since the re-check of {card['rechecks'][-1]['date'][:10]}; {status_text(first)} at registration"


def holds_back(settings: Mapping) -> bool:
    """Whether the store holds bars back from finders, by the research settings in force."""
    value = settings.get("finder_unseen_bars")
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def by_strength(settings: Mapping) -> bool:
    """Whether a strategy may also read signals for their expected strength."""
    return settings.get("strategy_signals") == STRENGTH


def required(card: Mapping, settings: Mapping, *, after_cap: bool = False, always: bool = False,
             rule: Mapping | None = None) -> dict | None:
    """The status that decides whether a strategy may read the signal: None when the store
    holds nothing back (every signal can be used). Otherwise the card's confirmation, a card
    never measured on held-back bars counting as unconfirmed with the measurement unavailable.
    `always`: the five-minute track, which has a signal test whatever `finder_unseen_bars` says.
    `rule`: a submitted strategy's `signal_rule`, which holds the status each signal had then: that one decides.

    With `after_cap` (something on the card was measured after the cap of the run or
    strategy asking, `measured_after`), no measurement is looked at: the signal counts as unconfirmed with
    the reason LATER_CAP, whatever it showed, so that neither the decision nor its reason can
    tell anything about bars after that cap."""
    if "confirmation" in (mine := _under(rule, card.get("signal_id"))):
        return mine["confirmation"]
    if not (always or holds_back(settings)):
        return None
    if after_cap:
        return {"status": UNCONFIRMED, "reason": LATER_CAP}
    return confirmation(card) or {"status": UNCONFIRMED, "reason": UNAVAILABLE}


def measured_after(card: Mapping, cap, no_later) -> bool:
    """Whether the card's own measurements or its held-back one end after `cap`, by `no_later(day, cap)` (the engine's
    comparison of a store's days, passed in to keep this module free of the tools). A held-back block without measurements
    names no last day, and there the finder's own last day decides."""
    unseen = card.get("unseen")
    last = unseen.get("last_day") if isinstance(unseen, Mapping) else None
    return any(day is not None and not no_later(day, cap) for day in (card.get("seen_through"), last))


def usable(card: Mapping, settings: Mapping, *, after_cap: bool = False, always: bool = False,
           rule: Mapping | None = None) -> bool:
    """Whether a strategy may read the signal. Every place asks here. It may where the store holds nothing back, where
    the signal is confirmed, and under `rule` where its expected strength is at least the least the rule asks for.

    `rule`: the `signal_rule` of a run or of a submitted strategy; None for confirmed signals only."""
    found = required(card, settings, after_cap=after_cap, always=always, rule=rule)
    strength = _under(rule, card.get("signal_id")).get("strength")
    return found is None or found["status"] == CONFIRMED or strength is not None and strength >= rule["least_strength"]


def _under(rule: Mapping | None, signal_id) -> Mapping:
    """What a rule holds of one signal: its "strength" and "range_90" where it had them, and in a strategy's rule its
    "confirmation"."""
    return (rule or {}).get("signals", {}).get(signal_id) or {}


def kept_rule(rule: Mapping, found: Mapping[str, Mapping | None]) -> dict:
    """The part of a session's rule that a strategy keeps. `found`: the status of each signal it reads."""
    return {**rule, "signals": {sid: {**_under(rule, sid), "confirmation": status} for sid, status in found.items()}}


def may_read(rule: Mapping | None) -> str:
    if rule is None:
        return "confirmed signals only"
    return f"only signals that are confirmed or have an expected strength of at least {rule['least_strength']:g} t a year"


def strength_text(rule: Mapping | None, signal_id: str) -> str:
    mine = _under(rule, signal_id)
    if mine.get("strength") is None:
        return "no expected strength"
    low, high = mine["range_90"]
    return f"expected strength {mine['strength']:g} t a year, 90% range {low:g} to {high:g}"


def refusal(signal_id: str, found: Mapping, rule: Mapping | None = None) -> str:
    """The plain message for a strategy that reads a signal it may not."""
    if found.get("reason") == LATER_CAP:
        return (f"{signal_id} cannot be read here: {LATER_CAP}, so whether it held is not known on this data, and "
                f"a strategy may read {may_read(rule)}")
    if rule is not None:
        return (f"{signal_id} is {status_text(found)}, with {strength_text(rule, signal_id)} when this session began, and a "
                f"strategy may read {may_read(rule)}")
    if found.get("reason") == DISCOUNTED:
        return f"{signal_id} is unconfirmed ({DISCOUNTED}), and a strategy may read confirmed signals only"
    return (f"{signal_id} is unconfirmed ({found.get('reason') or 'no reason recorded'}): it did not hold on the bars "
            "its finder never saw, and a strategy may read confirmed signals only")


def chance_summary(cards: Iterable[Mapping]) -> dict:
    """For the owner: how many signals were measured on held-back bars, how many of those are
    confirmed, and how many confirmations chance alone would give if none had anything behind
    it; and how many were registered in a run that held bars back but have no usable
    measurement there (unconfirmed, measurement unavailable), counted apart from the measured."""
    statuses = [(c, card) for card in cards if (c := confirmation(card)) is not None]
    measured = [(c, card) for c, card in statuses if c["reason"] != UNAVAILABLE]
    confirmed = sum(1 for c, _ in measured if c["status"] == CONFIRMED)
    expected = sum(CHANCE_SHARE if judged_by(card) is not None or group_of(card.get("outcome")) is not None
                   else CHANCE_SHARE_BEFORE[claim_of(card)] for _, card in measured)
    return {"measured": len(measured), "confirmed": confirmed, "unavailable": len(statuses) - len(measured),
            "expected_by_chance": expected, "chance_share": expected / len(measured) if measured else CHANCE_SHARE}
