"""The funds a strategy may hold: those its signals' cards name, their inverse funds, and cash.

A signal card's outcome names the fund it predicts (`symbol`, and `symbol_b` for a relative
return, or `symbols` for a group it ranks). A developer designs how that prediction is traded;
using it on a fund the card does not name is a new relationship, which is a finder's question.
So when the rule is on
(`strategy_funds_from_signals` in config/research.yaml, on in the template and when the line is
absent) a strategy may hold only:

- the funds named in the outcomes of the signals it declares in SIGNALS,
- the inverse funds of those funds (`inverse_of` in config/universe.yaml, {inverse: fund}),
- and cash.

A strategy that reads no signal may hold cash only.

`FundGuard` wraps a decision source and stops a simulation, with a RuleBreach of rule
FUND_RULE, at the first decision that gives any other fund a weight other than zero. It keeps
every fund the strategy asked to hold and the first breach, so a caller that ran several
simulations (a walk-forward test, neighbouring parameters, stress runs, the holdout) can tell
afterwards whether any of them reached one. The developer's tools and the evaluator's gates use
the same guard.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from numbers import Real

from .accounting import RuleBreach
from .decisions import Decision, Holdings, close_source

FUND_RULE = "fund_not_named_by_signals"
OUTSIDE_FUNDS = "fund_outside_signals"          # the evaluation's failure category


def funds_named(cards: Iterable[Mapping]) -> set[str]:
    """The funds the outcomes of these signal cards name."""
    named: set[str] = set()
    for card in cards:
        outcome = card.get("outcome") or {}
        for key in ("symbol", "symbol_b"):
            if isinstance(outcome.get(key), str):
                named.add(outcome[key])
        named.update(outcome.get("symbols") or ())           # a signal that ranks a group names them all
    return named


def allowed_funds(cards: Iterable[Mapping], inverse_of: Mapping[str, str]) -> frozenset[str]:
    """The funds the signals' cards name and their inverse funds. `inverse_of` maps an inverse
    fund to the fund it is the inverse of, in the store's own names."""
    named = funds_named(cards)
    return frozenset(named | {inverse for inverse, fund in inverse_of.items() if fund in named})


def inverse_in_store(inverse_of: Mapping[str, str], names: Mapping[str, str]) -> dict[str, str]:
    """`inverse_of` (fund names as in the configuration) in the store's own names: pairs whose
    two funds the store holds."""
    return {names[inverse]: names[fund] for inverse, fund in inverse_of.items() if inverse in names and fund in names}


def _zero(weight) -> bool:
    return isinstance(weight, Real) and not isinstance(weight, bool) and weight == 0


class FundRecord:
    """What the guards of one strategy saw, over every simulation they took part in."""

    def __init__(self, allowed: frozenset[str]):
        self.allowed = allowed
        self.targeted: set[str] = set()      # every fund asked for with a weight other than zero
        self.breach: dict | None = None      # the first {"fund", "bar"} outside the allowed funds

    def guard(self, source) -> "FundGuard":
        return FundGuard(source, self)

    def copy(self) -> "FundRecord":
        other = FundRecord(self.allowed)
        other.back_to(self)
        return other

    def back_to(self, other: "FundRecord") -> None:
        """Hold what `other` holds: for runs that are made again."""
        self.targeted, self.breach = set(other.targeted), other.breach

    def message(self) -> str | None:
        """A plain message about the first breach, or None."""
        if self.breach is None:
            return None
        named = ", ".join(sorted(self.allowed)) or "none"
        return (f"the strategy holds {self.breach['fund']}, which no signal it reads names (the funds its signals' "
                f"cards name, with their inverse funds, are: {named}). A strategy may hold only those funds and "
                "cash. Using a signal on a fund its card does not name is a new relationship: a finder's question, "
                "to be tested on bars a developer never sees")


class FundGuard:
    """A decision source that refuses a weight for any fund outside the record's allowed funds."""

    def __init__(self, source, record: FundRecord):
        self.source, self.record = source, record
        self.until: int | None = None        # from this bar on nothing is recorded, though a fund is still refused

    def decide(self, bar: int, holdings: Holdings) -> Decision:
        decision = self.source.decide(bar, holdings)
        if isinstance(decision, Mapping):
            for fund, weight in decision.items():
                if _zero(weight):
                    continue
                recorded = self.until is None or bar < self.until
                if recorded:
                    self.record.targeted.add(str(fund))
                if fund not in self.record.allowed:
                    if recorded and self.record.breach is None:
                        self.record.breach = {"fund": str(fund), "bar": int(bar)}
                    raise RuleBreach(bar, FUND_RULE, f"{str(fund)[:40]!r} is not named by the strategy's signals")
        return decision

    def close(self) -> None:
        close_source(self.source)
