"""What the checks found: faults, which keep a strategy out, and weaknesses, which are recorded and count in its rank.

docs/evaluation.md, "Faults and weaknesses", has both lists with their reasons. A failed check whose name is not in
WEAKNESSES is a fault, so a new check has to be put on a side. `read` sorts the checks of an evaluation, one being made
or one from the ledger. Older records said `rejected` or `insufficient_evidence` for what is a weakness today. They are never
rewritten: `read` says what they mean, and `tested.read_verdict` gives the verdict that follows.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from engine.stops import by_machine
from .claims import CLAIMS, FALLING, LOWER_RISK, RETURN, STEADY
from .settings import default_settings

GATES = ("account_fit", "audit", "stress", "screen", "evidence", "holdout")
REJECTED, INSUFFICIENT = "rejected", "insufficient_evidence"
NOT_RELEASED = "holdout_not_released"      # no fault, and the final test was not run
TESTED = "tested"                          # the final test was read to its end without a fault, whatever its figures
NOT_FINISHED = "not_finished"              # the machine stopped the final test after its release: no fault and no result
# the check of the holdout gate when the family has used its tests
NO_TESTS_LEFT = "tests_left"
# the check of the falling-markets claim that the market fell often enough
TOO_FEW_DECLINES = "enough_declines"

# every check that is no fault, in a few words
WEAKNESSES = {
    "costs": "dearer costs", "late_fills": "late fills", "missed_orders": "missed orders", "nearby_parameters": "nearby settings",
    "benchmarks": "no better than its fixed mix", "short_days": "lives off the short sessions",
    "edge_t": "weak on its own data",
    "downside_size": "swings hardly smaller", "downside_t": "smaller swings not certain", "yearly_return": "gives up too much return",
    "worst_fall": "deeper worst fall", "holding_less": "no better than holding less",
    "beats_cash": "too seldom above cash", "steadier": "hardly steadier", "steadier_t": "steadiness not certain", "worst_stretch": "worse worst year",
    TOO_FEW_DECLINES: "too few declines to judge", "above_cash_t": "gain in declines not certain", "own_choice": "little of the gain is its own choice",
    "beyond_mix_t": "gain over its fixed mix not certain", "given_back": "gives too much back",
    "edge_shows": "unseen years too short to show it", "claim_shows": "unseen years too short to show it",
    "position_changes": "too few changes of position to test", NO_TESTS_LEFT: "no final tests left in its family"}
# the checks of a final test that say how strong its result was; whatever else fails in one is a fault
STRENGTH = frozenset({"edge_t", "downside_size", "downside_t", "yearly_return", "worst_fall", "holding_less", "beats_cash", "steadier",
                      "steadier_t", "worst_stretch", "above_cash_t", "own_choice", "beyond_mix_t", "given_back", "costs", TOO_FEW_DECLINES})
FAULT, WEAKNESS, STOPPED = "fault", "weakness", "stopped"


@dataclass(frozen=True)
class Reading:
    """What an evaluation says of its strategy. `faults` and `stopped` hold (gate, check); `missing` the gates before the final
    test that an older evaluation never reached."""
    faults: tuple[tuple[str, str], ...]
    weaknesses: tuple[dict, ...]             # {"gate", "check", "words", "figures"}
    stopped: tuple[tuple[str, str], ...]     # by the machine, so nothing is known of the check
    missing: tuple[str, ...]

    @property
    def spotless(self) -> bool:
        """Whether every check before the final test was made and held, and a test is left. What the final test found does not count."""
        return not (self.weaknesses or self.missing or any(gate != GATES[-1] for gate, _ in (*self.faults, *self.stopped)))

    @property
    def failure(self) -> dict | None:
        """{"gate", "checks"}: the first gate that found a fault, and only its faults."""
        first = self.faults[0][0] if self.faults else None
        return first and {"gate": first, "checks": [check for gate, check in self.faults if gate == first]}

    @property
    def words(self) -> list[str]:
        """The weaknesses in a few words each, without repeats."""
        return list(dict.fromkeys(w["words"] for w in self.weaknesses))


def _errors(row: Mapping) -> list:
    return [row[key] for key in ("error", "breach") if row.get(key)]


def _deciding(check: Mapping, stress: Mapping, leaving_out: Callable[[object], bool] = lambda error: False) -> list[Mapping]:
    """The runs at the strategy's own settings that decided the check: a break-off in one of them is a fault. Runs with
    missed orders decide it only where enough of them broke off, not counting errors that are `leaving_out`."""
    name, numbers = check["name"], check.get("numbers") or {}
    if name == "costs" and "runs" in numbers:
        return [row for row in numbers["runs"] if row.get("multiple") == stress["cost_pass_multiple"]]
    if name == "late_fills" and "delays" in numbers:
        return numbers["delays"]
    if name == "missed_orders":
        rows = numbers.get("runs_missed", numbers.get("errors")) or []
        broke, seeds = [row for row in rows if any(not leaving_out(e) for e in _errors(row))], stress["missed_order_seeds"]
        return broke if 1 - len(broke) / seeds < stress["missed_order_pass_share"] else []
    if name == "nearby_parameters":              # not its own settings
        return []
    return [numbers]


def _holds(claim: str, row: Mapping, settings: Mapping) -> bool:
    """Whether a neighbour's run holds the claim, from the figures a record keeps of it (`Judge.reading`)."""
    def least(*names):
        found = [row.get(name) for name in names]
        return -math.inf if None in found else min(found)

    if claim == LOWER_RISK:
        change, given = row.get("downside_change"), row.get("return_difference")
        return change is not None and change < 0 and given is not None and given >= -(
            row["return_may_be_given_up"] + (row.get("return_slack") or 0)) - 1e-9
    if claim == STEADY:
        return least("over_mix", "over_plain") > 0
    if claim == FALLING:
        most = settings[FALLING]["max_given_back"]
        return least("above_cash", "beyond_mix") > 0 and -row["outside"] <= most * row["above_cash"] + 1e-9
    return least("annual_edge") > 0


def _only_refused(claim: str, numbers: Mapping, settings: Mapping) -> bool:
    """Whether an older record failed the nearby settings for nothing but a parameter without a value the account allows."""
    if not numbers.get("parameters_without_permitted_neighbour"):
        return False
    kept = [row for row in numbers.get("neighbours") or [] if row.get("permitted")]
    if not kept:
        return True
    median, base = (next((v for k, v in numbers.items() if k.startswith(start)), None) for start in ("median_", "base_"))
    return (median is not None and base is not None and median >= settings["stress"]["nearby_median_share"] * base
            and all(not _errors(row) and _holds(claim, row, settings) for row in kept if row.get("positive_required")))


def _side(check: Mapping, claim: str, settings: Mapping, machine: Callable[[object], bool]) -> str | None:
    """Which list a failed check is on; None for one that is no failure by today's rules. `machine` says which errors stand
    for a stop by the machine. An error of the strategy that is a fault by itself stays one beside such a stop."""
    numbers, stress = check.get("numbers") or {}, settings["stress"]
    if any(not machine(e) for row in _deciding(check, stress, machine) for e in _errors(row)):
        return FAULT
    near = [row for row in numbers.get("neighbours") or [] if row.get("permitted")]
    if any(machine(e) for row in [*_deciding(check, stress), *near] for e in _errors(row)):
        return STOPPED
    if check["name"] not in WEAKNESSES:
        return FAULT
    if check["name"] == "nearby_parameters" and _only_refused(claim, numbers, settings):
        return None
    return WEAKNESS


def _figures(check: Mapping, stress: Mapping) -> dict:
    """The few figures of a check that failed: its own numbers, or those of the run that decided it."""
    numbers = check.get("numbers") or {}
    if check["name"] in ("costs", "late_fills"):
        rows = _deciding(check, stress)
        numbers = next((row for row in rows if row.get("positive") is False), rows[0] if rows else {})
    return {k: v for k, v in numbers.items() if v is None or isinstance(v, bool | int | float | str)}


def _settings(report: Mapping, record: Mapping) -> dict:
    """The thresholds the evaluation was made with; the defaults for what its record does not keep."""
    return {**default_settings(), **(record.get("thresholds") or {}), **(report.get("settings") or {})}


def read(evaluation: Mapping) -> Reading:
    """The faults and weaknesses of an evaluation: a record of the ledger, or `{"report": Evaluation.as_dict()}`."""
    report = evaluation.get("report") or {}
    gates, settings = report.get("gates") or [], _settings(report, evaluation)
    claim = evaluation.get("claim") or next((c for c in CLAIMS if c in (report.get("settings") or {})), RETURN)
    faults, weaknesses, stopped, machine = [], [], [], by_machine(evaluation)
    failed = [(gate, check) for gate in gates for check in gate.get("checks") or [] if check.get("passed") is False]
    for gate, check in failed:
        side = _side(check, claim, settings, machine)
        if side == FAULT:
            faults.append((gate["name"], check["name"]))
        elif side == STOPPED:
            stopped.append((gate["name"], check["name"]))
        elif side == WEAKNESS and not (gate["name"] == GATES[-1] and check["name"] in STRENGTH):
            weaknesses.append({"gate": gate["name"], "check": check["name"], "words": WEAKNESSES[check["name"]],
                               "figures": _figures(check, settings["stress"])})
    if evaluation.get("verdict", report.get("verdict")) == REJECTED and not failed:      # turned down before any gate ran
        failure = evaluation.get("failure") or {}
        where = failure.get("gate") or evaluation.get("failure_category") or "before the gates"
        faults.extend((where, name) for name in failure.get("checks") or [where])
    reached = {gate["name"] for gate in gates}
    return Reading(tuple(faults), tuple(weaknesses), tuple(stopped), tuple(g for g in GATES[:-1] if g not in reached))


def stopping_at_the_first(evaluation: Mapping) -> tuple[str, dict | None]:
    """(verdict, failure) as the gates gave them until 30 December 2026, when a strategy stopped at the first gate it failed.
    For the calibration and the benchmarks, whose figures stay comparable with those of earlier ones. No strategy is
    judged by it. An evaluation with a final test keeps its own verdict."""
    report = evaluation.get("report") or {}
    verdict, failure = (evaluation.get(k, report.get(k)) for k in ("verdict", "failure"))
    gates = report.get("gates") or []
    failed = {gate["name"]: names for gate in gates
              if (names := [c["name"] for c in gate["checks"] if c["passed"] is False])}
    if evaluation.get("holdout_released", report.get("holdout_released")) or not failed:
        return verdict, failure
    if TOO_FEW_DECLINES in failed.get("screen", ()) and not failed.keys() & set(GATES[:2]):
        return INSUFFICIENT, {"gate": "evidence", "checks": [TOO_FEW_DECLINES]}
    first = next(name for name in GATES if name in failed)
    return INSUFFICIENT if first in GATES[-2:] else REJECTED, {"gate": first, "checks": failed[first]}
