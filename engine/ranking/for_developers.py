"""What a developer's session may be shown of how strong a strategy looks: the figure of the owner's ranking for its claim,
from the days that session may read (`strength_shown` in config/research.yaml, engine/tools/how_strong.py).

It is worked out by the ranking's own code with its settings (strategies.py), with two differences.

- NOTHING UNSEEN. Of an evaluation only the days up to the strategy's cap are taken (`_up_to_the_cap`). Final tests, paper
  accounts and the signals' new days are never read, and a signal counts by its card if everything on it was measured by
  the session's last day (for_sessions.py). So a strategy whose final test is known has the figure it would have without.
- NO PLACE. Neither a rank nor one of the owner's limits is shown, and near-copies are not put together.

A backtest has no evaluation. Its figure comes from the same runs: the outlook's figures, the stress checks' dearer costs,
late fills and nearby settings (engine/gates/part_of_stress.py), and the tries of the session so far with those behind its signals.
"""
from __future__ import annotations

import dataclasses
import statistics
from collections.abc import Iterable, Mapping

from ..config import Instance
from ..evaluation import combined_trials, signal_trials
from ..gates import GATES
from ..ledger import Ledger
from .for_sessions import known_by
from .listing import believed, with_strengths
from .strategies import add_support, by_signal, expect, settings_of
from .strategy_evidence import BUILT, DEAR, LATE, NEAR, Strategy, development_findings, development_side, read
from .strategy_model import Expected, Settings

TRIES, YEARS = "tries", "years"
LEAST_SHOWN = 0.0005             # a year: what takes less off is not named


def signals_known(inst: Instance, ledger: Ledger, store: str, cap) -> dict[str, tuple[str, str, float]]:
    """What each signal of the store may add to a strategy, from the cards that a session with this last day may read."""
    return by_signal(with_strengths(known_by(ledger.signals(), store, cap), believed(inst)[1])[0])


def _figure(e: Expected) -> dict:
    """The chance goes with the range: both take the figure's error as normal. It is never told as certain."""
    return {"expected": round(e.expected, 4) + 0.0, "range_90": [round(v, 4) + 0.0 for v in (e.low, e.high)],
            "chance_above_zero": min(max(round(statistics.NormalDist().cdf(e.expected / e.error), 2), 0.01), 0.99)}


def _strategy(spec: Mapping, side: Mapping, signals: Mapping, settings: Settings) -> Strategy:
    s = read(dict(spec), side, settings.return_weight)
    add_support(s, signals)
    return s


def _takes_off(s: Strategy, spec: Mapping, side: Mapping, signals: Mapping, settings: Settings, whole: float) -> dict[str, float]:
    """{what holds the figure back: how much higher it would be without that}: the run that is weaker than the strategy as built, if
    any, the tries, and that it was not measured on the `whole` years of the session's data."""
    now = expect(s, settings, unseen=False).expected

    def without(changed: Strategy) -> float:
        return expect(changed, settings, unseen=False).expected - now

    as_built = _strategy(spec, {**side, "gates": {**side["gates"], "stress": {"checks": []}}}, signals, settings)
    longer = {name: dataclasses.replace(part, development=(max(whole, part.development[0]), part.development[1])) for name, part in s.sides.items()}
    weakest = min(s.versions, key=s.versions.get)
    return {**({} if weakest == BUILT else {weakest: without(as_built)}), TRIES: without(dataclasses.replace(s, tries=1)),
            YEARS: without(dataclasses.replace(s, sides=longer))}


def _in_words(s: Strategy, takes: Mapping[str, float], side: Mapping, whole: float) -> str:
    """One sentence on what moves the figure most, and one more where the tries are among it."""
    years = next(iter(s.sides.values())).development[0]
    words = {DEAR: f"costs at {side['dear']:g} times today's", LATE: "orders filled one bar late",
             NEAR: "its nearby settings, which do worse than the declared ones", TRIES: f"the {s.tries:.0f} tries behind it and its signals",
             YEARS: f"the short time it could be measured, {years:.1f} of {whole:.1f} years"}
    if s.versions[BUILT] <= 0:
        return "As built it does no better than what it is compared with, so another signal or a different rule would move this most."
    first = [name for name in sorted(takes, key=takes.get, reverse=True) if takes[name] >= LEAST_SHOWN][:2]
    if not first:
        return "Nothing takes much off it. What it earned as built moves it most."
    said = ", then ".join(f"{words[name]} ({-takes[name]:.1%})" for name in first)
    return f"What takes most off it, a year: {said}." + (" A few more tries change little." if TRIES in first else "")


def of_backtest(inst: Instance, ledger: Ledger, *, store: str, cap, spec: Mapping, stress: Mapping, figures: Mapping, days: int, of_days: int,
                tries: int, settings: Mapping) -> dict:
    """The figure of a strategy that a session has just run, with what moves it most. `spec`: its claim, its signals and the backtest as
    `development`. `stress`: from `part_of_stress`. `figures`: the outlook's, as an evaluation has them for the development days.
    `days`: how many it was measured on, of the `of_days` of the session. `tries`: those of the session. `settings`: the evaluator's.
    Raises ValueError where the figure its claim needs is not there."""
    known, ranking = signals_known(inst, ledger, store, cap), settings_of(inst)
    side = {"gates": {"audit": {"numbers": {"bars": days}}, "stress": stress}, "figures": figures, "bars_per_year": settings["bars_per_year"],
            "tries": combined_trials(tries, signal_trials(ledger, spec["signals"])), "dear": settings["stress"]["cost_pass_multiple"]}
    s, whole = _strategy(spec, side, known, ranking), of_days / settings["bars_per_year"]
    return {**_figure(expect(s, ranking, unseen=False)),
            "moves_it_most": _in_words(s, _takes_off(s, spec, side, known, ranking, whole), side, whole)}


# ---------- strategies on record ----------

def _up_to_the_cap(evaluation: Mapping) -> dict:
    """An evaluation as it reads without its final test: not a figure of it, nor that there was one or that the machine stopped it."""
    report = evaluation.get("report") or {}
    gates = [g for g in report.get("gates") or [] if g["name"] != GATES[-1]]
    if not gates:                                                # turned down before any gate ran: there was no test
        return dict(evaluation)
    kept = {"settings": report.get("settings"), "stopped": None}
    return {"claim": evaluation.get("claim"), "thresholds": evaluation.get("thresholds"), "subject": evaluation.get("subject"),
            "figures": {"development": (evaluation.get("figures") or {}).get("development")},
            "report": {"gates": gates, **{k: v for k, v in kept.items() if k in report}}}


def on_record(inst: Instance, ledger: Ledger, specs: Iterable[Mapping], evaluations: Iterable[Mapping], store: str, cap) -> dict[str, dict]:
    """{strategy id: its figure}, for the strategies among `specs` that an evaluation has checked without finding a fault. The latest
    evaluation counts that was made without a final test, so that a later one with such a test changes nothing."""
    checked: dict[str, Mapping] = {}
    for e in evaluations:
        before = checked.get(e.get("strategy_id"))
        if e.get("report") is not None and (before is None or before.get("holdout_released") or not e.get("holdout_released")):
            checked[e.get("strategy_id")] = e
    known, ranking, out = signals_known(inst, ledger, store, cap), settings_of(inst), {}
    for spec in specs:
        sid = spec["strategy_id"]
        if sid not in checked or checked[sid].get("checksum") != spec.get("checksum"):
            continue
        seen = _up_to_the_cap(checked[sid])
        found = development_findings(seen)
        if found.faults or found.stopped:
            continue
        try:
            out[sid] = _figure(expect(_strategy(spec, development_side(seen), known, ranking), ranking, unseen=False))
        except (ValueError, KeyError, TypeError):                # an older record that lacks a figure
            continue
    return out
