"""`beyond` of test_signal: what a signal still says once other things are taken out, beside the engine's baseline.

Each of up to three is the id of a registered signal this run may read ("sig-0001", or "sig-0001:AAA" for one fund of
a signal that ranks a group), the name of a series the run is offered (or of a number it made with `stock_group`), or one
second formula, sent as code. `study` in explore has `beyond` too and means the same: the rank correlation of what is
left of the signal's ranks and of the outcome's, on the bars where everything has a value (engine/measure.py,
measure_beyond). Nothing is decided on the result: it is written beside the measurements and read by people and agents.

The second formula is submitted code like the first: the static check, the look-ahead test and the sandbox. The numbers
it may return beside its values are ignored. All of it is part of the one trial."""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from .. import groups
from ..lookahead import run_lookahead_test, test_bands
from ..measure import measure_beyond
from ..outcomes import GroupSpec, baseline_values, outcome_values, session_spans
from ..sandbox.later import MIN_FUNDS
from ..sim.declared import SIGNAL_ID
from .common import MAX_CODE_BYTES, Rejected, static_check
from .stock_groups import definitions, saved

MAX_BEYOND = 3
BASELINE = "baseline"                    # always taken out, so it need not be named
FORMULA = "formula"                      # how the second formula is called in a reply
IN_FORMULA = "in the formula of beyond: "
_CODE = re.compile(r"\bdef\s+signal\b")
_SIGNAL = re.compile(rf"({SIGNAL_ID.pattern})(?::(\S+))?")


@dataclass
class Named:
    """What a call named, in the order given."""
    names: list[str] = field(default_factory=list)              # as sent, with FORMULA for the code
    signals: dict[str, tuple[str, str | None]] = field(default_factory=dict)       # name: (signal id, fund)
    series: list[str] = field(default_factory=list)
    refs: list[str] = field(default_factory=list)               # the series that are the run's own stock groups
    formula: str | None = None
    reads: dict = field(default_factory=dict)                   # the run's own stock groups that the formula reads

    def record(self) -> dict:
        return {"taken_out": [BASELINE, *self.names], **({"formula": self.formula} if self.formula else {})}


def named(ctx, given, spec) -> Named | None:
    """`beyond` as sent, checked for its form. Raises ValueError with every problem."""
    if given is None:
        return None
    if not isinstance(given, list) or not given or not all(isinstance(v, str) and v.strip() for v in given):
        raise ValueError(f"beyond must be a list of 1 to {MAX_BEYOND} texts")
    out, problems, made = Named(), [], saved(ctx)
    for text in dict.fromkeys(v.strip() for v in given):
        if text == BASELINE:
            continue
        if _CODE.search(text):
            if out.formula is not None:
                problems.append("beyond may hold one formula")
            elif len(text.encode("utf-8", "replace")) > MAX_CODE_BYTES:
                problems.append(f"the formula of beyond is longer than {MAX_CODE_BYTES} bytes")
            out.formula = text
            out.names.append(FORMULA)
        elif read := _SIGNAL.fullmatch(text):
            out.signals[text] = (read[1], read[2])
            out.names.append(text)
        elif text in ctx.series_names or text in made:
            if isinstance(spec, GroupSpec):
                problems.append(f"beyond: {text} has one value a day for all funds, which ranks nothing; for a group "
                                "name a signal that ranks a group, or send a formula with a column per fund")
            out.series.append(text)
            out.refs += [text] if text in made else []
            out.names.append(text)
        else:
            problems.append(f"beyond: {text[:40]!r} is not a signal's id, a series list_universe offers, or the text of a "
                            "function signal(data)")
    if not problems and not out.names:
        problems.append("beyond names only the baseline, which is always taken out")
    if len(out.names) > MAX_BEYOND:
        problems.append(f"beyond may name at most {MAX_BEYOND}")
    if problems:
        raise ValueError("; ".join(problems))
    return out


def _of_signal(values, name: str, sid: str, fund: str | None, spec) -> np.ndarray:
    """One signal's values as the outcome needs them: one per bar, or for a group a column for each of its funds, empty
    where the signal does not rank that fund."""
    ranked = isinstance(values, Mapping)
    if isinstance(spec, GroupSpec):
        if not ranked or fund:
            raise Rejected("signals", f"beyond: {name} gives one value a day; for a group name a signal that ranks a group")
        if sum(f in values for f in spec.symbols) < MIN_FUNDS:
            raise Rejected("signals", f"beyond: {name} ranks fewer than {MIN_FUNDS} of the outcome's funds")
        nothing = np.full(len(next(iter(values.values()))), np.nan)
        return np.column_stack([values.get(f, nothing) for f in spec.symbols])
    if ranked and fund not in values:
        raise Rejected("signals", f"beyond: {sid} ranks a group; name one of its funds, such as {sid}:{next(iter(values))}")
    if fund and not ranked:
        raise Rejected("signals", f"beyond: {sid} has one value per bar; name it without a fund")
    return values[fund] if ranked else values


def known_values(ctx, wanted: Named, spec) -> dict[str, np.ndarray]:
    """The values of the signals and series named. A signal this run may not read is refused (check `signals`) before
    any submitted code runs."""
    from .signals import values_of                   # here: that module imports this one
    signals = values_of(ctx, list(dict.fromkeys(sid for sid, _fund in wanted.signals.values())))
    found = {name: _of_signal(signals[sid], name, sid, fund, spec) for name, (sid, fund) in wanted.signals.items()}
    if wanted.series:
        market = ctx.signal_data({"stock_groups": definitions(ctx, names=wanted.refs)}).market()
        found.update({name: market.reference[name] for name in wanted.series})
    return found


def check_formula(ctx, wanted: Named, outcome: dict) -> None:
    """The static check of the second formula, and what it reads. Nothing has run at this point."""
    if wanted.formula is not None:
        try:
            static_check(ctx, wanted.formula, outcome=outcome)
            wanted.reads = definitions(ctx, code=wanted.formula)
        except Rejected as r:
            r.message = IN_FORMULA + r.message
            raise


def formula_values(ctx, wanted: Named, group):
    """The look-ahead test of the second formula, whose full run gives its values."""
    test = run_lookahead_test(ctx.submitted, wanted.formula, ctx.signal_data({"stock_groups": wanted.reads}),
                              tag=ctx.run_id, edges=test_bands(ctx.settings["lookahead_bands"]), group=group)
    if test.error:
        test.error["message"] = IN_FORMULA + str(test.error.get("message", ""))
    elif not test.passed:
        test.message = IN_FORMULA + test.message
    return test


def measured(ctx, market, values: np.ndarray, spec, wanted: Named, found: dict[str, np.ndarray]) -> dict:
    """The `beyond` block of the measurements."""
    how = {"seed": ctx.settings["bootstrap_seed"], "samples": ctx.settings["bootstrap_samples"]}
    controls = [found[name] for name in wanted.names]
    if isinstance(spec, GroupSpec):
        got = groups.measure_beyond(values, groups.group_outcomes(market, spec),
                                    [*groups.group_baselines(market, spec).values(), *controls], market.labels(),
                                    market.calendar, spec, **how)
    else:
        spans = {} if market.clock is None else dict(zip(("sessions", "end_sessions"), session_spans(market, spec)))
        got = measure_beyond(values, outcome_values(market, spec), [baseline_values(market, spec), *controls],
                             market.labels(), market.calendar, spec.horizon, **how, **spans)
    return {**wanted.record(), **got}
