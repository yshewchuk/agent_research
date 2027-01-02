"""How strong an agent's work looks, shown while it can still make use of it.

A developer's backtest and the strategies on record have `expected_from_here`, the figure by which the owner orders strategies
(engine/ranking/for_developers.py). A finder's test has `earlier_signals`: how many earlier ones like it held up on days that
finders never see (engine/ranking/for_finders.py).

Each only with its line in config/research.yaml, or in the sessions that drew it (engine/agents/features.py). Nothing of a final test,
of paper trading or of days after the session's own gets in, and a finder is never told how a signal of its own did: those two
modules see to that. This one holds the words, and none of it ever makes a backtest, a search or a test fail.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from ..gates.claims import FALLING, LOWER_RISK, RETURN, STEADY
from ..gates.core import days_of
from ..gates.edge import days_in
from ..gates.part_of_stress import known_nearby, part_of_stress, replays
from ..runs import RunContext
from ..sim.accounting import Simulation
from ..stops import NotFinished
from .beside_mix import shown_of
from .common import no_later

STRENGTH, HELD_UP = "strength_shown", "held_up_shown"        # in config/research.yaml: for developers, and for finders
FROM_HERE, EARLIER = "expected_from_here", "earlier_signals"             # in the replies
NOT_WORKED_OUT = "expected_not_worked_out"
AGAIN = "at_dearer_costs_and_filled_late"

# ---------- developers ----------

UNIT = {RETURN: "of the account a year beyond its own mix, with what smaller or larger falls are worth",
        STEADY: "of the account a year, for being steadier than the harder of its two mixes",
        FALLING: "of the account a year beyond its own mix in the declines, counted over all years"}
UNIT[LOWER_RISK] = UNIT[RETURN]
NO_FIGURE = "there is nothing to go by, as for a strategy that never trades or does the same as its mix"
NO_ROOM = "it takes {runs} more runs of the strategy, which do not fit beside this backtest in max_decisions_per_backtest"
# added to the descriptions of the two tools
IN_A_BACKTEST = (
    "\n\n`expected_from_here` is what to expect of the strategy from here on, by its claim, as a share of the account a year: `expected`, its 90% range and "
    "the chance that it is above zero. It goes by the weakest of four runs (as built, at dearer costs, filled one bar late, and the middle of its nearby "
    "settings) and weighs the years measured, the tries behind it and the strength of its signals. It reads no day after your last one and adds no trial. "
    "`moves_it_most` names what takes most off it. The figure is uncertain and nearly always far below the backtest, and a range around zero is normal. "
    "Trust only the order: of two versions with the same claim, the higher one looks sturdier. Use it to see whether a change helped and where a new idea "
    "could add something. A low figure is a place to start from, so stay curious: another signal, another way to hold or a quite different rule can move "
    "it more than a setting does.")
ON_RECORD = (
    " A strategy that has been checked shows `expected`, what to expect of it from here on as a share of the account a year, with `expected_range_90` and "
    "`chance_above_zero`, worked out as `expected_from_here` in a backtest and from no day after your last one. Compare it only between strategies with "
    "the same claim, and trust only the order. Empty: not checked yet, or a fault was found. One with a low figure can still hold an idea worth taking "
    "further.")


def from_here(ctx: RunContext, strategy, full: Simulation, figures: Callable[[], Mapping], backtest: Mapping, near: Sequence[Mapping], tries: int,
              submit: Callable, room: int | None = None) -> dict:
    """The section of a backtest, or why there is none. `strategy`: of engine/gates/part_of_stress.py, or None where the outlook, whose settings
    it takes, is unavailable. `figures`: gives those that an evaluation has for the development days. `near`: the rows of the nearby
    settings, with what was `measured` of each. `tries`: what this call counts. `submit`: a Pool's. `room`: how many
    more runs as long as the strategy's own the backtest may make, where that is bounded."""
    if strategy is None:
        return {"unavailable": "it is measured as the outlook is, and the outlook is unavailable"}
    claim = strategy.subject.claim
    try:
        from ..ranking import for_developers          # here: it imports engine.evaluation, which imports these tools
        nearby = known_nearby(near)
        if room is not None and (runs := len(replays(strategy, nearby))) > room:
            return {"unavailable": NO_ROOM.format(runs=runs)}
        stress = part_of_stress(strategy, submit, nearby)
        found = for_developers.of_backtest(
            ctx.inst, ctx.ledger, store=ctx.store, cap=ctx.cap, stress=stress, figures=figures(), settings=strategy.settings,
            spec={"claim": claim, "signals": backtest["signals"], "development": backtest}, days=days_in(full), of_days=days_of(ctx.market),
            tries=ctx.ledger.run_totals(ctx.run_id)["trials"] + tries)
        again = {} if strategy.intraday else {AGAIN: _again(claim, stress)}
    except ValueError:
        return {"unavailable": NO_FIGURE}
    except NotFinished:
        return {"unavailable": "the machine stopped one of its runs"}
    except Exception as exc:  # noqa: BLE001 - it must never make a backtest fail
        return {"unavailable": f"it could not be worked out ({type(exc).__name__})"}
    return {"claim": claim, "unit": UNIT[claim], **found, **again}


def _again(claim: str, stress: Mapping) -> dict:
    """The claim's figures in the two replays that the figure rests on. Five-minute bars have them under `stress`."""
    of = {check["name"]: check["numbers"] for check in stress["checks"]}
    dearer, late = of["costs"]["runs"][0], of["late_fills"]

    def figures(numbers: Mapping) -> dict | None:
        broke = numbers.get("breach") or numbers.get("error")
        return {"broke_off": broke["rule"] if isinstance(broke, Mapping) else str(broke)[:300]} if broke else shown_of(claim, numbers)

    return {"cost_multiple": dearer["multiple"], "dearer_costs": figures({k: v for k, v in dearer.items() if k != "multiple"}), "late_fill": figures(late)}


def on_record(ctx: RunContext) -> dict[str, dict] | None:
    """{strategy id: its figure} for the strategies whose details this run may see, or None where it is not shown them. Worked
    out once per call."""
    if ctx.role != "developer" or not ctx.settings.get(STRENGTH):
        return None
    if FROM_HERE not in ctx.cache:
        try:
            from ..ranking import for_developers
            specs = [s for s in ctx.ledger.strategies() if s.get("store") == ctx.store and no_later(s.get("seen_through"), ctx.cap)]
            ctx.cache[FROM_HERE] = for_developers.on_record(ctx.inst, ctx.ledger, specs, ctx.ledger.evaluations(), ctx.store, ctx.cap) if specs else {}
        except Exception as exc:  # noqa: BLE001 - nor a search
            ctx.cache[FROM_HERE], ctx.cache[NOT_WORKED_OUT] = {}, f"could not be worked out ({type(exc).__name__})"
    return ctx.cache[FROM_HERE]


# ---------- finders ----------

ABOUT = {"forward_return": "the return of one fund", "forward_relative_return": "the return of one fund over another",
         "forward_group_return": "the order of a group's returns", "forward_volatility": "the volatility of one fund",
         "forward_downside_volatility": "the downside volatility of one fund", "forward_volume": "the volume of one fund"}
TOO_FEW = "Too few earlier signals on {about} are known to say how many held up."
BESIDE_A_TEST = (
    "\n\n`earlier_signals` sets the test beside signals registered before this session began: of those on the same kind of outcome and about as strong on "
    "your bars, how many held up later, on the bars held back. `t` is this test's result, the one its claim is judged by, in standard errors. Held up "
    "means that the 90% range on those bars lay wholly on the claimed side; others often leaned the right way and can still add to a strategy that reads "
    "several. The numbers are rounded, never include a signal of yours and stay the same all session long. For returns a low share is normal and no "
    "reason to turn away from them: they are hard to predict, and one that holds up is worth the search. Take it as a rough guide to how far one good "
    "test carries, and no verdict on your idea. Then look for what would make the idea stronger, or try one that nobody has thought of yet.")


def earlier(ctx: RunContext, outcome: Mapping, measurements: Mapping) -> dict | None:
    """What a finder's test says of earlier signals like it, from the counts in the run's record; None in a run without them, and for a test
    whose result has no range."""
    if (bands := ctx.record.get("held_up")) is None:
        return None
    from ..ranking import for_finders
    if (t := for_finders.seen_t(outcome, measurements)) is None:
        return None
    about, found = ABOUT[outcome["kind"]], for_finders.line(bands, outcome["kind"], t)
    if found is None:
        return {"t": round(t, 1), "held_up": TOO_FEW.format(about=about)}
    low, high, share = found["from"], found["below"], f"{found['share']:.0%}"
    strength = ("" if not low and high is None else f" with a t below {high} here" if not low else f" with a t of {low} or more here" if high is None
                else f" with a t from {low} to {high} here")
    share = f"{share} or fewer" if found["share"] <= for_finders.LOWEST else f"{share} or more" if found["share"] >= 1 - for_finders.LOWEST else share
    return {"t": round(t, 1), "held_up": f"Of about {found['about']} earlier signals on {about}{strength}, about {share} held up later."}
