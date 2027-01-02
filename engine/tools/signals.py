"""test_signal, register_signal and correct_signal.

Series (engine/series.py). A signal may read the run's series with `data.ref(name)`. Which ones
its code names is recorded on the trial and on the card (`series`: for each its source, its
first day, when its values become known and when publication began), because a signal is only
as old as the youngest series it reads: its usable bars begin where that series does.

The floor. `min_independent_windows` in config/research.yaml is the fewest independent windows a
signal needs in the finder's own data to be registered: outcome windows that do not overlap,
counted from its usable bars (`windows_behind`). For a signal with a value on every bar that is
the usable bars over the horizon; one that speaks only on expiry days has a window for each. A signal on a short series does not have them, whatever it shows; one
on a series a year or two shorter than the store usually does. 0 turns the floor off."""
from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from functools import partial
from pathlib import Path

import numpy as np

from .. import groups, sources as web_sources
from ..config import ConfigError
from ..confirmation import confirmation
from ..heldback import judge, stretch
from ..intraday import session_schedule
from ..ledger import AlreadyRegistered, LedgerError, now_utc
from ..lookahead import equal_bands, registration_bands, run_lookahead_test, same_bars, test_bands
from ..measure import against_registered, independent_windows, measure_signal, shared_bars, spearman
from ..outcomes import (FIRST_DEFINITION, RETURN_KINDS, GroupSpec, baseline_name, baseline_values, group_of, measured_by,
                        outcome_values, parse_outcome, session_spans, stored_outcome, target_of)
from ..own_work import OwnWork, as_told, copied_unseen
from ..payoff import displayed, fuller_reply, group_delay, in_short
from ..runner import RunnerError, series_named
from ..runs import RunContext, UnseenUnavailable
from ..sandbox.market import A_FUND
from ..series import SAME_DAY
from ..sim.accounting import load_costs
from ..sim.funds import inverse_in_store
from ..sizes import move_and_cost, without_costs
from ..storage import Unreachable
from . import beyond, reports
from .common import MAX_FREE_FORM, Inputs, Rejected, Reply, json_safe, no_later, static_check
from .how_strong import EARLIER, earlier
from .kept_values import KeptValues
from .stock_groups import definitions
from .universe import store_names

SESSION_BARS = "five-minute bars of the regular session; all bars of a session count as one session"
MAX_SOURCES = 20
MAX_SOURCE_LENGTH = 300
MAX_CORRECTIONS, MAX_CORRECTION = 5, 1000       # on one card, and characters in one
# the statuses of a signal card. New work is compared with the first two; a duplicate is left
# out, since whatever it duplicates is already there to compare with.
#   registered            compared with every registered signal it was allowed to see
#   registered_unchecked  as above, except that some of them could not be recomputed (their
#                         stored code no longer runs on the store), so it may duplicate one of
#                         those; the card lists them under `not_compared_with`
#   duplicate             too close to the signal named in `duplicate_of`, which predicts the same thing
COMPARED_STATUSES = ("registered", "registered_unchecked")
_FILLING = threading.Lock()      # one long list of values at a time: a session's calls run side by side in one process


# ---------- values of signals already registered ----------

def values_shape(bars: int, group: tuple[str, ...] | None) -> tuple[int, ...]:
    """The shape of a signal's values: one per bar, or for a group one per bar and fund."""
    return (bars, len(group)) if group else (bars,)


def _cached(ctx: RunContext, signal_id: str, shape: tuple[int, ...]) -> np.ndarray | None:
    f = ctx.registered_dir / f"{signal_id}.npy"
    try:
        raw = f.read_bytes()
    except FileNotFoundError:
        return None
    arr = np.load(io.BytesIO(raw), allow_pickle=False)
    return arr if arr.dtype == np.float64 and arr.shape == shape else None


def _cache(ctx: RunContext, signal_id: str, values: np.ndarray | None) -> None:
    ctx.registered_dir.mkdir(exist_ok=True)
    if values is None:
        (ctx.registered_dir / f"{signal_id}.failed").write_text("")
        return
    # atomic rename so another call reading the run's cache at the same moment never sees a half-written file
    fd, name = tempfile.mkstemp(dir=ctx.registered_dir, prefix=f".{signal_id}.", suffix=".npy")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "wb") as fh:
            np.save(fh, np.asarray(values, dtype=np.float64), allow_pickle=False)
        os.replace(tmp, ctx.registered_dir / f"{signal_id}.npy")
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _own_values(ctx: RunContext, cards: list[dict]) -> dict[str, np.ndarray | None]:
    """{signal_id: what this card's code gives on the run's own data, or None where it fails}. The first call that asks
    puts the values beside the working copy: those kept from earlier sessions (kept_values.py), and the others worked
    out by running the stored code through the runner, `parallel_simulations` at once (config/runner.yaml). That
    is code of an earlier, registered signal and not submitted in this call, so it goes to the runner directly and
    does not mark the call as having run code."""
    bars, found, missing = len(ctx.market), {}, []
    for card in cards:
        sid, group = card["signal_id"], group_of(card.get("outcome"))
        shape = values_shape(bars, group)
        found[sid] = _cached(ctx, sid, shape)
        if found[sid] is None and not (ctx.registered_dir / f"{sid}.failed").exists():
            # read here, not in the threads: this one may hold the ledger's lock, and they would wait for it for ever
            missing.append((card, group, ctx.ledger.read_code(card["code_sha256"]), shape))
    if not missing:
        return found
    kept, at_once = KeptValues(ctx), ctx.runner.config.parallel

    def fill(item) -> tuple[str, np.ndarray | None]:
        card, group, code, shape = item
        sid = card["signal_id"]
        values = _cached(ctx, sid, shape)            # another call of the run may have been here meanwhile
        if values is None and not (ctx.registered_dir / f"{sid}.failed").exists():
            values = kept.values(card, group, code, shape)
            _cache(ctx, sid, values)
        return sid, values

    with _FILLING if len(missing) > at_once else contextlib.nullcontext():
        with ThreadPoolExecutor(at_once) as pool:
            found.update(pool.map(fill, missing))
    return found


def registered_values(ctx: RunContext, wanted: Callable[[dict], bool] | None = None,
                      ranked: bool = False, ledger=None) -> tuple[list[dict], list[str]]:
    """Registered signals of the run's store with their values on the run's own capped data:
    [{"signal_id", "title", "outcome_key", "values"}], and the ids that could not be recomputed.
    Those of one fund or pair, or with `ranked` those that rank a group (each then also has
    `group`, its funds): a signal is compared with its own sort only.

    The values are those of each card's stored code on the run's own data (`_own_values`). Duplicates are left out,
    and so is work seen through a later date than this run's cap: the same rule search_ledger
    applies, so that a run with an earlier cap learns nothing from being compared with it.
    `wanted` chooses the cards by another rule than their status. The cards are those of `ledger`, by default what
    this run is shown.
    """
    wanted = wanted or (lambda card: card.get("status") in COMPARED_STATUSES)
    cards = []
    for card in (ledger or ctx.ledger).signals():
        if card.get("store") != ctx.store or not wanted(card):
            continue
        if not no_later(card.get("seen_through"), ctx.cap):
            continue
        if (group_of(card.get("outcome")) is not None) == ranked:
            cards.append(card)
    values_of_card, found, failed = _own_values(ctx, cards), [], []
    for card in cards:
        sid, group = card["signal_id"], group_of(card.get("outcome"))
        values = values_of_card[sid]
        if values is None:
            failed.append(sid)
        else:
            found.append({"signal_id": sid, "title": card.get("title"), "outcome_key": card.get("outcome_key"),
                          "values": values, **({"group": group} if group else {})})
    return found, failed


def closest(values: np.ndarray, others: list[dict]) -> dict | None:
    """Of these registered signals (as registered_values gives them), the one whose values are most
    like `values`: {"signal_id", "title", "rank_correlation"} and on how many bars that rests
    (measure.shared_bars), or None."""
    have, most = np.isfinite(values), None
    for other in others:
        its = np.isfinite(other["values"])
        both = have & its
        rho = spearman(values[both], other["values"][both])
        if rho is not None and (most is None or abs(rho) > abs(most["rank_correlation"])):
            most = {"signal_id": other["signal_id"], "title": other["title"], "rank_correlation": rho, **shared_bars(have, its)}
    return most


def copy_of(ctx: RunContext, trial: dict, values: np.ndarray, registered: list[dict], ledger=None,
            among: Callable[[dict], bool] = lambda card: True) -> tuple[str | None, list[str]]:
    """The registered signal that predicts the same thing (kind, funds, horizon, window and entry) and
    whose values are closest to these, when they are closer than `duplicate_threshold`. The same
    formula asked about another fund or another outcome is another prediction, and no copy. For a
    group the same thing is the same horizon and at least half of the same funds, which is where
    groups.compared draws its line: a fund added or dropped leaves most of the evidence as it was. A card
    marked a duplicate is looked at too, after the others: before this rule one could be a copy of a
    signal with another target, and be the only card for its own. Also the ids that could not be
    recomputed. `ledger` as in registered_values; `among` says which of its cards count."""
    target, group, horizon = target_of(trial.get("outcome_key")), group_of(trial["outcome"]), trial["outcome"].get("horizon")

    def same(record: dict) -> bool:
        key = record.get("outcome_key")
        return target_of(key) == target if group is None else bool(key) and json.loads(key)[-1] == horizon

    marked, failed = registered_values(ctx, lambda card: card.get("status") not in COMPARED_STATUSES and same(card) and among(card),
                                       ranked=group is not None, ledger=ledger)
    for others in ([r for r in registered if same(r)], marked):
        most = (groups.most_similar(groups.compared(values, GroupSpec(group, trial["outcome"]["horizon"]), others))
                if group else closest(values, others))
        if most is not None and abs(most["rank_correlation"]) > ctx.settings["duplicate_threshold"]:
            return most["signal_id"], failed
    return None, failed


def compared_with(ctx: RunContext, trial: dict, values: np.ndarray, unknown: list[str], ledger=None,
                  among: Callable[[dict], bool] = lambda card: True) -> dict:
    """What a card says of the signals registered before it: `status`, `duplicate_of` (copy_of), `most_similar`, the
    closest of all whatever it predicts, and `not_compared_with`, the ids that could not be recomputed, those already
    `unknown` included. `ledger` and `among` as in copy_of."""
    group = group_of(trial["outcome"])
    registered, not_compared = registered_values(ctx, lambda card: card.get("status") in COMPARED_STATUSES and among(card),
                                                 ranked=group is not None, ledger=ledger)
    not_compared += [sid for sid in unknown if sid not in not_compared]
    if group:
        most = groups.most_similar(groups.compared(values, GroupSpec(group, trial["outcome"]["horizon"]), registered))
    else:
        most = closest(values, registered)
    copied, unknown = copy_of(ctx, trial, values, registered, ledger, among)
    not_compared += [sid for sid in unknown if sid not in not_compared]
    # a signal that could not be compared with everything is not passed off as checked
    status = "duplicate" if copied is not None else "registered_unchecked" if not_compared else "registered"
    return {"status": status, "duplicate_of": copied, "most_similar": most, "not_compared_with": not_compared}


def other_claim(ctx: RunContext, trial: dict, values: np.ndarray, ledger=None) -> tuple[str | None, list[str]]:
    """The signal registered for the same target under another claim that these values duplicate, and the ids that
    could not be recomputed. A card that only repeats another under its second claim (`_not_judged_again`) chose none."""
    outcome_key = trial.get("outcome_key")
    others, failed = registered_values(ctx, lambda card: card.get("outcome_key") != outcome_key
                                       and target_of(card.get("outcome_key")) == target_of(outcome_key)
                                       and not (card.get("fresh_eyes") or {}).get("second_claim"), ledger=ledger)
    most = closest(values, others)
    close = most is not None and abs(most["rank_correlation"]) > ctx.settings["duplicate_threshold"]
    return most["signal_id"] if close else None, failed


def refuse_second_claim(ctx: RunContext, trial: dict, values: np.ndarray, code: str, record: dict) -> list[str]:
    """Raise Rejected("claim") when these values duplicate a signal registered for the same target
    under another claim. The claim is chosen once: each claim is another chance to be confirmed on
    the held-back bars. Duplicates count here too, since one may be the only card for its target.
    Says nothing about how the earlier signal did. Returns the ids that could not be recomputed.
    A signal that ranks a group can claim the order only, so it has no second claim."""
    if group_of(trial["outcome"]):
        return []
    known, failed = other_claim(ctx, trial, values)
    if known is not None:
        raise Rejected("claim", f"this signal, or one very close to it, is already registered as {known} "
                                "for the same outcome under the other claim. The claim is chosen once, so it cannot "
                                "be registered under this one as well. No card was written.",
                       outcome=trial["outcome"], record=record, code=code)
    return failed


def values_of(ctx: RunContext, ids: list[str]) -> dict:
    """The values of these registered signals on the run's own capped data, one per bar (for a
    signal that ranks a group, {fund: one per bar}), for code that reads them (a strategy,
    explore, chart). Each must be a signal of the run's store seen through no later than the
    run's cap. The values are those of the signal's stored code (`_own_values`).
    Raises Rejected("signals") naming every problem; nothing
    submitted in the call has run at that point.

    The values are trusted to be free of look-ahead on the strength of the look-ahead test the
    signal passed when it was registered: they are computed once over the whole capped history,
    not bar by bar."""
    if "signal_values" not in ctx.cache:
        ctx.cache["signal_values"] = {}
    known: dict = ctx.cache["signal_values"]
    cards, problems = [], {}
    for sid in dict.fromkeys(ids):
        if sid in known:
            continue
        try:
            card = ctx.ledger.read_signal(sid)
        except LedgerError:
            problems[sid] = f"there is no registered signal {sid}"
            continue
        if card.get("store") != ctx.store:
            problems[sid] = f"{sid} was registered on other data and cannot be used here"
            continue
        if not no_later(card.get("seen_through"), ctx.cap):
            problems[sid] = f"{sid} was found on data seen through a later date than this run's cap"
            continue
        if ctx.role == "developer" and (first := copied_unseen(card)):
            problems[sid] = f"{sid} is a copy of {first}: read {first}"
            continue
        cards.append(card)
    values_of_card = _own_values(ctx, cards)
    for card in cards:
        sid = card["signal_id"]
        if values_of_card[sid] is None:
            problems[sid] = f"{sid} could not be recomputed on this data"
        else:
            known[sid] = groups.by_fund(values_of_card[sid], group_of(card.get("outcome")))
    if problems:
        raise Rejected("signals", "; ".join(problems[sid] for sid in ids if sid in problems))
    return {sid: known[sid] for sid in ids}


def fund_costs(ctx: RunContext) -> dict | None:
    """{fund, by its name in this store: what a fill in it costs}, or None when the run has no costs."""
    if "fund_costs" not in ctx.cache:
        names = store_names(ctx) if ctx.costs else {}
        ctx.cache["fund_costs"] = {names[f]: c for f, c in load_costs(ctx.costs, names).items()} if names else None
    return ctx.cache["fund_costs"]


def measure_on(ctx: RunContext, market, values: np.ndarray, spec, registered: list[dict] | None = None,
               start: int = 0, held_back: int | None = None) -> dict:
    """The standard measurements of `values` against the outcome `spec` on `market`, over bars
    `start` onwards; on five-minute bars with whole sessions as the unit (engine/measure.py), and
    for a group day by day across its funds (engine/groups.py). Beside them, except for a group, the fuller
    reply (engine/payoff.py); `held_back` is the number of units held back from a finder. For a
    return, the size of the move, and its trading cost for the card (engine/sizes.py), except where a
    signal is measured under the first definition, whose cards did not have them."""
    if isinstance(spec, GroupSpec):
        m = groups.measure_group(
            values[start:], groups.group_outcomes(market, spec)[start:],
            {name: b[start:] for name, b in groups.group_baselines(market, spec).items()}, market.labels()[start:],
            market.calendar, spec, registered, seed=ctx.settings["bootstrap_seed"],
            samples=ctx.settings["bootstrap_samples"])
        return dict(m, delay=group_delay(market, spec, values, start),
                    **move_and_cost(market, values, spec, start, fund_costs(ctx)))
    sessions = end_sessions = None
    if market.clock is not None:
        sessions, end_sessions = (a[start:] for a in session_spans(market, spec))
    m = measure_signal(values[start:], outcome_values(market, spec)[start:], baseline_values(market, spec)[start:],
                       market.labels()[start:], market.calendar, spec.horizon, registered,
                       seed=ctx.settings["bootstrap_seed"], samples=ctx.settings["bootstrap_samples"],
                       sessions=sessions, end_sessions=end_sessions)
    m.update(fuller_reply(market, values, spec, start, m["independent_observations"], ctx.settings["bootstrap_seed"],
                          ctx.settings["bootstrap_samples"], held_back))
    if spec.kind in RETURN_KINDS and spec.definition != FIRST_DEFINITION:
        m.update(move_and_cost(market, values, spec, start, fund_costs(ctx)))
    return m


def needs_fast_action(measurements: dict | None) -> bool | None:
    """Whether the effect is there at the next open and gone for an order placed by hand; None where
    the two are the same open (daily bars) or it was not measured."""
    return ((measurements or {}).get("delay") or {}).get("needs_fast_action")


def beside_registered(ctx: RunContext, spec, ledger) -> tuple[list[dict], list[str]]:
    """The registered signals a test is compared with, from this ledger, and the ids that could not be recomputed."""
    registered, failed = registered_values(ctx, ranked=isinstance(spec, GroupSpec), ledger=ledger)
    for r in registered:
        r["same_outcome"] = target_of(r["outcome_key"]) == target_of(spec.key())
    return registered, failed


def told_of_registered(ctx: RunContext, market, values: np.ndarray, spec) -> dict:
    """The `registered` block of the measurements, for a session that does not see earlier work: beside its own
    signals alone (engine/own_work.py)."""
    own, failed = beside_registered(ctx, spec, ctx.ledger)
    found = (groups.against_registered(values, groups.group_outcomes(market, spec), spec, own) if isinstance(spec, GroupSpec)
             else against_registered(values, outcome_values(market, spec), own))
    return {**found, "could_not_recompute": failed}


def held_back_units(ctx: RunContext) -> int | None:
    """How many bars (sessions on five-minute bars) this run's finder is kept from, counted from
    the settings or the calendar and never from the data."""
    if ctx.unseen_through is None:
        return None
    if ctx.interval == "5m":
        first, last = (date.fromisoformat(d) for d in ctx.record["blocks"]["signal_test"])
        return len(np.unique(session_schedule(first, last)["session"]))
    return ctx.settings["finder_unseen_bars"]


def _mirrored(ctx: RunContext, spec) -> None:
    """Refuse a group that holds a fund and its inverse: the second only repeats the first
    upside down. Which funds are inverse is what config/universe.yaml says (`inverse_of`)."""
    if not isinstance(spec, GroupSpec):
        return
    said = ctx.inst.load_config("universe").get("inverse_of") or {}
    if not isinstance(said, dict):
        raise ConfigError("config/universe.yaml: inverse_of must map an inverse fund to the fund it is the inverse of")
    pairs = groups.mirrored(spec, inverse_in_store(said, store_names(ctx)))
    if pairs:
        raise ValueError("outcome.symbols holds a fund and its inverse, which would count one fund's moves twice: "
                         + ", ".join(f"{i} is the inverse of {f}" for i, f in pairs))


def windows_behind(market, values: np.ndarray, spec, measurements: dict) -> int:
    """How many outcome windows that do not overlap a signal's usable bars give, taken in time
    order: what the registration floor counts. On daily bars the window of bar t ends where that
    of bar t + horizon begins; on five-minute bars the measurements count whole sessions already."""
    if market.clock is not None:
        return int(measurements["independent_observations"])
    if isinstance(spec, GroupSpec):              # days, however many funds each ranks
        usable = groups.usable_days(values, groups.group_outcomes(market, spec))
    else:
        usable = np.flatnonzero(np.isfinite(values) & np.isfinite(outcome_values(market, spec)))
    return independent_windows(usable, usable + spec.horizon - 1)


# ---------- test_signal ----------

def failed_run(error: dict, outcome: dict, record: dict) -> Reply:
    """The reply when submitted code failed. For an outcome about one fund, a call shown in the message names that fund."""
    if "symbol" in outcome and "symbol_b" not in outcome:
        error["message"] = error["message"].replace(A_FUND, json.dumps(outcome["symbol"]))
    return Reply(status="error", error=error, outcome=outcome, record=record)


def test_signal(ctx: RunContext, args: dict) -> Reply:
    """Input: {"code": text of `signal(data)`, "outcome": {"kind", "symbol", "horizon",
    "symbol_b" for forward_relative_return, and optionally "claim": "order" (default) or
    "payoff", and for a five-minute return "entry": "by_hand" (default) or "next_open"}, or for a group {"kind": "forward_group_return", "symbols", "horizon"};
    "note": optional text, "short": true for a short reply (where long replies do not come as a summary, reports.py), "beyond": up to three things whose values are taken out
    beside the baseline (beyond.py)}.

    The code passes the static check and the look-ahead test, or the call is rejected (a
    look-ahead rejection counts one trial, since the code ran). Output:
    {"outcome", "baseline" (the baseline predictor's name), "bars", "measurements" (the standard
    set, see docs/measurements.md), "free_form" (the dict the function returned, at most 20
    numbers), "trials_counted"}. Signal values are never returned. A short reply holds `in_short` of the
    measurements (engine/payoff.py) in their place, and not the outcome and the baseline's name; the trial log is the same.
    """
    inp = Inputs(args, "code", "outcome", "note", *(() if reports.on(ctx.record) else ("short",)), "beyond")
    note, short = inp.text("note", 500, required=False), inp.flag("short")
    spec = inp.take(partial(parse_outcome, placement_bars=ctx.placement_bars), args.get("outcome"), ctx.market.symbols,
                    ctx.settings["max_horizon"], ctx.interval)
    outcome = spec.as_dict() if spec else None
    inp.take(_mirrored, ctx, spec)
    code = inp.code("signal")
    wanted = inp.take(beyond.named, ctx, args.get("beyond"), spec)
    inp.check(outcome=outcome)
    static_check(ctx, code, outcome=outcome)
    if wanted:
        beyond.check_formula(ctx, wanted, outcome)
        taken_out = beyond.known_values(ctx, wanted, spec)

    frozen = definitions(ctx, code=code)
    data = ctx.signal_data({"stock_groups": frozen})
    read = ctx.cache["series_named"] = series_named(code, data.series_names)
    test = run_lookahead_test(ctx.submitted, code, data, tag=ctx.run_id,
                              edges=test_bands(ctx.settings["lookahead_bands"]), group=group_of(outcome))
    record = {"outcome_key": spec.key(), "measured_by": measured_by(spec, ctx.interval), "lookahead": test.record(), "note": note}
    if read:
        record["series"] = read
    if frozen:
        record["stock_groups"] = frozen
    if wanted:
        record["beyond"] = wanted.record()
    if test.error:
        return failed_run(test.error, outcome, record)
    if not test.passed:
        raise Rejected("look_ahead", test.message, outcome=outcome, record=record)
    free_form = test.full.payload["extras"]
    if len(free_form) > MAX_FREE_FORM:
        raise Rejected("free_form", f"the free-form result holds {len(free_form)} values; at most {MAX_FREE_FORM} "
                                    "are allowed, because each one counts as a trial",
                       outcome=outcome, record=record)
    if wanted and wanted.formula:
        second = beyond.formula_values(ctx, wanted, group_of(outcome))
        record["beyond"]["lookahead"] = second.record()
        if second.error:
            return failed_run(second.error, outcome, record)
        if not second.passed:
            raise Rejected("look_ahead", second.message, outcome=outcome, record=record)
        taken_out[beyond.FORMULA] = second.full.arrays["signal"]

    market = ctx.market
    registered, failed = beside_registered(ctx, spec, ctx.whole_ledger)
    m = measure_on(ctx, market, test.full.arrays["signal"], spec, registered, held_back=held_back_units(ctx))
    m["registered"]["could_not_recompute"] = failed
    if wanted:
        m["beyond"] = beyond.measured(ctx, market, test.full.arrays["signal"], spec, wanted, taken_out)
    if not ctx.sees_record:
        record["told"] = {"registered": told_of_registered(ctx, market, test.full.arrays["signal"], spec)}
    counted = 1 + len(free_form)
    record["free_form"] = free_form
    told = without_costs(as_told(dict(record, measurements=m))["measurements"])
    if wanted:                                   # the formula is what the caller has just sent
        told["beyond"] = {k: v for k, v in told["beyond"].items() if k != beyond.FORMULA}
    result = {**({"measurements": in_short(told)} if short else
                 {"outcome": outcome, "baseline": baseline_name(spec), "bars": len(market), "measurements": displayed(told)}),
              "free_form": free_form, "trials_counted": counted}
    if (sets := earlier(ctx, outcome, m)) is not None:
        result[EARLIER] = record[EARLIER] = sets
    if read:
        result["series_read"] = read
    floor = ctx.settings["min_independent_windows"]
    if floor:
        windows = record["independent_windows"] = windows_behind(market, test.full.arrays["signal"], spec, m)
        result["registration"] = {"min_independent_windows": floor, "independent_windows": windows,
                                  "enough": windows >= floor}
    if market.clock is not None and not short:
        result["bars_are"] = SESSION_BARS
    return Reply(result=result, trials=counted, outcome=outcome, measurements=m, record=record)


# ---------- the stretch a finder never sees ----------

READ_LATER_DATA = "read_later_data"       # the rejection of a signal whose values change on a longer history
READ_LATER_MESSAGE = (
    "the signal's values changed when the engine computed it on a longer history than this run can see, or on that "
    "history cut short, so they depend on later data. A value for a bar may use that bar and earlier bars only. No "
    "card was written.")
UNSEEN_BANDS = 4      # cut-offs of the look-ahead screen inside the held-back bars: one per equal band of them


def unseen_note(bars: int) -> str:
    """All a finder is told about the measurement on the bars it never sees."""
    return (f"The engine measures each signal once on the {bars} bars after the last one this run can see, for the "
            "strategy developer. The result is not shown to you, here or in search_ledger.")


def unseen_note_intraday(first: str, last: str) -> str:
    """The same on five-minute bars, where the held-back stretch is the signal-test block."""
    return (f"The engine measures each signal once on the signal-test block, the five-minute bars from {first} to "
            f"{last}, for the strategy developer. The result is not shown to you, here or in search_ledger.")


def held_back_block(ctx: RunContext, market, values: np.ndarray, longer: np.ndarray, spec) -> dict:
    """The card's `unseen` block: the standard measurements on the bars after the run's own, and
    beside them `judged`, what decides whether the signal is confirmed (engine/heldback.py).
    `longer` holds the signal's values on `market`, the longer history."""
    n = len(values)
    m = measure_on(ctx, market, longer, spec, start=n)
    # the new signal is not compared with registered ones there: that would mean recomputing each
    # of them on the longer history, and it says nothing about whether this one holds up
    m.pop("registered", None)
    m.pop("smallest_effect", None)     # about the test the finder ran, not about these bars
    if market.clock is not None:       # the block's sessions, as dates a cap can be compared with
        first_day, last_day = market.session_label(n), market.session_label(len(market) - 1)
    else:
        first_day, last_day = market.label(n), market.label(len(market) - 1)
    block = {"first_day": first_day, "last_day": last_day, "bars": len(market) - n, "measurements": json_safe(m)}
    if not isinstance(spec, GroupSpec):            # a group is judged by the range it was measured with
        result = (m["high_low"] or {}).get("mean_difference") if spec.claim == "payoff" else m["rank_correlation"]
        block["judged"] = json_safe(judge(spec, stretch(ctx.market, values, spec), stretch(market, longer, spec, n),
                                          result))
    return block


def held_back_discount(ctx: RunContext, idea: dict) -> dict:
    """What the date of an idea from the web takes off the result on the held-back bars (engine/sources.py)."""
    market = ctx.unseen_data().market()
    days = {market.label(i) if market.clock is None else market.session_label(i) for i in range(len(ctx.market), len(market))}
    return web_sources.discount(idea, sum(day <= idea["date"] for day in days), len(days), web_sources.discount_factor(ctx.inst))


def measure_unseen(ctx: RunContext, code: str, trial: dict, values: np.ndarray) -> tuple[dict, dict]:
    """The signal of a passing trial measured on the bars a finder run holds back: (the card's `unseen` block, what
    the trial log records of it, which holds no measurement).

    The code runs through the run's submitted-code runner on the store's data through
    `unseen_through`, as the look-ahead test's full run does on the run's own data, and with it
    the look-ahead test's repeat and cut-offs, these drawn inside the held-back bars (one in each
    of UNSEEN_BANDS equal bands of them, plus the second-to-last bar). Two things make the signal
    one that read later data, and raise Rejected(read_later_data): its values on the run's own
    bars differ from `values` (the comparison the evaluator applies when it recomputes signals on
    a longer history), or a value on the held-back bars changes when later bars are withheld.
    The measurements are the standard set, on the held-back bars only, with signal values and
    outcomes from the longer history, and with them what decides the confirmation (held_back_block).
    When they cannot be made for any other reason, the block is {"unavailable": reason}."""
    def unavailable(reason: str, **more) -> tuple[dict, dict]:
        return {"unavailable": reason}, {"unavailable": reason, **more}

    outcome = trial["outcome"]
    try:
        data = ctx.signal_data(trial, ctx.unseen_data())
    except UnseenUnavailable as e:
        return unavailable(str(e))
    except Unreachable:                    # the same call works once the data can be loaded: nothing is written before
        raise
    except Exception as e:  # noqa: BLE001 - recorded, and the signal registered without it
        return unavailable("the store's data after this run's cap could not be prepared", error=type(e).__name__)
    market, n = data.market(), len(values)
    try:
        test = run_lookahead_test(ctx.submitted, code, data, tag=ctx.run_id, group=group_of(outcome),
                                  edges=equal_bands(UNSEEN_BANDS, n / len(market), (len(market) - 1) / len(market)))
    except RunnerError:
        return unavailable("the sandbox could not run the code on the longer history")
    screen = test.record()
    if test.full is None or not test.full.ok:
        error = test.error or {}
        return unavailable(f"the signal's code did not run to the end on the longer history "
                           f"({str(error.get('type') or 'error')[:60]})", error=error)
    longer = np.asarray(test.full.arrays["signal"], dtype=np.float64)
    same = same_bars(values, longer[:n])
    if not same.all():
        differing = np.flatnonzero(~same)
        raise Rejected(READ_LATER_DATA, READ_LATER_MESSAGE, outcome=outcome, code=code, record={
            "read_later_data": {"where": "this run's bars", "bars_differing": int(len(differing)),
                                "first_day_differing": ctx.market.label(int(differing[0])), "screen": screen}})
    if test.error:
        return unavailable(f"the signal's code did not run to the end on the longer history cut short "
                           f"({str(test.error.get('type') or 'error')[:60]})", error=test.error, screen=screen)
    if not test.passed:
        raise Rejected(READ_LATER_DATA, READ_LATER_MESSAGE, outcome=outcome, code=code, record={
            "read_later_data": {"where": "the held-back bars", "bars_differing": test.bars_differing,
                                "screen": screen}})
    try:
        spec = stored_outcome(trial, market.symbols, ctx.settings["max_horizon"], ctx.interval)
        block = held_back_block(ctx, market, values, longer, spec)
    except Exception as e:  # noqa: BLE001
        return unavailable("the measurements could not be computed on the later bars", error=type(e).__name__)
    return block, {"bars": len(market) - n, "measured": True, "screen": screen}


# ---------- register_signal ----------

def _sources(args: dict) -> list[str]:
    v = args.get("sources")
    if v is None:
        return []
    if not isinstance(v, list) or len(v) > MAX_SOURCES or not all(isinstance(s, str) and 0 < len(s) <= MAX_SOURCE_LENGTH
                                                                 for s in v):
        raise Rejected("input", f"sources must be a list of at most {MAX_SOURCES} texts of at most "
                                f"{MAX_SOURCE_LENGTH} characters")
    return [s.strip() for s in v]


ORIGIN_FIELDS = ("origin", "known_work", "web_sources", "no_page_about_it")      # of register_signal and submit_strategy, with web access only


def _transcript(ctx: RunContext) -> Path:
    return ctx.inst.reports_dir / "runs" / ctx.run_id / web_sources.TRANSCRIPT_FILE


def ask_about_pages(ctx: RunContext, origin: dict | None) -> None:
    """Asked before anything runs, and it tells nothing of the data, so the call that is sent again has cost nothing."""
    if not origin or origin["origin"] != "known_work" or origin["sources"] or origin.get("no_page_about_it"):
        return
    for wait in (1.0, 0.0):                  # the launcher may still be writing down the page just read
        if question := web_sources.pages_in_question(origin, web_sources.read_web(_transcript(ctx))):
            raise Rejected("input", question)
        time.sleep(wait)


def declared_origin(ctx: RunContext, origin: dict | None) -> tuple[dict | None, dict | None]:
    """What a card or a strategy's record keeps of where its idea came from, held against what the session's own
    transcript shows, and the idea's date (None without a web source). (None, None) without web access."""
    if origin is None:
        return None, None
    for wait in (1.0, 0.0):                  # the launcher may still be writing down the page just read
        seen = web_sources.read_web(_transcript(ctx))
        found = web_sources.checked(origin["sources"], seen, now_utc()[:10])
        if all(source["opened"] for source in found):
            break
        time.sleep(wait)
    return {**origin, "sources": found, "pages": web_sources.opened_before(seen)}, web_sources.label(found)


def read_besides_bars(ctx: RunContext, trial: dict, data, read: list[str]) -> dict:
    """What a signal read besides bars, with the facts that date it, as its card has them."""
    offered, out = {e["name"]: e for e in ctx.series.get("offered") or []}, {}
    if frozen := trial.get("stock_groups"):
        out["stock_groups"] = frozen
        for name in frozen:
            have = np.flatnonzero(np.isfinite(data.market().reference[name]))
            offered[name] = {"name": name, "source": "stock_group", "known": SAME_DAY,
                             "first_day": data.market().label(int(have[0])) if len(have) else None}
    return {**out, "series": [offered[name] for name in read]}


SECOND_CLAIM = "a copy of a signal registered under the other claim: it is not measured a second time"


def _not_judged_again(fields: dict, record: dict, known: str) -> None:
    """Any other session would be refused this card: its signal is registered already, as `known`, under the other claim. One
    that does not see earlier work is not told so. Its card is marked as a copy, and the measurement on the held-back
    bars is not kept, so that no signal has a second chance to be confirmed there. Changes the card, and what the
    trial log says of it, before they are written."""
    fields.update(status="duplicate", duplicate_of=fields["duplicate_of"] or known)
    fields["fresh_eyes"]["second_claim"] = True
    if "unseen" in fields:
        fields["unseen"] = record["unseen"] = {"unavailable": SECOND_CLAIM}
        fields["confirmation"] = confirmation(fields)


def _for_the_comparison(ctx: RunContext, trial: dict, values: np.ndarray) -> dict:
    """What the owner's reports on drawn sessions (engine/agents/drawn.py) need to know of a signal, the same way for
    both sides: what it copies, and is closest to, among the signals registered before its session began, those of
    them it could not be compared with, and whether it copies one of the session's own."""
    def earlier(card: dict) -> bool:             # times are kept to the second, so one in the same second counts
        return card.get("run") != ctx.run_id and (card.get("registered") or "") <= ctx.record["started"]

    before = compared_with(ctx, trial, values, [], ctx.whole_ledger, earlier)
    return {"copy_of_earlier": before["duplicate_of"], "most_similar_earlier": before["most_similar"],
            "not_compared_with_earlier": before["not_compared_with"], "copy_of_own": _copy_of_own(ctx, trial, values)}


def _copy_of_own(ctx: RunContext, trial: dict, values: np.ndarray) -> str | None:
    return compared_with(ctx, trial, values, [], OwnWork(ctx.whole_ledger, ctx.run_id))["duplicate_of"]


def enough_windows(ctx: RunContext, windows, outcome: dict) -> None:
    """Refuse a signal with too little history behind it (`min_independent_windows`), before any code runs."""
    floor = ctx.settings["min_independent_windows"]
    if floor and (windows is None or windows < floor):
        have = "none" if windows is None else f"{windows:.1f}".rstrip("0").rstrip(".")
        raise Rejected("too_few_windows",
                       f"that signal has {have} independent windows in this run's data (outcome "
                       f"windows that do not overlap) and registration needs at least {floor}. There is too little history behind it to "
                       "tell a real effect from luck: a series that starts late, a signal that is rarely defined, or "
                       "a long horizon each leave fewer windows. A shorter horizon, or a signal defined on more "
                       "bars, has more. No card was written and no trial is counted.",
                       outcome=outcome)


def register_signal(ctx: RunContext, args: dict) -> Reply:
    """Input: {"trial_id": a passing test_signal trial of this run, "title", "predicts" (what it
    predicts), "reason" (the economic reason), "sources": optional list of texts, "notes":
    optional text}.

    The engine copies the code, the outcome (its claim included) and the measurements from the trial; the caller
    cannot supply them. Before anything is written the look-ahead test is run again on that code
    with a denser set of cut-offs; if it fails, the call is rejected (counting one trial) and no
    card is written. Output: {"signal_id", "status", "duplicate_of", "most_similar" ({signal_id,
    title, rank_correlation} or null), "not_compared_with", "seen_through" (the run's cap),
    "trials_behind", "card" (where to read the rest)}: what is new since the trial's own reply. Nothing in that
    reply is measured again, so the outcome and the measurements are not repeated.

    A trial with fewer independent windows than `min_independent_windows` (config/research.yaml)
    is refused with check `too_few_windows` before any code runs, so it counts no trial. A
    signal that reads series has them on its card under `series`.

    The claim is chosen once. When the signal is a duplicate (rank correlation above
    `duplicate_threshold`) of one registered for the same target under another claim, by any run,
    the call is rejected with check `claim` (counting one trial, since the code ran) before
    anything is measured on held-back bars. The message does not say how the earlier one did.

    In a run that holds bars back (`unseen_through` in its record), the engine then runs the
    code on the longer history through `unseen_through` (measure_unseen). If its values on the
    run's own bars change there, or its values on the later bars change when the longer history
    is cut short, the call is rejected with check `read_later_data` (counting one trial) and no
    card is written. Otherwise the card gains `unseen`, the measurements on the
    held-back bars, and the reply gains `unseen`: {"bars", "note"}, which says only that the
    signal is measured there and how many bars that is. The card also records its
    `confirmation` (engine/confirmation.py), which the reply never gives.

    "status" is "duplicate" when the signal is too close to a registered one that predicts the same
    thing (copy_of), else "registered". "most_similar" is the closest signal of all, whatever that one
    predicts: strategies built on near-copies share their final tests by it.
    If some registered signals could not be recomputed for the comparison, their ids are in
    "not_compared_with" and a signal that is not a duplicate of the others gets the status
    "registered_unchecked" instead: nothing says it is new with respect to those.

    A session that does not see earlier work (engine/own_work.py) is told of its own signals only. Its card has the
    comparison with the whole ledger all the same, and what the session was told under `told`. A signal registered
    by an earlier session under the other claim is then no reason to refuse it: see `_not_judged_again`.

    A session with web access also says where the idea came from (`ORIGIN_FIELDS`, engine/sources.py). The card keeps
    that under `web`, with the pages opened so far, and the date of an idea from the web under `idea`; the reply says
    nothing of either.
    """
    web = web_sources.has_web(ctx.record)
    stocks = bool(ctx.record.get("stock_ranking"))
    inp = Inputs(args, "trial_id", "title", "predicts", "reason", "sources", "notes", *(ORIGIN_FIELDS if web else ()),
                 *(("outcome",) if stocks else ()))
    trial_id = inp.text("trial_id", 120)
    title, predicts = inp.text("title", 120), inp.text("predicts", 500)
    reason, notes = inp.text("reason", 2000), inp.text("notes", 4000, required=False)
    sources = inp.take(_sources, args)
    origin = web_sources.take_origin(inp, args) if web else None
    label = inp.text("outcome", 20, required=False) if stocks else None
    inp.check()

    trial = ctx.ledger.find_trial(trial_id)
    if trial is None:
        raise Rejected("trial", f"there is no trial {trial_id[:60]!r}")
    if trial["run"] != ctx.run_id:
        raise Rejected("trial", "that trial belongs to another run; a signal is registered from a passing "
                                "test_signal trial of the same run")
    ranks_stocks = stocks and trial["tool"] == "rank_stocks"
    if trial["tool"] != "test_signal" and not ranks_stocks:
        raise Rejected("trial", f"that trial is a {trial['tool']} call; only a test_signal trial can be registered")
    if trial["status"] != "ok":
        raise Rejected("trial", f"that trial did not pass (its status is '{trial['status']}'); only a passing "
                                "test_signal trial can be registered")
    if ranks_stocks:
        from .rank_stocks import register as register_order          # here, since that module uses this one
        return register_order(ctx, trial, label, origin, {
            "title": title, "predicts": predicts, "reason": reason, "sources": sources, "notes": notes})
    if label:
        raise Rejected("input", "outcome names one of the outcomes of a rank_stocks trial; a test_signal trial has one already")
    # asked here first so that a repeated call costs nothing; the check that decides is made by
    # the ledger when the card is written, with its lock held (see write_signal)
    already = [c["signal_id"] for c in ctx.ledger.signals() if c.get("trial_id") == trial_id]
    if already:
        raise Rejected("trial", f"that trial is already registered as {already[0]}")

    # a trial tested while the floor was off has no count of its own
    enough_windows(ctx, trial.get("independent_windows", (trial.get("measurements") or {}).get("independent_observations")),
                   trial["outcome"])
    ask_about_pages(ctx, origin)

    # a second, denser look-ahead test before anything is written: more cut-offs than test_signal
    # uses, from a fresh hidden seed. Its full run also gives the values to compare with.
    code = ctx.ledger.read_code(trial["code_sha256"])
    data = ctx.signal_data(trial)
    read = ctx.cache["series_named"] = series_named(code, data.series_names)
    group = group_of(trial["outcome"])
    test = run_lookahead_test(ctx.submitted, code, data, tag=ctx.run_id, group=group,
                              edges=registration_bands(ctx.settings["lookahead_bands_at_registration"]))
    record = {"registered_from": trial_id, "lookahead": test.record()}
    if test.error:
        return Reply(status="error", error=test.error, code=code, outcome=trial["outcome"], record=record)
    if not test.passed:
        raise Rejected("look_ahead", test.message, outcome=trial["outcome"], record=record, code=code)
    values = test.full.arrays["signal"]

    # before anything is measured on the held-back bars
    unknown = refuse_second_claim(ctx, trial, values, code, record)
    declared, idea = declared_origin(ctx, origin)
    unseen = None
    if ctx.unseen_through is not None:
        try:
            unseen, record["unseen"] = measure_unseen(ctx, code, trial, values)
        except Rejected as r:
            r.record = dict(record, **r.record)
            raise
        if idea and "unavailable" not in unseen:
            unseen["discount"] = held_back_discount(ctx, idea)
    ancestry = [t["id"] for t in ctx.ledger.trials(ctx.run_id)]
    fields = {
        **compared_with(ctx, trial, values, unknown, ctx.whole_ledger),
        "duplicate_threshold": ctx.settings["duplicate_threshold"],
        "title": title, "predicts": predicts, "reason": reason, "sources": sources, "notes": notes,
        "outcome": trial["outcome"], "outcome_key": trial.get("outcome_key"),
        "store": ctx.store, "store_kind": ctx.store_kind, "seen_through": ctx.cap,
        "run": ctx.run_id, "role": ctx.role, "trial_id": trial_id, "ancestry": ancestry,
        "measurements": trial["measurements"], "free_form": trial.get("free_form") or {},
    }
    fast = needs_fast_action(trial["measurements"])
    if fast is not None:
        fields["needs_fast_action"] = fast                # from the finder's own bars (engine/payoff.py)
    if trial.get("measured_by"):
        fields["measured_by"] = trial["measured_by"]      # what was measured (engine/outcomes.py, definitions)
    if read:
        fields.update(read_besides_bars(ctx, trial, data, read))
        record["series"] = read
    if unseen is not None:
        fields["unseen"] = unseen
        # recorded for the developer, the evaluator and the owner; the finder is never told it
        fields["confirmation"] = confirmation(fields)
    if not ctx.sees_record:
        fields["told"] = {**compared_with(ctx, trial, values, unknown), "registered": trial["told"]["registered"]}
    if drawn := [key for key in ("fresh_eyes", "web") if ctx.record.get(key)]:
        compared = _for_the_comparison(ctx, trial, values)
        fields.update({key: {**ctx.record[key], **compared} for key in drawn})
    if drew := ctx.record.get("features"):       # for the owner as well
        fields["features"] = drew
    if declared:
        fields["web"].update(declared)
    if idea:
        fields["idea"] = idea

    def last_check() -> None:
        refuse_second_claim(ctx, trial, values, code, record)
        if not ctx.sees_record and (known := other_claim(ctx, trial, values, ctx.whole_ledger)[0]):
            _not_judged_again(fields, record, known)
        if drawn:                                # another call of the session may have registered one since
            copied = _copy_of_own(ctx, trial, values)
            for key in drawn:
                fields[key]["copy_of_own"] = copied

    try:
        # and once more with the ledger's lock held: calls of one run, and other runs, may be
        # registering at the same moment
        card = ctx.ledger.write_signal(fields, code, check=last_check)
    except AlreadyRegistered as e:
        # another call registered this trial after the check above and before this write
        raise Rejected("trial", f"that trial is already registered as {e.signal_id}",
                       outcome=trial["outcome"], record=record, code=code) from None
    told = as_told(card)
    if told["status"] != "duplicate":
        _cache(ctx, card["signal_id"], values)       # later tests in this run are compared with it
    behind = ctx.ledger.trials_behind_signal(card["signal_id"])
    result = {"signal_id": card["signal_id"], "status": told["status"], "duplicate_of": told["duplicate_of"],
              "most_similar": told["most_similar"], "not_compared_with": told["not_compared_with"], "seen_through": ctx.cap,
              "trials_behind": {"trial_ids": len(behind["trial_ids"]), "trials": behind["trials"]},
              "card": f"Its measurements are those of {trial_id}. search_ledger with the id {card['signal_id']} gives the "
                      "full card."}
    if fast is not None:
        result["needs_fast_action"] = fast
    if unseen is not None:
        # the fact and the length of the stretch, never what was measured there (nor whether it could be)
        if ctx.interval == "5m":
            first, last = (ctx.record.get("blocks") or {}).get("signal_test") or [None, ctx.unseen_through]
            result["unseen"] = {"from": first, "through": last, "note": unseen_note_intraday(first, last)}
        else:
            bars = ctx.settings["finder_unseen_bars"]
            result["unseen"] = {"bars": bars, "note": unseen_note(bars)}
    return Reply(result=result, code=code, outcome=trial["outcome"], signal_id=card["signal_id"], record=record)


# ---------- correct_signal ----------

def correct_signal(ctx: RunContext, args: dict) -> Reply:
    """Input: {"signal_id": a signal this run registered, "correction": text}. The text is added to the card
    (`corrections`) and changes nothing on it: the first text, the code and the measurements stay. Runs no
    code and counts no trial. Output: {"signal_id", "corrections" (how many the card has now)}."""
    inp = Inputs(args, "signal_id", "correction")
    signal_id, correction = inp.text("signal_id", 60), inp.text("correction", MAX_CORRECTION)
    inp.check()
    cards = [*ctx.ledger.signals(), *(ctx.ledger.stock_signals() if ctx.record.get("stock_ranking") else ())]
    own = [c["signal_id"] for c in cards if c.get("run") == ctx.run_id]
    if signal_id not in own:
        raise Rejected("signal", f"this run did not register {signal_id!r}; it can correct "
                                 f"{', '.join(own[-20:]) or 'nothing yet: register_signal comes first'}")
    count = ctx.ledger.add_correction(signal_id, correction, MAX_CORRECTIONS)
    if count is None:
        raise Rejected("signal", f"{signal_id} has {MAX_CORRECTIONS} corrections, the most a card takes")
    return Reply(result={"signal_id": signal_id, "corrections": count}, record={"corrected": signal_id})
