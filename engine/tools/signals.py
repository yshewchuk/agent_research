"""test_signal and register_signal."""
from __future__ import annotations

import io

import numpy as np

from ..ledger import AlreadyRegistered, LedgerError
from ..lookahead import registration_bands, run_lookahead_test, test_bands
from ..measure import measure_signal, spearman
from ..outcomes import BASELINE_NAMES, baseline_values, outcome_values, parse_outcome
from ..runs import RunContext
from .common import MAX_FREE_FORM, Inputs, Rejected, Reply, no_later, static_check

MAX_SOURCES = 20
# the statuses of a signal card. New work is compared with the first two; a duplicate is left
# out, since whatever it duplicates is already there to compare with.
#   registered            compared with every registered signal it was allowed to see
#   registered_unchecked  as above, except that some of them could not be recomputed (their
#                         stored code no longer runs on the store), so it may duplicate one of
#                         those; the card lists them under `not_compared_with`
#   duplicate             too close to the signal named in `duplicate_of`
COMPARED_STATUSES = ("registered", "registered_unchecked")


# ---------- values of signals already registered ----------

def _cached(ctx: RunContext, signal_id: str, bars: int) -> np.ndarray | None:
    f = ctx.registered_dir / f"{signal_id}.npy"
    if not f.is_file():
        return None
    arr = np.load(io.BytesIO(f.read_bytes()), allow_pickle=False)
    return arr if arr.dtype == np.float64 and arr.shape == (bars,) else None


def _cache(ctx: RunContext, signal_id: str, values: np.ndarray | None) -> None:
    ctx.registered_dir.mkdir(exist_ok=True)
    if values is None:
        (ctx.registered_dir / f"{signal_id}.failed").write_text("")
    else:
        with open(ctx.registered_dir / f"{signal_id}.npy", "wb") as fh:
            np.save(fh, np.asarray(values, dtype=np.float64), allow_pickle=False)


def registered_values(ctx: RunContext) -> tuple[list[dict], list[str]]:
    """Registered signals of the run's store with their values on the run's own capped data:
    [{"signal_id", "title", "outcome_key", "values"}], and the ids that could not be recomputed.

    The values are recomputed by running each card's stored code through the runner, once per
    run (they are kept beside the working copy and deleted with it). Duplicates are left out,
    and so is work seen through a later date than this run's cap: the same rule search_ledger
    applies, so that a run with an earlier cap learns nothing from being compared with it.
    """
    bars = len(ctx.market)
    found, failed = [], []
    for card in ctx.ledger.signals():
        if card.get("store") != ctx.store or card.get("status") not in COMPARED_STATUSES:
            continue
        if not no_later(card.get("seen_through"), ctx.cap):
            continue
        sid = card["signal_id"]
        values = _cached(ctx, sid, bars)
        if values is None and not (ctx.registered_dir / f"{sid}.failed").exists():
            # stored code of an earlier, registered signal: not code submitted in this call, so it
            # goes to the runner directly and does not mark the call as having run code
            run = ctx.runner.run("signal", ctx.ledger.read_code(card["code_sha256"]), ctx.data, tag=ctx.run_id)
            values = run.arrays["signal"] if run.ok else None
            _cache(ctx, sid, values)
        if values is None:
            failed.append(sid)
        else:
            found.append({"signal_id": sid, "title": card.get("title"), "outcome_key": card.get("outcome_key"),
                          "values": values})
    return found, failed


def values_of(ctx: RunContext, ids: list[str]) -> dict[str, np.ndarray]:
    """The values of these registered signals on the run's own capped data, one per bar, for
    code that reads them (a strategy, explore, chart). Each must be a signal of the run's store
    seen through no later than the run's cap. The values are recomputed from the signal's stored
    code by the engine, once per run. Raises Rejected("signals") naming every problem; nothing
    submitted in the call has run at that point.

    The values are trusted to be free of look-ahead on the strength of the look-ahead test the
    signal passed when it was registered: they are computed once over the whole capped history,
    not bar by bar."""
    if "signal_values" not in ctx.cache:
        ctx.cache["signal_values"] = {}
    known: dict = ctx.cache["signal_values"]
    bars, problems = len(ctx.market), []
    for sid in ids:
        if sid in known:
            continue
        try:
            card = ctx.ledger.read_signal(sid)
        except LedgerError:
            problems.append(f"there is no registered signal {sid}")
            continue
        if card.get("store") != ctx.store:
            problems.append(f"{sid} was registered on other data and cannot be used here")
            continue
        if not no_later(card.get("seen_through"), ctx.cap):
            problems.append(f"{sid} was found on data seen through a later date than this run's cap")
            continue
        values = _cached(ctx, sid, bars)
        if values is None and not (ctx.registered_dir / f"{sid}.failed").exists():
            run = ctx.runner.run("signal", ctx.ledger.read_code(card["code_sha256"]), ctx.data, tag=ctx.run_id)
            values = run.arrays["signal"] if run.ok else None
            _cache(ctx, sid, values)
        if values is None:
            problems.append(f"{sid} could not be recomputed on this data")
            continue
        known[sid] = values
    if problems:
        raise Rejected("signals", "; ".join(problems))
    return {sid: known[sid] for sid in ids}


# ---------- test_signal ----------

def test_signal(ctx: RunContext, args: dict) -> Reply:
    """Input: {"code": text of `signal(data)`, "outcome": {"kind", "symbol", "horizon", and
    "symbol_b" for forward_relative_return}, "note": optional text}.

    The code passes the static check and the look-ahead test, or the call is rejected (a
    look-ahead rejection counts one trial, since the code ran). Output:
    {"outcome", "baseline" (the baseline predictor's name), "bars", "measurements" (the standard
    set, see docs/measurements.md), "free_form" (the dict the function returned, at most 20
    numbers), "trials_counted"}. Signal values are never returned.
    """
    inp = Inputs(args, "code", "outcome", "note")
    note = inp.text("note", 500, required=False)
    spec = inp.take(parse_outcome, args.get("outcome"), ctx.market.symbols, ctx.settings["max_horizon"])
    outcome = spec.as_dict() if spec else None
    code = inp.code("signal")
    inp.check(outcome=outcome)
    static_check(ctx, code, outcome=outcome)

    test = run_lookahead_test(ctx.submitted, code, ctx.data, tag=ctx.run_id,
                              edges=test_bands(ctx.settings["lookahead_bands"]))
    record = {"outcome_key": spec.key(), "lookahead": test.record(), "note": note}
    if test.error:
        return Reply(status="error", error=test.error, outcome=outcome, record=record)
    if not test.passed:
        raise Rejected("look_ahead", test.message, outcome=outcome, record=record)
    free_form = test.full.payload["extras"]
    if len(free_form) > MAX_FREE_FORM:
        raise Rejected("free_form", f"the free-form result holds {len(free_form)} values; at most {MAX_FREE_FORM} "
                                    "are allowed, because each one counts as a trial",
                       outcome=outcome, record=record)

    market = ctx.market
    registered, failed = registered_values(ctx)
    for r in registered:
        r["same_outcome"] = r["outcome_key"] == spec.key()
    m = measure_signal(test.full.arrays["signal"], outcome_values(market, spec), baseline_values(market, spec),
                       market.labels(), market.calendar, spec.horizon, registered,
                       seed=ctx.settings["bootstrap_seed"], samples=ctx.settings["bootstrap_samples"])
    m["registered"]["could_not_recompute"] = failed
    counted = 1 + len(free_form)
    record["free_form"] = free_form
    return Reply(result={"outcome": outcome, "baseline": BASELINE_NAMES[spec.kind], "bars": len(market),
                         "measurements": m, "free_form": free_form, "trials_counted": counted},
                 trials=counted, outcome=outcome, measurements=m, record=record)


# ---------- register_signal ----------

def _sources(args: dict) -> list[str]:
    v = args.get("sources")
    if v is None:
        return []
    if not isinstance(v, list) or len(v) > MAX_SOURCES or not all(isinstance(s, str) and 0 < len(s) <= 300 for s in v):
        raise Rejected("input", f"sources must be a list of at most {MAX_SOURCES} texts of at most 300 characters")
    return [s.strip() for s in v]


def register_signal(ctx: RunContext, args: dict) -> Reply:
    """Input: {"trial_id": a passing test_signal trial of this run, "title", "predicts" (what it
    predicts), "reason" (the economic reason), "sources": optional list of texts, "notes":
    optional text}.

    The engine copies the code, the outcome and the measurements from the trial; the caller
    cannot supply them. Before anything is written the look-ahead test is run again on that code
    with a denser set of cut-offs; if it fails, the call is rejected (counting one trial) and no
    card is written. Output: {"signal_id", "status", "duplicate_of", "most_similar" ({signal_id,
    title, rank_correlation} or null), "not_compared_with", "seen_through" (the run's cap),
    "trials_behind", "outcome", "measurements"}.

    "status" is "duplicate" when the signal is too close to a registered one, else "registered".
    If some registered signals could not be recomputed for the comparison, their ids are in
    "not_compared_with" and a signal that is not a duplicate of the others gets the status
    "registered_unchecked" instead: nothing says it is new with respect to those.
    """
    inp = Inputs(args, "trial_id", "title", "predicts", "reason", "sources", "notes")
    trial_id = inp.text("trial_id", 120)
    title, predicts = inp.text("title", 120), inp.text("predicts", 500)
    reason, notes = inp.text("reason", 2000), inp.text("notes", 4000, required=False)
    sources = inp.take(_sources, args)
    inp.check()

    trial = ctx.ledger.find_trial(trial_id)
    if trial is None:
        raise Rejected("trial", f"there is no trial {trial_id[:60]!r}")
    if trial["run"] != ctx.run_id:
        raise Rejected("trial", "that trial belongs to another run; a signal is registered from a passing "
                                "test_signal trial of the same run")
    if trial["tool"] != "test_signal":
        raise Rejected("trial", f"that trial is a {trial['tool']} call; only a test_signal trial can be registered")
    if trial["status"] != "ok":
        raise Rejected("trial", f"that trial did not pass (its status is '{trial['status']}'); only a passing "
                                "test_signal trial can be registered")
    # asked here first so that a repeated call costs nothing; the check that decides is made by
    # the ledger when the card is written, with its lock held (see write_signal)
    already = [c["signal_id"] for c in ctx.ledger.signals() if c.get("trial_id") == trial_id]
    if already:
        raise Rejected("trial", f"that trial is already registered as {already[0]}")

    # a second, denser look-ahead test before anything is written: more cut-offs than test_signal
    # uses, from a fresh hidden seed. Its full run also gives the values to compare with.
    code = ctx.ledger.read_code(trial["code_sha256"])
    test = run_lookahead_test(ctx.submitted, code, ctx.data, tag=ctx.run_id,
                              edges=registration_bands(ctx.settings["lookahead_bands_at_registration"]))
    record = {"registered_from": trial_id, "lookahead": test.record()}
    if test.error:
        return Reply(status="error", error=test.error, code=code, outcome=trial["outcome"], record=record)
    if not test.passed:
        raise Rejected("look_ahead", test.message, outcome=trial["outcome"], record=record, code=code)
    values = test.full.arrays["signal"]
    have = np.isfinite(values)
    registered, not_compared = registered_values(ctx)
    most = None
    for other in registered:
        both = have & np.isfinite(other["values"])
        rho = spearman(values[both], other["values"][both])
        if rho is not None and (most is None or abs(rho) > abs(most["rank_correlation"])):
            most = {"signal_id": other["signal_id"], "title": other["title"], "rank_correlation": rho}
    threshold = ctx.settings["duplicate_threshold"]
    duplicate = most is not None and abs(most["rank_correlation"]) > threshold

    ancestry = [t["id"] for t in ctx.ledger.trials(ctx.run_id)]
    # a signal that could not be compared with everything is not passed off as checked
    status = "duplicate" if duplicate else "registered_unchecked" if not_compared else "registered"
    fields = {
        "status": status,
        "duplicate_of": most["signal_id"] if duplicate else None,
        "most_similar": most, "duplicate_threshold": threshold, "not_compared_with": not_compared,
        "title": title, "predicts": predicts, "reason": reason, "sources": sources, "notes": notes,
        "outcome": trial["outcome"], "outcome_key": trial.get("outcome_key"),
        "store": ctx.store, "store_kind": ctx.store_kind, "seen_through": ctx.cap,
        "run": ctx.run_id, "role": ctx.role, "trial_id": trial_id, "ancestry": ancestry,
        "measurements": trial["measurements"], "free_form": trial.get("free_form") or {},
    }
    try:
        card = ctx.ledger.write_signal(fields, code)
    except AlreadyRegistered as e:
        # another call registered this trial after the check above and before this write
        raise Rejected("trial", f"that trial is already registered as {e.signal_id}",
                       outcome=trial["outcome"], record=record, code=code) from None
    if not duplicate:
        _cache(ctx, card["signal_id"], values)       # later tests in this run are compared with it
    behind = ctx.ledger.trials_behind_signal(card["signal_id"])
    return Reply(result={"signal_id": card["signal_id"], "status": card["status"], "duplicate_of": card["duplicate_of"],
                         "most_similar": most, "not_compared_with": not_compared, "seen_through": ctx.cap,
                         "trials_behind": {"trial_ids": len(behind["trial_ids"]), "trials": behind["trials"]},
                         "outcome": trial["outcome"], "measurements": trial["measurements"]},
                 code=code, outcome=trial["outcome"], signal_id=card["signal_id"], record=record)
