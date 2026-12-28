"""How a finder's session ends: close_session, the overview it is shown first, and the dead ends it
hands over.

Two settings of config/research.yaml, frozen in the run's record, each switch one part on:

- `closing_step`: the first call that wants to close the session, close_session or
  report_nothing_found, does not close it. It answers with an overview of what the session has
  measured and read and what it has not. The next call closes. The overview is given once a session,
  and not when the budget is nearly used up: then the first call closes.
- `dead_ends`: a call that closes takes a short list of what was tried and dropped, which later
  finders of the same store find with search_ledger.

With both off there is no close_session, and everything else is as it was. A session that ends without
closing is a session like any other.

The overview is made from the trial log alone (`looked_at`, `series` and `outcome` of the calls that
succeeded), so it says what the engine saw and nothing the agent said. It holds counts and names in
alphabetical order: no advice, no ranking, and nothing about how anything did.
"""
from __future__ import annotations

from ..outcomes import GROUP_KIND, OUTCOME_KINDS
from ..ledger import now_utc
from ..runs import RunContext
from .common import Inputs, Rejected, Reply

SWITCHES = ("closing_step", "dead_ends")
MAX_DEAD_ENDS = 10             # in one call
MAX_DEAD_ENDS_KEPT = 20        # of one session
MAX_TRIED, MAX_SEEN, MAX_HORIZON_TEXT = 200, 300, 40
OTHER = "other"                # a kind of outcome that is not on the menu
ALL = "all"                    # every fund of the store
NEARLY_USED_UP = 0.05          # the share of the calls or trials left at which nothing new can be started
MAX_NAMES = 300                # characters of one list of names in the overview

OVERVIEW_NOTE = ("From this session's calls that succeeded. An outcome counts as measured when test_signal measured it, or "
                 "explore or chart asked study for it; what code worked out another way is not known here. A fund or "
                 "series counts as read when code or a chart read it.")
DEAD_ENDS_NOTE = ("What earlier sessions tried and dropped, in the agents' own words: it was tried this way, and this is what was "
                  "seen. The engine has not checked it, and agents sometimes make a mistake, misread a result or miss something. "
                  "So take it as evidence and not as a verdict: when you have a reason to think an idea deserves another look, "
                  "test it yourself, in this form or another.")
OPEN_NOTE = "The session is still open: carry on with any tool, or call {by} to close it. This overview is shown once."
NOTHING_REGISTERED = "this session has registered no signal, so report_nothing_found closes it"

_FIRST_CALL = ("The first call does not close: it returns an overview, made by the engine from this session's record, of the "
               "outcomes, funds and series that have been measured or read and those that have not, and of the calls and "
               "trials left. Then carry on with any tool, or call again to close. This happens once a session, and not when "
               "the calls or trials are nearly used up.")
_HAND_OVER = (f"`dead_ends` hands over what you tried that did not hold up, at most {MAX_DEAD_ENDS}, for later sessions to "
              "find with search_ledger. Say what you did and what you saw; another form of the idea may still hold. Send [] "
              "for none, and on a second call only what is new.")
_SEARCH = ("\n\nSend the group `dead_ends` for what earlier sessions tried and dropped, in their own words. The engine has not "
           "checked it and agents can be wrong, so it is evidence and not a verdict. Other lists only give their number.")
CLOSE_FIRST = ("The session is still open: carry on while something is worth trying. When you believe nothing more is, call "
               "close_session before your final report.")


def switches(record: dict | None) -> dict[str, bool]:
    """The two settings as a run froze them. Off without a record, and in one from before they existed."""
    settings = ((record or {}).get("measured_with") or {}).get("settings") or {}
    return {name: settings.get(name) is True for name in SWITCHES}


# ---------- what the agent is told ----------

def dead_ends_schema(intraday: bool) -> dict:
    kinds = [*OUTCOME_KINDS, *([] if intraday else [GROUP_KIND]), OTHER]
    return {"type": "array", "maxItems": MAX_DEAD_ENDS, "description": "What you tried that did not hold up. May be empty.",
            "items": {"type": "object", "additionalProperties": False,
                      "required": ["tried", "funds", "outcome_kind", "horizon", "seen"], "properties": {
                          "tried": {"type": "string", "maxLength": MAX_TRIED, "description": "The idea, and how it was tried, in a line."},
                          "funds": {"type": "array", "minItems": 1, "items": {"type": "string"},
                                    "description": f'The funds it was tried on, or ["{ALL}"].'},
                          "outcome_kind": {"type": "string", "enum": kinds},
                          "horizon": {"type": "string", "maxLength": MAX_HORIZON_TEXT,
                                      "description": "The window or windows." if intraday else "In bars; several are fine."},
                          "seen": {"type": "string", "maxLength": MAX_SEEN, "description": "What you saw that made you drop it, and any doubt you have."}}}}


def close_session_definition(record: dict) -> tuple[str, dict]:
    """(description, input schema) of close_session for this run."""
    on, intraday = switches(record), record.get("interval") == "5m"
    parts = ["Closes a session that has registered at least one signal. Registering does not end a session: call this when you "
             "believe nothing more is worth trying, before your final report. A session that registered nothing is closed with "
             "report_nothing_found."]
    parts += [_FIRST_CALL] * on["closing_step"] + [_HAND_OVER] * on["dead_ends"]
    parts.append("It counts no trial. Once the session is closed, explore, chart, test_signal and register_signal no longer run.")
    fields = {"dead_ends": dead_ends_schema(intraday)} if on["dead_ends"] else {}
    return "\n\n".join(parts), {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def report_definition(record: dict | None, description: str, schema: dict) -> tuple[str, dict]:
    """The same of report_nothing_found: as it is with both settings off, and what each adds."""
    on = switches(record)
    if on["closing_step"]:
        description += (f"\n\n{_FIRST_CALL} Send the whole report each time. If you stop without calling again, and register "
                        "nothing, the report you sent first is recorded.")
    if on["dead_ends"]:
        description += f"\n\n{_HAND_OVER}"
        schema = {**schema, "properties": {**schema["properties"], "dead_ends": dead_ends_schema(record.get("interval") == "5m")},
                  "required": [*schema["required"], "dead_ends"]}
    return description, schema


def search_definition(record: dict | None, description: str, schema: dict) -> tuple[str, dict]:
    """The same of a finder's search_ledger, which `dead_ends` gives one more group."""
    if not switches(record)["dead_ends"]:
        return description, schema
    group = schema["properties"]["group"]
    return description + _SEARCH, {**schema, "properties": {
        **schema["properties"], "group": {**group, "enum": [*group["enum"], "dead_ends"]}}}


# ---------- the overview ----------

def _names(names, of: int) -> str:
    """Names in alphabetical order, as many as fit in MAX_NAMES characters and how many more there are."""
    names = sorted(names)
    if not names or (len(names) == of and of > 1):
        return f"all {of}" if names else "none"
    shown = names
    while len(", ".join(shown)) > MAX_NAMES:
        shown = shown[:-1]
    return ", ".join(shown) + (f" and {len(names) - len(shown)} more" if len(shown) < len(names) else "")


def _measured_in(trial: dict) -> dict[str, dict]:
    """{kind: {"funds", "over"}}: the outcomes one call of the trial log measured."""
    outcome = trial.get("outcome")
    if trial["tool"] != "test_signal" or not outcome:
        return (trial.get("looked_at") or {}).get("outcomes") or {}
    funds = outcome.get("symbols") or [outcome[k] for k in ("symbol", "symbol_b") if outcome.get(k)]
    return {outcome["kind"]: {"funds": funds, "over": [outcome.get("horizon") or outcome.get("window")]}}


def _left(ctx: RunContext) -> dict[str, tuple[int, int]]:
    """{"tool_calls", "trials"}: (used, left), this call counted as the tool server will count it."""
    from ..agents.settings import load_budget
    budget, totals = load_budget(ctx.inst), ctx.ledger.run_totals(ctx.run_id)
    return {"tool_calls": (totals["calls"] + 1, max(0, budget.max_tool_calls - totals["calls"] - 1)),
            "trials": (totals["trials"], max(0, budget.max_trials - totals["trials"]))}


def overview(ctx: RunContext) -> dict:
    """What this session has measured and read and what it has not, and what is left of its budget."""
    calls = [t for t in ctx.ledger.trials(ctx.run_id) if t["status"] == "ok"]
    over: dict[str, set] = {}
    outcome_funds, read, series = set(), set(), set()
    for t in calls:
        for kind, found in _measured_in(t).items():
            over.setdefault(kind, set()).update(found["over"])
            outcome_funds.update(found["funds"])
        read.update((t.get("looked_at") or {}).get("funds") or ())
        series.update(t.get("series") or ())
    kinds = [*OUTCOME_KINDS, *([] if ctx.interval == "5m" else [GROUP_KIND])]
    funds, offered = ctx.market.symbols, ctx.series_names
    out = {name: f"{used} used, {left} left" for name, (used, left) in _left(ctx).items()}
    # horizons in bars first, in order of length, then the windows that have a name
    out["horizons_measured"] = {k: ", ".join(map(str, sorted(over[k], key=lambda o: (isinstance(o, str), o))))
                                for k in kinds if k in over} or "none"
    out["outcomes_never_measured"] = _names([k for k in kinds if k not in over], len(kinds))
    out["funds_read_but_never_an_outcome"] = _names([f for f in funds if f in read - outcome_funds], len(funds))
    out["funds_never_read"] = _names([f for f in funds if f not in read | outcome_funds], len(funds))
    if offered:
        out["series_never_read"] = _names([s for s in offered if s not in series], len(offered))
    if ctx.record.get("stock_groups") and not any(t["tool"] == "stock_group" for t in calls):
        out["stock_group"] = "never used"
    return {**out, "how_counted": OVERVIEW_NOTE}


def asks_first(ctx: RunContext, by: str, report: dict | None = None) -> bool:
    """Whether this call, which wants to close the session, is answered with the overview instead: once a
    session, with the step on and enough of the budget left to go on with. `report`: what a
    report_nothing_found call sent, kept in case the session ends there (`end_run`)."""
    if not ctx.settings["closing_step"] or any(left <= NEARLY_USED_UP * (used + left) for used, left in _left(ctx).values()):
        return False
    return ctx.ledger.begin_closing(ctx.run_id, {"by": by, **({"report": report} if report else {})})


def show_overview(ctx: RunContext, by: str, handed: dict) -> Reply:
    shown = overview(ctx)
    return Reply(result={"assignment": "open", "overview": shown, **handed, "note": OPEN_NOTE.format(by=by)},
                 record={"overview": shown})


# ---------- dead ends ----------

def take_dead_ends(ctx: RunContext, inp: Inputs, required: bool = True) -> list[dict]:
    """The `dead_ends` of a call, ready for the ledger; with every problem noted in `inp`."""
    if not ctx.settings["dead_ends"]:
        return []
    given = inp.args.get("dead_ends")
    if given is None and not required:
        return []
    if not isinstance(given, list) or len(given) > MAX_DEAD_ENDS:
        inp.problem(f"dead_ends must be a list of at most {MAX_DEAD_ENDS} entries; send [] when there is nothing to hand over")
        return []
    return [_dead_end(ctx, inp, i, entry) for i, entry in enumerate(given, 1)]


def _dead_end(ctx: RunContext, inp: Inputs, number: int, given) -> dict:
    if not isinstance(given, dict):
        inp.problem(f"dead_ends, entry {number}: it must be an object with tried, funds, outcome_kind, horizon and seen")
        return {}
    if isinstance(given.get("horizon"), int):
        given = {**given, "horizon": str(given["horizon"])}
    one = Inputs(given, "tried", "funds", "outcome_kind", "horizon", "seen")
    entry = {"tried": one.text("tried", MAX_TRIED), "outcome_kind": one.text("outcome_kind", 40),
             "horizon": one.text("horizon", MAX_HORIZON_TEXT), "seen": one.text("seen", MAX_SEEN)}
    kinds = [*OUTCOME_KINDS, *([] if ctx.interval == "5m" else [GROUP_KIND]), OTHER]
    if entry["outcome_kind"] and entry["outcome_kind"] not in kinds:
        one.problem(f"outcome_kind must be one of: {', '.join(kinds)}")
    funds = given.get("funds")
    if not isinstance(funds, list) or not funds or (funds != [ALL] and any(f not in ctx.market.symbols for f in funds)):
        one.problem(f'funds must be a list of funds from list_universe, or ["{ALL}"]')
    else:
        entry["funds"] = list(dict.fromkeys(funds))
    for problem in one.problems:
        inp.problem(f"dead_ends, entry {number}: {problem}")
    return {**entry, "run": ctx.run_id, "role": ctx.role, "store": ctx.store, "store_kind": ctx.store_kind,
            "seen_through": ctx.cap}


def hand_over(ctx: RunContext, entries: list[dict]) -> dict:
    """Record a call's dead ends. What its reply says of them: the ids they got, and how many were past
    the number one session may keep."""
    if not ctx.settings["dead_ends"]:
        return {}
    ids, past = ctx.ledger.write_dead_ends(ctx.run_id, entries, MAX_DEAD_ENDS_KEPT) if entries else ([], 0)
    return {"dead_ends_recorded": ids,
            **({"dead_ends_not_recorded": f"{past}: a session keeps at most {MAX_DEAD_ENDS_KEPT}"} if past else {})}


# ---------- close_session ----------

def close_session(ctx: RunContext, args: dict) -> Reply:
    """Input: {"dead_ends": a list, when that setting is on}, else {}.

    With `closing_step` on, the first call of the session answers {"assignment": "open", "overview",
    "note"} and closes nothing. Any other call closes the run's assignment and answers {"assignment":
    "closed", "signals"}: the signals the run registered. A run that registered none is
    refused with check `nothing_registered`: report_nothing_found closes it. Runs nothing and counts no trial.
    """
    inp = Inputs(args, *(("dead_ends",) if ctx.settings["dead_ends"] else ()))
    entries = take_dead_ends(ctx, inp)
    inp.check()
    signals = [c["signal_id"] for c in ctx.ledger.signals() if c.get("run") == ctx.run_id]
    first = asks_first(ctx, "close_session")
    if not first and not signals:
        raise Rejected("nothing_registered", NOTHING_REGISTERED)
    handed = hand_over(ctx, entries)
    if first:
        return show_overview(ctx, "close_session" if signals else "report_nothing_found", handed)
    ctx.record = ctx.ledger.update_run(ctx.run_id, f"run {ctx.run_id}: assignment closed", assignment_closed={
        "by": "close_session", "time": now_utc()})
    return Reply(result={"assignment": "closed", "signals": signals, **handed})
