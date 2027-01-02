"""rank_stocks, and registration of what it tested. The engine's module `stock_ranking` has the measurement.

One call is one line in the trial log, whatever the number of outcomes, and counts a trial for each. Each outcome can
be registered by itself. Its card lies apart from the other signals (`Ledger.stock_signals`) and keeps both functions,
`when`, the outcome and the rules on who takes part, so that the signal can be worked out again from it."""
from __future__ import annotations

import ast
import json
from functools import partial

import numpy as np

from .. import stock_ranking as measuring
from ..confirmation import confirmation
from ..ledger import AlreadyRegistered
from ..lookahead import equal_bands, registration_bands, run_lookahead_test, same_bars, test_bands
from ..own_work import OwnWork, as_told
from ..payoff import _short as shortened
from ..runner import RunnerError, series_named
from ..runs import RunContext, UnseenUnavailable
from ..sandbox.stock_groups import MAX_CODE, SCORE_FIELDS, SCORES, Program
from ..stock_groups import GroupError
from ..storage import Unreachable, open_storage
from . import stock_groups
from .common import Inputs, Rejected, Reply, json_safe, no_later, static_check
from .kept_values import KeptGroups, KeptOrders, KeptValues
from .signals import (COMPARED_STATUSES, READ_LATER_DATA, READ_LATER_MESSAGE, UNSEEN_BANDS, ask_about_pages, declared_origin,
                      enough_windows, held_back_discount, read_besides_bars, unseen_note)

MAX_OUTCOMES = 6
DESCRIPTION = (
    "Put the US stocks of a large sample in order each day, and learn whether the best ones later do better than the rest. "
    "You send formulas and get figures about the whole order. No stock is ever shown or named.\n"
    "code holds two functions, each with one return expression over arrays of days by stocks: select(s) returns booleans, the "
    "stocks that may take part, and score(s) numbers, the higher the better. rank(x) gives each stock's place among that "
    "day's members, from 0 for the lowest to 1 for the highest. The following example shows the form.\n"
    "def select(s): return s.low + 17 > s.high / 3\n"
    "def score(s): return rank(s.open * 7 - s.close / 11)\n"
    "when is optional: ordinary code with a function when(data), which returns True on the days that count. It reads what "
    "test_signal code reads. The figures for the other days stand beside those for the days you choose.\n"
    "outcomes: what each stock does next, over 3, 5, 10, 20, 40 or 60 sessions. A return runs from the open after the day to "
    "the open that many sessions later, with dividends. Volatility and volume are measured against what the stock's own past "
    "leads one to expect, so a score has to say more than that. Each outcome counts one trial.\n"
    "The reply also gives refs of series: the daily return of the best stocks by your score, and of all that took part. Read one "
    'with data.ref("ID"), the literal ID written out, in the code of explore, chart, test_signal and when, or plot it in chart with '
    '{"series": [{"ref": "ID"}]}.\n'
    "list_universe gives the columns, the operations and what each figure is, under rank_stocks."
)
SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["code", "outcomes"],
    "properties": {
        "code": {"type": "string", "maxLength": MAX_CODE, "description": "select(s) and score(s) as Python expressions."},
        "when": {"type": "string", "description": "Optional. Code with when(data): a pandas Series over data.days, True on the days that count."},
        "outcomes": {"type": "array", "minItems": 1, "maxItems": MAX_OUTCOMES,
                     "items": {"type": "string", "enum": list(measuring.OUTCOMES)}},
        "note": {"type": "string", "description": "Optional. A short note for the trial log."},
    },
}
OUTCOME_FIELD = {"type": "string", "enum": list(measuring.OUTCOMES),
                 "description": "Only for a rank_stocks trial with several outcomes: the one to register."}
REGISTER_NOTE = " A trial of rank_stocks is registered in the same way, one outcome at a time."

FIGURES = {
    "rank_correlation": "how well the order by score agrees with the order by outcome across a day's stocks, from -1 to 1, the mean "
                        "over the days; a day is one observation",
    "rank_correlation_range_90": "the 90% range of that mean, from resampling blocks of days",
    "independent_observations": "how many outcome windows that do not overlap the days hold",
    "fifths": "the mean outcome of each fifth of the stocks, lowest scores first, less the mean of all that took part",
    "best": "the same for the 5, 10, 20 and 30 highest scores, equally weighted",
    "without_market": "returns only: the same once each stock's usual movement with the average of the sample is taken out",
    "best_fifth_and_rest": "the highest fifth, then the others: usual volatility a year, and how far a stock moves when the sample's "
                           "average moves by 1",
    "best_30_replaced": "the share of the best 30 that is no longer among them a day later, and after the outcome's sessions",
    "ten_best_picks": "returns only: the share of the best 30's gain over all stocks that comes from its ten best single picks, on "
                      "days whose windows do not overlap; null when there is no gain",
    "stability": "the same figures year by year",
    "took_part": "stocks a day and stock-days measured; days not counted have too few stocks, or end before the outcome does; "
                 "flagged: left out, since the data behind the return is doubtful; not_traded_next_day: left out, since there was no "
                 "open to buy at; vanished: last traded inside the window, so the last price counts and the rest is cash; "
                 "vanished_after_a_fall: of these, the ones that had lost more than half and lose a further part",
    "other_days": "with when: the same figures for the days you did not choose",
}
DAILY = ("for each number of sessions: refs of five series, of the best 5, 10, 20 and 30 stocks and of all that took part. Each day's picks "
         "are bought in equal parts at the next open and held that many sessions, so the picks of several days are in hand side by side. "
         "A day's number is what they return from the close before to that day's close, dividends included, as a fraction. Stocks are "
         "picked every day, whatever `when` says. saved_refs has the scores of this session with their numbers of sessions: a ref is "
         f"score.sessions.stocks, where stocks is one of {', '.join(measuring.SERIES)}.")


def interface(ctx: RunContext) -> dict:
    rules, base = ctx.record["stock_ranking"], stock_groups.interface(ctx)
    return {
        "columns": list(SCORE_FIELDS),
        "rows": base["rows"] + " dividend is what was paid since the previous row as a fraction of the previous close: add it to "
                               "close_return for the return with dividends.",
        "sample_part": base["sample_part"], "flag_reason": base["flag_reason"],
        "expressions": stock_groups.EXPRESSIONS + " rank(x) compares the members of one day, and is missing for other stocks.",
        "takes_part": (f"a member that select lets through, with a score, a close of at least ${rules['least_close']:g} and a traded "
                       f"value of at least ${rules['least_traded_value']:,.0f} on more than half of the last {measuring.TRADED} sessions. "
                       f"A day needs {rules['least_stocks']} such stocks."),
        "outcomes": {
            "return": "from the next open to the open that many sessions later, with dividends",
            "volatility": "how much more or less the returns vary than the stock's own past volatility, over several lengths, leads one to expect",
            "volume": "the same for the shares traded"},
        "vanished": (f"A stock that had lost more than half over its last {measuring.FALL} sessions and is not seen again loses another "
                     f"{rules['vanished_loss']:.0%} on top of its last price."),
        "figures": FIGURES, "daily_returns": DAILY, "known": base["known"],
        "saved_refs": _saved_refs(ctx),
    }


def _saved_refs(ctx: RunContext) -> dict[str, list[int]]:
    """{what the refs of one score begin with: the numbers of sessions there are refs for}"""
    found: dict[str, list[int]] = {}
    for ref, trial in stock_groups.saved(ctx).items():
        if trial["tool"] == "rank_stocks" and ref.endswith(f".{measuring.SERIES[-1]}"):
            score, held, _ = ref.rsplit(".", 2)
            found.setdefault(score, []).append(int(held))
    return found


# ---------- the days that count ----------

def _as_signal(when: str) -> str:
    """`when` as the signal code that the look-ahead test runs."""
    return f"{when}\n\n\ndef signal(data):\n    return when(data)\n"


def _names_when(when: str) -> None:
    try:
        names = [node.name for node in ast.parse(when).body if isinstance(node, ast.FunctionDef)]
    except (SyntaxError, ValueError, RecursionError):
        return                                               # the static check says what is wrong
    if names.count("when") != 1 or "signal" in names:
        raise Rejected("input", "when must hold one function named when(data), and none named signal")


def _days_chosen(ctx: RunContext, when: str, data, edges, record: dict, tag: str) -> np.ndarray:
    """One value per session, 1 for the days that count, after the look-ahead test that any signal code goes through."""
    test = run_lookahead_test(ctx.submitted, _as_signal(when), data, tag=ctx.run_id, edges=edges)
    record["lookahead"][tag] = test.record()
    if test.error:
        raise _Failed(test.error)
    if not test.passed:
        raise Rejected("look_ahead", test.message, record=record)
    chosen = np.asarray(test.full.arrays["signal"], dtype=np.float64)
    if not np.isin(chosen[~np.isnan(chosen)], (0, 1)).all():
        raise Rejected("when", "when(data) must return True or False for each day", record=record)
    return chosen


class _Failed(Exception):
    """The submitted code did not run to its end."""

    def __init__(self, error: dict):
        super().__init__()
        self.error = error


def _scores(ctx: RunContext, runner, code: str, keys, edges):
    return measuring.compute_scores(open_storage(ctx.inst), _index(ctx), runner, ctx.run_id, keys, code, edges)


def _index(ctx: RunContext) -> str:
    return ctx.record["measured_with"]["store_index_sha256"]


def _measured(ctx: RunContext, market, scores, outcomes, rules, when=None, start=0, first=0, daily=None) -> dict:
    """`start`: the session of `market` that the scores begin with."""
    labels = [market.label(i) for i in range(start, len(market))]
    return json_safe(measuring.measure(open_storage(ctx.inst), _index(ctx), scores, outcomes, rules, labels, when=when, first=first,
                                     seed=ctx.settings["bootstrap_seed"], samples=ctx.settings["bootstrap_samples"],
                                     daily=daily))


# ---------- rank_stocks ----------

def _outcomes(given) -> list[str]:
    if not isinstance(given, list) or not 1 <= len(given) <= MAX_OUTCOMES or len(set(map(str, given))) < len(given) or any(
            o not in measuring.OUTCOMES for o in given):
        raise Rejected("input", f"outcomes must be a list of 1 to {MAX_OUTCOMES} different ones of: {', '.join(measuring.OUTCOMES)}")
    return given


def rank_stocks(ctx: RunContext, args: dict) -> Reply:
    """Input: {"code": select(s) and score(s), "when": optional code with when(data), "outcomes": some of OUTCOMES, "note"}.
    Output: {"outcomes": {outcome: its figures}, "trials_counted", and with `when` what it read}."""
    inp = Inputs(args, "code", "when", "outcomes", "note")
    code = inp.code("select", "(s) and score(s)")
    if code and len(code) > MAX_CODE:
        inp.problem(f"code is longer than {MAX_CODE} characters")
    when, note = inp.text("when", MAX_CODE, required=False), inp.text("note", 500, required=False)
    outcomes = inp.take(_outcomes, args.get("outcomes"))
    if when:
        inp.take(_names_when, when)
    inp.check()
    static_check(ctx, code)
    if when:
        static_check(ctx, when)
    try:
        Program(code, SCORES)
    except ValueError as e:
        raise Rejected("static", str(e)) from None
    except (SyntaxError, OverflowError, RecursionError):
        raise Rejected("static", "use smaller array expressions") from None

    ctx.cache["trials_once_run"] = len(outcomes)
    rules = ctx.record["stock_ranking"]
    record = {"outcomes": outcomes, "when": when, "rules": rules, "note": note, "lookahead": {}}
    edges, chosen, read = test_bands(ctx.settings["lookahead_bands"]), None, []
    try:
        if when:
            frozen = stock_groups.definitions(ctx, code=when)
            data = ctx.signal_data({"stock_groups": frozen})
            read = ctx.cache["series_named"] = series_named(when, data.series_names)
            if frozen:
                record["stock_groups"] = frozen
            chosen = _days_chosen(ctx, when, data, edges, record, "when")
            if not (chosen == 1).any():
                raise Rejected("when", "when(data) chooses no day", record=record)
        scores, record["lookahead"]["scores"] = _scores(ctx, ctx.submitted, code, ctx.market.keys, edges)
    except _Failed as e:
        return Reply(status="error", error=e.error, code=code, record=record)
    except GroupError as e:
        return _not_computed(code, record, e)
    record["ref"] = measuring.score_name(code, rules)
    refs = stock_groups.of_a_score(record["ref"], outcomes)
    daily = measuring.DailyReturns(len(ctx.market), refs, rules)
    figures = _measured(ctx, ctx.market, scores, outcomes, rules, chosen, daily=daily)
    _keep(ctx, code, rules, daily)
    record["figures"] = figures
    result = {"outcomes": shortened(figures), "daily_returns": {f"held {h} sessions": of for h, of in refs.items()},
              "trials_counted": len(outcomes)}
    if read:
        result["series_read"] = read
    floor = ctx.settings["min_independent_windows"]
    if floor:
        result["registration"] = {"min_independent_windows": floor,
                                  "enough": {o: m["independent_observations"] >= floor for o, m in figures.items()}}
    return Reply(result=result, trials=len(outcomes), code=code, record=record)


def _keep(ctx: RunContext, code: str, rules: dict, daily) -> None:
    """The daily returns, for the calls that read them: worked out from these scores, which passed their look-ahead check."""
    kept = KeptGroups(ctx, ctx.market.keys)
    for h in daily.held:
        for stocks, values in zip(measuring.SERIES, daily.table(h).T):
            kept.write({"code": code, "rules": rules, "sessions_held": h, "stocks": stocks}, values)


def _not_computed(code: str, record: dict, e: GroupError) -> Reply:
    return Reply(status="error", code=code, record=dict(record, stopped=e.stopped) if e.too_long else record, error={
        "type": "StockRankingError", "line": None,
        "message": str(e) if e.too_long else "Could not compute the scores. Check the array types and operations."})


# ---------- registration ----------

def _own_order(ctx: RunContext, scores, code: str) -> np.ndarray:
    """This score's order, kept for the sessions that come to compare theirs with it."""
    mine = measuring.order(scores)
    KeptOrders(ctx, ctx.market.keys, mine.shape).write(_definition(code), mine)
    return mine


def _definition(code: str) -> dict:
    return {"code": code, **measuring.ORDER}


class _Earlier:
    """The registered orders this run's store has, each worked out once in a call."""

    def __init__(self, ctx: RunContext, mine: np.ndarray, when: np.ndarray | None):
        self.ctx, self.mine, self.when, self.found = ctx, mine, when, {}
        self.kept, self.values = KeptOrders(ctx, ctx.market.keys, mine.shape), KeptValues(ctx)

    def alike(self, card: dict) -> dict | None:
        """This signal beside that one, or None when that one could not be worked out."""
        sid = card["signal_id"]
        if sid not in self.found:
            self.found[sid] = self._compare(card)
        return self.found[sid]

    def _compare(self, card):
        ctx, code = self.ctx, self.ctx.whole_ledger.read_code(card["code_sha256"])
        its, when = self.kept.read(_definition(code)), None
        if its is None:
            try:
                its = _own_order(ctx, _scores(ctx, ctx.runner, code, ctx.market.keys, test_bands(ctx.settings["lookahead_bands"]))[0], code)
            except GroupError:
                return None
        if card.get("when"):
            when = self.values.values(card, None, _as_signal(card["when"]), (len(ctx.market),))
            if when is None:
                return None
        return measuring.alike(self.mine, its, self.when, when)

    def compared(self, ledger, outcome_key: str, among=lambda card: True) -> dict:
        """What a card says of the signals registered before it, as `compared_with` in signals.py: a copy orders the same
        stocks alike and has the same outcome."""
        ctx, found, failed = self.ctx, [], []
        for card in ledger.stock_signals():
            if card.get("store") != ctx.store or not no_later(card.get("seen_through"), ctx.cap) or not among(card):
                continue
            beside = self.alike(card)
            if beside is None:
                failed.append(card["signal_id"])
            elif beside["rank_correlation"] is not None:
                found.append(({"signal_id": card["signal_id"], "title": card.get("title"), **beside}, card))
        found.sort(key=lambda pair: -abs(pair[0]["rank_correlation"]))
        new = [pair for pair in found if pair[1].get("status") in COMPARED_STATUSES]
        copies = [beside for beside, card in (*new, *(p for p in found if p not in new))
                  if card.get("outcome_key") == outcome_key and abs(beside["rank_correlation"]) > ctx.settings["duplicate_threshold"]]
        return {"status": "duplicate" if copies else "registered_unchecked" if failed else "registered",
                "duplicate_of": copies[0]["signal_id"] if copies else None,
                "most_similar": new[0][0] if new else None, "not_compared_with": failed}


NOT_TOLD = "later_years"                  # the refusal of a registration whose job with stocks failed on the longer history
NOT_TOLD_MESSAGE = (
    "the stock formulas could not be worked out on a longer history than this run can see, or their values changed on that "
    "history cut short. Nothing was registered and no card was written. The cause can be a machine that was too busy, so you "
    "can send the same registration again.")
TOO_LONG_MESSAGE = (
    "the scores of the stocks were to be worked out on a longer history than this run can see, and take more room there than one "
    "job may write. The formulas may be right: the history is too long for them. This is a limit of the machine and says nothing "
    "against the signal. Nothing was registered and no card was written. Sending the same registration again does not help.")


def _not_told(code: str, where: str, e: GroupError) -> Rejected:
    """The sandbox gives one error for every failure of a job with stocks. So one that did not finish may be one whose
    values depend on later data, and no card may come of it. Scores that did not fit say nothing against the signal."""
    if e.too_long:
        return Rejected(NOT_TOLD, TOO_LONG_MESSAGE, code=code, record={"failed_on_longer_history": where, "stopped": e.stopped})
    return Rejected(NOT_TOLD, NOT_TOLD_MESSAGE, code=code, record={"failed_on_longer_history": where})


def _unseen(ctx: RunContext, trial: dict, code: str, when: str | None, outcome: str, scores, chosen) -> tuple[dict, dict]:
    """The signal measured once on the sessions this run holds back: (the card's `unseen` block, what the trial log
    records of it), as `measure_unseen` in signals.py. The scores are worked out from a year before the last year the run
    sees, which gives that year all the past a formula can read: on the run's own days of that year they must be the same."""
    def unavailable(reason: str) -> tuple[dict, dict]:
        return ({"unavailable": reason},) * 2

    try:
        data = ctx.signal_data({"stock_groups": trial.get("stock_groups")}, ctx.unseen_data())
    except UnseenUnavailable as e:
        return unavailable(str(e))
    except GroupError as e:
        raise _not_told(code, "a series that when reads", e) from None
    except Unreachable:                    # the same call works once the data can be loaded: nothing is written before
        raise
    except Exception:  # noqa: BLE001 - recorded, and the signal registered without it
        return unavailable("the store's data after this run's cap could not be prepared")
    market, n = data.market(), len(ctx.market)
    year = scores.blocks[-1][0]
    start = max(0, year - measuring.YEAR)
    bands, record = partial(equal_bands, UNSEEN_BANDS), {"lookahead": {}}

    def differs(where: str) -> Rejected:
        return Rejected(READ_LATER_DATA, READ_LATER_MESSAGE, code=code, record={"read_later_data": {"where": where}})

    try:
        longer = None
        if when:
            longer = _days_chosen(ctx, when, data, bands(n / len(market), (len(market) - 1) / len(market)), record, "when")
            if not same_bars(chosen, longer[:n]).all():
                raise differs("when, on this run's bars")
            longer = longer[start:]
    except Rejected as r:
        raise r if r.check == READ_LATER_DATA else differs("when, on the held-back bars") from None
    except (_Failed, RunnerError):
        return unavailable("the code of when did not run to the end on the longer history")
    length = len(market) - start
    try:
        later, record["lookahead"]["scores"] = _scores(ctx, ctx.submitted, code, market.keys[start:],
                                                       bands((n - start) / length, (length - 1) / length))
    except GroupError as e:
        raise _not_told(code, "the scores", e) from None
    mine, its = scores.table(np.arange(year, n)), later.table(np.arange(year, n) - start)
    place = np.searchsorted(its[0], mine[0])
    has = np.isfinite(mine[1]).any(axis=0)                # a member of another year has no column there, and no score here
    if not np.isin(mine[0][has], its[0]).all() or not same_bars(mine[1][:, has], its[1][:, place[has]]).all():
        raise differs("this run's bars")
    try:
        found = _measured(ctx, market, later, [outcome], trial["rules"], longer, start, n - start)[outcome]
    except Unreachable:
        raise
    except Exception:  # noqa: BLE001
        return unavailable("the measurements could not be computed on the later bars")
    return ({"first_day": market.label(n), "last_day": market.label(len(market) - 1), "bars": len(market) - n, "measurements": found},
            {"bars": len(market) - n, "measured": True, **record})


def register(ctx: RunContext, trial: dict, label: str | None, origin: dict | None, texts: dict) -> Reply:
    """What register_signal does with a passing rank_stocks trial, in the same order and with the same reply."""
    if label is None and len(trial["outcomes"]) == 1:
        label = trial["outcomes"][0]
    if label not in trial["outcomes"]:
        raise Rejected("input", f"outcome must name one of that trial's outcomes: {', '.join(trial['outcomes'])}")
    kind, horizon = measuring.spec(label)
    outcome = {"kind": f"stock_{kind}", "horizon": horizon}
    outcome_key = json.dumps([outcome["kind"], horizon])
    already = [c["signal_id"] for c in ctx.ledger.stock_signals() if c.get("trial_id") == trial["id"] and c["outcome_key"] == outcome_key]
    if already:
        raise Rejected("trial", f"that outcome of the trial is already registered as {already[0]}")
    figures = trial["figures"][label]
    enough_windows(ctx, figures["independent_observations"], outcome)
    ask_about_pages(ctx, origin)

    code, when, chosen = ctx.ledger.read_code(trial["code_sha256"]), trial["when"], None
    record = {"registered_from": trial["id"], "lookahead": {}}
    edges = registration_bands(ctx.settings["lookahead_bands_at_registration"])
    try:
        if when:
            data = ctx.signal_data(trial)
            read = ctx.cache["series_named"] = series_named(when, data.series_names)
            chosen = _days_chosen(ctx, when, data, edges, record, "when")
        scores, record["lookahead"]["scores"] = _scores(ctx, ctx.submitted, code, ctx.market.keys, edges)
    except _Failed as e:
        return Reply(status="error", error=e.error, code=code, outcome=outcome, record=record)
    except GroupError as e:
        return _not_computed(code, record, e)
    declared, idea = declared_origin(ctx, origin)
    unseen = None
    if ctx.unseen_through is not None:
        unseen, record["unseen"] = _unseen(ctx, trial, code, when, label, scores, chosen)
        if idea and "unavailable" not in unseen:
            unseen["discount"] = held_back_discount(ctx, idea)
    earlier = _Earlier(ctx, _own_order(ctx, scores, code), chosen)
    fields = {
        **earlier.compared(ctx.whole_ledger, outcome_key), "duplicate_threshold": ctx.settings["duplicate_threshold"], **texts,
        "outcome": outcome, "outcome_key": outcome_key, "when": when, "rules": trial["rules"],
        "store": ctx.store, "store_kind": ctx.store_kind, "seen_through": ctx.cap, "run": ctx.run_id, "role": ctx.role,
        "trial_id": trial["id"], "ancestry": [t["id"] for t in ctx.ledger.trials(ctx.run_id)], "measurements": figures, "free_form": {},
    }
    if when and read:
        fields.update(read_besides_bars(ctx, trial, data, read))
    if unseen is not None:
        fields["unseen"] = unseen
        fields["confirmation"] = confirmation(fields)        # for the owner; the finder is never told it
    if not ctx.sees_record:
        fields["told"] = {}
    for key in ("fresh_eyes", "web", "features"):            # what the session drew, for the owner
        if drew := ctx.record.get(key):
            fields[key] = drew
    if declared:
        fields["web"] = {**fields["web"], **declared}
    if idea:
        fields["idea"] = idea

    def last_check() -> None:
        """With the ledger's lock held: another call may have registered one since. Only what is new is worked out here."""
        fields.update(earlier.compared(ctx.whole_ledger, outcome_key))
        if not ctx.sees_record:
            fields["told"] = earlier.compared(OwnWork(ctx.whole_ledger, ctx.run_id), outcome_key)

    try:
        card = ctx.ledger.write_stock_signal(fields, code, check=last_check)
    except AlreadyRegistered as e:
        raise Rejected("trial", f"that outcome of the trial is already registered as {e.signal_id}", outcome=outcome, record=record,
                       code=code) from None
    told = as_told(card)
    behind = ctx.ledger.trials_behind_signal(card["signal_id"])
    result = {"signal_id": card["signal_id"], "outcome": label, "status": told["status"], "duplicate_of": told["duplicate_of"],
              "most_similar": told["most_similar"], "not_compared_with": told["not_compared_with"], "seen_through": ctx.cap,
              "trials_behind": {"trial_ids": len(behind["trial_ids"]), "trials": behind["trials"]},
              "card": f"Its measurements are those of {trial['id']}. search_ledger with the id {card['signal_id']} gives the full card."}
    if unseen is not None:
        bars = ctx.settings["finder_unseen_bars"]
        result["unseen"] = {"bars": bars, "note": unseen_note(bars)}
    return Reply(result=result, code=code, outcome=outcome, signal_id=card["signal_id"], record=record)
