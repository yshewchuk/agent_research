"""search_ledger, report_nothing_found and request_tool."""
from __future__ import annotations

import ast
import json
import re
from collections import Counter

from .. import confirmation
from ..gates.claims import claim_of
from ..gates.tested import TESTED, for_agents
from ..gates.tested import UNSEEN_NOTE as TESTED_NOTE
from ..ledger import LedgerError, TooManyRequests, now_utc
from ..payoff import displayed
from ..outcomes import GROUP_KIND, OUTCOME_KINDS, definition_note
from ..own_work import copied_unseen
from ..runner import text_constants
from ..sim.funds import funds_named
from ..sizes import without_costs
from ..sources import real_store
from ..runs import RunContext
from . import how_strong
from .common import Inputs, Rejected, Reply, json_safe, no_later

VISIBILITY_RULE = ("Titles, outcomes and statuses of all past work in this store are shown. Measurements and "
                   "details are shown only for work whose seen-through date is no later than this run's cap.")
OWN_WORK_RULE = "Only what this run has recorded is shown."        # to a run that does not see earlier work
HIDDEN = "seen through a later date than this run's cap"
UNSEEN_NOTE = ("measured by the engine on a later stretch of data that the finder who registered it never saw; "
               "the result is shown to strategy developers only")


def _unseen(ctx: RunContext, card: dict) -> dict | None:
    """A card's measurements on the bars its finder never saw: in full for a developer whose cap
    reaches them, and otherwise only the fact that they exist, so that no finder can select on them."""
    block = card.get("unseen")
    if not isinstance(block, dict):
        return None
    if ctx.role == "developer" and ("unavailable" in block or no_later(block.get("last_day"), ctx.cap)):
        if "measurements" in block:
            block = {**block, "measurements": displayed(block["measurements"])}
        return {**block, "rechecks": card["rechecks"]} if card.get("rechecks") else block
    return {"note": UNSEEN_NOTE}


def _confirmation(ctx: RunContext, card: dict) -> dict | None:
    """A signal's confirmation as a developer or evaluator is shown it (None where the store
    holds nothing back, and always None for a finder: a finder never learns how a signal did on
    the bars it never saw). A status that rests on bars after this run's cap is not given."""
    if ctx.role == "finder":
        return None
    return confirmation.required(card, ctx.settings, always=ctx.interval == "5m",
                                 after_cap=confirmation.measured_after(card, ctx.cap, no_later))


def signal_rule(ctx: RunContext) -> dict | None:
    """The rule by which this run chooses signals for their expected strength, with the strengths, as it was started
    with. None where only confirmed signals may be read, and for every role but a developer."""
    return ctx.record.get("signal_rule") if ctx.role == "developer" else None


def may_read(ctx: RunContext, card: dict) -> bool:
    """Whether a strategy of this run may read the signal."""
    return confirmation.usable(card, ctx.settings, always=ctx.interval == "5m", rule=signal_rule(ctx),
                               after_cap=confirmation.measured_after(card, ctx.cap, no_later))


def _hidden_from_finder(ctx: RunContext, kind: str, rec: dict) -> bool:
    """A finder is not shown strategies or declines made on data it cannot see: where the store
    holds bars back, which signals were built on or declined would tell it which were confirmed."""
    return (ctx.role == "finder" and kind in ("strategy", "decline")
            and not no_later(rec.get("seen_through"), ctx.cap))


def _idea_from(ctx: RunContext, card: dict) -> str | None:
    """Where the idea of a signal came from, when that is a published source, and the date up to which the source can have
    seen data (engine/sources.py). It is made from the source's date alone, so that it tells a finder nothing of how the
    signal did on the bars held back. On the owner's own store only: no benchmark shows it, whatever its cards hold."""
    idea = card.get("idea")
    return f"published source that can have seen data up to {idea['date']}" if idea and real_store(ctx.inst, ctx.store) else None


def _signal_headline(card: dict) -> dict | None:
    m = card.get("measurements") or {}
    base = m.get("baseline") or {}
    if not m:
        return None
    line = {"rank_correlation": m.get("rank_correlation"), "partial_rank_correlation":
            base.get("partial_rank_correlation"), "usable_bars": m.get("usable_bars")}
    if confirmation.claim_of(card) == "payoff":
        line.update(claim="payoff", mean_difference=(displayed(m).get("high_low") or {}).get("mean_difference"))
    return line


def _strategy_headline(spec: dict) -> dict | None:
    dev = spec.get("development") or {}
    full = dev.get("full_period") or {}
    chained = (dev.get("walk_forward") or {}).get("chained") or {}
    if not dev:
        return None
    return {"sharpe": full.get("sharpe"), "annualised_return": full.get("annualised_return"),
            "max_drawdown": full.get("max_drawdown"), "walk_forward_sharpe": chained.get("sharpe")}


def _verdicts(ctx: RunContext, strategy_id: str) -> list[dict]:
    """What a developer may see of a strategy's evaluations: the verdict, the failure category and the names of the
    weaknesses found on development bars, never a number from the report. Of a final test it says that there was one, and
    never how it went (engine/gates/tested.py)."""
    if "evaluations" not in ctx.cache:
        ctx.cache["evaluations"] = ctx.ledger.evaluations()
    return [for_agents(e) for e in ctx.cache["evaluations"] if e.get("strategy_id") == strategy_id]


def _entries(ctx: RunContext) -> list[tuple[str, str, dict]]:
    """(kind, id, record) for every item of the run's own store, in ledger order."""
    out = []
    for card in ctx.ledger.signals():
        if card.get("store") == ctx.store and not (ctx.role == "developer" and copied_unseen(card)):
            out.append(("signal", card["signal_id"], card))
    if ctx.record.get("stock_ranking"):          # to other runs they are not there
        out += [("signal", card["signal_id"], card) for card in ctx.ledger.stock_signals() if card.get("store") == ctx.store]
    for rep in ctx.ledger.nothing_found():
        if rep.get("store") == ctx.store:
            out.append(("nothing_found", rep["report_id"], rep))
    for spec in ctx.ledger.strategies():
        if spec.get("store") == ctx.store and not _hidden_from_finder(ctx, "strategy", spec):
            out.append(("strategy", spec["strategy_id"], spec))
    for dec in ctx.ledger.declines():
        if dec.get("store") == ctx.store and not _hidden_from_finder(ctx, "decline", dec):
            out.append(("decline", dec["decline_id"], dec))
    if ctx.interval == "5m" and ctx.role == "developer":
        return [(kind, ident, rec) for kind, ident, rec in out
                if no_later(rec.get("seen_through"), ctx.cap) and (kind != "signal" or may_read(ctx, rec))]
    return out


def _copy_left_out(ctx: RunContext, signal_id: str) -> str | None:
    """For a developer, the signal in whose place this copy is not listed."""
    return next((copied_unseen(c) for c in ctx.ledger.signals()
                 if c["signal_id"] == signal_id and c.get("store") == ctx.store and no_later(c.get("seen_through"), ctx.cap)), None)


ID_KEYS = {"signal": "signal_id", "nothing_found": "report_id", "strategy": "strategy_id", "decline": "decline_id"}
GROUPS = {"signal": "signals", "nothing_found": "nothing_found", "strategy": "strategies", "decline": "declines"}


def _compact(ctx: RunContext, kind: str, ident: str, rec: dict) -> dict:
    seen = no_later(rec.get("seen_through"), ctx.cap)
    item = {ID_KEYS[kind]: ident}
    if kind == "signal":
        item.update(title=rec.get("title"), outcome=rec.get("outcome"), status=rec.get("status"),
                    duplicate_of=rec.get("duplicate_of") if seen else None,
                    headline=_signal_headline(rec) if seen else None)
        if seen and rec.get("needs_fast_action") is not None:
            item["needs_fast_action"] = rec["needs_fast_action"]
        if seen and (idea_from := _idea_from(ctx, rec)):
            item["idea_from"] = idea_from
        found = _confirmation(ctx, rec) if seen else None
        if found is not None:
            item["confirmation"] = found
            if ctx.interval == "5m" and item["headline"]:
                item["headline"]["usable_sessions"] = rec["measurements"].get("usable_sessions")
        if seen and (rule := signal_rule(ctx)):
            item["expected_strength"] = rule["signals"].get(ident)        # null: there is nothing to go by
    elif kind == "nothing_found":
        item.update(title=rec.get("summary"), status="nothing_found")
    elif kind == "strategy":
        item.update(title=rec.get("title"), claim=claim_of(rec) if seen else None,
                    signals=rec.get("signals") if seen else None,
                    status=rec.get("status"),
                    headline=_strategy_headline(rec) if seen else None)
        if seen:
            item["evaluations"] = _verdicts(ctx, ident)
            if (figures := how_strong.on_record(ctx)) is not None:
                item[how_strong.FROM_HERE] = figures.get(ident)        # null: not checked yet, or a fault was found
    elif seen:
        item.update(title=f"declined {', '.join(rec.get('signal_ids') or [])}", signals=rec.get("signal_ids"),
                    status="declined")
    else:
        item.update(title="declined", signals=None, status="declined")
    if not seen:
        item["hidden"] = HIDDEN
    return item


def _measured(ctx: RunContext, card: dict) -> dict | None:
    """A card's measurements on its finder's bars. What a trade costs is for the developer: it depends
    on how the signal is traded, and a finder does not decide that."""
    m = card.get("measurements")
    return m if ctx.role == "developer" else without_costs(m)


def _full(ctx: RunContext, kind: str, ident: str, rec: dict) -> dict:
    item = _compact(ctx, kind, ident, rec)
    if "hidden" in item:
        return item
    item["seen_through"] = rec.get("seen_through")
    if kind == "signal":
        behind = ctx.ledger.trials_behind_signal(ident)
        item.update(predicts=rec.get("predicts"), reason=rec.get("reason"), sources=rec.get("sources"),
                    notes=rec.get("notes"), trials_behind=behind["trials"], measurements=displayed(_measured(ctx, rec)),
                    free_form=rec.get("free_form"))
        if rec.get("corrections"):
            item["corrections"] = [c["text"] for c in rec["corrections"]]        # its finder's own, oldest first
        note = definition_note(rec, ctx.interval, ctx.placement_bars)
        if note:
            item["measured_under"] = note
        if rec.get("series"):
            item["series"] = rec["series"]        # what it read besides bars (engine/series.py)
        if "unseen" in rec:
            item["unseen"] = _unseen(ctx, rec)
    elif kind == "nothing_found":
        item.update(reasons=rec.get("reasons"), tried=rec.get("tried"), trials=rec.get("trials"))
    elif kind == "strategy":
        # the outlook the developer saw at submission, and the views measured like it, are a
        # record for the owner, not part of this card
        development = rec.get("development")
        if isinstance(development, dict):
            development = {k: v for k, v in development.items()
                           if k not in ("outlook", "overlap", "sweep", "time_shift", "what_it_did", how_strong.FROM_HERE)}
            if isinstance(development.get("walk_forward"), dict):
                development["walk_forward"] = {k: v for k, v in development["walk_forward"].items()
                                               if k != "beside_fixed_mix"}
        if any(e["verdict"] == TESTED for e in item["evaluations"]):
            item["evaluations_note"] = TESTED_NOTE
        item.update(description=rec.get("description"), rationale=rec.get("rationale"), params=rec.get("params"),
                    development=development, trials_behind=rec.get("trials"))
    else:
        item.update(reasons=rec.get("reasons"), tried=rec.get("tried"), trials=rec.get("trials"),
                    backtests=rec.get("backtests"))
    return item


# ---------- the listing ----------

MAX_LISTING = 30_000         # bytes of one listing: Claude Code cuts a reply off at about 50,000
MAX_FULL_FORM = 15_000       # and of one in the full form
MAX_FUND_ROWS = 100          # funds counted one by one
MAX_IN_A_CELL = 20           # ids or evaluations in one cell
WITHHELD = "hidden"          # in place of what this run may not see
OTHER = "other"              # a kind of outcome that is not on the menu
# each group's columns: those of the short form, and what the full form adds
COLUMNS = {
    "signals": (("id", "predicts", "title", "rank_correlation", "partial_rank_correlation"),
                ("usable_bars", "mean_difference", "status", "duplicate_of")),
    "nothing_found": (("id", "title"), ()),
    "strategies": (("id", "title", "signals", "sharpe", "walk_forward_sharpe", "evaluations"),
                   ("claim", "annualised_return", "max_drawdown")),
    "declines": (("id", "signals"), ()),
}
EXPECTED = ("expected", "expected_range_90", "chance_above_zero")         # of strategies, in a run that is shown it
ALWAYS_SHOWN = ("id", "predicts", "title", "status")      # whatever date the work was seen through
PREDICTS = "signals: by the kind of outcome they predict, with the funds and the horizon in bars or the window under predicts."
DETAIL = (PREDICTS + " signals_by_fund: a signal of a pair or a group counts under each of its funds. Send an id for one "
          "item's full card")
NEXT = "; send what `next` holds as the input for the older items left"
NEXT_BY_STRENGTH = "; send what `next` holds as the input for the signals left"


def _has_confirmations(ctx: RunContext) -> bool:
    """Whether this run is shown each signal's confirmation. By role and store alone, never by what is in the ledger."""
    return ctx.role == "developer" and (ctx.interval == "5m" or confirmation.holds_back(ctx.settings))


def _columns(ctx: RunContext, group: str, full: bool) -> list[str]:
    short, more = COLUMNS[group]
    if group == "signals":
        if _has_confirmations(ctx):
            short += ("confirmation",) if full else ("confirmed",)
        if signal_rule(ctx):
            short += ("strength", "strength_range_90")
        if ctx.interval == "5m":
            more += ("needs_fast_action",)
        if ctx.role == "developer":
            short += ("declines",)
            more += (("usable_sessions",) if ctx.interval == "5m" else ()) + ("strategies",)
    elif group == "strategies" and ctx.role == "developer" and ctx.settings.get(how_strong.STRENGTH):
        short, more = (*short, "claim", *EXPECTED), tuple(c for c in more if c != "claim")
    return [*short, *(more if full else ())]


def _predicts(outcome: dict) -> str:
    """The funds and the horizon of an outcome, in a few words: "SPY 5", or "SPY/TLT 10 payoff"."""
    pair = [outcome[k] for k in ("symbol", "symbol_b") if outcome.get(k)]
    funds = ",".join(outcome.get("symbols") or ()) or "/".join(pair)
    rest = [outcome.get(k) for k in ("window", "horizon", "entry", "claim")]
    return " ".join(str(v) for v in (funds, *rest) if v is not None)


def _in_a_cell(values: list) -> list:
    """The newest of a long list, which is in ledger order, saying how many came before."""
    extra = len(values) - MAX_IN_A_CELL
    return values if extra <= 0 else [f"{extra} earlier", *values[extra:]]


def _row(kind: str, item: dict, columns: list[str], named_by: dict[str, dict[str, list[str]]]) -> list:
    """One line of the list, taken from the short entry `_compact` makes, so that it shows no more than that does."""
    ident = item[ID_KEYS[kind]]
    cells = {**item, **(item.get("headline") or {}), "id": ident, "predicts": _predicts(item.get("outcome") or {}),
             **{group: _in_a_cell(ids.get(ident, [])) for group, ids in named_by.items()}}
    if item.get("confirmation"):
        cells.update(confirmation=confirmation.status_text(item["confirmation"]),
                     confirmed=item["confirmation"]["status"] == confirmation.CONFIRMED)
    if strength := item.get("expected_strength"):
        cells.update(strength=strength["strength"], strength_range_90=strength["range_90"])
    if figure := item.get(how_strong.FROM_HERE):
        cells.update(zip(EXPECTED, (figure["expected"], figure["range_90"], figure["chance_above_zero"])))
    if item.get("evaluations"):
        cells["evaluations"] = _in_a_cell([
            f"{e['evaluation_id']} {e['verdict']}" + (f" ({e['failure_category']})" if e["failure_category"] else "")
            + (f" (weak: {', '.join(e['weaknesses'])})" if e["weaknesses"] else "")
            for e in item["evaluations"]])
    row = []
    for column in columns:
        value = WITHHELD if "hidden" in item and column not in ALWAYS_SHOWN else cells.get(column)
        if isinstance(value, float) and column not in ("mean_difference", *EXPECTED):      # which come shortened already
            value = round(value, 3)
        row.append(value)
    return row


def _recorded(rec: dict) -> str:
    """When an item was recorded, to the second."""
    return rec.get("registered") or rec.get("submitted") or rec.get("time") or ""


def _newest_first(entries: list[tuple[str, str, dict]]) -> list[tuple[str, str, dict]]:
    """By when each item was recorded, then by its number."""
    return sorted(entries, key=lambda e: (_recorded(e[2]), int(e[1].rsplit("-", 1)[1])), reverse=True)


def _strongest_first(rule: dict, entries: list[tuple[str, str, dict]]) -> list[tuple[str, str, dict]]:
    """The strongest signal of each kind of outcome, then the second of each, and so on, so that a page that cannot hold
    them all begins with the best of every kind. Strengths of two kinds are never set against each other. A signal
    without a strength comes after those of its kind, and other items after all signals."""
    def strength(entry):
        return (rule["signals"].get(entry[1]) or {}).get("strength", float("-inf"))

    place, seen = {}, Counter()
    for kind, ident, rec in sorted(entries, key=strength, reverse=True):
        if kind == "signal":
            of = (rec.get("outcome") or {}).get("kind")
            place[ident] = seen[of]
            seen[of] += 1
    return sorted(entries, key=lambda entry: place.get(entry[1], len(entries)))


def _shown(ctx: RunContext, listed: set[str], signals: list[str], run_id: str | None) -> bool:
    """Whether this run may be told that work of the run `run_id` read these signals: where it is shown them all, or where
    that run chose signals by strength. On five-minute bars a run that reads confirmed signals only is not shown the others,
    and work that its own rule allowed is not left out for them."""
    if listed.issuperset(signals):
        return True
    kept = ctx.cache.setdefault("chose_by_strength", {})
    if run_id not in kept:
        try:
            kept[run_id] = bool(ctx.ledger.read_run(run_id).get("signal_rule"))
        except LedgerError:
            kept[run_id] = False
    return kept[run_id]


def _built_on(ctx: RunContext, entries: list[tuple[str, str, dict]], by: str = "strategy") -> dict[str, list[str]]:
    """For a developer, the strategies that read each signal, oldest first, or with `by` "decline" the declines that
    considered it. Of one seen through a later date than the run's cap, or that names a signal it is not shown (`_shown`),
    it is not told which signals those are."""
    found: dict[str, list[str]] = {}
    listed = {ident for kind, ident, _ in entries if kind == "signal"}
    for kind, ident, rec in reversed(entries):
        signals = rec.get("signals") or rec.get("signal_ids") or []
        if (ctx.role == "developer" and kind == by and no_later(rec.get("seen_through"), ctx.cap)
                and _shown(ctx, listed, signals, rec.get("run"))):
            for signal in signals:
                found.setdefault(signal, []).append(ident)
    return found


def _about(kind: str, item: dict, rec: dict, outcomes: dict[str, dict], fund: str | None,
           outcome_kind: str | None) -> bool | None:
    """Whether an item is about this fund and this kind of outcome: a signal by its outcome, a
    strategy or decline by those of its signals (`outcomes`: each listed signal's), a nothing-found
    report by the funds its text names. None when what this run is shown of the item does not say."""
    of = [outcomes[s] for s in (item.get("signals") or [item[ID_KEYS[kind]]]) if outcomes.get(s)]
    if of:
        return any((not fund or fund in funds_named([{"outcome": o}])) and outcome_kind in (None, o.get("kind"))
                   for o in of)
    if kind != "nothing_found" or not fund:
        return None
    texts = [rec.get("summary")] + ([] if "hidden" in item else [rec.get("reasons"), rec.get("tried")])
    if not re.search(rf"(?<!\w){re.escape(fund)}(?!\w)", " ".join(t or "" for t in texts)):
        return None if "hidden" in item else False
    return None if outcome_kind else True


def _mentions(ctx: RunContext, kind: str, item: dict, rec: dict, query: str) -> bool | None:
    """Whether the query is in the title, the outcome or the ids of the signals used, or is the
    name of something the signal's formula reads: a fund, a field or a series. None when it is in
    nothing this run is shown of an item that keeps the rest hidden."""
    if query in f"{item['title']} {rec.get('outcome_key', '')} {' '.join(item.get('signals') or [])}".lower():
        return True
    if "hidden" in item and kind != "nothing_found":        # of a report only the title is searched
        return None
    return kind == "signal" and query in (c.lower() for c in text_constants(ctx.ledger.read_code(rec["code_sha256"])))


def _kind(item: dict) -> str:
    """The kind of outcome a signal predicts, OTHER for one the menu does not name."""
    kind = (item.get("outcome") or {}).get("kind")
    return kind if kind in (*OUTCOME_KINDS, GROUP_KIND) else OTHER


def _by_fund(signals: list[dict]) -> dict:
    """How many of these signals predict each kind of outcome for each fund, the most-studied fund first."""
    counts: dict[str, Counter] = {}
    for item in signals:
        for fund in funds_named([item]):
            counts.setdefault(fund, Counter())[_kind(item)] += 1
    kinds = [k for k in (*OUTCOME_KINDS, GROUP_KIND, OTHER) if any(k in c for c in counts.values())]
    funds = sorted(counts, key=lambda f: (-counts[f].total(), f))
    rows = [[f, *(counts[f][k] for k in kinds)] for f in funds[:MAX_FUND_ROWS]]
    if rest := funds[MAX_FUND_ROWS:]:
        rows.append([f"{len(rest)} other funds", *(sum(counts[f][k] for f in rest) for k in kinds)])
    return {"columns": ["fund", *kinds], "rows": rows}


def _size(obj) -> int:
    """Bytes of `obj` in the reply the tool server sends."""
    return len(json.dumps(json_safe(obj), ensure_ascii=False).encode("utf-8", "replace"))


def _listing(ctx: RunContext, head: dict, items: list[tuple[str, dict]], start: int, filters: dict,
             named_by: dict[str, dict[str, list[str]]]) -> dict:
    """`head` and the items from position `start` on that fit in MAX_LISTING, whole and in order. In
    the full form when all of them would fit in MAX_FULL_FORM that way, and otherwise in the short one."""
    for full, limit in ((True, MAX_FULL_FORM), (False, MAX_LISTING)):
        columns = {g: _columns(ctx, g, full) for g in GROUPS.values()}
        if any("idea_from" in item for _, item in items):          # a list without such a signal looks as it always did
            columns["signals"].append("idea_from")
        result = {**head, "left": len(items), "next": {**filters, "after": ""},
                  **{g: {"columns": c, "rows": []} for g, c in columns.items()}, "detail": DETAIL + (NEXT_BY_STRENGTH if "order" in filters else NEXT)}
        result["signals"]["rows"] = by_kind = {k: [] for k in (*OUTCOME_KINDS, GROUP_KIND, OTHER)}
        rows = [(by_kind[_kind(item)] if kind == "signal" else result[GROUPS[kind]]["rows"],
                 _row(kind, item, columns[GROUPS[kind]], named_by)) for kind, item in items]
        room = limit - _size(result) - max((len(row[0]) for _, row in rows), default=0)       # the id under `after`
        if sum(_size(row) + 2 for _, row in rows) <= room:         # 2: the comma and space between rows
            break
    result["left"] = len(rows) - start
    for place, row in rows[start:]:
        room -= _size(row) + 2
        if room < 0:
            break
        place.append(row)
        result["left"] -= 1
        result["next"]["after"] = row[0]
    result["signals"]["rows"] = {k: found for k, found in by_kind.items() if found}
    if not result["left"]:
        del result["next"]
        result["detail"] = DETAIL
    return result


def search_ledger(ctx: RunContext, args: dict) -> Reply:
    """Input, all optional: {"group": one of GROUPS' names, "fund", "outcome_kind", "query": text
    in a title or an outcome, a signal id used, or the name of what a formula reads, "after": an
    item's id, to list only older ones, "id": one item's full card, whatever else is sent}. The
    filters are combined. A developer in a daily store also has "confirmation", and every developer "not_used_in"
    (one of UNUSED: only the confirmed signals that no recorded strategy reads, or that no backtest with a result
    has read), "since" (any item's id: only the signals registered after it, or in the same second) and "versions_of": a signal's id. A developer whose run chooses signals by strength (`signal_rule`) also has
    "order": "strength", the signals alone with the strongest of each kind of outcome first; `not_used_in` then lists
    every signal a strategy may read, and each signal shows its expected strength.

    Output without `id`: {"cap", "rule", "counts", "signals_by_fund", "left", "signals",
    "nothing_found", "strategies", "declines", "detail"} for the run's own store. Each group is a
    table, {"columns", "rows"}, with one row for each item, newest first; the rows of the signals
    are under the kind of outcome they predict. All of it is at most
    MAX_LISTING bytes: when the items do not all fit, `left` says how many older ones remain and
    `next` is the input that lists them. A list that fits in MAX_FULL_FORM bytes that way has the
    columns of the full form, a longer one those of the short form (COLUMNS). The counts are of
    every item that matches, on this page or not. `left_out` counts the items that a filter could not
    judge from what this run is shown of them.

    With `id`: {"cap", "rule", "item"}, that item's full card.

    With `versions_of`: {"cap", "rule", "tried"}, the strategies backtested with that signal in any run of this store
    on data no later than this run's (`_tried`), from the trial log. `after` is then the id of a row.

    A signal whose idea came from a published source says so in `idea_from`, in the list and on the card (`_idea_from`).

    Work seen through a later date than the run's cap shows only its id, title, outcome and
    status, and is filtered by those alone. A signal's full card may hold `unseen`, its
    measurements on bars its finder never saw: in full for a developer, and for anyone else only
    a note that they exist. Where the store holds bars back from finders, a developer's row and
    card for each signal have its confirmation (engine/confirmation.py) and its row the
    strategies built on it and the declines that considered it. A finder's never do, and a finder is not shown, or told the number
    of, strategies or declines seen through a later date than its cap, since which signals were
    built on would tell it which were confirmed: a finder's reply is made from the entries it may
    see and nothing else, so it is the same whether or not such work exists.
    """
    confirmable = ctx.role == "developer" and ctx.interval != "5m"      # a five-minute developer sees only what it may read
    developer, rule = ("not_used_in", "versions_of", "since") if ctx.role == "developer" else (), signal_rule(ctx)
    inp = Inputs(args, "group", "fund", "outcome_kind", "query", "after", "id", *(("confirmation",) if confirmable else ()),
                 *developer, *(("order",) if rule else ()))
    kinds = OUTCOME_KINDS if ctx.interval == "5m" else (*OUTCOME_KINDS, GROUP_KIND)
    group, outcome_kind = _one_of(inp, "group", tuple(GROUPS.values())), _one_of(inp, "outcome_kind", kinds)
    status = _one_of(inp, "confirmation", (confirmation.CONFIRMED, confirmation.UNCONFIRMED)) if confirmable else None
    fund = (inp.text("fund", 40, required=False) or "").upper() or None
    query = inp.text("query", 100, required=False)
    after, wanted = inp.text("after", 120, required=False), inp.text("id", 40, required=False)
    unused = _one_of(inp, "not_used_in", UNUSED) if developer else None
    versions_of, since = (inp.text(key, 40, required=False) if developer else None for key in ("versions_of", "since"))
    order = _one_of(inp, "order", ("strength",)) if rule else None
    if wanted and versions_of:
        inp.problem("send id for a card or versions_of for what was tried with a signal, not both")
    inp.check()
    entries = _newest_first(_entries(ctx))
    marked = next((_recorded(rec) for _, ident, rec in entries if ident == since), None)
    # Records hold whole seconds: what came in the same second is listed too, since it may be the newer one.
    newer = set() if marked is None else {ident for _, ident, rec in entries if _recorded(rec) >= marked and ident != since}
    if order:
        entries = _strongest_first(rule, entries)
    scope = {"cap": ctx.cap, "rule": VISIBILITY_RULE if ctx.sees_record else OWN_WORK_RULE}
    if ctx.interval == "5m" and ctx.role == "developer":
        scope.update(interval="5m", blocks=ctx.record["blocks"],
                     rule=f"Only {'signals a strategy may read' if rule else 'confirmed signals'} and work on five-minute bars "
                          "through this run's cap are shown.")
    if versions_of:
        return Reply(result={**scope, "tried": _tried(ctx, entries, versions_of, after)})
    position = {ident: i for i, (_, ident, _) in enumerate(entries)}
    for name, ident in (("id", wanted), ("after", None if wanted else after), ("since", None if wanted else since)):
        if ident and ident not in position:
            if ctx.role == "developer" and (first := _copy_left_out(ctx, ident)):
                raise Rejected(name, f"{ident} is a copy of {first}: send {first}")
            raise Rejected(name, f"nothing in this store's ledger has the id {ident!r}; send no {name} to list everything")
    if wanted:
        return Reply(result={**scope, "item": _full(ctx, *entries[position[wanted]])})

    outcomes = {ident: rec.get("outcome") for kind, ident, rec in entries if kind == "signal"}
    used = _used(ctx, entries, unused) if unused else set()
    if unused and confirmable and not rule and _has_confirmations(ctx):
        status = status or confirmation.CONFIRMED
    items, start, left_out = [], 0, 0          # what matches, how much of it `after` skips, and what cannot be judged
    for i, (kind, ident, rec) in enumerate(entries):
        if (group and GROUPS[kind] != group) or ((status or unused or order or since) and kind != "signal") or ident in used:
            continue
        if since and ident not in newer:
            continue
        item = _compact(ctx, kind, ident, rec)
        found = [_about(kind, item, rec, outcomes, fund, outcome_kind) if fund or outcome_kind else True,
                 _mentions(ctx, kind, item, rec, query.lower()) if query else True,
                 (item["confirmation"]["status"] == status if item.get("confirmation") else None) if status else True,
                 (None if "hidden" in item else may_read(ctx, rec)) if unused and rule else True]
        if False in found:
            continue
        if None in found:
            left_out += 1
            continue
        items.append((kind, item))
        start += bool(after) and i <= position[after]
    groups = Counter(GROUPS[kind] for kind, _ in items)
    head = {**scope, "counts": {g: groups[g] for g in GROUPS.values()},
            "signals_by_fund": _by_fund([item for kind, item in items if kind == "signal"])}
    if any("hidden" in item for _, item in items):
        head["hidden"] = HIDDEN
    if how_strong.NOT_WORKED_OUT in ctx.cache:
        head["expected"] = ctx.cache[how_strong.NOT_WORKED_OUT]
    if left_out:
        head["left_out"] = f"{left_out} more items do not say what these filters ask about, and are not counted or listed"
    given = {"group": group, "fund": fund, "outcome_kind": outcome_kind, "confirmation": status, "query": query,
             "not_used_in": unused, "since": since, "order": order}
    page = _listing(ctx, head, items, start, {k: v for k, v in given.items() if v},
                    {"strategies": _built_on(ctx, entries), "declines": _built_on(ctx, entries, "decline")})
    return Reply(result=page, order=[item[ID_KEYS[kind]] for kind, item in items[start:len(items) - page["left"]]])


# ---------- what was tried with a signal ----------

MAX_TRIED = 6_000            # bytes of the versions in one reply
UNUSED = ("strategies", "backtests")                       # what `not_used_in` may name
TRIED_COLUMNS = ("id", "tries", "claim", "funds", "params", "other_signals", "position_details", "annual_edge", "t",
                 "walk_forward_sharpe", "submitted_as")
# the names by which a strategy reads its own trades from `state` (engine/sandbox/strategy.py)
POSITION_DETAILS = ("entry_price", "bars_held", "highest_close", "lowest_close", "return_since_entry", "bars_since_sold")
TRIED_NOTE = ("A record of what was run, not a list of what is closed. A row rules out only itself: the same signal with another "
              "entry, exit, holding time or size is another version, and one that is not here has no result on the record. "
              "Under params a list holds the values tried, the declared one first. position_details are what the code "
              "reads of its own trades. The figures are those the backtest itself gave on its development data; t is that of "
              "the claim's screen. tries is the line its developer wrote, where there is one. funds is null where the "
              "record does not say.")


def _signals_read(trial: dict) -> list[str]:
    return trial.get("signals") or (trial.get("backtest") or {}).get("signals") or []


def _backtests(ctx: RunContext, listed: set[str], signal_id: str | None = None) -> list[dict]:
    """The backtests with a result that this run may see, newest first: of its store, on data no later than its own, and
    reading only signals it may be told of (`_shown`)."""
    found = [t for t in ctx.ledger.backtests(signal_id)
             if t.get("store") == ctx.store and no_later(t.get("cap"), ctx.cap) and _shown(ctx, listed, _signals_read(t), t.get("run"))]
    return sorted(found, key=lambda t: (t.get("time") or "", t["id"]), reverse=True)


def _version(trial: dict) -> tuple:
    """What makes two backtests one version: the same code, tried in the same way for the same job."""
    return trial.get("code_sha256"), claim_of(trial), trial.get("max_risk"), json.dumps(trial.get("grid"), sort_keys=True)


def _position_details(code: str) -> list[str]:
    """Which of its position's details a strategy's text reads."""
    try:
        read = {node.attr for node in ast.walk(ast.parse(code)) if isinstance(node, ast.Attribute)}
    except (SyntaxError, ValueError):
        return []
    return [name for name in POSITION_DETAILS if name in read]


def _tried_row(ctx: RunContext, trial: dict, signal_id: str, submitted: dict[tuple, str]) -> list:
    """One version, from its line in the trial log. Only named figures are taken: the outlook also holds how many
    final tests were used, which is not about this version."""
    result = trial.get("backtest") or {}
    outlook, chained = result.get("outlook") or {}, (result.get("walk_forward") or {}).get("chained") or {}
    edge, screen, grid = outlook.get("edge") or {}, outlook.get("screen") or {}, trial.get("grid") or {}
    funds = (trial.get("funds") or {}).get("targeted")
    if funds is None and (weights := edge.get("fair_benchmark_weights")) is not None:     # not logged where any fund may be held
        funds = sorted(f for f, weight in weights.items() if weight)
    declared = trial.get("declared") or result.get("parameters") or {}
    params = {name: list(dict.fromkeys([value, *grid[name]])) if name in grid else value for name, value in declared.items()}
    row = [trial["id"], trial.get("tries"), claim_of(trial), funds, params,
           [s for s in _signals_read(trial) if s != signal_id], _position_details(ctx.ledger.read_code(trial["code_sha256"])),
           _rounded(edge.get("annual_edge"), 4), _rounded(screen["t"] if "t" in screen else edge.get("t"), 2),
           _rounded(chained.get("sharpe"), 2), submitted.get(_version(trial)[:3])]
    return [*row, trial.get("schedule")] if ctx.interval == "5m" else row


def _rounded(value, places: int):
    return round(value, places) if isinstance(value, float) else value


def _tried(ctx: RunContext, entries: list[tuple[str, str, dict]], signal_id: str, after: str | None) -> dict:
    """The versions of a strategy that were backtested with one signal, newest first, as many as fit in MAX_TRIED."""
    recs = {ident: rec for kind, ident, rec in entries if kind == "signal"}
    if signal_id not in recs:
        raise Rejected("versions_of", f"nothing in this store's ledger is a signal with the id {signal_id!r}")
    versions = {}
    for trial in _backtests(ctx, set(recs), signal_id):
        if signal_id in _signals_read(trial):
            versions.setdefault(_version(trial), trial)               # the newest of a version that was run again
    trials = list(versions.values())
    start = 0
    if after:
        start = next((i for i, t in enumerate(trials, 1) if t["id"] == after), None)
        if start is None:
            raise Rejected("after", f"no version listed for {signal_id} has the id {after!r}; send no after to begin with the newest")
    submitted = {(rec.get("code_sha256"), claim_of(rec), rec.get("max_risk")): ident for kind, ident, rec in entries
                 if kind == "strategy" and no_later(rec.get("seen_through"), ctx.cap)}
    rows, room = [], MAX_TRIED
    for trial in trials[start:]:
        row = _tried_row(ctx, trial, signal_id, submitted)
        room -= _size(row) + 2
        if room < 0 and rows:
            break
        rows.append(row)
    left = len(trials) - start - len(rows)
    return {"signal_id": signal_id, "title": recs[signal_id].get("title"), "versions": len(trials), "left": left,
            **({"next": {"versions_of": signal_id, "after": rows[-1][0]}} if left else {}),
            "columns": [*TRIED_COLUMNS, *(["schedule"] if ctx.interval == "5m" else [])], "rows": rows, "note": TRIED_NOTE}


def _used(ctx: RunContext, entries: list[tuple[str, str, dict]], where: str) -> set[str]:
    """The signals that a recorded strategy reads, or that a backtest with a result has read. A decline is neither."""
    if where == "strategies":
        return set(_built_on(ctx, entries))
    listed = {ident for kind, ident, _ in entries if kind == "signal"}
    return {sid for trial in _backtests(ctx, listed) for sid in _signals_read(trial)}


def _one_of(inp: Inputs, key: str, choices: tuple[str, ...]) -> str | None:
    value = inp.text(key, 40, required=False)
    if value is not None and value not in choices:
        inp.problem(f"{key} must be one of: {', '.join(choices)}")
    return value


def report_nothing_found(ctx: RunContext, args: dict) -> Reply:
    """Input: {"summary": one line, "reasons": why nothing held up, "tried": what was tried}. Without
    `tried` the record says so, and holds the engine's own count of the run's trials by tool in its place.

    Records the report and closes the run's assignment: after it, only list_universe,
    search_ledger and request_tool still answer. Output: {"report_id", "assignment": "closed", "trials"}.
    """
    inp = Inputs(args, "summary", "reasons", "tried")
    summary, reasons, tried = inp.text("summary", 120), inp.text("reasons", 4000), inp.text("tried", 4000, required=False)
    inp.check()
    totals = ctx.ledger.run_totals(ctx.run_id)
    if tried is None:
        counts = ", ".join(f"{tool} {n['trials']}" for tool, n in totals["by_tool"].items() if n["trials"]) or "none"
        tried = f"Not described by the agent. The engine's count of its trials, by tool: {counts}."
    report = ctx.ledger.write_nothing_found({
        "run": ctx.run_id, "role": ctx.role, "store": ctx.store, "store_kind": ctx.store_kind,
        "seen_through": ctx.cap, "summary": summary, "reasons": reasons, "tried": tried,
        "ancestry": [t["id"] for t in ctx.ledger.trials(ctx.run_id)], "trials": totals["trials"],
    })
    record = dict(ctx.record, assignment_closed={"by": "report_nothing_found", "report_id": report["report_id"],
                                                 "time": now_utc()})
    ctx.ledger.write_run(record, f"run {ctx.run_id}: assignment closed, nothing found")
    ctx.record = record
    return Reply(result={"report_id": report["report_id"], "assignment": "closed", "trials": totals["trials"]},
                 record={"report_id": report["report_id"]})


# ---------- asking for a tool ----------

MAX_REQUESTS = 50            # tool requests one run may record
MAX_REQUEST_LENGTH = 4000    # characters of `need`, and of `why`
REQUEST_REPLY = ("Recorded. The owner of the system reads every request. What you asked for will not appear in this "
                 "session, so carry on with what you have.")


def _working_on(ctx: RunContext) -> dict | None:
    """What the run was at work on, for the owner: from its trial log, the newest call that sent
    code or named a registered signal or a strategy. Before any such call, those its assignment
    names; where they name no strategy, the one an evaluator was given, if it was one."""
    for t in reversed(ctx.ledger.trials(ctx.run_id)):
        signals = t.get("signals") or [s for s in (t.get("signal_id"),) if s]
        if t.get("code_sha256") or signals or t.get("strategy_id"):
            return {"trial_id": t["id"], "tool": t["tool"], "signals": signals, "strategy_id": t.get("strategy_id")}
    text = (ctx.record.get("assignment") or {}).get("text") or ""
    signals, strategies = (list(dict.fromkeys(re.findall(rf"\b{kind}-\d{{4,}}\b", text))) for kind in ("sig", "str"))
    given = ctx.record.get("submissions") or []
    if not strategies and len(given) == 1:
        strategies = given
    if not signals and not strategies:
        return None
    return {"trial_id": None, "tool": None, "signals": signals, "strategy_id": strategies[0] if strategies else None}


def request_tool(ctx: RunContext, args: dict) -> Reply:
    """Input: {"need": what the agent wants, "why": what it would let it find or do, "title":
    optional line}.

    Records the request for the owner (`research tool-requests`), with the run, role, store,
    assignment and what was being worked on. Runs nothing and counts nothing, and still answers
    once the assignment is closed or the budget is used up. Output: the same words every time.
    The text is data for the owner to judge. No tool gives it, or the number of requests, to any
    agent: a developer or an evaluator has seen later data than a finder.
    """
    inp = Inputs(args, "need", "why", "title")
    need, why = inp.text("need", MAX_REQUEST_LENGTH), inp.text("why", MAX_REQUEST_LENGTH)
    title = inp.text("title", 120, required=False)
    inp.check()
    given = ctx.record.get("assignment")
    assignment = {"file": given.get("file"), "sha256": given.get("sha256")} if given else None   # its text is in the run
    try:
        ctx.ledger.write_tool_request({
            "run": ctx.run_id, "role": ctx.role, "store": ctx.store, "store_kind": ctx.store_kind,
            "seen_through": ctx.cap, "assignment": assignment, "working_on": _working_on(ctx),
            "title": title, "need": need, "why": why}, MAX_REQUESTS)
    except TooManyRequests as e:
        raise Rejected("limit", f"{e}; put anything further in your final report") from None
    return Reply(result={"request": REQUEST_REPLY})
