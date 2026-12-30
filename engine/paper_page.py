"""The owner's page on paper trading (`research paper show`), and the commands' entry in the
command line. It reads the records engine/paper.py wrote and the store's index, and runs nothing.
docs/paper-trading.md explains what the page says."""
from __future__ import annotations

import math
from collections.abc import Callable
from datetime import date, datetime
from zoneinfo import ZoneInfo

import numpy as np

from .config import ConfigError, Instance, resolve_instance
from .curated import load_index
from .gates import RETURN, claim_of
from .gates.claims import DESCRIBED
from .intraday import TRACK
from .ledger import read_ledger
from .owner import Page
from .paper import FAIR_MIX, Account, Outcome, Record, accounts, follow, now, refresh_steps, store_end, update
from .paper_intraday import DAY_AND_NIGHT, SESSION
from .sessions import EXCHANGE_TZ, last_completed, next_session, opens, sessions_between
from .simconfig import simulator_settings
from .storage import Storage, open_storage
from .util import parse_date

NONE_PASSED = "No strategy is approved or followed, so there is nothing to trade on paper."
MIDDLE_90 = 1.645                 # standard deviations either side that hold nine results in ten
TELL_APART = 1.645 + 0.842        # a test wrong one time in twenty that finds four real edges in five
WHEN = "after 20:00 New York, or the next morning before the open"
SHOWN = 8                         # how many changed values of one revision the page lists
RESULTS = {"strategy": "Strategy", "late": "Every fill one session late", FAIR_MIX: "Fair benchmark (fixed mix)",
           "buy_and_hold": "Buy and hold", "moving_average": "200-day average", "volatility_target": "Volatility target"}
# of an account on five-minute bars (engine/paper_intraday.py)
SESSION_RESULTS = {"strategy": "Strategy", "late": "Every fill one bar later", FAIR_MIX: "The same funds at the same times of day, without costs",
                   "buy_and_hold": "Buy and hold", "cash": "Cash"}
SPREADS = {SESSION: "The same holding spread over the session, without costs", DAY_AND_NIGHT: "The same holding spread over day and night, without costs"}


def by_session(days: list[dict]) -> bool:
    """Whether these are the days of an account on five-minute bars."""
    return bool(days) and days[0].get("interval") == "5m"


# ---------- results ----------

def growth(entries: list[dict], start: float) -> tuple[np.ndarray, np.ndarray]:
    """For each day, the account's growth over the day, and the step that corrected earlier days
    (1 when nothing was revised). Their product over all days is the last equity over the first cash."""
    equity = np.array([e["equity"] for e in entries])
    before = np.concatenate([[start], equity[:-1]])
    corrected = before + np.array([e["adjustment"] for e in entries])
    return equity / corrected, corrected / before


def in_time(days: list[dict]) -> np.ndarray:
    """The days whose trades were written down before they could be filled: the record of the session
    before was written before this session opened. The first day has no trades, only its own record.
    On five-minute bars no trade is written down before it is filled: a day counts when it was written before the next
    session opened."""
    if by_session(days):
        return np.array([d["in_time"] for d in days], dtype=bool)
    return np.array([days[max(i - 1, 0)]["in_time"] for i in range(len(days))], dtype=bool)


def result(entries: list[dict | None], start: float, kept: np.ndarray) -> dict | None:
    """Total return and largest fall over the days kept. A correction counts whichever days are kept."""
    if any(e is None for e in entries):
        return None
    day, step = growth(entries, start)
    path = np.concatenate([[1.0], np.cumprod(np.where(kept, day, 1.0) * step)])
    return {"return": path[-1] - 1, "fall": float(np.max(1 - path / np.maximum.accumulate(path)))}


def expectation(evaluation: dict, days: int) -> dict | None:
    """What the evaluation led one to expect of `days` sessions: nine-in-ten ranges of the return,
    and of the lead over the fair benchmark if the strategy works and if it is empty. A working one is
    taken to keep the share of its measured edge that the evaluator's evidence gate assumes."""
    if claim_of(evaluation) != RETURN:
        return None
    gates = {g["name"]: g for g in evaluation["report"]["gates"]}
    edge, a_year = gates["audit"]["numbers"]["edge"], evaluation["thresholds"]["bars_per_year"]
    if not edge.get("t") or edge["annual_edge"] <= 0 or days < 1:
        return None
    measured = edge["annual_edge"] / a_year
    spread = measured / abs(edge["t"]) * math.sqrt(edge["returns"])     # of one session, runs of days allowed for
    mean, wide = evaluation["thresholds"]["evidence"]["edge_share"] * measured, MIDDLE_90 * spread * math.sqrt(days)
    out = {"works": (mean * days - wide, mean * days + wide), "empty": (-wide, wide),
           "share": evaluation["thresholds"]["evidence"]["edge_share"],
           "needed": math.ceil((TELL_APART * spread / mean) ** 2), "a_year": a_year}
    checks = {c["name"]: c for c in gates["stress"]["checks"]}
    whole = (checks["benchmarks"]["numbers"].get("report") or {}).get("strategy") or {}
    if whole.get("annualised_return") is not None and whole.get("annualised_volatility") is not None:
        middle = math.log1p(whole["annualised_return"]) * days / a_year
        wide = MIDDLE_90 * whole["annualised_volatility"] * math.sqrt(days / a_year)
        out["return"] = (math.expm1(middle - wide), math.expm1(middle + wide))
    return out


# ---------- the page ----------

def _percent(value: float) -> str:
    return f"{value:+.2%}"


def _range(pair) -> str:
    return f"{_percent(pair[0])} to {_percent(pair[1])}"


def _value(value) -> str:
    if isinstance(value, dict):
        return ", ".join(f"{k} {_value(v)}" for k, v in value.items()) or "all cash"
    return "none" if value is None else f"{value:.6g}" if isinstance(value, float) else str(value)


def _moment(at: datetime) -> str:
    return f"{at.astimezone(ZoneInfo(EXCHANGE_TZ)):%Y-%m-%d %H:%M} New York"


def _table(page: Page, head: list[str], rows: list[list]):
    page.blank()
    page.line("| " + " | ".join(head) + " |")
    page.line("| " + " | ".join(["---"] + ["---:"] * (len(head) - 1)) + " |")
    for row in rows:
        page.line("| " + " | ".join(str(c) for c in row) + " |")
    page.blank()


def _trades(page: Page, record: Record, end: date | None, completed: date, clock: datetime):
    """What to trade at the next open, or why nothing is listed."""
    last, opening = record.days[-1], opens(next_session(completed))
    page.section(f"Trades for the next open, {_moment(opening)}", level=3)
    if end is None or end < completed:
        page.line(f"None listed: the data ends on {end}, and the last completed session is {completed}.")
    elif last["day"] != completed.isoformat():
        page.line(f"None listed: the record ends on {last['day']}, and the last completed session is {completed}.")
    elif clock >= opening:
        page.line("None listed: that open has passed. The next trades follow today's close.")
    elif not last["orders"]:
        page.line("No trades: it keeps what it holds.")
    else:
        _table(page, ["Fund", "Side", "Shares", "About, at the last close"],
               [[f, "buy" if n > 0 else "sell", f"{abs(n):,}", f"${abs(n) * last['prices'][f]['close']:,.0f}"]
                for f, n in sorted(last["orders"].items(), key=lambda o: (o[1] > 0, o[0]))])


def _holdings(page: Page, last: dict):
    page.section(f"Holdings at the close of {last['day']}", level=3)

    def row(name, shares, value):
        return [name, shares, f"${value:,.2f}", f"{value / last['equity']:.1%}" if last["equity"] else ""]

    held = last["cash"]
    rows = [row("Cash", "", held)]
    for fund, n in sorted(last["shares"].items(), reverse=True):
        close = last["prices"][fund]["close"]
        rows.insert(0, row(fund, f"{n:,}", n * close) if close is not None else [fund, f"{n:,}", "no price today", ""])
    _table(page, ["Fund", "Shares", "Value", "Of the account"], [*rows, row("Total", "", last["equity"])])


def _spreads(days: list[dict], start: float, kept: np.ndarray) -> tuple[list[list[str]], str | None]:
    """(the rows of a five-minute account's holding spread over the whole day, a line on the days recorded without it). Its
    equity is worked out from the account's first session at every update, so the newest day says what it made since then."""
    rows, said = [], None
    for name, title in SPREADS.items():
        entries = [d["comparisons"].get(name) for d in days]
        first = next((i for i, e in enumerate(entries) if e is not None), None)
        if first is None:
            if name == SESSION:
                rows.append([f"{title}, return", "not recorded", "not recorded"])
                said = "While the account is followed, its next session brings the spread holding, with what it made since the account opened."
            continue
        found = [result(entries[first:], start, np.ones(len(days) - first, dtype=bool)), None if first else result(entries, start, kept)]
        if first:
            said = (f"The spread holding was added on {days[first]['day']}. That day's record holds its equity since the account opened, worked out from "
                    "the sizes of the evaluation. The sessions recorded before stay as written, so what it made on each of them is not known.")
        rows.append([f"{title}, return", *("not known" if r is None else _percent(r["return"]) for r in found)])
    return rows, said


def _result(page: Page, record: Record, start: float, *, forward: bool = False):
    days, kept = record.days, in_time(record.days)
    every, five = np.ones(len(days), dtype=bool), by_session(days)
    titles = SESSION_RESULTS if five else RESULTS
    page.section(f"Result since {days[0]['day']}", level=4 if forward else 3)
    entries = {"strategy": days, "late": [d["late"] for d in days],
               **{name: [d["comparisons"].get(name) for d in days] for name in titles if name not in ("strategy", "late")}}
    both = {name: [result(e, start, k) for k in (every, kept)] for name, e in entries.items()}

    def cells(name, what, show):
        return ["did not run every day" if r is None else show(r[what]) for r in both[name]]

    fills = [[f for d, k in zip(days, keep) if k for f in d["fills"]] for keep in (every, kept)]
    rows = [["Sessions", len(days), int(kept.sum())]]
    rows += [[f"{title}, return", *cells(name, "return", _percent)] for name, title in titles.items()]
    spreads, added = _spreads(days, start, kept) if five else ([], None)
    rows += spreads
    rows += [["Strategy, largest fall", *cells("strategy", "fall", "{:.2%}".format)],
             ["The same times of day, largest fall" if five else "Fair benchmark, largest fall", *cells(FAIR_MIX, "fall", "{:.2%}".format)],
             ["Trades", *(len(f) for f in fills)], ["Costs", *(f"${sum(x['cost'] for x in f):,.2f}" for f in fills)]]
    if any(d["adjustment"] for d in days):
        rows.append(["Of the return, corrections of revised data"]
                    + [_percent(float(np.prod(growth(days, start)[1])) - 1)] * 2)
    _table(page, ["", "All sessions", "Recorded in time"], rows)
    if added:
        page.line(added)
    page.line(("A session counts as recorded in time when it was written down before the next one opened. Its trades had "
               "been filled by then, on paper: a day's five-minute bars arrive after its close. " if five else
               "A session counts as recorded in time when its trades were written down before they could be filled. ")
              + ("These observations cannot approve a strategy." if forward else "Only that column is evidence."))
    if any(n["kind"] == "revision" for n in record.notes):
        page.line("The largest fall is of the equity as recorded, so it can hold a wrong price that was corrected later.")
    return both


def _last_session(page: Page, record: Record, start: float):
    """What a five-minute account did in its newest session: nothing here is still to be done."""
    last = record.days[-1]
    page.section(f"On paper on {last['day']}, after the fact", level=4)
    page.line("Worked out after the close from that day's bars. These are not orders to place.")

    def moment(at):
        return at[11:] if at[:10] == last["day"] else at

    rows = [[x["fund"], "bought" if x["shares"] > 0 else "sold", f"{abs(x['shares']):,}", moment(x["decided"]), moment(x["time"]),
             f"${x['price']:,.2f}" if "price" in x else f"not filled ({x['reason'].replace('_', ' ')})"]
            for x in sorted([*last["fills"], *last["unfilled"]], key=lambda x: (x["time"], x["fund"]))]
    if rows:
        _table(page, ["Fund", "Side", "Shares", "Decided, New York time", "Filled", "Price with costs"], rows)
    else:
        page.line("It traded nothing.")
    held = ", ".join(f"{n:,} {fund}" for fund, n in sorted(last["shares"].items()))
    page.line(f"At the close it held {held or 'cash only'}, in all ${last['equity']:,.2f}.")
    entries = {"strategy": record.days, **{n: [d["comparisons"].get(n) for d in record.days] for n in (FAIR_MIX, "buy_and_hold", "cash")}}
    _table(page, ["", "That session"], [[SESSION_RESULTS[name], "did not run" if None in e else _percent(growth(e, start)[0][-1] - 1)]
                                        for name, e in entries.items()])


def _expected(page: Page, evaluation: dict, both: dict, kept: int):
    page.section("What the evaluation led one to expect", level=3)
    found = expectation(evaluation, kept)
    if found is None:
        page.line("Nothing to compare yet: no session was recorded in time.")
        return
    strategy, mix = both["strategy"][1], both[FAIR_MIX][1]
    lead = _percent(strategy["return"] - mix["return"]) if strategy and mix else "not known"
    rows = [[f"Lead over the fair benchmark, if it works at {found['share']:.0%} of its measured edge",
             _range(found["works"]), lead],
            ["Lead over the fair benchmark, if it is empty", _range(found["empty"]), lead]]
    if "return" in found:
        rows.insert(0, ["Return", _range(found["return"]), _percent(strategy["return"]) if strategy else "not known"])
    _table(page, [f"Over {kept} session{'s' if kept != 1 else ''}", "Nine times in ten", "On paper, recorded in time"], rows)
    years = found["needed"] / found["a_year"]
    page.line(f"Telling those two apart takes about {found['needed']:,} sessions ({years:.1f} years). Until then a good "
              "result does not show that the strategy works, and a poor one does not show that it is empty. What a few "
              "weeks can show is whether the trades, fills and costs are as expected.")


def _attention(sid: str, record: Record, start: date, end: date | None, inst: Instance) -> list[str]:
    out, days = [], record.days
    reached = days[-1]["day"] if days else None
    out += [f"{sid} {'stands at ' + reached if reached else 'has no record yet'}: {n['message']} (noted {n['written']})"
            for n in record.notes if n["kind"] == "problem" and n["after"] == reached]
    missing = len(sessions_between(next_session(parse_date(reached)) if reached else start, end)) if end else 0
    if missing:
        out.append(f"{sid}: {missing} session{'s' if missing != 1 else ''} in the store not recorded yet; run "
                   "`research paper update`")
    if late := sum(not d["in_time"] for d in days):
        out.append(f"{sid}: {late} of {len(days)} sessions were recorded after the next open")
    out += [f"{sid}: data revised under recorded sessions (noted {n['written']}, below)"
            for n in record.notes if n["kind"] == "revision"]
    if record.account:
        try:
            if simulator_settings(inst) != record.account["simulator"]:
                out.append(f"{sid}: the instance's costs, account rules or funds have changed since the account opened; "
                           "it keeps those it opened with")
        except ConfigError as e:
            out.append(f"the instance's settings cannot be read: {e}")
    return out


def _revisions(page: Page, record: Record, level: int = 3):
    notes = [n for n in record.notes if n["kind"] == "revision"]
    if not notes:
        return
    page.section("Revised data", level=level)
    page.line("The records stay as written. The trades in them stand, and the account goes on from the corrected prices.")
    for n in notes:
        page.section(f"Noted {n['written']}", level=level + 1)
        _table(page, ["Session", "What", "Was", "Now"],
               [[c["day"], c["what"], _value(c["was"]), _value(c["now"])] for c in n["changes"][:SHOWN]])
        if len(n["changes"]) > SHOWN:
            page.line(f"And {len(n['changes']) - SHOWN} more, in the strategy's `notes` folder in the ledger.")
        e = n["equity"]
        again = "it could not be run" if e["decided_again"] is None else f"${e['decided_again']:,.2f}"
        page.line(f"Equity at the close of {n['through']}: ${e['recorded']:,.2f} as recorded, ${e['corrected']:,.2f} "
                  f"corrected ({e['corrected'] - e['recorded']:+,.2f}). Had the strategy decided every day afresh on "
                  f"the corrected data: {again}.")


def _claim_evidence(page: Page, claim: str, evaluation: dict):
    """For claims other than return, the evidence gate resamples the claim's own rules."""
    page.field("Claim", DESCRIBED[claim])
    name = claim.replace("_", "-")
    estimate = next((c["numbers"] for g in evaluation["report"]["gates"] if g["name"] == "evidence"
                     for c in g["checks"] if c["name"] == "claim_shows"), None)
    if estimate:
        page.line(f"In development resampling, {estimate['share']:.0%} of samples lasting "
                  f"{estimate['holdout_bars']:,} sessions met the {name} claim's rules. "
                  "That is a planning estimate only.")
    else:
        page.line(f"The development checks give no estimate for this {name} claim.")


def _strategy(item: Account, end: date | None, completed: date, at: datetime) -> list:
    """The lines of one strategy's part of the page, made apart so that it is there whole or not at all."""
    spec, evaluation, record = item.spec, item.evaluation, item.record
    page = Page("")
    page.lines = [""]
    page.section(f"{spec['strategy_id']}: {spec.get('title')}")
    claim = claim_of(spec)
    if claim != RETURN:
        _claim_evidence(page, claim, evaluation)
    if not record.days:
        page.line(f"Starts on {item.start}. No session is recorded yet.")
        return page.lines[1:]
    _trades(page, record, end, completed, at)
    _holdings(page, record.days[-1])
    both = _result(page, record, record.account["simulator"]["starting_cash"])
    if claim == RETURN:
        _expected(page, evaluation, both, int(in_time(record.days).sum()))
    _revisions(page, record)
    return page.lines[1:]


def _forward(item: Account, end: date | None, completed: date, inst: Instance) -> list:
    """A separate history, including a time estimate even before the first in-time decision."""
    period, record = item.period, item.record
    sid = item.spec["strategy_id"]
    page = Page("")
    page.section(f"{sid}: {item.spec.get('title')} (not approved during this period)", level=3)
    page.line(f"Following began on {period.began} in New York. "
              f"First eligible session is {item.start}. {period.ended or 'Still following.'}")
    claim = claim_of(item.spec)
    if claim != RETURN:
        _claim_evidence(page, claim, item.evaluation)
    elif estimate := expectation(item.evaluation, 1):
        years = estimate["needed"] / estimate["a_year"]
        page.line(f"Distinguishing {estimate['share']:.0%} of the development edge from zero would take about "
                  f"{estimate['needed']:,} sessions recorded in time ({years:.1f} years).")
    else:
        page.line("The development evidence gives no reliable time estimate.")
    if item.spec["store"] == TRACK:
        page.line("It trades on five-minute bars, so its days are recorded after their close and never list trades to place."
                  + ("" if period.ended or (end and end >= completed) else
                     f" The store's five-minute bars end on {end}, and the last completed session is {completed}: it waits for them."))
    for message in _attention(sid, record, item.start, None if period.ended else end, inst):
        page.line(f"- {message}")
    if record.days:
        if by_session(record.days):
            _last_session(page, record, record.account["simulator"]["starting_cash"])
        _result(page, record, record.account["simulator"]["starting_cash"], forward=True)
        _revisions(page, record, level=4)
    else:
        page.line("No session is recorded yet.")
    return page.lines[1:]


def build(inst: Instance, *, storage: Storage | None = None, clock: Callable[[], datetime] = now) -> Page:
    page = Page("Paper trading")
    page.blank()
    at = clock()
    completed = last_completed(at)
    with read_ledger(inst.ledger_dir) as ledger:
        approved, forward = accounts(ledger)
        if not approved and not forward:
            page.line(NONE_PASSED)
            return page
    index = load_index(storage or open_storage(inst))
    end = store_end(index)
    page.field("Data ends on", str(end) if end else None)
    page.field("Last completed session", str(completed))
    page.field("Next open", _moment(opens(next_session(completed))))
    page.section("Needs attention")
    items = []
    if end is None or end < completed:
        steps = ", then ".join(f"`{s}`" for s in [*refresh_steps(inst, index), "research paper update"])
        items.append(f"The data does not include the last completed session, so no trades are listed. Run {steps}, "
                     f"{WHEN}.")
    parts = []
    for item in approved:
        if isinstance(item, Outcome):
            items.append(f"{item.strategy_id} is not traded on paper: {item.text}")
            continue
        sid = item.spec["strategy_id"]
        try:
            noted = _attention(sid, item.record, item.start, end, inst)
            parts.append(_strategy(item, end, completed, at))
            items += noted
        except Exception as e:  # noqa: BLE001 - one strategy's damaged record must not cost the others their page
            items.append(f"{sid} is not shown: its paper record cannot be read: {type(e).__name__}: {e}")
    for item in items or ["Nothing."]:
        page.line(f"- {item}" if items else item)
    for part in parts:
        page.blank()
        page.lines.extend(part)
    if forward:
        page.section("Forward tracking — not approved — no trades to place")
        page.line("These accounts are separate from approved paper trading. Their results never change a verdict "
                  "or release a holdout. The fixed mix uses development weights only.")
        for item in forward:
            if isinstance(item, Outcome):
                page.line(f"- {item.strategy_id} is not shown: {item.text}")
                continue
            try:
                page.lines.extend(_forward(item, store_end(index, item.spec["store"]), completed, inst))
            except Exception:  # a damaged record cannot expose partial results or hide its neighbours
                page.line(f"- {item.spec['strategy_id']} is not shown: its forward record cannot be read")
    return page


# ---------- the commands ----------

def cmd_update(args) -> int:
    inst = resolve_instance(args.instance)
    outcomes = update(inst)
    if not outcomes:
        print(NONE_PASSED)
        return 0
    index = load_index(open_storage(inst))
    end, completed = store_end(index), last_completed(now())
    print(f"The store's data ends on {end}; the last completed session is {completed}.")
    if end is None or end < completed:
        print("To bring it up to date: " + ", then ".join([*refresh_steps(inst, index), "research paper update"]) + f", {WHEN}.")
    for o in outcomes:
        label = "Forward (not approved) " if o.forward else ""
        print(f"{label}{o.strategy_id}: {o.text}")
    return 1 if any(o.failed for o in outcomes) else 0


def cmd_show(args) -> int:
    inst = resolve_instance(args.instance)
    build(inst).publish(inst, "paper", "latest")
    return 0


def cmd_follow(args) -> int:
    stop = args.paper_command == "unfollow"
    event = follow(resolve_instance(args.instance), args.strategy_id, args.reason, stop=stop, clock=now)
    print(f"{event['strategy_id']}: {'stopped following' if stop else 'following (not approved, no trades to place)'} "
          f"at {event['written']}")
    return 0


def add_parsers(sub, add_instance) -> None:
    p = sub.add_parser("paper", help="paper trading: record what each approved or followed strategy does day by day, and show it")
    modes = p.add_subparsers(dest="paper_command", required=True)
    for action, description in (("follow", "start observing a strategy without a fault, without approving it"),
                                ("unfollow", "stop observing a strategy and keep its history")):
        p = modes.add_parser(action, help=description)
        add_instance(p)
        p.add_argument("strategy_id")
        p.add_argument("--reason", required=True, help="why you are making this decision")
        p.set_defaults(func=cmd_follow)
    p = modes.add_parser("update", help="record missing sessions for approved and followed accounts (downloads nothing)")
    add_instance(p)
    p.set_defaults(func=cmd_update)
    p = modes.add_parser("show", help="holdings, the trades for the next open and the result so far, on one page")
    add_instance(p)
    p.set_defaults(func=cmd_show)
