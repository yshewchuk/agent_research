"""Which funds, fields and outcomes each call of a run looked at.

The trial log says so for every call whose code ran on data, under `looked`:

    {"funds": {fund: [fields]}, "all_funds": [fields read of every fund at once], "outcomes": [...]}

and "cut": true where there was more than a job may send back, so that some of it is missing.

That is the account of the process the code ran in: each read goes through `data` (engine/sandbox/market.py), and the
outcomes are those `study` worked out. What `test_signal` measures is the line's own `outcome`. An outcome that code made
itself, from later prices, shows as those prices. `data.frame()` without a list of funds hands over all of them, and which
of its columns were then used is not known.

A strategy's process sends back decisions and nothing else, and code that was stopped sends nothing. There the line has
{"named": [funds written out in the code]} instead.

Nothing is refused or hidden because of any of it, and no agent is shown it. `research run looked RUN` sums it up.
"""
from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Iterator, Sequence

from .ledger import Ledger


def add(cache: dict, account: dict | None) -> None:
    """Join one job's account to those of the call's other jobs."""
    if account is None:
        return
    whole = cache.setdefault("looked", {"funds": {}, "all_funds": [], "outcomes": []})
    for fund, fields in account["funds"].items():
        whole["funds"][fund] = sorted({*whole["funds"].get(fund, ()), *fields})
    for part in ("all_funds", "outcomes"):
        whole[part] = sorted({*whole[part], *account[part]})
    if account.get("cut"):
        whole["cut"] = True


def of_call(ctx, code: str | None) -> dict:
    return ctx.cache.get("looked") or {"named": named(code, ctx.market.symbols)}


def named(code: str | None, symbols: Sequence[str]) -> list[str]:
    """The funds a piece of code has written out in it."""
    try:
        found = {n.value for n in ast.walk(ast.parse(code or "")) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    except (SyntaxError, ValueError, RecursionError):
        return []
    return [s for s in symbols if s in found]


def tested(outcome: dict) -> str:
    """The outcome a call measured a signal on, in the words `study`'s are given in."""
    funds = outcome.get("symbols") or [s for s in (outcome.get("symbol"), outcome.get("symbol_b")) if s]
    span = f"h{outcome['horizon']}" if outcome.get("horizon") else outcome.get("window")
    return f"{outcome.get('kind')} of {('-' if outcome.get('symbol_b') else ', ').join(funds)}, {span}"


def report(ledger: Ledger, run_id: str) -> Iterator[str]:
    ledger.read_run(run_id)                                    # an unknown run is refused
    ran = [t for t in ledger.trials(run_id) if t.get("code_ran")]
    lines = [t for t in ran if t.get("looked")]
    funds, fields, whole, outcomes, only_named = Counter(), {}, Counter(), Counter(), Counter()
    for t in lines:
        account = t["looked"]
        for fund, read in account.get("funds", {}).items():
            funds[fund] += 1
            fields.setdefault(fund, set()).update(read)
        whole.update(account.get("all_funds", ()))
        only_named.update(account.get("named", ()))
        measured = set(account.get("outcomes", ()))
        if isinstance(t.get("outcome"), dict):
            measured.add(tested(t["outcome"]))
        outcomes.update(measured)
    yield f"{run_id}: {len(ran)} calls ran code on data" + (
        f"; {len(ran) - len(lines)} were logged before this was kept" if len(lines) < len(ran) else "") + "."
    if cut := sum(bool(t["looked"].get("cut")) for t in lines):
        yield f"{cut} of them read more than is kept of one call, so some funds or outcomes are missing below."
    if funds:
        yield "Funds read, by the number of calls that did"
        yield from (f"  {fund:<8} {n:4d}   {', '.join(sorted(fields[fund]))}" for fund, n in funds.most_common())
    if whole:
        yield "Read of every fund at once: " + ", ".join(f"{field} ({n} calls)" for field, n in whole.most_common())
    if only_named:
        yield ("Written out in code whose reads are not known (strategies, and code that was stopped): "
               + ", ".join(f"{fund} ({n})" for fund, n in only_named.most_common()))
    if outcomes:
        yield "Outcomes measured, by the number of calls that did"
        yield from (f"  {n:4d}   {name}" for name, n in outcomes.most_common())
