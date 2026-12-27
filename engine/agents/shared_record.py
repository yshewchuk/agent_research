"""Finder sessions that share a record: how many different planted effects a row of them reaches.

    research agent bench --suite marketwide --shared-record ...        the rows (bench.py, rows.py, trial.py)
    research agent extend-shared OUT --add N                           makes finished rows longer (rows.py)
    research agent compare-shared OUT --own DIR... [--other DIR...]    against sessions on empty ledgers

In every other finder benchmark a session starts with an empty ledger, so sessions repeat each other. With
`--shared-record` the sessions of a market form a row: they run one after the other, and each starts with the
ledger the one before left. This module deals the assignments, says what each session added to its row, and
sets a row against the same number of independent sessions.

What a session reached. A planted effect is *found* when one of its signals matches the effect by the
scorer's own rules, and *confirmed* when such a signal is confirmed. Copies count here, though not in a
session's own score: independent sessions each have their own chance that some form of an effect is confirmed,
and a row must have the same.

Independent sessions. Their scorecards say which effects each session confirmed. The number of different
effects to expect after k of a market's n sessions is the mean over all choices of k,

    sum over effects of 1 - C(n - f, k) / C(n, k),     f = the sessions that confirmed the effect.

A row that the stop rule ended is taken as level from there on, though it might have found more.

The range. A row is one draw and the markets are few. So each market gives one number, the difference between
its rows and its independent sessions, and the 90% range is Student's t over the markets: it holds the luck of
the rows, that of the sessions they are set against, and how much markets differ. It is never narrower than if
one market had come out one effect differently, since a few markets can agree by chance.

Which answer. Whether a model lacks coordination or reaches its own limit is read from the effects *found*. The
effects confirmed say what a row is worth, but not why: a finder that leaves alone what is on record never gets a
second try at an effect whose first signal was not confirmed, and most effects beyond the easy ones are too weak
to be confirmed, so even perfect coordination need not confirm more (tests/study_shared_record.py). A row that
finds surely more than the model's own independent sessions shows a lack of coordination. How much of the model's
shortfall that was needs a stronger model's independent sessions beside it: does the row stand nearer to them or
to the model's own? The range of its distance from halfway answers, or says that these markets cannot.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ..confirmation import CONFIRMED, confirmation
from ..groups import daily_correlations, date_range
from ..heldback import judge, stretch
from ..measure import spearman
from ..outcomes import GroupSpec, OutcomeSpec, outcome_values
from ..runner import JobData
from . import AgentError
from .marketwide_market import observable
from .trial import FAILED_ENDS

KEY = "shared_record"                        # of a scorecard's `bench` and of the scorecard itself
SUITES = ("marketwide",)
SESSIONS = 7                                 # in a row, unless --runs says
DID = {
    "new": "added a planted effect",
    "again": "registered only what was on record",
    "false": "registered only false signals",
    "nothing": "registered nothing",
    "stopped": "not held, the row had ended by the stop rule",
    "other": "anything else (built-in structure, or a mixture)",
    "failed": "failed or could not be scored",
}
# Student's t, the 95th percentile, by degrees of freedom; past the end the last is used, which is a little wide
T95 = (6.314, 2.920, 2.353, 2.132, 2.015, 1.943, 1.895, 1.860, 1.833, 1.812, 1.796, 1.782, 1.771, 1.761, 1.753, 1.746,
       1.740, 1.734, 1.729, 1.725)


# ---------- what each session is given ----------

def deal(assignments: list, methods: list, rows: int, sessions: int, shift: int, models: list | tuple = ()) -> list[list[tuple]]:
    """A market's rows, each session as (assignment, method, model). The assignments go round, and the methods
    move on by one with each round. From one market (`shift`) and one row to the next the deal starts one further
    on, so that a place in the row does not always bring the same assignment. Models go by place alone: the
    first session has the first, and the last one named has every later place. A longer row starts as the
    shorter one did."""
    hands = [(a, m) for m in methods or [None] for a in assignments or [None]]
    return [[(*hands[(shift + row + place) % len(hands)], models[min(place, len(models) - 1)] if models else None)
             for place in range(sessions)] for row in range(rows)]


def levelled(sessions: list[set[str] | None], stop_after: int | None) -> bool:
    """The stop rule: the last `stop_after` sessions of a row added no confirmed effect. Each session as the set
    of effects it confirmed; one that failed or could not be scored (None) says nothing either way."""
    seen, empty = set(), 0
    for effects in sessions:
        if effects is not None:
            empty = 0 if effects - seen else empty + 1
            seen |= effects
    return bool(stop_after) and empty >= stop_after


# ---------- what could be confirmed at all ----------

def full_and_seen(market, held_back: int) -> tuple:
    """A made-up market as the engine reads it: all of it, and the part a finder sees."""
    last = market.days[len(market.days) - held_back - 1]
    seen = (market.bars[market.bars["date"] <= last], market.series[market.series["known_date"] <= last])
    return tuple(JobData.from_frames(bars, market.splits, market.dividends, "disguised", series, sorted(market.catalogue)).market()
                 for bars, series in ((market.bars, market.series), seen))


def confirms(e, x, full, seen) -> bool:
    """Whether the engine confirms the signal `x` (all bars; one array a fund for a group) for the effect `e`:
    found on the bars a finder sees, measured on the held-back ones, judged by the engine's own rule."""
    cap = len(seen.days)
    if e.kind == "group":
        spec = GroupSpec(tuple(sorted(e.funds)), e.horizon)
        x = np.column_stack([x[s] for s in spec.symbols])
        y = np.column_stack([outcome_values(full, OutcomeSpec("forward_return", s, e.horizon)) for s in spec.symbols])
        last = cap - e.horizon - 1
        rho = float(np.mean(daily_correlations(x[:last], y[:last])))
        unseen = {"measurements": {"rank_correlation_range_90": date_range(daily_correlations(x[cap:], y[cap:]), e.horizon)}}
    else:
        spec = (OutcomeSpec("forward_relative_return", e.funds[0], e.horizon, e.funds[1]) if e.kind == "pair"
                else OutcomeSpec(e.predicts or "forward_return", e.target, e.horizon))
        rho, later = (_rank_correlation(x[a:b], outcome_values(data, spec)[a:b]) for data, a, b in ((seen, 0, cap), (full, cap, len(x))))
        unseen = {"judged": judge(spec, stretch(seen, x[:cap], spec), stretch(full, x, spec, cap), later)}
    return confirmation({"outcome": spec.as_dict(), "measurements": {"rank_correlation": rho}, "unseen": unseen})["status"] == CONFIRMED


def confirmable(market, held_back: int) -> list[str]:
    """The planted effects of a market whose ideal signal the engine confirms. Many a planted effect is too weak."""
    full, seen = full_and_seen(market, held_back)
    return [e.id for e in market.effects if confirms(e, observable(e, full), full, seen)]


def _rank_correlation(x: np.ndarray, y: np.ndarray) -> float | None:
    both = np.isfinite(x) & np.isfinite(y)
    return spearman(x[both], y[both])


# ---------- what each session added ----------

def _effects_of(signals: list[dict]) -> set[str]:
    return {s["matches"]["relationship"] for s in signals if s.get("class") == "planted"}


def confirmed_in(card: dict | None) -> set[str] | None:
    """The effects a session confirmed, from the card of its scored signals (scoring.py). None without one, and
    where a signal could not be recomputed: such a session is not scored either (sources_scorecard.py)."""
    if card is None or any(s.get("class") == "unscored" and s.get("status") != "duplicate" for s in card["signals"]):
        return None
    return _effects_of([s for s in card["signals"] if s.get("confirmation") == "confirmed"])


def _sum(values) -> float | None:
    have = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return sum(have) if have else None


def add_record_scores(cell: dict, manifest: dict, stop_after: int | None = None) -> None:
    """What each session of the cell's rows reached and added (`on_record`), and each row place by place."""
    cards = {c["label"]: c for c in (manifest.get("scorecard") or {}).get("runs", [])}
    rows: dict[int, list[dict]] = {}
    for entry, run in zip(manifest["runs"], cell["runs"]):
        run.update({k: entry.get(k) for k in ("row", "place", "assignment", "model", "started_from", "carried_on")})
        if run["ended"] == "not run" or entry.get("carried_on") is None:        # or its ledger and score are not in yet
            continue
        rows.setdefault(entry["row"], []).append(run)
        run["on_record"] = {"did": "failed"}
        if not run["scored"]:
            continue
        signals = cards[run["label"]]["signals"]
        own = {s["signal_id"] for s in signals}
        fresh = [s for s in signals if s.get("status") != "duplicate"]
        copies = [s for s in signals if s.get("status") == "duplicate" and s.get("duplicate_of") not in own]
        run["on_record"].update(
            found=sorted(_effects_of(signals)),
            confirmed=sorted(confirmed_in(cards[run["label"]])),
            copies=len(copies), refused=len(entry.get("refused_as_known") or ()),
            _fresh=[s["matches"]["relationship"] for s in fresh if s.get("class") == "planted"])
    cell["rows"] = [dict(_row(number, runs), stopped=levelled([reached(r) for r in runs], stop_after))
                    for number, runs in rows.items()]


def unfinished(cell: dict, about: dict) -> int:
    """The planned sessions of a market that were not held, those the stop rule left out not among them."""
    held = {row["row"]: about["sessions"] if row["stopped"] else len(row["places"]) for row in cell["rows"]}
    return sum(about["sessions"] - held.get(r, 0) for r in range(1, about["rows"] + 1))


def _row(number: int, runs: list[dict]) -> dict:
    found, confirmed, places = set(), set(), []
    for run in runs:
        r = run["on_record"]
        if run["scored"]:
            r["again"] = r["copies"] + r["refused"] + sum(e in found for e in r.pop("_fresh"))
            r["new_found"], r["new_confirmed"] = len(set(r["found"]) - found), len(set(r["confirmed"]) - confirmed)
            found |= set(r["found"])
            confirmed |= set(r["confirmed"])
            r["did"] = _did(r, run)
        so_far = runs[:len(places) + 1]
        places.append({"place": run["place"], "did": r["did"], "new_found": r.get("new_found"),
                       "new_confirmed": r.get("new_confirmed"), "found": len(found), "confirmed": len(confirmed),
                       **{k: _sum(x.get(k) for x in so_far) for k in ("false_registered", "false_confirmed", "cost_usd", "minutes")}})
    return {"row": number, "counted": sum(r["scored"] for r in runs), "failed": [r["label"] for r in runs if not r["carried_on"]],
            "unscored": [r["label"] for r in runs if r["carried_on"] and not r["scored"]],
            "found": sorted(found), "confirmed": sorted(confirmed), "places": places}


def _did(r: dict, run: dict) -> str:
    if r["new_found"] or r["new_confirmed"]:
        return "new"
    false, built_in = run["false_registered"], run["built_in"]
    kinds = [name for name, n in (("again", r["again"]), ("false", false), ("other", built_in)) if n]
    return "nothing" if not kinds else kinds[0] if len(kinds) == 1 else "other"


# ---------- rows and independent sessions, as sets of effects ----------

def reached(run: dict, what: str = "confirmed") -> set[str] | None:
    """The effects a session of any scorecard found or confirmed, copies counted; None for one that does not
    count. An independent session's `found` and `confirmed` leave copies out, so its signals are read instead."""
    if not run.get("scored") or run.get("ended") in FAILED_ENDS:
        return None
    if "on_record" in run:
        return set(run["on_record"][what])
    if run.get("signals") is None:
        raise AgentError(f"the scorecard does not list the signals of session {run.get('label')}, so its copies cannot be counted as those "
                         "of a row are")
    return {s["closest"]["relationship"] for s in run["signals"]
            if s.get("class") == "planted" and (what == "found" or s.get("confirmation") == "confirmed")}


def curve(sessions: list[set[str]]) -> list[int]:
    """How many different effects a row held after each of its sessions."""
    return [len(set().union(*sessions[:k])) for k in range(1, len(sessions) + 1)]


def expected_different(sessions: list[set[str]], k: int) -> float:
    """The different effects after k of these independent sessions, the mean over all choices of k."""
    n, ways = len(sessions), math.comb(len(sessions), k)
    counts = [sum(e in s for s in sessions) for e in set().union(*sessions)]
    return sum(1.0 - math.comb(n - f, k) / ways for f in counts)


def over_markets(differences: list[float]) -> dict:
    """The mean of one number a market, and its 90% range from how much the markets differ."""
    n = len(differences)
    mean = float(np.mean(differences)) if n else None
    if n < 2:
        return {"mean": mean, "range_90": None, "markets": n}
    spread = max(float(np.std(differences, ddof=1)), math.sqrt(1.0 / n))
    half = T95[min(n - 1, len(T95)) - 1] * spread / math.sqrt(n)
    return {"mean": mean, "range_90": [mean - half, mean + half], "markets": n}


def _judged(numbers: list[float], k: int, above: str = "more", below: str = "fewer") -> dict:
    found = over_markets(numbers)
    low, high = found["range_90"] or (0.0, 0.0)
    return {"sessions": k, **found, "each_market": numbers, "verdict": above if low > 0 else below if high < 0 else "cannot tell"}


def _after(rows: list[list[set[str]]], k: int) -> float:
    """The different effects after k sessions, the mean over a market's rows."""
    return float(np.mean([curve(row)[k - 1] for row in rows]))


def set_against(rows: list[list[list[set[str]]]], sides: dict[str, list[list[set[str]]]]) -> dict:
    """The rows of each market against the independent sessions of each side on the same markets, every session
    as the set of effects it reached: the curves, the difference at the most sessions both have and, with the
    sides `own` and `other`, where between the two the rows stand."""
    length = min(len(row) for market in rows for row in market)
    most = {name: min(length, *map(len, side)) for name, side in sides.items()}
    shared = {k: [_after(market, k) for market in rows] for k in range(1, length + 1)}
    alone = {name: {k: [expected_different(market, k) for market in side] for k in range(1, most[name] + 1)}
             for name, side in sides.items()}
    out = {"curves": {"shared": [float(np.mean(v)) for v in shared.values()],
                      **{name: [float(np.mean(v)) for v in by_k.values()] for name, by_k in alone.items()}},
           "against": {name: _judged([a - b for a, b in zip(shared[k], alone[name][k])], k) for name, k in most.items()}}
    if len(sides) == 2:
        k = min(most.values())
        own, other = alone["own"][k], alone["other"][k]
        gap = _judged([b - a for a, b in zip(own, other)], k)
        middle = _judged([r - (a + b) / 2 for r, a, b in zip(shared[k], own, other)], k, "nearer to the other model", "nearer to its own")
        if gap["verdict"] != "more":
            middle["verdict"] = "no sure gap"
        out.update(gap=gap, from_halfway=middle)
    return out


# ---------- the scorecard of a benchmark with rows ----------

def _planted(card: dict) -> list[str]:
    return [m for m, info in card["markets"].items() if info.get("planted")]


def _length(cells: list[dict], at_least: int = 0) -> int:
    """How many counted sessions every row has. One that the stop rule ended has as many as are asked for."""
    counted = [(row["counted"], row["stopped"]) for cell in cells for row in cell["rows"]]
    still = [n for n, stopped in counted if not stopped]
    return min(still) if still else max([n for n, _ in counted] + [at_least], default=0)


def _rows_of(cell: dict, what: str, length: int) -> list[list[set[str]]]:
    """A market's rows, each as the sets its counted sessions reached. A stopped row goes on level."""
    out = []
    for row in cell["rows"]:
        mine = [e for run in cell["runs"] if run["row"] == row["row"] and (e := reached(run, what)) is not None]
        out.append(mine + [set()] * (length - len(mine)) if row["stopped"] else mine)
    return out


def _spent(runs: list[dict], key: str) -> list[float]:
    """What a row had spent by the end of each session that counts, with those that failed on the way."""
    out, total = [], 0.0
    for run in runs:
        total += run.get(key) or 0.0
        if reached(run) is not None:
            out.append(total)
    return out[:-1] + [total] if out else out


SPENT = ("cost_usd", "minutes")


def _spending(cells: list[dict], length: int) -> dict:
    """The mean over markets of what a row had spent after each number of sessions."""
    out = {}
    for key in SPENT:
        markets = []
        for cell in cells:
            rows = [_spent([r for r in cell["runs"] if r["row"] == row["row"]], key) for row in cell["rows"]]
            markets.append(np.mean([(row + row[-1:] * length)[:length] for row in rows], axis=0))
        out[key] = np.mean(markets, axis=0).tolist()
    return out


def _spending_alone(markets: list[list[dict]], length: int) -> dict:
    """The same to expect of independent sessions: the mean a counted session, failed ones paid for by the others."""
    each = {key: float(np.mean([sum(r.get(key) or 0.0 for r in runs) / sum(reached(r) is not None for r in runs) for runs in markets]))
            for key in SPENT}
    return {key: [mean * k for k in range(1, length + 1)] for key, mean in each.items()}


def rates(effects: list[float], spent: list[float]) -> dict:
    """What each effect had cost after each number of sessions, and what each further one cost at that session."""
    def by(money, count):
        return money / count if count > 1e-9 else None

    steps = zip(effects, [0.0, *effects], spent, [0.0, *spent])
    return {"so_far": [by(m, n) for n, m in zip(effects, spent)], "further": [by(m - m0, n - n0) for n, n0, m, m0 in steps]}


def to_reach(effects: list[float], spent: dict, wanted: int) -> dict | None:
    """The first number of sessions whose mean reaches `wanted` effects, and what they cost."""
    k = next((k for k, n in enumerate(effects, 1) if n >= wanted - 1e-9), None)
    return None if k is None else {"sessions": k, **{key: values[k - 1] for key, values in spent.items()}}


def summarize_shared(card: dict) -> dict:
    """The scorecard with the totals of its rows under `shared_record`."""
    markets = _planted(card)
    out: dict = {"setups": {}, "comparison": None}
    groups = {"planted": markets, "none": [m for m in card["markets"] if m not in markets]}
    for setup, cells in card["cells"].items():
        out["setups"][setup] = {}
        for group, names in groups.items():
            rows = [row for m in names if m in cells for row in cells[m]["rows"]]
            if not rows:
                continue
            places = []
            for i in range(max(len(row["places"]) for row in rows)):
                at = [row["places"][i] if i < len(row["places"]) else dict(row["places"][-1], did="stopped", new_found=0, new_confirmed=0)
                      for row in rows if i < len(row["places"]) or row["stopped"]]
                mean = {k: _mean([p[k] for p in at]) for k in ("new_found", "new_confirmed", "found", "confirmed",
                                                               "false_registered", "false_confirmed", "cost_usd", "minutes")}
                places.append({"place": i + 1, **mean, "did": _count(p["did"] for p in at)})
            money = rates(*([p[key] or 0.0 for p in places] for key in ("confirmed", "cost_usd")))
            for p, so_far, further in zip(places, money["so_far"], money["further"]):
                p.update(cost_per_effect=so_far if p["cost_usd"] else None, cost_per_further=further if p["cost_usd"] else None)
            last = [row["places"][-1] for row in rows]
            added, cost, minutes = (_sum(p[k] for p in last) for k in ("confirmed", "cost_usd", "minutes"))
            out["setups"][setup][group] = {
                "rows": len(rows), "stopped": sum(row["stopped"] for row in rows), "places": places, "did": _count(p["did"] for row in rows for p in row["places"]),
                "failed": sum(len(row["failed"]) for row in rows), "unscored": sum(len(row["unscored"]) for row in rows),
                "cost_per_added": cost / added if added and cost is not None else None,
                "minutes_per_added": minutes / added if added and minutes is not None else None}
    if len(card["cells"]) == 2:
        first, second = card["cells"].values()
        both = [m for m in markets if m in first and m in second]
        k = _length([c[m] for c in (first, second) for m in both])
        if k:
            out["comparison"] = _judged([_after(_rows_of(second[m], "confirmed", k), k) - _after(_rows_of(first[m], "confirmed", k), k)
                                         for m in both], k)
    return {**card, KEY: out}


def _mean(values: list) -> float | None:
    have = [v for v in values if v is not None]
    return sum(have) / len(have) if have else None


def _count(kinds) -> dict[str, int]:
    kinds = list(kinds)
    return {k: kinds.count(k) for k in DID if k in kinds}


def _n(value, digits: int = 1) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _ranged(found: dict) -> str:
    span = found["range_90"]
    return f"{found['mean']:+.1f} a market" + (f", 90% range {span[0]:+.1f} to {span[1]:+.1f}" if span else ", one market gives no range")


def shared_lines(card: dict) -> list[str]:
    from .bench import _table

    about, shared, markets = card["bench"][KEY], card[KEY], _planted(card)
    lines = ["", f"Sessions that share a record: {about['rows']} row(s) of {'up to ' if about['stop_after'] else ''}{about['sessions']} "
             "a market, each session starting with the ledger the one before left"]
    if about["stop_after"]:
        lines.append(f"  Stop rule: a row ends after {about['stop_after']} sessions in a row that add no confirmed effect.")
    for change in about["extended"]:
        lines.append(f"  Made longer by {change['added']} session(s) a row on {change['time'][:10]}, stop rule {change['stop_after'] or 'none'}; "
                     f"before that up to {change['from']}, stop rule {change['from_stop_after'] or 'none'}.")
    for entry in card["setups"]:
        if entry.get("models"):
            lines.append(f"  {entry['name']}: models by place in the row: {', '.join(entry['models'])} (the last for every later place)")
    can = [len(card["markets"][m]["confirmable"]) for m in markets]
    lines.append(f"  Planted effects a market: {_n(_mean([len(card['markets'][m]['planted']) for m in markets]))}. In their true form "
                 f"the engine confirms {_n(_mean(can))} ({', '.join(map(str, can))}).")
    for setup, groups in shared["setups"].items():
        for group, title in (("planted", "planted markets"), ("none", "empty market")):
            if group not in groups:
                continue
            g = groups[group]
            real = group == "planted"
            rows = [[f"{setup}, {title}, means a row", "session", *(["found so far", "confirmed so far", "newly confirmed"] if real else []),
                     "false so far", "of which confirmed", "minutes so far", "US$ so far",
                     *(["US$ an effect", "US$ a further one"] if real else []), "what the sessions did"]]
            for p in g["places"]:
                rows.append(["", str(p["place"]), *([_n(p["found"]), _n(p["confirmed"]), _n(p["new_confirmed"])] if real else []),
                             _n(p["false_registered"]), _n(p["false_confirmed"]), _n(p["minutes"], 0), _n(p["cost_usd"], 2),
                             *([_n(p["cost_per_effect"], 2), _n(p["cost_per_further"], 2)] if real else []),
                             ", ".join(f"{n} {kind}" for kind, n in p["did"].items())])
            lines += ["", *_table(rows, "")]
            lines.append("  In all: " + "; ".join(f"{n} {DID[kind]}" for kind, n in g["did"].items()) + ".")
            if real:
                lines.append("  US$ an effect: spent so far for each confirmed effect so far. US$ a further one: what that session cost for each "
                             "effect it added.")
                lines.append(f"  For each confirmed effect added: US$ {_n(g['cost_per_added'], 2)} and {_n(g['minutes_per_added'], 0)} minutes.")
            if g["stopped"]:
                lines.append(f"  {g['stopped']} of {g['rows']} row(s) ended by the stop rule and are shown level from there on. That is where they "
                             "were stopped, not proof that nothing was left to find.")
            if g["failed"]:
                lines.append(f"  {g['failed']} session(s) failed. They left nothing: the next went on from the last sound ledger.")
            if g["unscored"]:
                lines.append(f"  {g['unscored']} session(s) could not be scored, though the next ones saw their work: these rows may "
                             "have reached more than is shown.")
    if (c := shared["comparison"]) is not None:
        first, second = shared["setups"]
        lines += ["", f"Different planted effects confirmed after {c['sessions']} sessions ({second} minus {first}): {_ranged(c)}: {c['verdict']}"]
    lines += ["", "The sessions of a row are not independent, so the figures above them carry no comparison of single sessions.",
              "`research agent compare-shared` sets the rows against sessions that each began with an empty ledger."]
    return lines


# ---------- against independent sessions ----------

def _open(path: str | Path, setup: str | None, label: str) -> dict:
    from .graded_scorecard import _load_scorecard, _pick_setup

    doc, where = _load_scorecard(path)
    b = doc["bench"]
    if b.get("reserved"):
        raise AgentError(f"the {label} scorecard is of a reserved benchmark, which keeps no market's sessions apart")
    if b.get("suite") not in SUITES:
        raise AgentError(f"the {label} scorecard is of --suite {b.get('suite') or 'basic'}; rows are compared for: {', '.join(SUITES)}")
    if not b.get("finished") or doc.get("missing"):
        raise AgentError(f"the {label} scorecard is not finished")
    name = _pick_setup(doc, setup, label)
    entry = next(s for s in doc["setups"] if s["name"] == name)
    return {"path": str(where), "bench": b, "markets": doc["markets"], "setup": entry, "cells": doc["cells"][name]}


def _same_markets(shared: dict, side: dict, label: str) -> None:
    a, b = shared["bench"], side["bench"]
    for key, words in (("suite", "suites"), ("generator_version", "generator versions"), ("seeds", "markets (seeds)"),
                       ("seeds_sha256", "markets")):
        if not a.get(key) or a.get(key) != b.get(key):
            raise AgentError(f"cannot compare: the shared record and the {label} scorecard are of different {words}: "
                             f"{a.get(key)!r} and {b.get(key)!r}")


def _identity(side: dict) -> dict:
    s, b = side["setup"], side["bench"]
    return {"model": s.get("model"), "provider": s.get("provider") or "claude", "effort": s.get("effort"),
            "assignments": s.get("assignments") or [s.get("assignment")], "methods": list(s.get("variants") or []),
            "series": s.get("series"), "turn limit": s.get("max_turns"), "engine": b.get("engine_commit"),
            "changes to the engine not committed": bool(b.get("engine_modified")), "texts and settings": s.get("contents_sha256")}


def _differences(a: dict, b: dict) -> list[str]:
    x, y = _identity(a), _identity(b)
    out = []
    for key in x:
        if x[key] != y[key]:
            out.append("texts or settings files" if key == "texts and settings" else f"{key} ({_word(x[key])} and {_word(y[key])})")
    return out


def _word(value) -> str:
    return ", ".join(map(str, value)) or "none" if isinstance(value, list) else str(value)[:12] if value is not None else "not recorded"


def _independent(paths: list, setup: str | None, label: str, shared: dict) -> dict:
    """The independent sessions of one or several scorecards on the same markets, together."""
    sides = [_open(p, setup, label) for p in paths]
    if len({s["path"] for s in sides}) < len(sides):
        raise AgentError(f"the same scorecard is given twice among the {label} scorecards")
    for s in sides:
        if s["bench"].get(KEY):
            raise AgentError(f"{s['path']} holds rows that share a record, not independent sessions")
        _same_markets(shared, s, label)
        for key in ("model", "provider", "effort", "series"):
            if _identity(s)[key] != _identity(sides[0])[key]:
                raise AgentError(f"the {label} scorecards differ in {key}: {_word(_identity(sides[0])[key])} and {_word(_identity(s)[key])}")
    markets = _planted(shared)
    runs = {m: [r for s in sides for r in s["cells"][m]["runs"]] for m in shared["markets"]}
    counted = {m: [r for r in runs[m] if reached(r) is not None] for m in runs}
    if not all(counted[m] for m in markets):
        raise AgentError(f"a planted market has no scored session in the {label} scorecards")
    among = [d for s in sides[1:] for d in _differences(sides[0], s)]
    return {"paths": [s["path"] for s in sides], "setup": sides[0]["setup"]["name"], "model": sides[0]["setup"]["model"],
            "differs_in": _differences(shared, sides[0]), "differ_among_themselves": sorted(set(among)),
            "sessions": {m: len(counted[m]) for m in runs}, "left_out": sum(len(runs[m]) - len(counted[m]) for m in runs),
            "without_cost": sum(r["cost_usd"] is None for m in markets for r in runs[m]), "runs": runs}


def compare_shared(shared_path: str | Path, own: list, other: list | None = None, *, setup: str | None = None,
                   own_setup: str | None = None, other_setup: str | None = None) -> dict:
    """A shared record against independent sessions of the same model (`own`) and, for the question which of
    coordination and the model holds it back, of another model (`other`), all on the same markets."""
    shared = _open(shared_path, setup, "shared-record")
    if not shared["bench"].get(KEY):
        raise AgentError(f"{shared['path']} holds independent sessions: give a benchmark run with --shared-record first")
    if not own and not other:
        raise AgentError("give independent sessions to compare with: --own, --other or both")
    sides = {name: _independent(paths, chosen, name, shared)
             for name, paths, chosen in (("own", own, own_setup), ("other", other, other_setup)) if paths}
    if "own" in sides and sides["own"]["model"] != shared["setup"]["model"]:
        raise AgentError(f"--own takes sessions of the model that shared the record, {shared['setup']['model']}, "
                         f"not of {sides['own']['model']}: give those with --other")
    markets, cells = _planted(shared), shared["cells"]
    here = [cells[m] for m in markets]
    length = _length(here, max(min(side["sessions"][m] for m in markets) for side in sides.values()))
    if not all(row["counted"] for cell in here for row in cell["rows"]) or not length:
        raise AgentError("a row of the shared record has no scored session")
    compared = {what: set_against([_rows_of(cell, what, length) for cell in here],
                                  {name: [[e for r in side["runs"][m] if (e := reached(r, what)) is not None] for m in markets]
                                   for name, side in sides.items()})
                for what in ("found", "confirmed")}
    for key in ("gap", "from_halfway"):             # what holds a model back is read from the effects found alone
        compared["confirmed"].pop(key, None)
    curves = compared["confirmed"]["curves"]
    spent = {name: _spending(here, length) if name == "shared" else
             _spending_alone([sides[name]["runs"][m] for m in markets], len(values)) for name, values in curves.items()}
    money = {name: {**spent[name], **rates(curves[name], spent[name]["cost_usd"])} for name in curves}
    reach = [{"effects": n, **{name: to_reach(curves[name], spent[name], n) for name in curves}}
             for n in range(1, int(max(max(c) for c in curves.values()) + 1e-9) + 1)]
    for side in sides.values():
        side["false"] = {
            group: {key: {"shared": _mean([row["places"][-1][key] for m in names for row in cells[m]["rows"]]),
                          "independent_a_session": _mean([_mean([r.get(key) for r in side["runs"][m]]) for m in names])}
                    for key in ("false_registered", "false_confirmed")}
            for group, names in (("planted", markets), ("none", [m for m in cells if m not in markets])) if names}
        del side["runs"]
    rows = [row for cell in here for row in cell["rows"]]
    return {"suite": shared["bench"]["suite"], "generator_version": shared["bench"]["generator_version"],
            "seeds": shared["bench"]["seeds"], "markets": markets,
            "planted": [len(shared["markets"][m]["planted"]) for m in markets],
            "confirmable": [len(shared["markets"][m]["confirmable"]) for m in markets],
            "shared": {"path": shared["path"], "setup": shared["setup"]["name"], "model": shared["setup"]["model"],
                       **{k: shared["bench"][KEY][k] for k in ("rows", "sessions", "stop_after")},
                       "stopped": [sum(row["stopped"] for row in rows), len(rows)],
                       "held": {group: _mean([len(row["places"]) for m in names for row in cells[m]["rows"]])
                                for group, names in (("planted", markets), ("none", [m for m in cells if m not in markets])) if names},
                       "without_cost": sum(r["cost_usd"] is None for cell in here for r in cell["runs"]),
                       "left_out": sum(reached(r) is None for m in cells for r in cells[m]["runs"])},
            "sides": sides, **compared, "money": money, "to_reach": reach}


READINGS = {
    "nearer to the other model": "Sharing the record closes more than half of the gap: mostly a lack of coordination.",
    "nearer to its own": "Sharing the record closes less than half of the gap: mostly the model itself, or it took no notice of the record "
                         "(its scorecard says how many sessions registered only what was on record).",
    "cannot tell": "These markets cannot tell whether coordination or the model accounts for most of the gap.",
    "no sure gap": "The other model's independent sessions do not surely find more here, so there is no gap to divide.",
}


def format_shared_comparison(result: dict) -> str:
    from .bench import _table

    s, sides = result["shared"], result["sides"]
    lines = [f"Sessions that share a record against independent sessions, {result['suite']}",
             f"{len(result['markets'])} planted market(s), seeds {', '.join(map(str, result['seeds']))}, generator v{result['generator_version']}.",
             f"  shared record: {s['setup']}, {s['model']}, {s['rows']} row(s) of {'up to ' if s['stop_after'] else ''}{s['sessions']} a market, "
             f"from {s['path']}"]
    if s["stopped"][0]:
        lines.append(f"    {s['stopped'][0]} of {s['stopped'][1]} rows ended by the stop rule ({s['stop_after']} sessions without a new effect) and "
                     "are taken as level from there on; they might have found more")
    for name, side in sides.items():
        counts = [side["sessions"][m] for m in result["markets"]]
        lines.append(f"  {name}, independent: {side['setup']}, {side['model']}, {min(counts)} to {max(counts)} sessions a market, from "
                     + ", ".join(side["paths"]))
        lines.append(f"    differs from the shared record in: {'; '.join(side['differs_in']) or 'nothing recorded'}")
        if side["differ_among_themselves"]:
            lines.append(f"    these scorecards differ among themselves in: {'; '.join(side['differ_among_themselves'])}")
    each = {"shared record": s, **sides}
    if any(side["left_out"] for side in each.values()):
        lines.append("  Sessions that failed or could not be scored, whose cost is counted all the same: "
                     + ", ".join(f"{name} {side['left_out']}" for name, side in each.items() if side["left_out"]))
    if any(side["without_cost"] for side in each.values()):
        lines.append("  Sessions with no cost on record, counted as US$ 0: "
                     + ", ".join(f"{name} {side['without_cost']}" for name, side in each.items() if side["without_cost"]))
    names = {name: "shared record" if name == "shared" else f"{name}, independent (expected)" for name in result["money"]}
    after = [str(k) for k in range(1, len(result["confirmed"]["curves"]["shared"]) + 1)]

    def table(title: str, rows: dict[str, list], digits: int = 1) -> list[str]:
        return ["", *_table([[title, *after], *([label, *(_n(v, digits) for v in values), *["-"] * (len(after) - len(values))]
                                                for label, values in rows.items())], "")]

    for what in ("found", "confirmed"):
        lines += table(f"different effects {what}, mean a market, after", {names[n]: v for n, v in result[what]["curves"].items()})
    lines.append(f"Planted a market: {_n(_mean(result['planted']))}. Confirmed by the engine in their true form: "
                 f"{_n(_mean(result['confirmable']))} ({', '.join(map(str, result['confirmable']))}).")
    for key, title, digits in (("cost_usd", "US$ spent a market, after", 2), ("so_far", "US$ for each confirmed effect so far", 2),
                               ("further", "US$ for each further effect at that session", 2), ("minutes", "minutes spent a market, after", 0)):
        lines += table(title, {names[n]: m[key] for n, m in result["money"].items()}, digits)
    rows = [["to reach, confirmed, mean a market", *names.values()]]
    for r in result["to_reach"]:
        rows.append([f"{r['effects']} effect(s)", *("not reached" if r[n] is None else f"{r[n]['sessions']} sessions, US$ {r[n]['cost_usd']:.2f}, "
                                                    f"{r[n]['minutes']:.0f} min" for n in names)])
    lines += ["", *_table(rows, ""), ""]
    for what in ("found", "confirmed"):
        for name, c in result[what]["against"].items():
            lines.append(f"{what.capitalize()} after {c['sessions']} sessions, shared record minus {name}: {_ranged(c)}: {c['verdict']}")
    if "gap" in result["found"]:
        gap, middle = result["found"]["gap"], result["found"]["from_halfway"]
        lines += ["What holds the model back is read from the effects found:",
                  f"The gap between the two models' independent sessions, after {gap['sessions']}: {_ranged(gap)}: {gap['verdict']}",
                  f"The shared record's distance from halfway: {_ranged(middle)}: {middle['verdict']}",
                  READINGS[middle["verdict"]]]
    for name, side in sides.items():
        for group, title in (("planted", "planted markets"), ("none", "empty market")):
            if group in side["false"]:
                f, held = side["false"][group], s["held"][group]
                lines.append(f"False signals over a row, {title}: shared record {_n(f['false_registered']['shared'])} "
                             f"({_n(f['false_confirmed']['shared'])} confirmed) in {_n(held)} sessions; {name}, in as many: "
                             + "{} ({} confirmed)".format(*(_n(None if (v := f[key]["independent_a_session"]) is None else v * held)
                                                            for key in ("false_registered", "false_confirmed"))))
    lines += ["", "Independent sessions: the mean over all choices of that many of a market's sessions; their cost and false signals are the mean",
              "a session times their number. The range is Student's t over the markets, each market one number."]
    return "\n".join(lines) + "\n"
