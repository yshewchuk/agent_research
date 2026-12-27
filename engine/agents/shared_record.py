"""Finder sessions that share a record: how many different planted effects a row of them reaches.

    research agent bench --suite marketwide --shared-record ...        the rows (bench.py, trial.py)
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

The range. A row is one draw and the markets are few. So each market gives one number, the difference between
its rows and its independent sessions, and the 90% range is Student's t over the markets: it holds the luck of
the rows, that of the sessions they are set against, and how much markets differ. It is never narrower than if
one market had come out one effect differently, since a few markets can agree by chance.

Which answer. A gain over a model's own independent sessions does not say how much of its shortfall was a lack
of coordination. With a stronger model's independent sessions beside it the question has two sides of the same
size: does the row stand nearer to the stronger model or to the model's own independent sessions? The range of
its distance from halfway answers, or says that these markets cannot.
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
    "other": "anything else (built-in structure, or a mixture)",
    "failed": "failed or could not be scored",
}
# Student's t, the 95th percentile, by degrees of freedom; past the end the last is used, which is a little wide
T95 = (6.314, 2.920, 2.353, 2.132, 2.015, 1.943, 1.895, 1.860, 1.833, 1.812, 1.796, 1.782, 1.771, 1.761, 1.753, 1.746,
       1.740, 1.734, 1.729, 1.725)


# ---------- what each session is given ----------

def deal(assignments: list, methods: list, rows: int, sessions: int, shift: int) -> list[list[tuple]]:
    """A market's rows, each session as (assignment, method). The assignments go round, and the methods move on
    by one with each round. From one market (`shift`) and one row to the next the deal starts one further on, so
    that a place in the row does not always bring the same assignment."""
    hands = [(a, m) for m in methods or [None] for a in assignments or [None]]
    return [[hands[(shift + row + place) % len(hands)] for place in range(sessions)] for row in range(rows)]


# ---------- what could be confirmed at all ----------

def confirmable(market, held_back: int) -> list[str]:
    """The planted effects of a market whose ideal signal the engine confirms: found on the bars a finder sees,
    measured on the held-back ones, and judged by the engine's own rule. Many a planted effect is too weak."""
    cap, series = len(market.days) - held_back, market.series
    seen_days = market.bars["date"] <= market.days[cap - 1]
    full, seen = (JobData.from_frames(bars, market.splits, market.dividends, "disguised", rows, sorted(market.catalogue)).market()
                  for bars, rows in ((market.bars, series),
                                     (market.bars[seen_days], series[series["known_date"] <= market.days[cap - 1]])))
    out = []
    for e in market.effects:
        x = observable(e, full)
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
            rho, later = (_rank_correlation(x[a:b], outcome_values(market_, spec)[a:b])
                          for market_, a, b in ((seen, 0, cap), (full, cap, len(x))))
            unseen = {"judged": judge(spec, stretch(seen, x[:cap], spec), stretch(full, x, spec, cap), later)}
        card = {"outcome": spec.as_dict(), "measurements": {"rank_correlation": rho}, "unseen": unseen}
        if confirmation(card)["status"] == CONFIRMED:
            out.append(e.id)
    return out


def _rank_correlation(x: np.ndarray, y: np.ndarray) -> float | None:
    both = np.isfinite(x) & np.isfinite(y)
    return spearman(x[both], y[both])


# ---------- what each session added ----------

def _effects_of(signals: list[dict]) -> set[str]:
    return {s["matches"]["relationship"] for s in signals if s.get("class") == "planted"}


def _sum(values) -> float | None:
    have = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return sum(have) if have else None


def add_record_scores(cell: dict, manifest: dict) -> None:
    """What each session of the cell's rows reached and added (`on_record`), and each row place by place."""
    cards = {c["label"]: c for c in (manifest.get("scorecard") or {}).get("runs", [])}
    rows: dict[int, list[dict]] = {}
    for entry, run in zip(manifest["runs"], cell["runs"]):
        run.update({k: entry.get(k) for k in ("row", "place", "assignment", "started_from", "carried_on")})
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
            confirmed=sorted(_effects_of([s for s in signals if s.get("confirmation") == "confirmed"])),
            copies=len(copies), refused=len(entry.get("refused_as_known") or ()),
            _fresh=[s["matches"]["relationship"] for s in fresh if s.get("class") == "planted"])
    cell["rows"] = [_row(number, runs) for number, runs in rows.items()]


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
    """The effects a session of any scorecard found or confirmed; None for one that does not count."""
    if not run.get("scored") or run.get("ended") in FAILED_ENDS:
        return None
    if "on_record" in run:
        return set(run["on_record"][what])
    return {e for e, yes in (run.get(what) or {}).items() if yes}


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


def side_of_zero(found: dict, above: str, below: str) -> str:
    low, high = found["range_90"] or (0.0, 0.0)
    return above if low > 0 else below if high < 0 else "cannot tell"


# ---------- the scorecard of a benchmark with rows ----------

def _planted(card: dict) -> list[str]:
    return [m for m, info in card["markets"].items() if info.get("planted")]


def _rows_of(cell: dict, what: str) -> list[list[set[str]]]:
    rows: dict[int, list] = {}
    for run in cell["runs"]:
        mine = rows.setdefault(run["row"], [])
        if (effects := reached(run, what)) is not None:
            mine.append(effects)
    return list(rows.values())


def _after(cell: dict, k: int, what: str) -> float:
    """The different effects after k sessions that count, the mean over a market's rows."""
    return float(np.mean([curve(row)[k - 1] for row in _rows_of(cell, what)]))


def _shortest(cells: list[dict]) -> int:
    return min((len(row) for cell in cells for row in _rows_of(cell, "confirmed")), default=0)


def summarize_shared(card: dict) -> dict:
    """The scorecard with the totals of its rows under `shared_record`."""
    markets, groups = _planted(card), {}
    out: dict = {"setups": {}, "comparison": None}
    groups = {"planted": markets, "none": [m for m in card["markets"] if m not in markets]}
    for setup, cells in card["cells"].items():
        out["setups"][setup] = {}
        for group, names in groups.items():
            rows = [row for m in names if m in cells for row in cells[m]["rows"]]
            if not rows:
                continue
            places = []
            for at in zip(*(row["places"] for row in rows)):
                mean = {k: _mean([p[k] for p in at]) for k in ("new_found", "new_confirmed", "found", "confirmed",
                                                               "false_registered", "false_confirmed", "cost_usd", "minutes")}
                places.append({"place": at[0]["place"], **mean, "did": _count(p["did"] for p in at)})
            last = [row["places"][-1] for row in rows]
            added, cost, minutes = (_sum(p[k] for p in last) for k in ("confirmed", "cost_usd", "minutes"))
            out["setups"][setup][group] = {
                "rows": len(rows), "places": places, "did": _count(p["did"] for row in rows for p in row["places"]),
                "failed": sum(len(row["failed"]) for row in rows), "unscored": sum(len(row["unscored"]) for row in rows),
                "cost_per_added": cost / added if added and cost is not None else None,
                "minutes_per_added": minutes / added if added and minutes is not None else None}
    if len(card["cells"]) == 2:
        first, second = card["cells"].values()
        both = [m for m in markets if m in first and m in second]
        k = _shortest([c[m] for c in (first, second) for m in both])
        if k:
            found = over_markets([_after(second[m], k, "confirmed") - _after(first[m], k, "confirmed") for m in both])
            out["comparison"] = {"sessions": k, **found, "verdict": side_of_zero(found, "more", "fewer")}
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
    lines = ["", f"Sessions that share a record: {about['rows']} row(s) of {about['sessions']} a market, each session starting with the "
             "ledger the one before left"]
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
                     "false so far", "of which confirmed", "minutes so far", "cost so far, US$", "what the sessions did"]]
            for p in g["places"]:
                rows.append(["", str(p["place"]), *([_n(p["found"]), _n(p["confirmed"]), _n(p["new_confirmed"])] if real else []),
                             _n(p["false_registered"]), _n(p["false_confirmed"]), _n(p["minutes"], 0), _n(p["cost_usd"], 2),
                             ", ".join(f"{n} {kind}" for kind, n in p["did"].items())])
            lines += ["", *_table(rows, "")]
            lines.append("  In all: " + "; ".join(f"{n} {DID[kind]}" for kind, n in g["did"].items()) + ".")
            if real:
                lines.append(f"  For each confirmed effect added: US$ {_n(g['cost_per_added'], 2)} and {_n(g['minutes_per_added'], 0)} minutes.")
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
            "runs": counted}


def _false(runs: list[dict], key: str) -> float | None:
    return _mean([r.get(key) for r in runs])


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
    length = _shortest([cells[m] for m in markets])
    if not length:
        raise AgentError("a row of the shared record has no scored session")
    most = {name: min(length, *(side["sessions"][m] for m in markets)) for name, side in sides.items()}

    def rows(k: int, what: str) -> list[float]:
        return [_after(cells[m], k, what) for m in markets]

    def alone(name: str, k: int, what: str) -> list[float]:
        return [expected_different([reached(r, what) for r in sides[name]["runs"][m]], k) for m in markets]

    def ranged(numbers: list[float], k: int, above: str, below: str) -> dict:
        found = over_markets(numbers)
        return {"sessions": k, **found, "each_market": numbers, "verdict": side_of_zero(found, above, below)}

    curves = {what: {"shared": [float(np.mean(rows(k, what))) for k in range(1, length + 1)],
                     **{name: [float(np.mean(alone(name, k, what))) for k in range(1, most[name] + 1)] for name in sides}}
              for what in ("confirmed", "found")}
    result = {"suite": shared["bench"]["suite"], "generator_version": shared["bench"]["generator_version"],
              "seeds": shared["bench"]["seeds"], "markets": markets,
              "planted": [len(shared["markets"][m]["planted"]) for m in markets],
              "confirmable": [len(shared["markets"][m]["confirmable"]) for m in markets],
              "shared": {"path": shared["path"], "setup": shared["setup"]["name"], "model": shared["setup"]["model"],
                         **shared["bench"][KEY], "counted_in_the_shortest_row": length,
                         "left_out": sum(reached(r) is None for m in cells for r in cells[m]["runs"])},
              "sides": {name: {k: v for k, v in side.items() if k != "runs"} for name, side in sides.items()},
              "curves": curves, "comparisons": {}, "halfway": None}
    for name, side in sides.items():
        k = most[name]
        result["comparisons"][name] = {what: ranged([a - b for a, b in zip(rows(k, what), alone(name, k, what))], k, "more", "fewer")
                                       for what in ("confirmed", "found")}
        result["sides"][name]["false"] = {
            group: {key: {"shared": _mean([row["places"][-1][key] for m in names for row in cells[m]["rows"]]),
                          "independent": None if (each := _mean([_false(side["runs"][m], key) for m in names])) is None
                          else each * shared["bench"][KEY]["sessions"]}
                    for key in ("false_registered", "false_confirmed")}
            for group, names in (("planted", markets), ("none", [m for m in cells if m not in markets])) if names}
    if len(sides) == 2:
        k = min(most.values())
        row, mine, theirs = rows(k, "confirmed"), alone("own", k, "confirmed"), alone("other", k, "confirmed")
        gap = ranged([b - a for a, b in zip(mine, theirs)], k, "more", "fewer")
        middle = ranged([r - (a + b) / 2 for r, a, b in zip(row, mine, theirs)], k, "nearer to the other model", "nearer to its own")
        if gap["verdict"] != "more":
            middle["verdict"] = "no gap to explain"
        result["halfway"] = {"gap": gap, "from_halfway": middle}
    return result


READINGS = {
    "nearer to the other model": "Sharing the record closes more than half of the gap: mostly a lack of coordination.",
    "nearer to its own": "Sharing the record closes less than half of the gap: mostly the model itself.",
    "cannot tell": "These markets cannot tell whether coordination or the model accounts for most of the gap.",
    "no gap to explain": "The other model's independent sessions do not surely reach more, so there is no gap to explain.",
}


def format_shared_comparison(result: dict) -> str:
    from .bench import _table

    s, sides, curves = result["shared"], result["sides"], result["curves"]
    lines = [f"Sessions that share a record against independent sessions, {result['suite']}",
             f"{len(result['markets'])} planted market(s), seeds {', '.join(map(str, result['seeds']))}, generator v{result['generator_version']}.",
             f"  shared record: {s['setup']}, {s['model']}, {s['rows']} row(s) of {s['sessions']} a market, from {s['path']}"]
    for name, side in sides.items():
        counts = [side["sessions"][m] for m in result["markets"]]
        lines.append(f"  {name}, independent: {side['setup']}, {side['model']}, {min(counts)} to {max(counts)} sessions a market, from "
                     + ", ".join(side["paths"]))
        lines.append(f"    differs from the shared record in: {'; '.join(side['differs_in']) or 'nothing recorded'}")
        if side["differ_among_themselves"]:
            lines.append(f"    these scorecards differ among themselves in: {'; '.join(side['differ_among_themselves'])}")
    left = {"shared record": s["left_out"], **{n: side["left_out"] for n, side in sides.items()}}
    if any(left.values()):
        lines.append("  Sessions that failed or could not be scored are left out: " + ", ".join(f"{n} {k}" for k, n in left.items() if n))
    for what in ("confirmed", "found"):
        rows = [[f"different effects {what}, mean a market, after", *(str(k) for k in range(1, len(curves[what]["shared"]) + 1))]]
        for name, values in curves[what].items():
            label = "shared record" if name == "shared" else f"{name}, independent (expected)"
            rows.append([label, *(f"{v:.1f}" for v in values), *["-"] * (len(rows[0]) - 1 - len(values))])
        lines += ["", *_table(rows, "")]
    lines.append(f"Planted a market: {_n(_mean(result['planted']))}. Confirmed by the engine in their true form: "
                 f"{_n(_mean(result['confirmable']))} ({', '.join(map(str, result['confirmable']))}).")
    lines.append("")
    for name, comparison in result["comparisons"].items():
        for what, c in comparison.items():
            lines.append(f"{what.capitalize()} after {c['sessions']} sessions, shared record minus {name}: {_ranged(c)}: {c['verdict']}")
    if result["halfway"]:
        gap, middle = result["halfway"]["gap"], result["halfway"]["from_halfway"]
        lines += [f"The gap between the two models' independent sessions, after {gap['sessions']}: {_ranged(gap)}: {gap['verdict']}",
                  f"The shared record's distance from halfway: {_ranged(middle)}: {middle['verdict']}",
                  READINGS[middle["verdict"]]]
    for name, side in sides.items():
        for group, title in (("planted", "planted markets"), ("none", "empty market")):
            if group in side["false"]:
                f = side["false"][group]
                lines.append(f"False signals after {s['sessions']} sessions, {title}: shared record "
                             + ", {} ".format(name).join(f"{_n(f['false_registered'][w])} ({_n(f['false_confirmed'][w])} confirmed)"
                                                         for w in ("shared", "independent")))
    lines += ["", "Independent sessions: the mean over all choices of that many of a market's sessions; for false signals the mean a session",
              "times their number, copies of one another included. The range is Student's t over the markets, each market one number."]
    return "\n".join(lines) + "\n"
