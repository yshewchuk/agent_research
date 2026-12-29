"""Pool several finished benchmark runs of one side before comparing two sides.

Benchmarks are often run in blocks with different `--seed` values. `pool_side` checks that all
runs on one side belong to the same suite, generator version, set-up, model and assignment, with
disjoint markets, and combines them into one scorecard whose totals, breakdowns, comparison
vectors and failed-call figures equal those of one run that held all the markets.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import AgentError
from .endings import knows_endings, recounted
from .failed_calls import KEY as FAILED_CALLS
from .failed_calls import _mean as _mean_shares

FINDER_SUITES = ("graded", "sources", "marketwide", "stocks")
DEVELOPER_SUITES = ("developer", "earlier-work", "developer-deep", "developer-mixed")
COMPARABLE_SUITES = (*FINDER_SUITES, *DEVELOPER_SUITES)


def _setup_entry(doc: dict, name: str, label: str) -> dict:
    setups = doc.get("setups")
    if isinstance(setups, list):
        for entry in setups:
            if isinstance(entry, dict) and entry.get("name") == name:
                return entry
    raise AgentError(f"cannot pool {label}: scorecard has no set-up details for {name!r}")


def _setup_signature(doc: dict, name: str, suite: str, label: str) -> tuple[dict, dict]:
    entry = _setup_entry(doc, name, label)
    if entry.get("model") is None or entry.get("assignment") is None:
        raise AgentError(f"cannot pool {label}: scorecard does not record model and assignment for {name!r}")
    effort = entry.get("effort") if entry.get("effort") is not None else (doc["bench"].get("efforts") or {}).get(name)
    provider = entry.get("provider") or (doc["bench"].get("providers") or {}).get(name) or "claude"
    sig: dict[str, Any] = {
        "set-up": name,
        "from": entry.get("from"),
        "brought": sorted(entry.get("brought") or []),
        "provider": provider,
        "model": entry.get("model"),
        "effort": effort,
        "assignment": entry.get("assignment"),
        "variants": list(entry.get("variants") or []),
        "max_turns": entry.get("max_turns"),
    }
    if suite in ("sources", "marketwide"):
        sig["series"] = entry.get("series")
    if suite == "stocks":
        sig["stock_groups"] = entry.get("stock_groups")
    return entry, sig


def _disk_setup_fingerprint(out_dir: Path, name: str, markets: Sequence[str] = ()) -> str | None:
    """Hash a prepared set-up folder under `OUT/setups/<name>/` for scorecards written before `contents_sha256`."""
    from ..config import ConfigError, Instance
    from .bench import setup_fingerprint

    setup_dir = out_dir / "setups" / name
    if not setup_dir.is_dir():
        return None
    candidates = [setup_dir / m for m in markets]
    candidates += [p for p in sorted(setup_dir.iterdir()) if p.name != "evaluator" and p not in candidates]
    for sub in candidates:
        if sub.is_dir() and (sub / "config").is_dir():
            try:
                return setup_fingerprint(Instance(sub))
            except (ConfigError, OSError):
                continue
    return None


def _check_fit(docs: list[dict], paths: list[Path], setup: str | None, label: str) -> tuple[str, str, dict, list[dict], bool]:
    """Verify every scorecard in `docs` fits in one pooled side; return `(suite, setup_name, ref_entry, docs, contents_unchecked)`."""
    from .graded_scorecard import _is_unfinished, _pick_setup

    ref_b = docs[0]["bench"]
    suite = ref_b.get("suite") or "basic"
    for doc in docs[1:]:
        other = doc["bench"].get("suite") or "basic"
        if other != suite:
            raise AgentError(f"cannot pool {label}: different suites ({suite!r} vs {other!r})")
    if suite not in COMPARABLE_SUITES:
        raise AgentError(
            "scorecard comparison requires --suite graded, sources, marketwide, stocks, developer, "
            f"earlier-work, developer-deep or developer-mixed scorecards, not {suite!r}"
        )

    is_dev = suite in DEVELOPER_SUITES
    for doc in docs:
        why = _is_unfinished(doc)
        if why is not None:
            raise AgentError(f"cannot pool an unfinished scorecard ({label}: {why})")

    reserved_flags = {bool(d["bench"].get("reserved")) for d in docs}
    if len(reserved_flags) > 1:
        raise AgentError(f"cannot pool {label}: cannot mix reserved and ordinary scorecards")
    if True in reserved_flags:
        raise AgentError(
            f"cannot pool reserved scorecards ({label}): they do not keep market seeds or set-up details"
        )

    gv = ref_b.get("generator_version")
    if not gv:
        raise AgentError(f"cannot pool {label}: scorecard has no generator_version")
    for doc in docs[1:]:
        other_gv = doc["bench"].get("generator_version")
        if not other_gv:
            raise AgentError(f"cannot pool {label}: scorecard has no generator_version")
        if other_gv != gv:
            raise AgentError(f"cannot pool {label}: different generator versions ({gv!r} vs {other_gv!r})")

    geom = ("earlier", "market_settings", "dev_bars", "finder_unseen_bars", "holdout_bars", "unseen_bars", "runs") if is_dev else (
        "bars", "held_back", "runs"
    )
    for doc in docs[1:]:
        b = doc["bench"]
        for fld in geom:
            if b.get(fld) != ref_b.get(fld):
                raise AgentError(f"cannot pool {label}: different {fld} ({ref_b.get(fld)!r} vs {b.get(fld)!r})")
        if b.get("engine_commit") != ref_b.get("engine_commit"):
            raise AgentError(
                f"cannot pool {label}: different engine commits "
                f"({ref_b.get('engine_commit')!r} vs {b.get('engine_commit')!r})"
            )
        if bool(b.get("engine_modified")) != bool(ref_b.get("engine_modified")):
            raise AgentError(f"cannot pool {label}: cannot mix modified and unmodified engine checkouts")

    names = [_pick_setup(doc, setup, label) for doc in docs]
    name = names[0]
    for other_name in names[1:]:
        if other_name != name:
            raise AgentError(f"cannot pool {label}: different set-ups ({name!r} vs {other_name!r})")

    ref_entry, ref_sig = _setup_signature(docs[0], name, suite, label)
    for doc in docs[1:]:
        _, sig = _setup_signature(doc, name, suite, label)
        for key, val in sig.items():
            if val != ref_sig[key]:
                raise AgentError(f"cannot pool {label}: different {key} ({ref_sig[key]!r} vs {val!r})")

    for doc in docs:
        if not isinstance(doc.get("markets"), dict) or not isinstance((doc.get("cells") or {}).get(name), dict):
            raise AgentError(f"cannot pool {label}: scorecard has no per-market cells for {name!r}")

    fps: list[str | None] = []
    for doc, path in zip(docs, paths):
        entry = _setup_entry(doc, name, label)
        fp = entry.get("contents_sha256")
        if not isinstance(fp, str) or not fp:
            fp = _disk_setup_fingerprint(path.parent, name, list(doc["markets"]))
        fps.append(fp)
    known = [fp for fp in fps if fp is not None]
    if len(set(known)) > 1:
        raise AgentError(f"cannot pool {label}: set-up {name!r} has different file contents")
    contents_unchecked = len(known) < len(docs)
    said = {_setup_entry(doc, name, label).get("options_sha256") for doc in docs} - {None}      # older ones have none
    if len(said) > 1:
        raise AgentError(f"cannot pool {label}: set-up {name!r} has a different bench.yaml")

    return suite, name, ref_entry, docs, contents_unchecked


def _merge_told(items: list[dict]) -> dict | None:
    from .session_survey import PLACES

    tolds = [x.get("told") for x in items]
    if not tolds or any(not isinstance(t, dict) for t in tolds):
        return None
    keys = {(t["what"], t["message"]) for t in tolds}
    if len(keys) != 1:
        return None
    what, message = next(iter(keys))
    calls = sum(int(t.get("calls") or 0) for t in tolds)
    places: Counter[str] = Counter()
    for t in tolds:
        for place, cnt in (t.get("names") or {}).items():
            places[place] += int(cnt)
    ordered = {p: places[p] for p in PLACES if places[p]}
    for p, c in places.items():
        if p not in ordered and c:
            ordered[p] = c
    return {"what": what, "message": message, "calls": calls, "names": ordered}


def _merge_always_failing(fc_list: list[dict]) -> list[dict]:
    from .session_survey import ANY_USE, FEWEST_CALLS, FEWEST_SESSIONS, NEARLY

    groups: list[dict] = []
    for idx, fc in enumerate(fc_list):
        for x in fc.get("always_failing") or []:
            uses = {x["use"], *(x.get("also") or [])}
            same = next(
                (g for g in groups if g["tool"] == x["tool"] and idx not in g["by_doc"] and uses & g["uses"]),
                None,
            )
            if same is None:
                same = {
                    "tool": x["tool"], "use": x["use"], "also": list(x.get("also") or []),
                    "uses": set(uses), "by_doc": {},
                }
                groups.append(same)
            else:
                same["also"] = [u for u in same["also"] if u in uses]
            same["by_doc"][idx] = x

    merged = []
    for g in groups:
        items = list(g["by_doc"].values())
        calls = sum(int(x["calls"]) for x in items)
        failed = sum(int(x["failed"]) for x in items)
        sessions = sum(int(x["sessions"]) for x in items)
        others = sum(int(x["others"]) for x in items)
        others_failed = sum(int(x["others_failed"]) for x in items)
        unlisted_called = False
        unlisted_failed = False
        for idx, fc in enumerate(fc_list):
            if idx in g["by_doc"]:
                continue
            worked, made = (fc.get("worked_of_made") or {}).get("tools", {}).get(g["tool"], [0, 0])
            made, worked = int(made), int(worked)
            if not made:
                continue
            unlisted_called = True
            if g["use"] == ANY_USE:
                calls += made
                failed += made - worked
                if made > worked:
                    unlisted_failed = True
                    tool_shares = ((fc.get("shares") or {}).get("tools") or {}).get(g["tool"]) or []
                    sessions += sum(1 for row in tool_shares for v in row if v is not None and v > 0)
        if g["use"] == ANY_USE and not (calls >= FEWEST_CALLS and failed >= NEARLY * calls and sessions >= FEWEST_SESSIONS):
            continue
        told = None if (g["use"] == ANY_USE and unlisted_failed) else _merge_told(items)
        row: dict[str, Any] = {
            "tool": g["tool"],
            "use": g["use"],
            "also": g["also"],
            "calls": calls,
            "failed": failed,
            "sessions": sessions,
            "others": others,
            "others_failed": others_failed,
            "told": told,
            "example": next((x.get("example") for x in items if x.get("example") is not None), None) if told is not None else None,
        }
        if g["use"] != ANY_USE and unlisted_called:
            row["blocks_listed"] = len(g["by_doc"])
            row["blocks_total"] = len(fc_list)
            row["listed_sessions"] = sum(int(fc_list[idx]["sessions"]) for idx in g["by_doc"])
        merged.append(row)

    whole_tools = {r["tool"] for r in merged if r["use"] == ANY_USE}
    merged = [r for r in merged if r["use"] == ANY_USE or r["tool"] not in whole_tools]
    return sorted(merged, key=lambda r: (-r["sessions"], r["tool"], r["use"]))


def _pool_failed_calls(docs: list[dict], name: str, origin: list[tuple[int, int]]) -> dict | None:
    """Combine `failed_calls` for `name` in the pooled market order `origin = [(doc_idx, orig_market_pos), ...]`.

    Returns None if any pooled scorecard predates `failed_calls` or lacks per-market shares.
    """
    fc_list = [((doc.get(FAILED_CALLS) or {}).get("setups") or {}).get(name) for doc in docs]
    if any(fc is None or not fc.get("shares") for fc in fc_list):
        return None
    for doc, fc in zip(docs, fc_list):
        if len(fc["shares"]["sessions"]) != len(doc["markets"]):
            return None

    tools = sorted({t for fc in fc_list for t in (fc["shares"].get("tools") or {})})
    sess_shares = [fc_list[di]["shares"]["sessions"][pos] for di, pos in origin]
    call_shares = [fc_list[di]["shares"]["calls"][pos] for di, pos in origin]
    tool_shares: dict[str, list[list[float | None]]] = {}
    for t in tools:
        rows = []
        for di, pos in origin:
            t_vec = fc_list[di]["shares"]["tools"].get(t)
            rows.append(t_vec[pos] if t_vec is not None else [None] * len(fc_list[di]["shares"]["sessions"][pos]))
        tool_shares[t] = rows

    worked_calls = [
        sum(int(fc["worked_of_made"]["calls"][0]) for fc in fc_list),
        sum(int(fc["worked_of_made"]["calls"][1]) for fc in fc_list),
    ]
    worked_tools = {
        t: [
            sum(int(fc["worked_of_made"]["tools"].get(t, [0, 0])[0]) for fc in fc_list),
            sum(int(fc["worked_of_made"]["tools"].get(t, [0, 0])[1]) for fc in fc_list),
        ]
        for t in tools
    }
    worked_in = {
        t: [
            sum(int(fc["worked_in_of_called_in"].get(t, [0, 0])[0]) for fc in fc_list),
            sum(int(fc["worked_in_of_called_in"].get(t, [0, 0])[1]) for fc in fc_list),
        ]
        for t in tools
    }
    pooled = {
        "sessions": sum(int(fc["sessions"]) for fc in fc_list),
        "left_out": sum(int(fc["left_out"]) for fc in fc_list),
        "touched": sum(int(fc["touched"]) for fc in fc_list),
        "worked_of_made": {"calls": worked_calls, "tools": worked_tools},
        "worked_in_of_called_in": worked_in,
        "mean_share": {
            "sessions": _mean_shares(sess_shares),
            "calls": _mean_shares(call_shares),
            "tools": {t: _mean_shares(tool_shares[t]) for t in tools},
        },
        "always_failing": _merge_always_failing(fc_list),
        "shares": {"sessions": sess_shares, "calls": call_shares, "tools": tool_shares},
    }
    return {"setups": {name: pooled}, "comparison": None}


def _finder_digest(suite: str, generator_version: str, planted_seeds: list[int], empty_seeds: list[int],
                   *, bars: int, held_back: int) -> str:
    if len(empty_seeds) == 1:
        if suite == "graded":
            from .graded_scorecard import seeds_digest
            return seeds_digest(planted_seeds, empty_seeds[0], reserved=False, bars=bars, held_back=held_back)
        from .sources_scorecard import seeds_digest as sources_seeds_digest
        return sources_seeds_digest(planted_seeds, empty_seeds[0], reserved=False, bars=bars, held_back=held_back,
                                    suite=suite)
    payload = json.dumps({
        "suite": suite,
        "generator_version": generator_version,
        "planted_seeds": list(planted_seeds),
        "empty_seeds": list(empty_seeds),
        "reserved": False,
        "bars": int(bars),
        "held_back": int(held_back),
    }, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _pool_finder(docs: list[dict], suite: str, name: str, ref_entry: dict, label: str) -> dict:
    from .graded_scorecard import summarize_graded
    from .sources_scorecard import summarize_sources

    seen_planted: dict[int, tuple[int, int, str]] = {}
    seen_empty: dict[int, tuple[int, int, str]] = {}
    for di, doc in enumerate(docs):
        mnames = list(doc["markets"])
        pos_of = {m: i for i, m in enumerate(mnames)}
        planted_names = [m for m in mnames if doc["markets"][m].get("planted")]
        empty_names = [m for m in mnames if not doc["markets"][m].get("planted")]
        b = doc["bench"]
        p_seeds = b.get("seeds")
        if not isinstance(p_seeds, list) or len(p_seeds) != len(planted_names):
            raise AgentError(f"cannot pool {label}: scorecard seeds do not match its planted markets")
        e_seeds = (list(b["empty_seeds"]) if isinstance(b.get("empty_seeds"), list)
                   else ([b["empty_seed"]] if b.get("empty_seed") is not None else []))
        if len(e_seeds) != len(empty_names):
            raise AgentError(f"cannot pool {label}: scorecard empty_seed does not match its empty markets")
        for mname, s in zip(planted_names, p_seeds):
            if mname not in doc["cells"][name]:
                raise AgentError(f"cannot pool {label}: missing cell for market {mname!r}")
            key = int(s)
            if key in seen_planted:
                raise AgentError(f"cannot pool {label}: same market appears twice (planted seed {key})")
            seen_planted[key] = (di, pos_of[mname], mname)
        for mname, s in zip(empty_names, e_seeds):
            if mname not in doc["cells"][name]:
                raise AgentError(f"cannot pool {label}: missing cell for market {mname!r}")
            key = int(s)
            if key in seen_empty:
                raise AgentError(f"cannot pool {label}: same market appears twice (empty seed {key})")
            seen_empty[key] = (di, pos_of[mname], mname)

    sorted_p = sorted(seen_planted)
    sorted_e = sorted(seen_empty)
    markets: dict[str, dict] = {}
    cells: dict[str, dict] = {}
    origin: list[tuple[int, int]] = []
    for idx, s in enumerate(sorted_p):
        new_name = "planted" if idx == 0 else f"planted-{idx + 1}"
        di, pos, old_name = seen_planted[s]
        markets[new_name] = docs[di]["markets"][old_name]
        cells[new_name] = docs[di]["cells"][name][old_name]
        origin.append((di, pos))
    for idx, s in enumerate(sorted_e):
        new_name = "none" if idx == 0 else f"none-{idx + 1}"
        di, pos, old_name = seen_empty[s]
        markets[new_name] = docs[di]["markets"][old_name]
        cells[new_name] = docs[di]["cells"][name][old_name]
        origin.append((di, pos))

    ref_b = docs[0]["bench"]
    runs = int(ref_b["runs"])
    bench = dict(ref_b)
    bench.update(
        markets=len(sorted_p),
        seeds=sorted_p,
        seed=sorted_p[0] if sorted_p else None,
        empty_seed=sorted_e[0] if sorted_e else None,
        sessions=(len(sorted_p) + len(sorted_e)) * runs,
        seeds_sha256=_finder_digest(
            suite, ref_b["generator_version"], sorted_p, sorted_e,
            bars=int(ref_b["bars"]), held_back=int(ref_b["held_back"]),
        ),
    )
    if len(sorted_e) > 1:
        bench["empty_seeds"] = sorted_e
    else:
        bench.pop("empty_seeds", None)
    effort = ref_entry.get("effort") if ref_entry.get("effort") is not None else (ref_b.get("efforts") or {}).get(name)
    if "efforts" in ref_b or effort is not None:
        bench["efforts"] = {name: effort}
    provider = ref_entry.get("provider") or (ref_b.get("providers") or {}).get(name)
    if "providers" in ref_b or provider is not None:
        bench["providers"] = {name: provider}

    card = {
        "bench": bench,
        "setups": [ref_entry],
        "differ_in": None,
        "markets": markets,
        "cells": {name: cells},
        "evaluator": None,
        "missing": [],
    }
    summarized = summarize_graded(card) if suite == "graded" else summarize_sources(card)
    fc = _pool_failed_calls(docs, name, origin)
    if fc is not None:
        summarized = {**summarized, FAILED_CALLS: fc}
    return summarized


def _pool_developer(docs: list[dict], suite: str, name: str, ref_entry: dict, label: str) -> dict:
    from .developer_market import market_plan as dev_market_plan
    from .developer_scorecard import _situations, seeds_digest as dev_seeds_digest, summarize_developer
    from .deeper_market import SUITE as DEEPER_SUITE, market_plan as deeper_market_plan
    from .earlier_market import SUITE as EARLIER_SUITE, market_plan as earlier_market_plan

    seen: dict[tuple[str, int], tuple[int, int, str]] = {}
    for di, doc in enumerate(docs):
        for pos, (mname, info) in enumerate(doc["markets"].items()):
            if mname not in doc["cells"][name]:
                raise AgentError(f"cannot pool {label}: missing cell for market {mname!r}")
            sit, seed = info.get("situation"), info.get("seed")
            if not isinstance(sit, str) or isinstance(seed, bool) or not isinstance(seed, int):
                raise AgentError(f"cannot pool {label}: market {mname!r} is missing situation or seed")
            key = (sit, seed)
            if key in seen:
                raise AgentError(f"cannot pool {label}: same market appears twice ({sit}, seed {seed})")
            seen[key] = (di, pos, mname)

    sits = _situations(suite)
    all_seeds = {s for _, s in seen}
    s0 = min(all_seeds)
    per_sit = len(seen) // len(sits) if len(seen) % len(sits) == 0 else 0
    contiguous = per_sit > 0 and set(seen) == {(sit, s0 + off) for off in range(per_sit) for sit in sits}
    if contiguous:
        plan = {EARLIER_SUITE: earlier_market_plan, DEEPER_SUITE: deeper_market_plan}.get(suite, dev_market_plan)(s0, per_sit)
    else:
        sit_rank = {sit: i for i, sit in enumerate(sits)}
        ordered = sorted(seen, key=lambda k: (k[1], sit_rank.get(k[0], len(sits)), k[0]))
        width = max(2, len(str(len(ordered))))
        plan = [(f"m{i:0{width}d}", sit, seed) for i, (sit, seed) in enumerate(ordered, 1)]

    markets: dict[str, dict] = {}
    cells: dict[str, dict] = {}
    origin: list[tuple[int, int]] = []
    for new_name, sit, seed in plan:
        di, pos, old_name = seen[(sit, seed)]
        markets[new_name] = docs[di]["markets"][old_name]
        cells[new_name] = docs[di]["cells"][name][old_name]
        origin.append((di, pos))

    ref_b = docs[0]["bench"]
    runs = int(ref_b["runs"])
    counts = Counter(sit for _, sit, _ in plan)
    markets_per_sit = counts[sits[0]] if len(counts) == len(sits) and len(set(counts.values())) == 1 else len(plan)
    extra = {name: ref_b[name] for of, name in ((EARLIER_SUITE, "earlier"), (DEEPER_SUITE, "market_settings")) if suite == of}
    digest = dev_seeds_digest(
        plan, reserved=False,
        dev_bars=int(ref_b["dev_bars"]),
        finder_unseen_bars=int(ref_b["finder_unseen_bars"]),
        holdout_bars=int(ref_b["holdout_bars"]),
        unseen_bars=int(ref_b["unseen_bars"]),
        suite=suite,
        generator_version=ref_b["generator_version"],
        **extra,
    )
    bench = dict(ref_b)
    bench.update(
        markets=markets_per_sit,
        total_markets=len(plan),
        sessions=len(plan) * runs,
        seed=s0,
        seeds_sha256=digest,
    )
    effort = ref_entry.get("effort") if ref_entry.get("effort") is not None else (ref_b.get("efforts") or {}).get(name)
    if "efforts" in ref_b or effort is not None:
        bench["efforts"] = {name: effort}
    provider = ref_entry.get("provider") or (ref_b.get("providers") or {}).get(name)
    if "providers" in ref_b or provider is not None:
        bench["providers"] = {name: provider}

    card = {
        "bench": bench,
        "setups": [ref_entry],
        "differ_in": None,
        "markets": markets,
        "cells": {name: cells},
        "evaluator": None,
        "missing": [],
    }
    summarized = summarize_developer(card)
    fc = _pool_failed_calls(docs, name, origin)
    if fc is not None:
        summarized = {**summarized, FAILED_CALLS: fc}
    return summarized


def _by_todays_rules(doc: dict, label: str) -> dict:
    """An ordinary scorecard written before today's rules, worked out again from its rows: which sessions have a
    score, and a developer's score after the checks."""
    from .developer_scorecard import _with_main_score
    from .graded_scorecard import summarize_graded
    from .sources_scorecard import summarize_sources

    suite = doc["bench"].get("suite")
    if suite in DEVELOPER_SUITES:
        return _with_main_score(doc, label)
    if suite not in FINDER_SUITES or not doc.get("cells") or knows_endings(doc):
        return doc
    doc = dict(doc, cells={name: {m: recounted(c) for m, c in cells.items()} for name, cells in doc["cells"].items()})
    return (summarize_graded if suite == "graded" else summarize_sources)(doc)


def pool_side(paths: Sequence[str | Path], setup: str | None, label: str) -> tuple[dict, list[Path], bool]:
    """Load one scorecard, or pool several scorecards of one side into a single scorecard.

    Returns `(scorecard_doc, resolved_paths, contents_unchecked)`, where `contents_unchecked` is True
    only when pooling multiple scorecards and at least one lacks both `contents_sha256` and a readable
    `OUT/setups/<name>/` copy on disk.
    """
    from .graded_scorecard import _load_scorecard

    if not paths:
        raise AgentError(f"compare needs at least one scorecard for {label}")
    loaded = [_load_scorecard(p) for p in paths]
    docs = [doc for doc, _ in loaded]
    resolved = [path for _, path in loaded]
    if any(doc["bench"].get("shared_record") for doc in docs):
        raise AgentError(f"the {label} scorecard holds sessions that share a record, which are not independent; "
                         "use `research agent compare-shared`")
    docs = [_by_todays_rules(doc, label) for doc in docs]
    if len(docs) == 1:
        return docs[0], resolved, False
    suite, name, ref_entry, docs, contents_unchecked = _check_fit(docs, resolved, setup, label)
    if suite in DEVELOPER_SUITES:
        return _pool_developer(docs, suite, name, ref_entry, label), resolved, contents_unchecked
    return _pool_finder(docs, suite, name, ref_entry, label), resolved, contents_unchecked
