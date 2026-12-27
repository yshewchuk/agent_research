"""Running the rows of a benchmark whose sessions share a record, and making finished rows longer.

What a row is and how it is scored is in shared_record.py; here the rows of all markets are run side by side
from what the scorecard says, so that a later command can go on from it:

    research agent extend-shared OUT --add N [--stop-after S] [--parallel K]

runs N more sessions in every row of a finished benchmark, or of one that was interrupted, whose sessions that
were not held come first. Markets, texts and settings are those kept in OUT, never those of the set-up's folder,
and the command refuses if they, an assignment or the engine changed since: sessions from before and after
would then not be of one row.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from functools import partial
from pathlib import Path

from ..config import Instance
from ..instance import REPO_ROOT
from ..ledger import now_utc
from . import AgentError
from .places import turns
from .settings import BenchAPI, check_outside, load_agents_config
from .shared_record import KEY, add_record_scores, confirmed_in, deal, levelled
from .sources_scorecard import FAMILIES, add_sources_scores
from .trial import resolve_assignment, run_trial, runner_for

LOCK = ".rows.lock"


def engine_digest() -> str:
    """SHA-256 of the engine's code and of the texts and settings it ships, committed or not."""
    h = hashlib.sha256()
    for f in sorted(f for folder in ("engine", "templates") for f in (REPO_ROOT / folder).rglob("*")
                    if f.is_file() and "__pycache__" not in f.parts):
        data = f.read_bytes()
        h.update(f"{f.relative_to(REPO_ROOT)}:{len(data)}:".encode() + data)
    return h.hexdigest()


def fingerprints(sources: dict[str, dict[str, Instance]], setups: list[dict]) -> dict:
    """What the sessions of each set-up are given on each market: its texts and settings, every settings file
    that is copied into a session, and its assignments."""
    from .bench import setup_fingerprint

    out = {}
    for s in setups:
        for market, source in sources[s["name"]].items():
            texts = [hashlib.sha256(resolve_assignment(source, a)[1].encode()).hexdigest() for a in s["assignments"]]
            files = json.dumps([(f.name, f.read_text(encoding="utf-8")) for f in sorted(source.config_dir.glob("*.yaml"))])
            out[f"{s['name']}/{market}"] = [setup_fingerprint(source), hashlib.sha256(files.encode()).hexdigest(), *texts]
    return out


@contextmanager
def only_one(out: Path):
    """Held from before the scorecard is first written, or read to go on from it, until it is written for the last
    time, so that a benchmark still running is not made longer beside itself."""
    with open(out / LOCK, "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise AgentError(f"the benchmark in {out} is still running") from None
        yield


def run_rows(out: Path, card: dict, sources: dict[str, dict[str, Instance]], apis: dict[str, BenchAPI], watch, *,
             parallel: int | None = None, say=print) -> None:
    """Run what the scorecard `card` plans and has not got, for every set-up and market side by side. The
    scorecard is brought up to date after every session. The caller holds `only_one`."""
    from .bench import STORE, _write_scorecard, finder_cell

    about, family, markets = card["bench"][KEY], FAMILIES[card["bench"]["suite"]], card["markets"]
    writing, stop = threading.Lock(), threading.Event()
    least = min(load_agents_config(next(iter(sources[s["name"]].values()))).parallel for s in card["setups"])
    gate = threading.Semaphore(parallel or least)

    def enough(cards: list[dict | None]) -> bool:
        return levelled([confirmed_in(c) for c in cards], about["stop_after"])

    def one_market(s: dict, name: str, shift: int) -> None:
        planted, trial = markets[name]["planted"], out / "trials" / s["name"] / name

        def scored(manifest: dict) -> None:
            cell = finder_cell(manifest, [r["id"] for r in planted])
            add_sources_scores(cell, planted, source_family=family.source, parts=family.parts)
            add_record_scores(cell, manifest, about["stop_after"])
            cell["report"] = str(trial / "report.txt")
            with writing:
                done = {**card["cells"][s["name"]], name: cell}
                card["cells"][s["name"]] = {m: done[m] for m in markets if m in done}     # in market order
                _write_scorecard(out, card, watch)

        rows = deal(s["assignments"], s["variants"], about["rows"], about["sessions"], shift, s["models"] or ())
        scored(run_trial(sources[s["name"]][name], trial, STORE, answers_file=markets[name]["answers"], model=s["model_id"],
                         max_turns=s["max_turns"], keep=about["keep"], effort=s["effort"], bench_api=apis.get(s["name"]),
                         rows=rows, go_on=True, enough=enough, cancel=stop, gate=gate, on_scored=scored,
                         on_end=partial(watch.ended, s["name"], name, "finder"),
                         say=lambda text, where=f"{s['name']}/{name}": say(f"{where}: {text}")))

    with ThreadPoolExecutor(len(card["setups"]) * len(markets)) as pool:
        # The first sessions of all rows ask for a place in this order and later ones as they come, so the set-ups take turns.
        going = [pool.submit(one_market, card["setups"][at], name, i) for i, name in enumerate(markets)
                 for at in turns([1] * len(card["setups"]), i)]
        try:
            for done in as_completed(going):
                done.result()
        except BaseException:               # the running sessions are stopped; what had ended is in the scorecard
            stop.set()
            raise


def extend(out: str | Path, add: int, *, stop_after: int | None = None, parallel: int | None = None, say=print) -> dict:
    """Make the rows of the benchmark in `out` longer by `add` sessions, those it had not held first. `stop_after`:
    a new stop rule for the whole rows, 0 for none, None for the one they have. Returns the scorecard."""
    out = check_outside(Path(out), None, "the output folder")
    if isinstance(add, bool) or not isinstance(add, int) or add < 0:
        raise AgentError("--add must be 0 or more; 0 only holds the sessions that an interruption left out")
    if stop_after is not None and (isinstance(stop_after, bool) or not isinstance(stop_after, int) or stop_after < 0):
        raise AgentError("--stop-after must be at least 1, or 0 for no stop rule")
    if parallel is not None and parallel < 1:
        raise AgentError("--parallel must be at least 1")
    _saved(out)
    with only_one(out):
        try:
            return _extend(out, add, stop_after, parallel, say)
        finally:                            # also when it was refused half-way: a set-up's API key may be among them
            for f in (out / "setups").glob("*/*/.env"):
                f.unlink()


def _saved(out: Path) -> dict:
    from .graded_scorecard import _load_scorecard

    card, _ = _load_scorecard(out)
    if not card["bench"].get(KEY):
        raise AgentError(f"{out} holds no benchmark run with --shared-record")
    return card


def _extend(out: Path, add: int, stop_after: int | None, parallel: int | None, say) -> dict:
    from .bench import SCORECARD_TEXT, STORE, _bring_key, _write_scorecard
    from .failed_calls import CallWatch

    card = _saved(out)                      # as it is now that nothing else writes it
    about = card["bench"][KEY]
    if about["engine_sha256"] != engine_digest():
        raise AgentError("the engine or its templates changed since these rows were run, and a row must be of one engine: check out "
                         f"commit {card['bench']['engine_commit']}" + (" (which had uncommitted changes)" if card["bench"]["engine_modified"] else ""))
    sources = {s["name"]: {m: Instance(out / "setups" / s["name"] / m) for m in card["markets"]} for s in card["setups"]}
    if (now := fingerprints(sources, card["setups"])) != about["given"]:
        raise AgentError("the texts, settings or assignments changed since these rows were run: "
                         + ", ".join(k for k in now if now[k] != about["given"].get(k)))
    apis = {}
    for s in card["setups"]:
        folder = None if s["path"] is None else Path(s["path"])
        for source in sources[s["name"]].values():
            runner_for(source)
            _bring_key(source, folder)      # it was removed when the benchmark ended
        if s["provider"] != "claude":
            apis[s["name"]] = BenchAPI.load(source, s["provider"], folder)
            apis[s["name"]].prepare(source, "finder", STORE, s["assignments"][0], s["models"] or [s["model_id"]], s["effort"],
                                    folder=out / "dry-run", parallel=parallel, say=say)
    watch = CallWatch(False, say)
    for s in card["setups"]:                # the sessions held before count in the figures on failed calls too
        for name, cell in card["cells"][s["name"]].items():
            for run in cell["runs"]:
                if run["run"] and run["records"] and run.get("carried_on") is not None:
                    watch.ended(s["name"], name, "finder", run)
    rule = about["stop_after"] if stop_after is None else stop_after or None
    if add or rule != about["stop_after"]:
        about["extended"].append({"time": now_utc(), "added": add, "from": about["sessions"], "from_stop_after": about["stop_after"],
                                  "stop_after": rule})
    about.update(sessions=about["sessions"] + add, stop_after=rule)
    say(f"Each row goes on to {'up to ' if rule else ''}{about['sessions']} session(s); stop rule: "
        + (f"after {rule} in a row that add no confirmed effect" if rule else "none"))
    card["bench"].update(finished=None, stopped=None, runs=about["rows"] * about["sessions"],
                         sessions=len(card["setups"]) * len(card["markets"]) * about["rows"] * about["sessions"])
    try:
        _write_scorecard(out, card, watch)
        run_rows(out, card, sources, apis, watch, parallel=parallel, say=say)
        card["bench"]["finished"] = now_utc()
    except BaseException as e:
        card["bench"]["stopped"] = f"{type(e).__name__}: {e}"[:300]
        say(f"stopped early; the scorecard of what had ended is {out / SCORECARD_TEXT}")
        raise
    finally:
        card = _write_scorecard(out, card, watch)
    return card
