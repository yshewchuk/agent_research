"""What follows a session: the strategies it registered are checked, followed on paper and scored, and its signals scored.

    research score-registered       do it now for all that is still waiting

`research agent run` starts that command as a process of its own once its session has closed (`hand_over`), and `research
daily` runs it at its end, for sessions that were cut off. It is on where config/data.yaml holds `strength_at_registration`,
on the owner's own stores alone: never in a trial's copy of an instance, on a made-up market or in a benchmark.

What waits is read from the ledger: every signal and strategy registered since the day in that setting without a line in
strengths/log.jsonl. One strategy at a time:

1. gates 1 to 5, unless an evaluation is there. `release=False`, always: no final test is ever opened from here;
2. a paper account where no fault was found, unless it was followed before;
3. its place by the owner's ranking (engine/ranking/strategies.py), from the records alone.

A signal was measured on its unseen years when it was registered, so only its strength is worked out, from the cards alone.

Each line says what the figure was made of, on which day, by which commit and with which settings. It is never changed. The
owner alone reads the lines. No agent tool returns them, their folder or their number.

One step at a time works on an instance. Before each check there must be memory to spare and the machine must not be too
busy, or the rest waits for the next step. A check that breaks off leaves no evaluation. It counts as a try, which is noted
before it starts, so that one that is killed counts too. After so many tries the strategy is named in the daily report.
"""
from __future__ import annotations

import contextlib
import dataclasses
import fcntl
import json
import math
import os
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

from . import paper
from .config import ConfigError, Instance, resolve_instance
from .downloads import counted_as
from .evaluation import EvaluationError, evaluate_strategy
from .gates import claim_of, read
from .instance import REPO_ROOT
from .intraday import TRACK
from .ledger import Ledger
from .ranking.evidence import not_beyond
from .ranking.listing import believed, with_strengths
from .ranking.strategies import expect, strategy_list
from .ranking.strategy_model import RANGE
from .runner import NotReady
from .runs import engine_commit
from .storage import Unreachable

SETTING = "strength_at_registration"         # in config/data.yaml
FOLDER = SETTING                             # under reports/: the log of the steps, and the tries
STORES = (paper.STORE, TRACK)                # the owner's own data
REASON = "Followed after registration: gates 1 to 5 found no fault"
LOOK_AGAIN = 15.0                            # seconds between two looks at a busy machine


@dataclass(frozen=True)
class Settings:
    since: date                  # what was registered on this day (UTC) or later
    least_free_gb: float = 4.0   # of memory, before each check
    most_load: float = 0.7       # of one minute, for each processor, before each check
    wait_minutes: float = 10.0   # for both, before the rest is left to the next step
    tries: int = 3               # of a check that breaks off


def settings_of(inst: Instance) -> Settings | None:
    """The settings, or None where the step is off."""
    raw, instance = inst.data_settings.get(SETTING), inst.load_config("instance")
    if raw is None or instance.get("kind") != "research" or instance.get("trial_copy_of"):
        return None
    known = [f.name for f in dataclasses.fields(Settings)]
    if not isinstance(raw, dict) or set(raw) - set(known) or raw.get("since") is None:
        raise ConfigError(f"{SETTING} in config/data.yaml takes {', '.join(known)}, and since must be given")
    since = raw["since"]
    try:
        found = {"since": since if type(since) is date else date.fromisoformat(since)}
        if str(found["since"]) != str(since):            # a date in another form
            raise ValueError
    except (TypeError, ValueError):                      # a time of day is refused too: a datetime is a date to Python
        raise ConfigError(f"since under {SETTING} in config/data.yaml must be a day, YYYY-MM-DD") from None
    for name in known[1:]:
        value = raw.get(name, getattr(Settings, name))
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < math.inf:
            raise ConfigError(f"{name} under {SETTING} in config/data.yaml must be a number of 0 or more")
        found[name] = value
    if type(found["tries"]) is not int or found["tries"] < 1:
        raise ConfigError(f"tries under {SETTING} in config/data.yaml must be a whole number of at least 1")
    return Settings(**found)


# ---------- what waits ----------

def waiting(ledger: Ledger, settings: Settings) -> tuple[list[dict], list[dict]]:
    """(the cards, the specs) that have no line yet, the oldest first."""
    have, since = {row["id"] for row in ledger.strengths()}, str(settings.since)

    def new(items, name, when):
        return [x for x in items if x.get("store") in STORES and str(x.get(when) or "")[:10] >= since and x[name] not in have]

    return new(ledger.signals(), "signal_id", "registered"), new(ledger.strategies(), "strategy_id", "submitted")


def _tries_file(inst: Instance) -> Path:
    return inst.reports_dir / FOLDER / "tries.json"


def _tries(inst: Instance) -> dict[str, int]:
    """{strategy: how often its check broke off}."""
    f = _tries_file(inst)
    return json.loads(f.read_text()) if f.is_file() else {}


def _note_tries(inst: Instance, tries: dict[str, int]) -> None:
    f = _tries_file(inst)
    f.parent.mkdir(parents=True, exist_ok=True)
    draft = f.with_suffix(".draft")
    draft.write_text(json.dumps(tries, sort_keys=True) + "\n")
    os.replace(draft, f)


# ---------- the machine ----------

def _free_gb() -> float:
    line = next(line for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:"))
    return int(line.split()[1]) / 1024 ** 2


def _load() -> float:
    return os.getloadavg()[0] / (os.cpu_count() or 1)


def _too_busy(settings: Settings) -> str | None:
    """Why no check may start now, or None. It waits as long as the settings say for the machine to have room."""
    until = time.monotonic() + 60 * settings.wait_minutes
    while True:
        free, load = _free_gb(), _load()
        if free >= settings.least_free_gb and load <= settings.most_load:
            return None
        if time.monotonic() + LOOK_AGAIN > until:
            return (f"{free:.1f} GB of memory free (at least {settings.least_free_gb:g}), load {load:.2f} for each processor "
                    f"(at most {settings.most_load:g})")
        time.sleep(LOOK_AGAIN)


@contextlib.contextmanager
def _alone(ledger: Ledger) -> Iterator[None]:
    """One step at a time; BlockingIOError when another is at work. It ends with the process, however that ends."""
    lock = os.open(ledger.path / ".git" / "research-registered.lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(lock)


# ---------- the lines ----------

def _line(kind: str, ident: str, item: dict, when: str, settings: dict, **found) -> dict:
    commit, modified = engine_commit()
    return {"kind": kind, "id": ident, "store": item["store"], "registered": item[when], "strength": None, "range_90": None,
            "chance_above_zero": None, "parts": None, "why_none": None, "settings": settings, "engine_commit": commit,
            "engine_modified": modified, **found}


def _figure(expected: float, low: float, high: float) -> dict:
    """The chance is the one that goes with the range: both take the figure's error as normal."""
    return {"strength": expected, "range_90": [low, high],
            "chance_above_zero": statistics.NormalDist().cdf(expected / ((high - low) / 2 / RANGE))}


def signal_lines(inst: Instance, ledger: Ledger, cards: list[dict]) -> list[dict]:
    """A line for each card, by the ranking's strengths of all the store's cards. No signal's code runs and no price is read."""
    lines, beliefs = [], believed(inst)[1]
    settings, everything = {"ranking": dataclasses.asdict(beliefs)}, ledger.signals()
    for store in dict.fromkeys(c["store"] for c in cards):
        of_store = [c for c in everything if c.get("store") == store]
        entries, forecast = with_strengths(of_store, beliefs)
        place = {c["signal_id"]: i for i, e in enumerate(entries) for c in e.cards}
        for card in (c for c in cards if c["store"] == store):
            sid = card["signal_id"]
            found = {"unit": "t a year", "signals_read": len(of_store)}
            if sid not in place:
                found["why_none"] = "it has no result beyond the baseline" if not_beyond(card) else "its own result has no range"
            else:
                e, before = entries[place[sid]], forecast.strength(place[sid], later=False)
                found |= _figure(e.strength.expected, e.strength.low, e.strength.high)
                found["parts"] = {"searched": {"years": e.finder.years, "t": e.finder.t, "strength": before.expected},
                                  "unseen": e.later and {"years": e.later.years, "t": e.later.t}}
                found["near_copies"] = [c["signal_id"] for c in e.cards if c["signal_id"] != sid]
            lines.append(_line("signal", sid, card, "registered", settings, **found))
    return lines


def strategy_line(inst: Instance, spec: dict, evaluation: dict, account: str) -> dict:
    """The line of an evaluated strategy, by the owner's ranking read from the records alone. `account`: what became of its
    paper account, in words."""
    sid = spec["strategy_id"]
    listed = strategy_list(inst, spec["store"], cards_only=True, only={sid})
    found = {"unit": "yearly return beyond the comparison of its job", "claim": claim_of(spec), "evaluation_id": evaluation["evaluation_id"],
             "weaknesses": read(evaluation).words, "paper": account}
    placed = [row.strategy for rows in listed.jobs.values() for row in rows] + [s for s, _ in listed.apart]
    if placed:
        e = expect(placed[0], listed.settings)
        found |= {**_figure(e.expected, e.low, e.high), "parts": e.parts}
    else:
        found["why_none"] = listed.unranked.get(sid) or f"a fault was found: {evaluation.get('failure_category') or 'in its final test'}"
    settings = {"strategy_ranking": dataclasses.asdict(listed.settings), "ranking": dataclasses.asdict(believed(inst)[1])}
    return _line("strategy", sid, spec, "submitted", settings, **found)


# ---------- the step ----------

def _evaluation(ledger: Ledger, spec: dict) -> dict | None:
    """The evaluation that the ranking reads."""
    found = [e for e in ledger.evaluations(spec["strategy_id"]) if e.get("report") is not None]
    return found[-1] if found and found[-1].get("checksum") == spec["checksum"] else None


def _follow(inst: Instance, ledger: Ledger, sid: str) -> str:
    """Start its paper account, unless it had one: whether that one goes on is the owner's decision."""
    if (ledger.path / paper.FOLDER / paper.FORWARD / sid).exists():
        return "it had one before"
    try:
        paper.follow(inst, sid, REASON)
    except EvaluationError as e:
        return f"none: {e}"
    return "started"


def _check(inst: Instance, ledger: Ledger, spec: dict) -> dict:
    sid = spec["strategy_id"]
    if _evaluation(ledger, spec) is None:
        with counted_as("check"):
            evaluate_strategy(inst, sid, release=False)      # never a final test: only the owner orders one
    evaluation = _evaluation(ledger, spec)
    return ledger.add_strengths([strategy_line(inst, spec, evaluation, _follow(inst, ledger, sid))])[0]


def _said(line: dict) -> str:
    if line["strength"] is None:
        text = f"no strength, {line['why_none']}"
    else:
        size, unit = (100, " points a year") if line["kind"] == "strategy" else (1, " a year")
        low, high = (f"{size * end:+.2f}" for end in line["range_90"])
        text = f"{size * line['strength']:+.2f}{unit} ({low} to {high}), chance above zero {line['chance_above_zero']:.0%}"
    return f"{line['id']}: {text}" + (f". Paper account: {line['paper']}" if "paper" in line else "")


def _error(e: Exception) -> str:
    return f"{type(e).__name__}: {e}"[:500]


def _work(inst: Instance, ledger: Ledger, settings: Settings, seen: set[str], say: Callable[[str], None]) -> bool:
    """Do all that waits and is not in `seen`, and add it there. False when it had to stop before the end."""
    while True:
        signals, strategies = waiting(ledger, settings)
        if new := [c for c in signals if c["signal_id"] not in seen]:
            seen.update(c["signal_id"] for c in new)
            try:
                for line in ledger.add_strengths(signal_lines(inst, ledger, new)):
                    say(_said(line))
            except Exception as e:  # noqa: BLE001 - the strategies do not wait for it
                say(f"{len(new)} signals not scored: {_error(e)}")
        tries = _tries(inst)
        left = [s for s in strategies if s["strategy_id"] not in seen and tries.get(s["strategy_id"], 0) < settings.tries]
        if not left:
            return True
        if why := _too_busy(settings):
            say(f"{len(left)} left for the next step: {why}")
            return False
        spec, sid = left[0], left[0]["strategy_id"]
        seen.add(sid)
        before = tries.get(sid, 0)
        _note_tries(inst, {**tries, sid: before + 1})
        try:
            say(_said(_check(inst, ledger, spec)))
            tries.pop(sid, None)
        except (NotReady, KeyboardInterrupt):            # neither says anything of this strategy
            _note_tries(inst, tries)
            raise
        except Unreachable as e:                         # nor does this, and the others need the data as well
            _note_tries(inst, tries)
            say(f"{len(left)} left for the next step: {_error(e)}")
            return False
        except Exception as e:  # noqa: BLE001 - one strategy must not stop the others
            tries[sid] = before + 1
            say(f"{sid}: not finished, try {before + 1} of {settings.tries}: {_error(e)}")
        _note_tries(inst, tries)


def run(inst: Instance, settings: Settings, say: Callable[[str], None] = print, again: bool = False) -> bool:
    """One step: everything that waits, also what is registered meanwhile. again: those whose tries are used up as well.
    Returns whether nothing waits any more."""
    ledger, seen = Ledger(inst.ledger_dir), set()
    while True:
        try:
            with _alone(ledger):
                if again:
                    _note_tries(inst, {})
                    again = False
                went_through = _work(inst, ledger, settings, seen, say)
        except BlockingIOError:
            say("Another step is at work on this instance and takes up what waits.")
            return False
        # a session that closed while the lock was still held has left its work to this step
        waits = [x[name] for items, name in zip(waiting(ledger, settings), ("signal_id", "strategy_id")) for x in items]
        if not went_through or set(waits) <= seen | set(_tries(inst)):
            return not waits


# ---------- who starts it ----------

def start(inst: Instance) -> subprocess.Popen:
    """The step as a process of its own: whatever happens to it happens to nothing else. What it says goes to its log."""
    folder = inst.reports_dir / FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "log.txt", "a") as log:
        return subprocess.Popen([sys.executable, "-m", "engine.cli", "score-registered", "--instance", str(inst.path)],
                                cwd=REPO_ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)


def hand_over(inst: Instance, summary: dict) -> None:
    """After a session has closed: start the step for what it registered, and do not wait for it. Nothing that goes wrong
    here reaches the session, its result or its exit code."""
    try:
        if (summary.get("signals_registered") or summary.get("strategies_submitted")) and settings_of(inst):
            start(inst)
    except Exception as e:  # noqa: BLE001
        with contextlib.suppress(Exception):
            print(f"The strength of what it registered was not worked out: {_error(e)}", file=sys.stderr)


def standing(inst: Instance, settings: Settings, now: datetime) -> tuple[str, list[str]]:
    """For the daily report: (one line of counts, the strategies whose tries are used up)."""
    ledger = Ledger(inst.ledger_dir)
    signals, strategies = waiting(ledger, settings)
    tries, day = _tries(inst), now - timedelta(days=1)
    given_up = [s["strategy_id"] for s in strategies if tries.get(s["strategy_id"], 0) >= settings.tries]
    late = [row["kind"] for row in ledger.strengths() if datetime.fromisoformat(row["written"]) > day]
    return (f"{late.count('strategy')} strategies checked and {late.count('signal')} signals scored in the last 24 hours, "
            f"{len(strategies) - len(given_up)} and {len(signals)} waiting", given_up)


def cmd_score_registered(args) -> int:
    inst = resolve_instance(args.instance)
    settings = settings_of(inst)
    if settings is None:
        print(f"Off: it needs {SETTING} in config/data.yaml, and never runs in a trial's copy or on a made-up market.")
        return 1
    print(f"{datetime.now().astimezone():%Y-%m-%d %H:%M %Z}: strength of what was registered since {settings.since}", flush=True)
    return int(not run(inst, settings, lambda text: print(" ".join(text.split()), flush=True), args.again))


def add_parsers(sub, add_instance) -> None:
    p = sub.add_parser("score-registered", help="check, follow on paper and score the strategies and signals registered since the day in "
                                                f"{SETTING} (config/data.yaml) that still wait, for the owner")
    add_instance(p)
    p.add_argument("--again", action="store_true", help="also those whose check broke off as often as it is tried")
    p.set_defaults(func=cmd_score_registered)
