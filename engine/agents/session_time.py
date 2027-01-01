"""How long a session has left, as its agent is told it.

When a session starts, the launcher writes its beginning and its limits into a small file beside the transcript
(`begin`). The tool server reads them there, also when it is started again within the session, puts the minutes left into
every reply, and adds what an agent should hear early and plainly: when half, a quarter and a tenth of the time is left,
and when another call as long as the slowest may not finish. At `max_minutes` the tools for new work close, and a session
has `minutes_to_hand_in` more to register, submit or report. Then the launcher stops it.

Both sides go by the machine's steady clock (time.monotonic), which every process here reads alike and nobody can set.
The file also keeps which notices were given and what was handed in, for the session's summary, and is then removed.
A tool server that somebody starts by hand has no such file, and says nothing of time.
"""
from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path

from ..ledger import now_utc
from .settings import Budget

log = logging.getLogger("research.toolserver")

TIME_FILE = "time.json"                                   # below reports/runs/<run>/, while the session goes on
NOTICES = (("half", 1 / 2), ("quarter", 1 / 4), ("tenth", 1 / 10))       # the share of the time that is left
LIMIT = "limit"                                           # what was handed in after the time for new work
CLOSING = ("report_nothing_found", "decline", "nothing_to_evaluate")      # after one of these there is nothing left to hand in
HANDING_IN = ("register_signal", "submit_strategy", "evaluate", *CLOSING)

LEFT = "About {left} of this session's {total:g} minutes are left."
SLOWEST = " Your slowest calls so far: {calls}."
ALL_SHORT = " None of your calls so far took longer than a minute."
NOTICE_TEXTS = {
    "quarter": {
        "finder": (" What is not registered or reported when the session ends is lost, so now is the time to register what has "
                   "held up so far with register_signal, if you have not done so yet. If time remains, carry on afterwards, "
                   "and keep a few minutes for your report."),
        "developer": (" What is not submitted when the session ends is lost, so now is the time to hand in the best version you "
                      "have so far with submit_strategy, if you have not done so yet. If time remains, improve on it afterwards "
                      "and submit the better version too."),
        "evaluator": (" What is not on record when the session ends stays unfinished, so now is the time to bring the "
                      "submission you are on to its evaluation. If time remains, go on to the next one afterwards."),
    },
    "tenth": {
        "finder": (" If you have not handed in yet, do it now, so that your work counts: register what held up with "
                   "register_signal, or report that nothing did with report_nothing_found. Then write your final report."),
        "developer": (" If you have not handed in yet, do it now, so that your work counts: submit the best version you have "
                      "backtested with submit_strategy, or close the assignment with decline. Then write your final report."),
        "evaluator": (" If the submission you are on has no evaluation yet, start it now. Then write your final report and "
                      "name the submissions that remain unfinished."),
    },
}
MAY_NOT_FINISH = "Another {tool} like your slowest so far, which took {minutes}, may not finish in the time left."
TIME_MESSAGES = {
    "finder": ("This session's time for new work is over, so explore, chart and test_signal no longer run. If you have not handed "
               "in yet, you still can: register what held up with register_signal, or report that nothing did with "
               "report_nothing_found. Then write your final report. The session stops {stops}."),
    "developer": ("This session's time for new work is over, so explore, chart, check_constraints and run_research_backtest no "
                  "longer run. If you have not handed in yet, you still can: submit a strategy you have already backtested with "
                  "submit_strategy, or close the assignment with decline. Then write your final report. The session stops {stops}."),
    "evaluator": ("This session's time for new work is over, so no more evaluations can start. Write your final report and name "
                  "the submissions that remain unfinished. The session stops {stops}."),
}
CUT_OFF = "This call was still running when the time was up, and you get no result from it. "


def _minutes(seconds: float) -> str:
    n = round(seconds / 60)
    return "less than a minute" if seconds < 60 else "about a minute" if n == 1 else f"{n} minutes"


def _write(file: Path, kept: dict) -> None:
    new = file.with_suffix(".new")
    with open(os.open(new, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600), "w", encoding="utf-8") as fh:
        json.dump(kept, fh)
    os.replace(new, file)


def begin(folder: Path, clock: float, budget: Budget) -> None:
    """`clock`: when the session began, by time.monotonic."""
    _write(folder / TIME_FILE, {"began": clock, "minutes": budget.max_minutes, "minutes_to_hand_in": budget.minutes_to_hand_in,
                                "notices": [], "handed_in": []})


def end(folder: Path) -> dict:
    """What the session's summary keeps of it."""
    file = folder / TIME_FILE
    try:
        kept = json.loads(file.read_text(encoding="utf-8"))
        file.unlink()
        return {"time": {key: kept[key] for key in ("notices", "handed_in")}}
    except (OSError, ValueError, KeyError):               # no session was started, or its file is no longer whole
        return {}


class SessionTime:
    def __init__(self, folder: Path):
        self.file = folder / TIME_FILE
        self.clock = time.monotonic
        self._lock = threading.Lock()
        self._kept = json.loads(self.file.read_text(encoding="utf-8"))
        self.total = self._kept["minutes"] * 60

    @classmethod
    def of(cls, folder: Path) -> SessionTime | None:
        return cls(folder) if (folder / TIME_FILE).is_file() else None

    def left(self) -> float:
        """Seconds until the tools for new work close."""
        return max(0.0, self._kept["began"] + self.total - self.clock())

    def over(self) -> bool:
        return self.left() <= 0

    def minutes_left(self) -> int:
        """Whole minutes, and 0 only when the time is over."""
        return math.ceil(self.left() / 60)

    def over_message(self, role: str) -> str:
        stop = self._kept["began"] + self.total + self._kept["minutes_to_hand_in"] * 60
        minutes = round((stop - self.clock()) / 60)
        return TIME_MESSAGES[role].format(stops=f"in about {minutes} minutes" if minutes > 1 else "very soon")

    def notice(self, role: str, calls: Callable[[], list[dict]]) -> str | None:
        """The notice that is due, once. Where a long call has gone past two of them it is the later one. `calls` gives the
        logged calls of the tools for new work."""
        with self._lock:
            left = self.left()
            due = [name for name, share in NOTICES if left <= share * self.total]
            if (not left or not due or due[-1] in (n["notice"] for n in self._kept["notices"])
                    or any(h["tool"] in CLOSING for h in self._kept["handed_in"])):
                return None
            self._note("notices", notice=due[-1])
        text, slowest = LEFT.format(left=self.minutes_left(), total=self.total / 60), _slowest(calls())
        if due[-1] != "tenth" and slowest:
            long = sorted(((s, tool) for tool, s in slowest.items() if s >= 60), reverse=True)[:2]
            text += SLOWEST.format(calls=", ".join(f"{tool} took {_minutes(s)}" for s, tool in long)) if long else ALL_SHORT
        return text + NOTICE_TEXTS.get(due[-1], {}).get(role, "")

    def may_not_finish(self, tool: str, calls: Callable[[], list[dict]]) -> str | None:
        """After a call of `tool`: a word when another one as long as its slowest would not fit any more."""
        slowest = _slowest(calls()).get(tool, 0.0)
        return MAY_NOT_FINISH.format(tool=tool, minutes=_minutes(slowest)) if 0 < self.left() < slowest else None

    def handed_in(self, tool: str) -> None:
        """Keep that something was handed in, and after which notice."""
        with self._lock:
            given = self._kept["notices"]
            self._note("handed_in", tool=tool, after=LIMIT if self.over() else given[-1]["notice"] if given else None)

    def _note(self, key: str, **what) -> None:
        self._kept[key].append({**what, "minutes_left": self.minutes_left(), "time": now_utc()})
        try:
            _write(self.file, self._kept)
        except OSError:                                   # the agent's call is worth more than this record
            log.exception("could not keep the session's %s", key)


def _slowest(calls: list[dict]) -> dict[str, float]:
    """The seconds of the slowest call of each tool."""
    out: dict[str, float] = {}
    for c in calls:
        out[c["tool"]] = max(out.get(c["tool"], 0.0), float(c.get("seconds") or 0.0))
    return out
