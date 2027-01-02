"""The full result of a long reply, kept as a numbered report beside the summary that the agent gets, and the tool that opens it.

For runs with `reply_reports` (config/research.yaml, or drawn: engine/agents/features.py). A tool whose result is long then answers with
a summary (engine/tools/summaries.py) and a reference: the report's number and its sections, with the size of each. `read_report`
gives the whole report or some of its sections, word for word. It runs nothing, counts no trial and uses up no tool call.

**A run reads its own reports and nothing else.** They lie in the run's own report folder, where neither an agent nor submitted
code can write or read. A report is asked for by its number alone, `r` and digits, so a caller can name no run, path or file; the folder is
always that of the open run. A file that is not a plain one made here for this very run is not read, whatever its name.
Nothing of them is in the ledger, so no search finds them.

A report counts only once its line is in the log beside the folder, and its file is put in place whole before that. So nothing half written
can be read, and a number without a line is given out again. The log also says what was opened, for the owner.

**They go again.** `research daily` deletes the folder of a run that is not running and has neither written nor read a report for
`kept_reports_days` (config/data.yaml). The log stays, with the transcript and all else of the run. Whether a session runs is not taken from
the ledger, where one that was cut off stays open: its tool server holds a lock that ends with the process.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import shutil
import stat
import uuid
import weakref
from collections.abc import Iterator, Mapping, Sequence

from ..config import ConfigError
from ..ledger import now_utc
from ..runs import RunContext, research_settings
from .common import Inputs, Rejected, Reply

SETTING = "reply_reports"          # in config/research.yaml
TOOL = "read_report"
ROLES = ("finder", "developer")
FOLDER, LOG = "reply_reports", "reply_reports.jsonl"         # in the run's own report folder
NUMBER = re.compile(r"r[1-9][0-9]{0,5}")
MOST_NAMED = 100                   # sections in one call
DESCRIPTION = (
    "Opens a report of this session: the full result behind a summary. Where the reply of another tool is a summary, its `report` gives the report's "
    "`number` and its `sections`, each with its size in characters. Send the number as `report` and, if you want only some of it, the names of those "
    "sections as `sections`. The parts come word for word as the tool worked them out. Nothing is run again: it costs no trial and no tool call, and you "
    "may open a report as often as you like. Open it whenever what you decide next rests on something the summary only points to.")
# added to the descriptions of the tools whose replies are summaries then
IN_SHORT = {
    "list_universe": "\n\nWhat comes back is a summary. It names every fund, field, series and function there is, and gives the rules that code has to keep. The whole "
                     "is in the report that it names: what each series is, and the arguments and results of each function. read_report opens it at no cost, whole or "
                     "by section, such as `interface.ta`.",
    "test_signal": "\n\nWhat comes back is a summary: the main figures among those described above, under the same names, and everything that speaks against the "
                   "result. All fields are in the report that it names, and read_report opens it, with no trial and nothing run again.",
    "search_ledger": "\n\nLists and cards that are long come in short: a list with one short row for each item, a card with all its texts and its main figures. The rest "
                     "is in the report that the reply names, and read_report opens it at no cost.",
    "run_research_backtest": "\n\nWhat comes back is a summary: the strategy beside its fixed mix with the figures of its claim, a row for each setting of the grid, the "
                             "worst and the middle of the nearby settings, higher costs and late fills, the walk-forward test by period, the closest recorded "
                             "strategies, and everything that speaks against the result. All parts described above are in the report that it names, and read_report "
                             "opens it, whole or by section, with no trial and nothing run again.",
    "read_page": "\n\nThe first of several parts brings an `outline`: the headings found in the text, each with the part that it is in."}
# added to the assignment, since the role's text counts the tools without this one
TOLD = (f"In this session you have one more tool, `{TOOL}`. Long results, such as what list_universe says of the data and the code interface, come as a summary, "
        "and it opens the full report behind one, whole or by section. That costs no trial and no tool call.")
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["report"], "properties": {
    "report": {"type": "string", "description": "The report's number, such as r1."},
    "sections": {"type": "array", "minItems": 1, "items": {"type": "string"}, "description": "Names of sections, as the summary lists them. Left out: the whole report."}}}


def on(record: Mapping | None, role: str | None = None) -> bool:
    """Whether the run of this record, or one in `role` that is set up like it, gets summaries with reports behind them."""
    record = record or {}
    return (role or record.get("role")) in ROLES and bool(((record.get("measured_with") or {}).get("settings") or {}).get(SETTING))


def drawn(inst, role: str, features: Mapping | None) -> bool:
    """The same of a session that is about to start, with what it drew. A mistake in the settings file is left for the start of the run to report."""
    with contextlib.suppress(ConfigError):
        return role in ROLES and bool(research_settings(inst, features).get(SETTING))
    return False


def size(document) -> int:
    """Characters of it in a reply."""
    return len(json.dumps(document, ensure_ascii=False))


def cut(document, paths: Sequence[Sequence]):
    """The parts of the document that the paths name, in its own shape and order. A path is the keys, and the places in lists, that lead
    to a part."""
    if any(not path for path in paths):
        return document
    heads: dict = {}
    for first, *rest in paths:
        heads.setdefault(first, []).append(rest)
    if isinstance(document, list):
        return [cut(part, heads[i]) for i, part in enumerate(document) if i in heads]
    return {key: cut(part, heads[key]) for key, part in document.items() if key in heads}


class Reports:
    """The reports of one run."""

    def __init__(self, inst, run_id: str):
        self.run_id, self.folder = run_id, inst.reports_dir / "runs" / run_id / FOLDER
        self.log_file, self._running = self.folder.with_name(LOG), None

    def hold(self) -> None:
        """Say that the run is running, until this object or its process is gone: `clean_up` deletes nothing of it meanwhile."""
        if self._running is None:
            self.folder.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.folder.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            running = weakref.finalize(self, os.close, fd)
            fcntl.flock(fd, fcntl.LOCK_SH)
            self._running = running

    @contextlib.contextmanager
    def _held(self) -> Iterator:
        """Alone with the log, among the calls of a session that run side by side."""
        self.folder.parent.mkdir(parents=True, exist_ok=True)
        with open(os.open(self.log_file, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o600), "a+", encoding="utf-8") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)

            def write(**line) -> None:
                # on a line of its own, also after one that was cut off
                fh.write(("" if self._ends_a_line() else "\n") + json.dumps({**line, "time": now_utc()}, ensure_ascii=False) + "\n")
            yield write

    def _ends_a_line(self) -> bool:
        text = self.log_file.read_bytes()
        return not text or text.endswith(b"\n")

    def log(self) -> list[dict]:
        """Every whole line, in order."""
        try:
            text = self.log_file.read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            return []
        lines = []
        for line in text.split("\n"):
            with contextlib.suppress(ValueError):
                if isinstance(found := json.loads(line), dict):
                    lines.append(found)
        return lines

    def given(self) -> dict[str, dict]:
        """{number: its line in the log}."""
        return {line["given"]: line for line in self.log() if "given" in line}

    def keep(self, tool: str, content: dict, sections: Mapping[str, Sequence[Sequence]], summary: dict, left_out: str) -> dict:
        """Keep a result, and give back its summary with the reference. A result that is no longer than that is given back itself, and not kept."""
        sizes = {name: size(cut(content, paths)) for name, paths in sections.items()}
        self.hold()
        with self._held() as write:
            number = f"r{len(self.given()) + 1}"
            reply = {**summary, "report": {"number": number, "characters": size(content), "sections": sizes, "left_out": left_out}}
            if size(reply) >= size(content):
                return content
            self.folder.mkdir(mode=0o700, exist_ok=True)
            part = self.folder / f"{uuid.uuid4().hex}.part"
            try:
                with open(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as fh:
                    json.dump({"run": self.run_id, "number": number, "tool": tool, "sections": sections, "content": content}, fh, ensure_ascii=False)
                os.replace(part, self.folder / f"{number}.json")
            finally:
                part.unlink(missing_ok=True)
            write(given=number, tool=tool, sections=sizes, characters=size(content), summary_characters=size(reply))
        return reply

    def open(self, number: str) -> dict:
        """The report of this number: {"tool", "sections", "content"}."""
        known = list(self.given())
        if not isinstance(number, str) or not NUMBER.fullmatch(number) or number not in known:
            raise Rejected("report", f"this session has no such report; it has {', '.join(known)}" if known else "this session has no reports yet")
        try:
            folder = os.open(self.folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                with open(os.open(f"{number}.json", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder), encoding="utf-8") as fh:
                    about = os.fstat(fh.fileno())
                    found = json.load(fh) if stat.S_ISREG(about.st_mode) and about.st_nlink == 1 else {}
            finally:
                os.close(folder)
        except FileNotFoundError:
            raise Rejected("report", f"report {number} is no longer kept; make the call that gave it again if you need it") from None
        except (OSError, ValueError):
            found = {}
        if not isinstance(found, dict) or (found.get("run"), found.get("number")) != (self.run_id, number):
            raise Rejected("report", f"report {number} can no longer be read; make the call that gave it again if you need it")
        return found

    def note(self, **line) -> None:
        with self._held() as write:
            write(**line)


def clean_up(inst, now: float) -> tuple[int, int]:
    """Delete the reports of every run that is not running and has not used them for `kept_reports_days`. Gives the bytes that are left and
    those deleted. Only folders of this name right inside a run's own are looked at, and no link is followed."""
    left = gone = 0
    with contextlib.suppress(FileNotFoundError), os.scandir(inst.reports_dir / "runs") as runs:
        for run in runs:
            with contextlib.suppress(OSError):                   # a link, or a folder that went meanwhile
                fd = os.open(run.path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                try:
                    kept, deleted = _clean_up(fd, now - inst.kept_reports_days * 86400)
                finally:
                    os.close(fd)
                left, gone = left + kept, gone + deleted
    return left, gone


def _clean_up(run: int, before: float) -> tuple[int, int]:
    """The same of the run whose folder is open as `run`, where nothing was used since `before`."""
    folder = os.open(FOLDER, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=run)
    try:
        try:
            fcntl.flock(run, fcntl.LOCK_EX | fcntl.LOCK_NB)
            running = False
        except BlockingIOError:                                  # or another clean-up is at it
            running = True
        with os.scandir(folder) as files:
            about = [os.fstat(folder), *(file.stat(follow_symlinks=False) for file in files)]
    finally:
        os.close(folder)
    takes, used = sum(one.st_size for one in about[1:]), [one.st_mtime for one in about]
    with contextlib.suppress(FileNotFoundError):
        used.append(os.stat(LOG, dir_fd=run, follow_symlinks=False).st_mtime)        # every reading has a line there
    if running or max(used) >= before:
        return takes, 0
    shutil.rmtree(FOLDER, dir_fd=run)                            # follows no link either
    return 0, takes


def read_report(ctx: RunContext, args: dict) -> Reply:
    """Input: {"report": its number, "sections": optional names}. Output: {"report", "tool", "sections" (the names given, or "all"), "content"}:
    the full result of that call, or its parts, in the shape the tool gave it."""
    inp = Inputs(args, "report", "sections")
    number, wanted = inp.text("report", 20), args.get("sections")
    if wanted is not None and (not isinstance(wanted, list) or not 0 < len(wanted) <= MOST_NAMED or not all(isinstance(name, str) for name in wanted)):
        inp.problem("sections must be a list of names, or left out for the whole report")
    inp.check()
    reports = Reports(ctx.inst, ctx.run_id)
    try:
        found = reports.open(number)
        if unknown := [name for name in wanted or () if name not in found["sections"]]:
            raise Rejected("sections", f"report {number} has no section {', '.join(name[:60] for name in unknown[:5])}; it has {', '.join(found['sections'])}")
    except Rejected:
        reports.note(refused=number, sections=wanted)
        raise
    names = None if wanted is None else [name for name in found["sections"] if name in wanted]
    content = found["content"] if names is None else cut(found["content"], [path for name in names for path in found["sections"][name]])
    reports.note(read=number, sections=names, characters=size(content))
    return Reply(result={"report": number, "tool": found["tool"], "sections": "all" if names is None else names, "content": content})


def for_the_owner(inst, run_id: str) -> dict | None:
    """What the session's summary says of its reports, or None where it was given none."""
    lines = Reports(inst, run_id).log()
    given, read = [line for line in lines if "given" in line], [line for line in lines if "read" in line]
    if not given:
        return None
    tools = {line["given"]: line["tool"] for line in given}
    opened: dict[str, dict] = {}
    for line in read:
        one = opened.setdefault(line["read"], {"tool": tools.get(line["read"]), "times": 0, "sections": []})
        one["times"] += 1
        one["sections"] += [name for name in line["sections"] or ["all"] if name not in one["sections"]]
    return {"given": len(given), "opened": len(opened), "refused": sum("refused" in line for line in lines), "what_was_opened": opened,
            "characters_in_summaries": sum(line["summary_characters"] for line in given),
            "characters_in_reports_opened": sum(line["characters"] for line in read),
            "characters_in_full_results": sum(line["characters"] for line in given)}
