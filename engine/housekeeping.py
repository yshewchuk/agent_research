"""What `research daily` does and says about the room that the instance takes on this machine.

It removes copies and leftovers alone: files of the lake that nobody needs (engine/kept_files.py), working copies that a
stopped machine left behind, and the full results behind the summaries of sessions long over (engine/tools/reports.py). The ledger, all
other reports and the transcripts of sessions are never removed by themselves. They are measured, so that the owner sees what grows.
"""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .cache import KEPT_FILES, Cache, dir_size
from .config import Instance
from .downloads import HOUR, Downloads
from .kept_files import OPEN_FOR
from .ledger import Ledger
from .runner import RunnerConfig
from .storage import Storage
from .tools.reports import clean_up

GB = 1024 ** 3
UNKNOWN = timedelta(hours=24)            # a working copy that no run's record names may be that of a check, which takes minutes
A_DAY = timedelta(hours=20)              # the update runs twice a day, never at the same second
REMEMBER = timedelta(days=7)
FILE = "disk_use.json"
WARN = {"downloads_warn_gb": 5, "disk_free_warn_gb": 50, "disk_growth_warn_gb": 2}


def size_text(size: float) -> str:
    return f"{size / GB:.1f} GB" if abs(size) >= GB / 10 else f"{size / 1024 ** 2:.0f} MB"


def remove_leftovers(inst: Instance) -> int:
    """Remove the working copies and staged files of a machine that stopped, and give their bytes. What belongs to an open run
    stays, however old it is."""
    status = {r.get("working_copy"): r.get("status") for r in Ledger(inst.ledger_dir).runs()}
    removed, old = 0, time.time() - UNKNOWN.total_seconds()
    for path in (*inst.cache_dir.glob("workingcopy-*"), *inst.cache_dir.glob("ledger-copy-*"), *inst.cache_dir.glob("staging/*.part")):
        with contextlib.suppress(OSError):
            newest = max(p.stat().st_mtime for p in (path, *(path.iterdir() if path.is_dir() else ())))
            if status.get(path.name) == "open" or path.name not in status and newest > old:
                continue
            removed += dir_size(path) if path.is_dir() else path.stat().st_size
            Cache.remove(path) if path.is_dir() else path.unlink()
    return removed


def tidy(inst: Instance, storage: Storage, now: datetime) -> str:
    """Clean up, and say what the kept files take and what went since yesterday."""
    left, leftovers = 0, remove_leftovers(inst)
    before = inst.cache_dir / "stock_files"                  # of the stock table alone, which a session on an older engine may still read
    if before.is_dir() and time.time() - before.stat().st_mtime > OPEN_FOR.total_seconds():
        Cache.remove(before)
    if storage.kept is not None:
        left = storage.kept.tidy()
    old = sum(Downloads(inst.reports_dir).since("removed", _yesterday(now)).values())
    return (f"{size_text(left)} of at most {size_text(inst.kept_files_limit_bytes)}; removed {size_text(old)} of them in 24 hours "
            f"and {size_text(leftovers)} of leftovers")


def session_reports(inst: Instance, now: datetime) -> str:
    """Delete the reports that no session will open again, and say what the others take."""
    left, deleted = clean_up(inst, now.timestamp())
    return f"{size_text(left)}; deleted {size_text(deleted)} of sessions that are over and had not used them for {inst.kept_reports_days:g} days"


def downloads(inst: Instance, now: datetime) -> tuple[str, str | None]:
    """What came over the line, and a warning when that was much."""
    counts = Downloads(inst.reports_dir)
    day, month = counts.since("fetched", _yesterday(now)), counts.since("fetched", now.astimezone(timezone.utc).strftime("%Y-%m-01"))
    read, fetched = sum(counts.since("read", _yesterday(now)).values()), sum(day.values())
    most = f" (most by {day.most_common(1)[0][0]}: {size_text(day.most_common(1)[0][1])})" if fetched else ""
    warn = _limit(inst, "downloads_warn_gb")
    return (f"{size_text(fetched)} in 24 hours{most}, {size_text(sum(month.values()))} this month; {size_text(read)} read from this machine's copies",
            f"more than {warn:g} GB downloaded in 24 hours" if fetched > warn * GB else None)


def disk_use(inst: Instance, now: datetime) -> tuple[str, list[str]]:
    """What each part of the instance takes, how much all of it grew since the day before and what is free, with warnings."""
    kept = inst.cache_dir / KEPT_FILES
    parts = {"kept files": dir_size(kept), "other cache": dir_size(inst.cache_dir, kept), "ledger": dir_size(inst.ledger_dir),
             "reports": dir_size(inst.reports_dir)}
    total, free, file, at = sum(parts.values()), shutil.disk_usage(inst.path).free, inst.reports_dir / FILE, now.timestamp()
    try:
        before = {float(t): size for t, size in json.loads(file.read_text()).items() if at - float(t) < REMEMBER.total_seconds()}
    except (OSError, ValueError, AttributeError, TypeError):
        before = {}
    earlier = [t for t in before if at - t >= A_DAY.total_seconds()]
    grown = total - before[max(earlier)] if earlier else None
    with contextlib.suppress(OSError):
        new = file.with_suffix(".part")
        new.write_text(json.dumps({**{str(t): size for t, size in before.items()}, str(at): total}))
        os.replace(new, file)
    warn = []
    if free < (least := _limit(inst, "disk_free_warn_gb")) * GB:
        warn.append(f"less than {least:g} GB free on the disk")
    if grown is not None and grown > (most := _limit(inst, "disk_growth_warn_gb")) * GB:
        warn.append(f"the instance grew by more than {most:g} GB")
    change = "" if grown is None else f", {'+' if grown >= 0 else '-'}{size_text(abs(grown))} since {datetime.fromtimestamp(max(earlier), timezone.utc):%Y-%m-%d}"
    sandboxes, automatic = "", RunnerConfig.from_instance(inst).automatic
    if automatic is not None:                                # outside the instance, and perhaps another's as well
        sandboxes = f"prepared sandboxes {size_text(dir_size(automatic.root))}; "
    return (f"{size_text(total)}{change} ({', '.join(f'{name} {size_text(size)}' for name, size in parts.items())}); "
            f"{sandboxes}{size_text(free)} free"), warn


def _yesterday(now: datetime) -> str:
    return (now.astimezone(timezone.utc) - timedelta(hours=24)).strftime(HOUR)


def _limit(inst: Instance, name: str) -> float:
    value = inst.data_settings.get(name)
    return float(WARN[name] if value is None else value)
