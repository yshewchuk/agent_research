"""Runs: one assignment for one role, with one capped working copy that lives as long as the run.

`start_run` writes the run record and materialises the working copy (bars, splits and
dividends, with the cap applied; for the real store, only the funds of the instance's own
universe). The cap is not chosen by the caller: for the real store it is `cap_date` in
config/data.yaml, and for a disguised or noise store it is `cap_day` in the store's own
`store.json`. `end_run` deletes the working copy and closes the record.
"""
from __future__ import annotations

import hashlib
import json
import secrets
import shutil
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import yaml

from . import __version__, measure
from .cache import Cache
from .config import ConfigError, Instance
from .curated import schema_for
from .ledger import Ledger, now_utc
from .lookahead import DEFAULT_BANDS, DEFAULT_REGISTRATION_BANDS
from .outcomes import DEFAULT_MAX_HORIZON
from .runner import JobData, Runner, RunnerConfig
from .sandbox.market import MarketData
from .storage import Storage
from .util import parse_date
from .workingcopy import DEFAULT_DATASETS, STORE_ROOTS, build_working_copy

ROLES = ("finder",)
MAX_ASSIGNMENT_BYTES = 100_000
REGISTERED_DIR = "_registered"     # inside the working copy: recomputed values of registered signals
MAX_LOOKAHEAD_BANDS = 200          # each band is one more run of the submitted code


class RunError(Exception):
    pass


DEFAULT_SETTINGS = {
    "max_horizon": DEFAULT_MAX_HORIZON,
    "duplicate_threshold": 0.9,
    "bootstrap_samples": measure.BOOTSTRAP_SAMPLES,
    "bootstrap_seed": measure.BOOTSTRAP_SEED,
    "lookahead_bands": DEFAULT_BANDS,
    "lookahead_bands_at_registration": DEFAULT_REGISTRATION_BANDS,
}


def research_settings(inst: Instance) -> dict:
    """config/research.yaml over the defaults (the file is optional)."""
    f = inst.config_dir / "research.yaml"
    given = (yaml.safe_load(f.read_text()) or {}) if f.is_file() else {}
    if not isinstance(given, dict):
        raise ConfigError(f"{f} must hold a mapping")
    out = dict(DEFAULT_SETTINGS)
    out.update({k: v for k, v in given.items() if k in DEFAULT_SETTINGS and v is not None})
    out["max_horizon"] = int(out["max_horizon"])
    out["bootstrap_samples"] = int(out["bootstrap_samples"])
    out["bootstrap_seed"] = int(out["bootstrap_seed"])
    out["lookahead_bands"] = int(out["lookahead_bands"])
    out["lookahead_bands_at_registration"] = int(out["lookahead_bands_at_registration"])
    out["duplicate_threshold"] = float(out["duplicate_threshold"])
    if out["max_horizon"] < 1 or out["bootstrap_samples"] < 1 or not 0 < out["duplicate_threshold"] <= 1:
        raise ConfigError(f"{f}: max_horizon and bootstrap_samples must be at least 1, duplicate_threshold in (0, 1]")
    for key in ("lookahead_bands", "lookahead_bands_at_registration"):
        if not 1 <= out[key] <= MAX_LOOKAHEAD_BANDS:
            raise ConfigError(f"{f}: {key} must be between 1 and {MAX_LOOKAHEAD_BANDS}")
    return out


def store_cap(inst: Instance, storage: Storage, store: str) -> tuple[date | int, list[int] | None]:
    """The cap for a store, and the store's own range of day numbers when its days are numbers."""
    if store not in STORE_ROOTS:
        raise RunError(f"store must be one of: {', '.join(STORE_ROOTS)}")
    if store == "curated":
        raw = inst.data_settings.get("cap_date")
        if not raw:
            raise ConfigError("cap_date is not set in config/data.yaml")
        return parse_date(raw), None
    key = f"{STORE_ROOTS[store]}/store.json"
    if not storage.exists(key):
        raise RunError(f"the {store} store has no store.json; build it with `research build-calibration --mode {store}`")
    meta = json.loads(storage.get(key))
    try:
        cap, first, last = int(meta["cap_day"]), int(meta["first_day"]), int(meta["last_day"])
    except (KeyError, TypeError, ValueError):
        raise RunError(f"{key} must hold whole numbers cap_day, first_day and last_day") from None
    if not first <= cap <= last:
        raise RunError(f"{key}: cap_day must lie between first_day and last_day")
    return cap, [first, last]


def _cap_text(cap) -> str | int:
    return cap.isoformat() if isinstance(cap, date) else int(cap)


def new_run_id() -> str:
    return f"run-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{secrets.token_hex(3)}"


def start_run(inst: Instance, storage: Storage, role: str, store: str, assignment_file: str | Path | None = None) -> dict:
    if role not in ROLES:
        raise RunError(f"role must be one of: {', '.join(ROLES)}")
    cap, day_range = store_cap(inst, storage, store)
    assignment = None
    if assignment_file is not None:
        f = Path(assignment_file)
        try:
            if not f.is_file() or f.stat().st_size > MAX_ASSIGNMENT_BYTES:
                raise RunError(f"assignment file {f} is missing or larger than {MAX_ASSIGNMENT_BYTES} bytes")
            text = f.read_text(encoding="utf-8")
        except OSError as e:
            raise RunError(f"cannot read the assignment file {f}: {e.strerror or e}") from None
        except UnicodeDecodeError:
            raise RunError(f"cannot read the assignment file {f}: it is not UTF-8 text") from None
        assignment = {"file": f.name, "sha256": hashlib.sha256(text.encode()).hexdigest(), "text": text}
    ledger = Ledger(inst.ledger_dir)
    # the real store may hold more funds than this instance works with (those downloaded for the
    # calibration stores); a run sees the instance's own universe. A disguised store was built
    # from its instance's universe already, under made-up names.
    tickers = inst.all_tickers if store == "curated" else None
    wc = build_working_copy(storage, Cache(inst), cap, store, DEFAULT_DATASETS, tickers)
    try:
        if wc.rows.get("bars_daily", 0) == 0:
            raise RunError(f"the {store} store holds no bars up to its cap")
        record = {
            "id": new_run_id(), "role": role, "store": store,
            "store_kind": "real" if store == "curated" else "disguised",
            "cap": _cap_text(cap), "day_range": day_range, "status": "open", "started": now_utc(), "ended": None,
            "assignment": assignment, "assignment_closed": None, "working_copy": wc.path.name,
            "rows": wc.rows, "engine_version": __version__,
        }
        ledger.write_run(record, f"run {record['id']}: started ({role}, {store})")
    except BaseException:
        Cache.remove(wc.path)
        raise
    return record


def _working_copy_path(inst: Instance, record: dict) -> Path:
    name = str(record.get("working_copy") or "")
    path = (inst.cache_dir / name).resolve()
    if not name.startswith("workingcopy-") or path.parent != inst.cache_dir.resolve():
        raise RunError("the run record does not point at a working copy inside the instance's cache")
    return path


def end_run(inst: Instance, run_id: str) -> dict:
    """Delete the run's working copy and any job directory left behind, and close the record."""
    ledger = Ledger(inst.ledger_dir)
    try:
        record = ledger.read_run(run_id)
    except Exception as e:
        raise RunError(str(e)) from None
    Cache.remove(_working_copy_path(inst, record))
    jobs = RunnerConfig.from_instance(inst).jobs_dir
    if jobs.is_dir():
        for left in jobs.glob(f"job-{run_id}-*"):
            shutil.rmtree(left, ignore_errors=True)
        if jobs.parent == inst.cache_dir and not any(jobs.iterdir()):
            jobs.rmdir()
    if record["status"] != "closed":
        record.update(status="closed", ended=now_utc(), totals=ledger.run_totals(run_id))
        ledger.write_run(record, f"run {run_id}: ended")
    return record


def list_runs(inst: Instance) -> list[dict]:
    return Ledger(inst.ledger_dir).runs()


class SubmittedRunner:
    """The runner, as the tools use it for the code submitted in the current call. It notes on
    the run context that such code has run on data. From that moment the call counts a trial
    whatever happens to it afterwards, because an error message or a rejection can carry
    information about the data out just as a result can."""

    def __init__(self, ctx: "RunContext"):
        self._ctx = ctx

    def run(self, entry: str, code: str, data: JobData, tag: str = "", limits=None):
        result = self._ctx.runner.run(entry, code, data, tag=tag, limits=limits)
        # the runner returns only once the child has locked itself down and begun the code;
        # if the sandbox did not start it raises RunnerError, and nothing is noted
        self._ctx.code_ran = True
        return result


class RunContext:
    """An open run, as the tools see it: its record, its capped data and the runner. One is
    made for each tool call."""

    def __init__(self, inst: Instance, record: dict, ledger: Ledger):
        self.inst, self.record, self.ledger = inst, record, ledger
        self.run_id: str = record["id"]
        self.role: str = record["role"]
        self.store: str = record["store"]
        self.store_kind: str = record["store_kind"]
        self.cap = record["cap"]                      # 'YYYY-MM-DD' or a day number
        self.day_range = tuple(record["day_range"]) if record.get("day_range") else None
        self.settings = research_settings(inst)
        self.runner = Runner(RunnerConfig.from_instance(inst))
        self.submitted = SubmittedRunner(self)        # for code submitted in this call
        self.code_ran = False                         # whether such code has run on data in this call
        self.workdir = _working_copy_path(inst, record)
        self._data: JobData | None = None

    def _table(self, dataset: str) -> pd.DataFrame:
        files = sorted((self.workdir / dataset).glob("*.parquet"))
        if not files:
            return schema_for(dataset, self.day_range is not None).empty_table().to_pandas()
        return pd.concat([pq.read_table(f).to_pandas() for f in files], ignore_index=True)

    @property
    def data(self) -> JobData:
        """The run's capped tables, in the form jobs are given."""
        if self._data is None:
            self._data = JobData.from_frames(self._table("bars_daily"), self._table("splits"),
                                             self._table("dividends"), self.store_kind)
        return self._data

    @property
    def market(self) -> MarketData:
        return self.data.market()

    @property
    def charts_dir(self) -> Path:
        return self.inst.reports_dir / "runs" / self.run_id / "charts"

    @property
    def registered_dir(self) -> Path:
        return self.workdir / REGISTERED_DIR

    @property
    def closed(self) -> bool:
        return bool(self.record.get("assignment_closed"))


def open_run(inst: Instance, run_id: str) -> RunContext:
    ledger = Ledger(inst.ledger_dir)
    try:
        record = ledger.read_run(run_id)
    except Exception as e:
        raise RunError(str(e)) from None
    if record.get("status") != "open":
        raise RunError(f"run {run_id} has ended")
    ctx = RunContext(inst, record, ledger)
    if not ctx.workdir.is_dir():
        raise RunError(f"run {run_id} has no working copy any more; start a new run")
    return ctx
