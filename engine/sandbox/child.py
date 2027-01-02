"""Entry point of the process that runs submitted code.

    python -P -s -B -c <bootstrap> <package parent> <module> <job directory> <status fd>

The bootstrap (in the runner) blocks pyarrow, puts this package on the path and calls `main`.

Order of work:

1. Load everything while still trusted: the job description, the submitted code as text, the
   input tables, numpy and pandas and the modules submitted code may import.
2. Lock the process down (see `lockdown`). If any layer fails, report it and exit: the
   submitted code is never run. After this the process can read the Python runtime and read and
   write its output directory, and nothing else: not even the job's own input directory, which
   step 1 has finished with.
3. Tell the parent which layers are active through the status descriptor, then close it. From
   here on nothing this process writes is trusted by the parent.
4. Run the submitted code and write its result into the output directory as `result.json`
   plus `.npy` arrays.

A strategy (entry `strategy`) differs in two ways. In step 1 it is given only the history up to
its first decision bar, and it keeps two pipe descriptors open. In step 4 it does not return one
result: it answers one request per bar over those pipes (see `strategy`), and it has no
writable directory at all.

The process must have exactly one thread when it locks down, because Landlock, seccomp,
`no_new_privs` and capabilities apply to the calling thread and the threads it starts later.
That is why pyarrow is kept out of this process (importing it starts a background thread) and
why the input tables arrive as plain numpy files.
"""
from __future__ import annotations

import json
import math
import os
import sys
import sysconfig
import traceback

SUBMITTED = "<submitted>"
MAX_MESSAGE = 300
MAX_RESULT_BYTES = 64 * 1024             # what the parent reads of result.json (engine/runner.py)
ENTRIES = ("signal", "explore", "chart", "probe", "strategy", "stock_group")
READS_LATER = ("explore", "chart")       # the entries whose code is given `study`, which reads what came later


def _status(fd: int, report: dict) -> None:
    try:
        os.write(fd, (json.dumps(report) + "\n").encode())
    finally:
        os.close(fd)


def _written(result: dict, account: dict | None) -> str:
    """The result as the parent reads it, with as much of the account of what the code read as there is room for: the
    account may never cost a result. `cut` says that some of it is missing."""
    if account is None:
        return json.dumps(result, allow_nan=False)
    text, keep = json.dumps(dict(result, looked=account), allow_nan=False), max(len(account["funds"]), len(account["outcomes"]))
    while len(text) > MAX_RESULT_BYTES and keep:
        keep //= 2
        part = dict(account, funds=dict(list(account["funds"].items())[:keep]), outcomes=account["outcomes"][:keep], cut=True)
        text = json.dumps(dict(result, looked=part), allow_nan=False)
    return text if len(text) <= MAX_RESULT_BYTES else json.dumps(result, allow_nan=False)


def _runtime_dirs() -> list[str]:
    paths = sysconfig.get_paths()
    wanted = [paths.get(k) for k in ("stdlib", "platstdlib", "purelib", "platlib")]
    wanted.append(os.path.dirname(os.path.abspath(__file__)))
    out: list[str] = []
    for p in wanted:
        if p and os.path.isdir(p):
            p = os.path.realpath(p)
            if p not in out:
                out.append(p)
    return out


def _table(input_dir: str, name: str) -> dict:
    import numpy as np

    with np.load(os.path.join(input_dir, name + ".npz"), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _load_market(input_dir: str, job: dict):
    from .fills import DEFAULT_PLACEMENT_BARS
    from .market import FIELDS, market_from_columns

    ids = list(job.get("signals") or [])
    signals = {}
    if ids:
        stored = _table(input_dir, "signals")
        signals = {sid: stored[f"signal_{i}"] for i, sid in enumerate(ids)}
    clock = _table(input_dir, "clock") if job.get("interval") == "5m" else None
    names = list(job.get("series") or [])
    series = _table(input_dir, "series") if names else None
    market = market_from_columns(list(job["symbols"]), bool(job["calendar"]), job["store_kind"],
                                 _table(input_dir, "bars"), _table(input_dir, "splits"), _table(input_dir, "dividends"),
                                 signals, clock, series, names, job.get("placement_bars", DEFAULT_PLACEMENT_BARS))
    if job["entry"] in READS_LATER:
        market.offered = frozenset(job["offered"])
    # every field is worked out here, before the limits: a job's memory limit is for its own code. In this
    # order (a price beside the same price as traded) each column of the bars is soon let go.
    for field in sorted(FIELDS, key=lambda f: f.removeprefix("raw_")):
        market.arrays[field]
    return market


def _load_book(input_dir: str, job: dict):
    """A strategy's history up to its first decision bar, exactly as the parent cut it."""
    from .market import CLOCK_FIELDS, FIELDS
    from .strategy import Book

    stored = _table(input_dir, "history")
    ids = list(job.get("signals") or [])
    clock = {f: stored[f"clock_{f}"] for f in CLOCK_FIELDS} if job.get("interval") == "5m" else None
    return Book(list(job["symbols"]), bool(job["calendar"]), job["store_kind"], stored["keys"],
                {f: stored[f"field_{f}"] for f in FIELDS}, {sid: stored[f"signal_{i}"] for i, sid in enumerate(ids)},
                clock=clock)


def _close_other_fds(keep: set[int]) -> None:
    low = 3
    for fd in sorted(keep):
        if fd >= low:
            os.closerange(low, fd)
            low = fd + 1
    os.closerange(low, 1 << 20)


def _warm_up() -> None:
    """Import and exercise what submitted code is likely to use, so that nothing needs a
    shared library from outside the allowed directories after the lockdown."""
    import bisect, collections, datetime, decimal, fractions, functools, heapq, itertools  # noqa: E401,F401
    import numbers, operator, random, re, statistics  # noqa: E401,F401

    import numpy as np
    import pandas as pd

    s = pd.Series(np.arange(12.0))
    s.rolling(3).mean(), s.rolling(3).std(), s.rolling(3).corr(s), s.ewm(span=3).mean()
    s.rank(), s.quantile(0.5), s.shift(1), s.diff(), s.cumsum(), s.expanding().mean()
    frame = pd.DataFrame({"a": s, "b": s * 2.0})
    frame.corr(), frame.corr(method="spearman"), frame.describe(), str(frame)
    pd.qcut(s, 4, labels=False), pd.concat([s, s], axis=1)
    np.linalg.lstsq(frame.to_numpy(), s.to_numpy(), rcond=None)
    np.linalg.solve(np.eye(2), np.ones((2, 1)))
    np.random.default_rng(0).normal(size=3)
    # what code on five-minute bars reaches for: a time index, its parts, grouping by session
    t = pd.Series(np.arange(12.0), index=pd.date_range("2000-01-03 09:35", periods=12, freq="5min"))
    t.index.time, t.index.normalize(), t.index.hour, t.index.minute, t.resample("1h").last()
    t.groupby(t.index.normalize()).cumsum(), t.groupby(t.index.date).transform("first"), str(t)


# ---------- turning what the submitted function returned into files ----------

def _aligned(obj, data, what: str):
    import numpy as np
    import pandas as pd

    days = data.days
    if isinstance(obj, pd.DataFrame) and obj.shape[1] == 1:
        obj = obj.iloc[:, 0]
    if isinstance(obj, pd.Series):
        if not obj.index.equals(days):
            if not obj.index.is_unique:
                raise ValueError(f"{what}: the Series has repeated labels in its index")
            try:
                unknown = len(obj.index.difference(days))
            except Exception:
                unknown = len(obj.index)
            if unknown:
                unit = "bar ends" if getattr(data, "interval", None) == "5m" else "days"
                raise ValueError(f"{what}: the Series must be indexed by data.days; {unknown} of its labels are not {unit}")
            obj = obj.reindex(days)
        try:
            return obj.to_numpy(dtype=np.float64, na_value=np.nan)
        except (TypeError, ValueError):
            raise TypeError(f"{what}: the values must be numbers") from None
    if isinstance(obj, np.ndarray) and obj.ndim == 1 and len(obj) == len(days):
        try:
            return obj.astype(np.float64)
        except (TypeError, ValueError):
            raise TypeError(f"{what}: the values must be numbers") from None
    raise TypeError(f"{what} must be a pandas Series indexed by data.days, with one value per bar")


def _group(obj, data, funds: list[str]):
    """The values of a signal that ranks a group: one column per fund, in the order of `funds`."""
    import numpy as np
    import pandas as pd

    if not isinstance(obj, pd.DataFrame):
        raise TypeError("signal(data) must return a DataFrame indexed by data.days with one column per fund of "
                        "outcome.symbols, since the outcome is a group's")
    names = list(obj.columns)
    if len(names) != len(funds) or set(names) != set(funds):
        missing = [f for f in funds if f not in names]
        raise ValueError("signal(data): the DataFrame must have exactly one column per fund of outcome.symbols"
                         + (f"; missing: {', '.join(missing[:10])}" if missing else ""))
    return np.column_stack([_aligned(obj[f], data, f"signal(data), column {f}") for f in funds])


def _number(v):
    f = float(v)
    return f if math.isfinite(f) else None


def _text(v, limit: int) -> str:
    return str(v)[:limit]


def _result_signal(out, data, job) -> dict:
    import numpy as np

    extras = {}
    if isinstance(out, tuple):
        if len(out) != 2:
            raise TypeError("signal(data) must return a Series, or a pair: the Series and a dict of named numbers"
                            if not job.get("group") else "signal(data) must return a DataFrame, or a pair: the "
                            "DataFrame and a dict of named numbers")
        out, extras = out
    if extras is None:
        extras = {}
    if not isinstance(extras, dict):
        raise TypeError("the free-form result must be a dict of named numbers")
    funds = job.get("group")
    values = _group(out, data, funds) if funds else _aligned(out, data, "signal(data)")
    clean = {}
    for k, v in extras.items():
        name = _text(k, int(job["max_text"]))
        try:
            clean[name] = _number(v)
        except (TypeError, ValueError):
            raise TypeError(f"free-form value {name!r} is not a number") from None
    np.save("signal.npy", values, allow_pickle=False)
    return {"arrays": {"signal": "signal.npy"}, "extras": clean}


def _result_table(out, data, job) -> dict:
    from .study import _left_out
    from .tables import readable

    doc, missing = readable(out, data, job), _left_out()
    return {**doc, "left_out": missing[:int(job["max_left_out"])]} if missing else doc


def _result_chart(out, data, job) -> dict:
    import numpy as np
    import pandas as pd

    if isinstance(out, pd.Series):
        out = {out.name if out.name is not None else "series": out}
    elif isinstance(out, pd.DataFrame):
        out = {c: out[c] for c in out.columns}
    if not isinstance(out, dict) or not out:
        raise TypeError("chart(data) must return named Series: a dict of name to Series, or a DataFrame")
    if len(out) > int(job["max_series"]):
        raise ValueError(f"a chart shows at most {job['max_series']} series; {len(out)} were returned")
    names, arrays = [], {}
    for i, (name, series) in enumerate(out.items()):
        label = _text(name, int(job["max_text"]))
        file = f"series_{i}.npy"
        np.save(file, _aligned(series, data, f"chart series {label!r}"), allow_pickle=False)
        names.append(label)
        arrays[f"series_{i}"] = file
    return {"arrays": arrays, "names": names}


def _result_probe(out, data, job) -> dict:
    return {"value": json.loads(json.dumps(out, allow_nan=False))}


_RESULTS = {"signal": _result_signal, "explore": _result_table, "chart": _result_chart, "probe": _result_probe}


def _line_in_submitted(exc: BaseException):
    line = None
    for frame in traceback.extract_tb(exc.__traceback__):
        if frame.filename == SUBMITTED:
            line = frame.lineno
    if isinstance(exc, SyntaxError) and exc.filename == SUBMITTED:
        line = exc.lineno
    return line


def _run(code: str, job: dict, data) -> dict:
    import numpy as np
    import pandas as pd

    from . import ta, tables

    entry = job["entry"]
    try:
        namespace = {"__name__": "submitted", "np": np, "pd": pd, "math": math, "ta": ta}
        if entry in READS_LATER:
            from . import study

            namespace["study"] = study
        exec(compile(code, SUBMITTED, "exec"), namespace)
        fn = namespace.get(entry)
        if not callable(fn):
            raise NameError(f"the code must define a function named {entry}(data)")
        payload = _RESULTS[entry](fn(data), data, job)
        payload["ok"] = True
        return payload
    except BaseException as e:  # noqa: BLE001 - every failure of submitted code is reported, none escapes
        out_of_memory = isinstance(e, MemoryError)
        message = "the memory limit was reached" if out_of_memory else str(e)
        if isinstance(e, KeyError) and entry in READS_LATER:
            message += tables.what_it_has(e, SUBMITTED)
        return {"ok": False, "error": {"type": "MemoryError" if out_of_memory else type(e).__name__,
                                       "message": message[:MAX_MESSAGE], "line": _line_in_submitted(e)}}


def _asked_for(names: list[str]) -> dict:
    """The answer of a job whose code asked for series it had not been given: which, and no result, since
    made-up numbers stood in for them (`MarketData.not_given`)."""
    return {"ok": False, "asked": names, "error": {"type": "KeyError", "line": None, "message": (
        f"series {names[0]!r} was not given to this code; write its name out in full in the code")}}


def main(job_dir: str, status_fd: int) -> int:
    sys.dont_write_bytecode = True
    input_dir = os.path.join(job_dir, "input")
    output_dir = os.path.join(job_dir, "output")
    try:
        with open(os.path.join(input_dir, "job.json")) as fh:
            job = json.load(fh)
        if job.get("entry") not in ENTRIES:
            raise ValueError("unknown entry point")
        with open(os.path.join(input_dir, "code.py")) as fh:
            code = fh.read()
        strategy = job["entry"] == "strategy"
        keep = {status_fd}
        if strategy:
            book = _load_book(input_dir, job)
            bars = book.n
            request_fd, reply_fd = int(job["request_fd"]), int(job["reply_fd"])
            keep |= {request_fd, reply_fd}
        elif job["entry"] == "stock_group":
            from .stock_groups import compute

            panels = [_table(input_dir, f"stocks_{i}") for i in range(len(job["blocks"]))]
            bars = job["bars"]
        else:
            market = _load_market(input_dir, job)
            data = market.view()
            bars = len(market)
        _warm_up()
        os.chdir(output_dir)
        os.umask(0o022)
        _close_other_fds(keep)
    except BaseException as e:  # noqa: BLE001
        _status(status_fd, {"ok": False, "stage": "load", "error": f"{type(e).__name__}: {e}"[:MAX_MESSAGE]})
        return 3

    from . import lockdown

    limits = job["limits"]
    try:
        report = lockdown.lock_down(
            # nothing is read-only: the job's input was loaded above and is not needed again, so
            # the submitted code gets no access to it (the code, the job settings, the raw tables).
            # A strategy writes nothing at all: its decisions go back over the pipe.
            read_execute=_runtime_dirs(), read_only=[], read_write=[] if strategy else [output_dir],
            cpu_seconds=int(limits["cpu_seconds"]), memory_bytes=int(limits["memory_mb"]) * 1024 * 1024,
            file_bytes=int(limits["file_size_mb"]) * 1024 * 1024, open_files=int(limits["open_files"]),
        )
    except BaseException as e:  # noqa: BLE001
        _status(status_fd, {"ok": False, "stage": "lockdown", "error": f"{type(e).__name__}: {e}"[:MAX_MESSAGE]})
        return 3
    report.update(ok=True, bars=bars, python=sys.version.split()[0])
    _status(status_fd, report)

    if strategy:
        from .strategy import serve

        return serve(code, job, book, request_fd, reply_fd)
    account = None
    if job["entry"] == "stock_group":
        import numpy as np

        try:
            made = compute(code, job, panels)
            files = {f"scores_{i}": table for i, table in enumerate(made)} if isinstance(made, list) else {"daily": made}
            for name, array in files.items():
                np.save(f"{name}.npy", array, allow_pickle=False)
            result = {"ok": True}
        except BaseException:
            result = {"ok": False, "error": {"type": "StockGroupError", "line": None,
                                              "message": "the stock functions could not be evaluated"}}
    else:
        result = _run(code, job, data)
        if market.asked:
            result = _asked_for(market.asked)
        elif job["entry"] in READS_LATER:
            result["read"] = sorted(market.read)
        account = market.account()
    try:
        text = _written(result, account)
    except (TypeError, ValueError) as e:
        text = json.dumps({"ok": False, "error": {"type": type(e).__name__, "message": str(e)[:MAX_MESSAGE], "line": None}})
    with open("result.json", "w") as fh:
        fh.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], int(sys.argv[2])))
