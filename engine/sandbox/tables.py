"""What `explore` returned, as tables an agent can read.

One table comes back as `table`. A dict that holds tables, or dicts with values of their own, comes
back as `tables`: each under its name, names inside names joined with " / ". What fits one table
stays one: named numbers, and columns that share their row labels. Nothing is dropped or blanked
silently: what a cell cannot show is refused with a message that says how to return it, text too long for a
cell ends in an ellipsis, and only NaN, NaT and None are null. Tables too large together share the room, and
the reply says so: those that `study` made keep their strongest rows (study.py, `_left_out`), those of the
code's own their first. Two things are refused instead: more than CUT_UP_TO times the room, and a table to
be cut whose rows are bars. An agent gets summaries, and cutting is no way to read the first bars.
"""
from __future__ import annotations

import datetime
import math

import numpy as np
import pandas as pd

CUT = "\u2026"
MAX_NAME = 120                     # characters in a table's name
CUT_UP_TO = 2                      # times the cells of a reply: tables larger than that together are no summary
FEWEST_BARS = 10                   # fewer rows than this with a day for a label are no stretch of bars
MAX_LABELS = 110                   # characters of a table's labels in an error: two lists fit the message
HOW = ("Return tables by name, such as {'first': table_a, 'second': table_b}: each comes back labelled. For numbers, give "
       "each its own column")
HOLDERS = (pd.DataFrame, pd.Series, pd.Index, dict, list, tuple, set, frozenset, np.ndarray)


def _text(v, limit: int) -> str:
    s = " / ".join(str(p) for p in v) if isinstance(v, tuple) else str(v)
    s = "".join(ch if ch.isprintable() else " " for ch in s)
    return s if len(s) <= limit else s[:limit - 1] + CUT


def _labels(index: pd.Index) -> str:
    """The labels of a table for an error message: names one by one, as many as fit, and only the ends of others."""
    names = list(index.unique())
    if not names:
        return "none"
    if not all(isinstance(v, (str, tuple)) for v in names):
        return f"{_text(names[0], 40)} to {_text(names[-1], 40)}"
    shown, room = [], MAX_LABELS
    for name in names:
        shown.append(_text(name, 40))
        room -= len(shown[-1]) + 2
        if room < 0:
            break
    return ", ".join(shown) + (f" and {len(names) - len(shown)} more" if len(names) > len(shown) else "")


def what_it_has(e: KeyError, submitted: str) -> str:
    """The columns and rows of the table that the code in the file `submitted` looked `e` up in, to end the
    message with; empty when it was no table. pandas names only the label it did not find."""
    here, last = e.__traceback__, None
    while here:
        if here.tb_frame.f_code.co_filename == submitted:
            last = here
        here = here.tb_next
    here = last and last.tb_next
    while here and here.tb_frame.f_globals.get("__name__", "").startswith("pandas."):
        for held in (here.tb_frame.f_locals.get("self"), here.tb_frame.f_locals.get("data")):
            table = held if isinstance(held, (pd.DataFrame, pd.Series)) else getattr(held, "obj", None)     # .loc, a groupby
            if isinstance(table, pd.DataFrame):
                return f". The columns of this table are {_labels(table.columns)}; its rows (read with .loc) are {_labels(table.index)}"
            if isinstance(table, pd.Series):
                return f". The labels of this Series are {_labels(table.index)}"
        here = here.tb_next
    return ""


def _cell(v, limit: int, where: str):
    if v is None or v is pd.NaT or v is pd.NA:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v) if abs(int(v)) < 2 ** 53 else _text(v, limit)      # exact, where a float would round
    if isinstance(v, (float, np.floating)):
        v = float(v)
        return None if math.isnan(v) else v if math.isfinite(v) else str(v)
    if isinstance(v, (pd.Timestamp, np.datetime64, datetime.date)):
        t = pd.Timestamp(v)
        return None if t is pd.NaT else _text(t.date() if t == t.normalize() else t, limit)
    if isinstance(v, HOLDERS):
        flat = isinstance(v, (list, tuple)) and not any(isinstance(x, HOLDERS) for x in v)
        short = "[" + ", ".join(f"{x:.6g}" if isinstance(x, (float, np.floating)) else str(x) for x in v) + "]" if flat else ""
        if flat and len(short) <= limit:
            return short
        raise TypeError(f"{where} holds a {type(v).__name__}, which a cell cannot show. {HOW}")
    return _text(v, limit)


def _join(name: str | None, key) -> str:
    return str(key) if name is None else f"{name} / {key}"


def _same_labels(indexes: list) -> bool:
    return all(i.is_unique and len(i) == len(indexes[0]) and i.isin(indexes[0]).all() for i in indexes)


def _split(out, name: str | None = None) -> list[tuple[str | None, pd.DataFrame]]:
    """The tables in what was returned, in order, each with its name (None for a lone one)."""
    if isinstance(out, pd.DataFrame):
        return [(name, out)]
    if isinstance(out, pd.Series):
        return [(name, out.to_frame(name=out.name if out.name is not None else "value"))]
    if not isinstance(out, HOLDERS):
        return [(name, pd.DataFrame({"value": pd.Series([out], dtype=object)}))]
    if isinstance(out, (list, tuple)) and any(isinstance(v, (pd.DataFrame, pd.Series)) for v in out):
        out = {i: v for i, v in enumerate(out, 1)}
    if not isinstance(out, dict):
        try:
            return [(name, pd.DataFrame(list(out) if isinstance(out, (set, frozenset)) else out))]
        except Exception:
            raise TypeError(f"explore(data) must return a small table: a DataFrame, a Series or a dict. {HOW}") from None
    values = list(out.values())
    single = [not isinstance(v, HOLDERS) for v in values]
    if all(single):
        return [(name, pd.DataFrame({"value": pd.Series(out, dtype=object)}))]
    # columns of one table, when they share their row labels
    columns = [pd.Series(v, dtype=object) if isinstance(v, dict) and not any(isinstance(x, HOLDERS) for x in v.values())
               else v for v in values]
    if all(isinstance(v, pd.Series) for v in columns) and _same_labels([v.index for v in columns]):
        return [(name, pd.DataFrame({k: v.reindex(columns[0].index) for k, v in zip(out, columns)}))]
    if all(isinstance(v, (list, tuple, np.ndarray, pd.Index)) and np.ndim(np.asarray(v, dtype=object)) == 1 for v in values) \
            and len({len(v) for v in values}) == 1:
        return [(name, pd.DataFrame({k: pd.Series(list(v)) for k, v in out.items()}))]
    found = []
    alone = {k: v for (k, v), one in zip(out.items(), single) if one}
    if alone:
        found += _split(alone, _join(name, "values"))
    for (k, v), one in zip(out.items(), single):
        if not one:
            found += _split(v, _join(name, k))
    return found


def _check_summary(table: pd.DataFrame, ends) -> None:
    """Five-minute bars: a table is a summary, never the bars. It can have as many funds as there
    are bars, so look for the bar ends themselves, also after a transpose, a sort or reset_index()."""
    def covers_bars(labels):
        return len(labels) >= len(ends) and ends.isin(labels).all()

    timestamps = (col for _, col in table.items() if pd.api.types.is_datetime64_any_dtype(col))
    if covers_bars(table.index) or covers_bars(table.columns) or any(covers_bars(col) for col in timestamps):
        raise ValueError("summarise the five-minute bars before returning a table, even on a short history")


def _are_bars(table: pd.DataFrame, days, to_the_minute: bool) -> bool:
    """Whether the table has a row, or a column, for most bars of a stretch: then it holds bars and no summary
    of them. Goes by its labels and by each of its columns, in any order, and by dates written as text too."""
    long = 16 if to_the_minute else 10

    def text(v) -> str:
        s = str(v)
        return s[:long] if not isinstance(v, str) or s[long:] in (":00", " 00:00:00") else s

    place = {text(d): k for k, d in enumerate(days)}
    labels = [axis.get_level_values(k) for axis in (table.index, table.columns) for k in range(axis.nlevels)]
    for held in (*labels, *(table.iloc[:, k] for k in range(table.shape[1]))):
        at = {place[t] for t in map(text, held) if t in place}
        if len(at) >= FEWEST_BARS and len(at) > (max(at) - min(at) + 1) / 2:
            return True
    return False


def _in_room(given: list[pd.DataFrame], data, job: dict) -> list[pd.DataFrame]:
    """The tables as the reply shows them: cut where they have too many cells together, or refused."""
    from .study import _fitted, _is_ours

    max_cells, five_minutes = int(job["max_cells"]), job.get("interval") == "5m"
    cells, cut = sum(max(1, r, c, r * c) for r, c in (t.shape for t in given)), given
    if cells > max_cells:
        cut = _fitted(given, max_cells) or (_fitted(given, max_cells, others=True) if cells <= CUT_UP_TO * max_cells else None)
        said = (f"the {len(given)} tables have {cells} cells together" if len(given) > 1 else
                "the table has {} rows x {} columns = {} cells".format(*given[0].shape, cells)) + f"; at most {max_cells} are returned"
        if cut is None:
            raise ValueError(said)
    for whole, table in zip(given, cut):
        if five_minutes:
            _check_summary(whole, data.days)
        if len(table) < len(whole) and not _is_ours(table) and _are_bars(whole, data.days, five_minutes):
            raise ValueError(f"{said}, and one with a row for each bar is not cut. Summarise the bars first")
    return cut


def readable(out, data, job: dict) -> dict:
    """{"table": one} or {"tables": {name: one, ...}}, one being {"columns", "index", "rows"}, and "of", the
    rows it had, when it is a table of the code's own of which only the first are there."""
    from .study import _is_ours

    limit, found, shown = int(job["max_text"]), _split(out), {}
    given = [t for _, t in found]
    for (name, whole), table in zip(found, _in_room(given, data, job)):
        columns = [_text(c, limit) if isinstance(c, tuple) else _cell(c, limit, "a column label") for c in table.columns]
        index = [_text(i, limit) if isinstance(i, tuple) else _cell(i, limit, "a row label") for i in table.index]
        inside = "" if name is None else f" of table {_text(name, limit)!r}"
        rows = [[_cell(v, limit, f"the cell in row {index[i]!r}, column {columns[j]!r}{inside}") for j, v in enumerate(row)]
                for i, row in enumerate(table.itertuples(index=False, name=None))]
        label = None if name is None else _text(name, MAX_NAME)
        if label in shown:
            raise ValueError(f"two tables have the name {label!r}; give each a name of its own")
        shown[label] = {"columns": columns, "index": index, "rows": rows}
        if len(table) < len(whole) and not _is_ours(table):
            shown[label]["of"] = len(whole)
    return {"table": shown[None]} if None in shown else {"tables": shown}
