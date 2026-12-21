"""The static check: syntax, the import allow-list and fixed dates."""
import pytest

from engine.staticcheck import ALLOWED_IMPORTS, check_code, looks_like_date, rejection_message

SOUND = '''
import numpy as np
import pandas as pd
import math, statistics, itertools, functools, collections
from collections import deque
from numpy import log

def signal(data):
    """Stretch of the ratio between two funds over the last 60 bars."""
    ratio = data.series("AAA") / data.series("BBB")
    z = ta.zscore(ratio, 60)
    weekday = data.days.dayofweek if data.store_kind == "real" else None
    return -z, {"mean": float(z.mean()), "width": 60, "pi": math.pi}
'''
DAYS = (41000, 43500)


def rules(code, day_range=None):
    return [(p.rule, p.line) for p in check_code(code, day_range)]


def test_sound_code_passes_in_both_kinds_of_store():
    assert check_code(SOUND) == [] and check_code(SOUND, DAYS) == []
    assert ALLOWED_IMPORTS == ("numpy", "pandas", "math", "statistics", "itertools", "functools", "collections")


def test_syntax_errors_name_the_line():
    p = check_code("def signal(data):\n    return data.series('A') +\n")
    assert [(x.rule, x.line) for x in p] == [("syntax", 2)] and "line 2" in p[0].message
    assert rules("") == [("syntax", None)] and rules("   \n") == [("syntax", None)]


@pytest.mark.parametrize("line", [
    "import os", "import sys", "import socket", "import subprocess", "import os.path", "from os import path",
    "import numpy, os", "from . import x", "from .mod import y", "import ctypes", "import pyarrow",
    "import scipy.stats", "import datetime", "from datetime import date", "import pickle", "import importlib",
])
def test_imports_outside_the_allow_list_are_rejected(line):
    code = f"x = 1\n{line}\ndef signal(data):\n    return data.series('A')\n"
    found = rules(code)
    assert ("import", 2) in found, found
    assert "line 2" in rejection_message(check_code(code)) and "not allowed" in rejection_message(check_code(code))


@pytest.mark.parametrize("line", [
    "m = __import__('os')", "eval('1+1')", "exec('x = 1')", "f = open('/etc/passwd')", "g = globals()",
    "o = pd.io.common.os", "b = ().__class__.__bases__", "c = data._m", "h = getattr(data, 'x')",
    "compile('1', 'f', 'eval')", "v = __builtins__",
])
def test_ways_round_the_import_check_are_rejected(line):
    found = rules(f"def signal(data):\n    {line}\n    return data.series('A')\n")
    assert ("restricted", 2) in found or line.startswith("o = "), found
    if line.startswith("o = "):
        assert found == []           # reaching os through pandas is not caught here; the sandbox stops it


def test_reading_dunder_name_is_the_one_underscore_attribute_allowed():
    """`type(e).__name__` is a common idiom and gives a plain string. Everything else that
    begins with an underscore stays refused, and so does setting or deleting `__name__`."""
    allowed = ("def explore(data):\n    try:\n        return {'v': float(data.series('A').iloc[-1])}\n"
               "    except Exception as e:\n        return {'error': type(e).__name__, 'np': np.__name__}\n")
    assert check_code(allowed) == []
    for line in ("data.__name__ = 'x'", "del data.__name__", "data.__name__ += 'x'", "n = __name__",
                 "q = type(data).__qualname__", "c = data.__class__.__name__", "m = type(data).__module__",
                 "d = data.__dict__", "x = data._name", "y = data.__name", "z = data.name__ and data.__name___"):
        found = rules(f"def signal(data):\n    {line}\n    return data.series('A')\n")
        assert ("restricted", 2) in found, (line, found)


@pytest.mark.parametrize("text", [
    "2020-03-15", "2020/03/15", "2020.3.15", "15/03/2020", "03/15/2020", "2020-03", "2020/3", "03/2020",
    "20200315", "202003", "2020", "1999", "2020s", "March 2020", "mar 2020", "Mar. 15, 2020", "15 March 2020",
    "2020 March", "2020-Mar", "2020Q1", "2020-Q4", "Q1 2020", "2008H2", "during the 2020-03 crash",
    "after 2008-09-15 only", "data.loc['2021-12']",
])
def test_strings_that_name_dates_or_periods_are_recognised(text):
    assert looks_like_date(text), text
    assert ("fixed_date", 2) in rules(f"def signal(data):\n    x = {text!r}\n    return data.series('A')\n")


@pytest.mark.parametrize("text", [
    "close", "raw_close", "AAA", "QWERTY", "20", "252", "0.05", "ratio 1.5", "5-20 bars", "window=60", "3/4",
    "12/20", "top 2000 names", "v1.2.3", "mean", "may", "march", "decision", "100-200", "%Y", "1e-9", "20201",
    "120200315", "q1", "h2", "",
])
def test_ordinary_strings_are_not_taken_for_dates(text):
    assert not looks_like_date(text), text


@pytest.mark.parametrize("line", [
    "d = date(2020, 3, 15)", "d = datetime(2020, 3, 15)", "d = datetime.datetime(2020, 3, 15)",
    "d = pd.Timestamp(2020, 3, 15)", "d = pd.Timestamp(year=2020, month=3, day=1)", "d = pd.to_datetime(1584230400)",
    "d = pd.Timestamp(1584230400, unit='s')", "d = np.datetime64(18336, 'D')", "d = pd.Period(year=2020, freq='Y')",
    "r = pd.date_range(periods=5, freq='D', start=0)", "d = date.fromordinal(737500)",
])
def test_date_constructors_called_with_constants_are_rejected(line):
    assert ("fixed_date", 2) in rules(f"def signal(data):\n    {line}\n    return data.series('A')\n"), line


@pytest.mark.parametrize("head, line", [
    ("from pandas import Timestamp as TS", "cutoff = TS(2020, 3, 15)"),
    ("from pandas import to_datetime as when", "cutoff = when(1584230400)"),
    ("from numpy import datetime64 as d64", "cutoff = d64(18336, 'D')"),
    ("from pandas import Timestamp", "cutoff = Timestamp(2020, 3, 15)"),
    ("TS = pd.Timestamp", "cutoff = TS(2020, 3, 15)"),                      # a name given by assignment
    ("TS = pd.Timestamp\nT2 = TS", "cutoff = T2(year=2020, month=3, day=15)"),
    ("import pandas as p", "cutoff = p.Timestamp(2020, 3, 15)"),
    ("from pandas import Period as P, Timestamp as T", "cutoff = T(2020, 1, 1) if P else None"),
])
def test_date_constructors_under_another_name_are_rejected(head, line):
    code = f"{head}\ndef signal(data):\n    {line}\n    return data.series('A')\n"
    found = check_code(code)
    assert [p.rule for p in found] == ["fixed_date"], (head, line, found)
    assert found[0].line == head.count("\n") + 3 and "names a fixed date" in found[0].message


def test_other_names_that_are_not_date_constructors_stay_allowed():
    code = ("from numpy import log as ln\nfrom pandas import Series as S, Timestamp as TS\nmean = np.mean\n"
            "def signal(data):\n    s = data.series('A')\n    start = TS(s.index[0]) if data.store_kind == 'real' else None\n"
            "    return S(ln(s.to_numpy()) - mean([1, 2, 3]), index=s.index) + ta.sma(s, 5) * 0\n")
    assert check_code(code) == []                    # TS is called with a value from the data, not a constant
    # names that point at each other do not hang the check
    assert check_code("a = b\nb = a\ndef signal(data):\n    return data.series('A') * a(3)\n") == []


@pytest.mark.parametrize("line", [
    "m = s[s.index.year == 2020]", "m = s[2020 <= s.index.year]", "m = s[s.index.year > 2 * 1009]",
    "m = s[(s.index.year - 2000) >= 20]", "m = s[s.index.year.isin([2008, 2020])]", "m = data.now.year != 2022",
    "m = s[s.index.year == '2020']", "m = s[s.index.year.isin(values=[2008, 2020])]",
    "m = s[s.index.year.isin(values=(2008,))]", "m = s[pd.Series(s.index.year, index=s.index).isin(values={2020})]",
])
def test_year_compared_with_a_constant_is_rejected(line):
    assert ("fixed_date", 3) in rules(f"def signal(data):\n    s = data.series('A')\n    {line}\n    return s\n"), line


def test_year_used_without_a_constant_is_allowed():
    code = ("def signal(data):\n    s = data.series('A')\n    y = s.index.year\n"
            "    first = y == y.min()\n    return s.groupby(y).cumsum() * (y != y.shift(1) if False else 1)\n")
    assert check_code(code) == []
    # membership in values that come from the data, positionally or by keyword, is allowed too
    dynamic = ("def signal(data):\n    s = data.series('A')\n    y = s.index.year\n    recent = y.unique()[-3:]\n"
               "    return s.where(y.isin(recent) & y.isin(values=recent))\n")
    assert check_code(dynamic) == []


def test_day_numbers_inside_the_stores_range_are_rejected_only_in_a_day_number_store():
    code = "def signal(data):\n    s = data.series('A')\n    s = s[s.index > 42000]\n    return ta.sma(s, 250) * 40999 + 43501.0\n"
    assert check_code(code) == []                              # a calendar store has no such range
    found = check_code(code, DAYS)
    assert [(p.rule, p.line) for p in found] == [("fixed_date", 3)]
    assert "42000" in found[0].message and "day numbers" in found[0].message
    for literal in ("41000", "43500", "42000.0", "-42000", "4.2e4"):
        assert rules(f"x = {literal}\n", DAYS) == [("fixed_date", 1)], literal
    for literal in ("40999", "43501", "42000.5", "True", "1e400", "42000j"):
        assert rules(f"x = {literal}\n", DAYS) == [], literal


def test_several_problems_are_all_reported_in_line_order():
    code = "import os\nx = '2020-01-01'\ndef signal(data):\n    return eval('1')\n"
    found = check_code(code)
    assert [(p.rule, p.line) for p in found] == [("import", 1), ("fixed_date", 2), ("restricted", 4)]
    msg = rejection_message(found)
    assert msg.startswith("rejected by the static check: line 1:") and "line 2" in msg and "line 4" in msg


def test_known_limits_a_cutoff_by_position_and_seasonality_pass():
    """Recorded on purpose (docs/measurements.md, "Known limits of the checks"). A cut-off by
    position names a fixed day without a date or a day number, and the check does not see it.
    Month and weekday conditions are allowed, because calendar effects are a fair subject."""
    by_position = ("def signal(data):\n    c = data.series('A')\n"
                   "    late = pd.Series(np.arange(len(c)) > 800, index=c.index)\n    return c.where(late)\n")
    assert check_code(by_position) == [] and check_code(by_position, day_range=(5000, 7000)) == []
    seasonal = ("def signal(data):\n    c = data.series('A')\n"
                "    return c.pct_change().where((c.index.month == 1) | (c.index.dayofweek == 0) | (c.index.day <= 3))\n")
    assert check_code(seasonal) == []
    # the same position written as one of this store's day numbers is caught
    assert [p.rule for p in check_code(by_position.replace("800", "5800"), day_range=(5000, 7000))] == ["fixed_date"]


def test_date_patterns_do_not_backtrack_on_long_runs_of_spaces():
    """A year, then a long run of spaces, then something that is not a month or a quarter. A
    pattern with two overlapping optional runs of spaces tries every way of splitting them."""
    import time
    spaces = " " * 20_000
    for text in ("2020" + spaces + "x", "Q1" + spaces + "x", "2020" + spaces + "-" + spaces + "x"):
        started = time.perf_counter()
        assert not looks_like_date(text)
        assert time.perf_counter() - started < 1.0
    # the separators that were accepted still are
    for text in ("2020 March", "2020-Mar", "2020 - mar", "2020Q1", "2020 -Q1", "2020- h2", "Q1 2020", "q3-2021", "H1 - 2019"):
        assert looks_like_date(text), text
    code = "def signal(data):\n    label = " + repr("2020" + spaces + "x") + "\n    return data.series('A')\n"
    started = time.perf_counter()
    assert check_code(code) == []
    assert time.perf_counter() - started < 1.0
