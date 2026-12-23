"""The static check: syntax, the import allow-list and fixed dates."""
import pytest

from engine.staticcheck import ALLOWED_IMPORTS, check_code, looks_like_date, rejection_message
from engine.tools.common import MAX_CODE_BYTES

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

RECURRING = """
s[s.index.month == 12]
s[(s.index.month == 12) & (s.index.day >= 20)]
s[s.index.strftime('%m-%d') == '12-24']
s[[str(d)[5:10] == '12-24' for d in s.index]]
s.groupby(s.index.year).cumcount() < 3
s.groupby([s.index.year, s.index.month]).cumcount() == 0
pd.Series(s.index.year, index=s.index).diff() != 0
(lambda y: y != y.shift(1))(pd.Series(s.index.year, index=s.index))
y = pd.Series(s.index.year); new = (y - y.shift(1)) == 1
marks = [pd.Timestamp(year=y, month=12, day=24) for y in sorted(set(s.index.year))]
marks = [pd.Timestamp(int(y), 6, 1) for y in np.unique(s.index.year)]
marks = pd.to_datetime([f'{y}-12-24' for y in s.index.year.unique()], format='%Y-%m-%d')
days = pd.to_datetime(s.index, errors='coerce', utc=False)
ends = pd.date_range(s.index[0], s.index[-1], freq='MS')
later = s.index + pd.DateOffset(months=1)
eve = s.index[-1].replace(month=12, day=24)
n = [m == 6 for y, m in zip(s.index.year, s.index.month)]
new = [i > 0 and y != before[i - 1] for before in [list(s.index.year)] for i, y in enumerate(before)]
turn = s.index[-1].year != s.index[-2].year
seen = {}; k = [seen.get(y, 0) for y in s.index.year]
window = ta.sma(s, 2000)
s.index.isocalendar().week == 1
s.index.dayofyear <= 5
s.where((s.index.month * 100 + s.index.day) == 1224)
d = pd.to_datetime(data.clock().get('session'))
d = {'day': data.days}; e = pd.to_datetime(d['day'])
d = {'day': data.days}; e = pd.to_datetime(d.get('day'))
df = pd.DataFrame({'a': s.index}); e = pd.to_datetime(df.max(axis=1))
e = pd.to_datetime(s.round(2))
marks = pd.to_datetime({'year': s.index.year, 'month': 12, 'day': 24})
last = {'y': None}; last['y'] = s.index[-1].year; new = s.index[-2].year != last['y']
s.index.strftime('%Y-%m-%d').str[-2:] == '24'
t = s.index.strftime('%Y-%m-%d'); eve = t.str[5:] == '12-24'
s.index.strftime('%Y-%m-%d').str.endswith('-24')
y = pd.Series(s.index.year); new = y.sub(y.shift(1)) == 1
y = pd.Series(s.index.year); long = y.map(lambda v: (y == v).sum()) > 200
s.index.month.map(lambda v: v % 3) == 0
f = lambda d: d.month == 12; m = [f(d) for d in s.index]
""".strip().splitlines()

ONE_DATE = """
y = 2020; m = s.index.year == y
y = s.index.year; m = y == 2020
y = s.index.year; m = y % 100 == 20
y = s.index.year; m = y - y.min() == 3
y = s.index.year; m = y == y.min() + 3
y = s.index.year; m = y == y[0] + 3
y = s.index.year; m = y == y.unique()[3]
y = s.index.year; m = y == s.index[700].year
y = np.asarray(s.index.year, dtype=float); m = np.equal(y, 1010 * 2)
y = pd.Series(s.index.year); m = y.map({2020: 1}).fillna(0)
y = pd.Series(s.index.year); m = y.eq(1010 * 2)
m = [y in (2020,) for y in s.index.year]
m = [{1010 * 2: 1}.get(y, 0) for y in s.index.year]
m = [d.year == k for d in s.index for k in [1010 * 2]]
m = (s.index.month == 3) & (s.index.year == 1010 * 2)
y = 1010 * 2; d = pd.Timestamp(y, 3, 16)
d = [pd.Timestamp(y, 3, 16) for y in range(2020, 2021)]
d = pd.Timestamp(s.index.year.min() + 3, 3, 16)
d = pd.Timestamp(s.index.year.min(), 3, 16)
d = pd.Timestamp(year=s.index[0].year + 3, month=3, day=16)
d = pd.Timestamp('20' + '20-03-16')
d = pd.Timestamp(f'{2020}-03-16')
d = pd.to_datetime('-'.join(['2020', '03', '16']))
a = '2020-'; d = pd.Timestamp(a + '03-16')
d = pd.to_datetime({'year': [2020], 'month': [3], 'day': [16]})
d = pd.to_datetime(s.index.month, unit='D', origin=18000)
d = pd.date_range('2020', periods=1)
d = s.index[0].replace(year=1010 * 2)
d = s.index + pd.DateOffset(year=1010 * 2)
m = s.index.strftime('%y') == '20'
m = s.index.strftime('%Y%m%d').astype(int) == 20200316
m = [int(str(d)[:4]) % 100 == 20 for d in s.index]
m = [d.toordinal() == 737500 for d in s.index]
f = lambda y: y % 100 == 20; m = pd.Series(s.index.year).map(lambda y: y % 100 == 20)
m = list(map(lambda v: v % 100 == 20, s.index.year))
m = list(filter(lambda v: v % 100 == 20, s.index.year))
m = [v % 100 == 20 for v in map(int, s.index.year)]
m = s.index.map(lambda d: d.year) % 100 == 20
f = lambda d: d.year % 100; m = [f(d) == 20 for d in s.index]
m = s.index.year.astype(str).str[2:] == '20'
m = s.index.year.astype(str).str.endswith('20')
m = [str(d.year)[-2:] == '20' for d in s.index]
m = s.index.strftime('%d-%m-%Y').str[-2:] == '20'
m = s.index.year.mod(100) == 20
m = np.mod(s.index.year, 100) == 20
m = [divmod(d.year, 100)[1] == 20 for d in s.index]
y = s.index.year; m = y.sub(y.min()) == 3
y = s.index.year; m = y == np.add(y.min(), 3)
k = {'year': 1010 * 2}; m = s.index.year == k['year']
k = {'year': 1010 * 2}; m = s.index.year == k.get('year')
t = {1010 * 2: 1}; m = [t[v] for v in s.index.year]
d = pd.to_datetime({'year': s.index.year.min() + 3, 'month': 3, 'day': 16})
d = pd.Timestamp(np.asarray([1010 * 2]).max(), 3, 16)
""".strip().splitlines()


@pytest.mark.parametrize("line", RECURRING)
def test_rules_that_come_round_every_year_are_allowed(line):
    code = f"def signal(data):\n    s = data.series('A')\n    {line}\n    return s\n"
    assert check_code(code) == [], line


@pytest.mark.parametrize("line", ONE_DATE)
def test_a_single_date_or_year_cannot_be_slipped_through(line):
    code = f"def signal(data):\n    s = data.series('A')\n    {line}\n    return s\n"
    found = check_code(code)
    assert ("fixed_date", 3) in [(p.rule, p.line) for p in found], line
    assert all("comes round every year" in p.message or "the text" in p.message for p in found)


def test_a_year_is_followed_into_the_codes_own_functions():
    held = "def crash(y, m=3):\n    return (y {op} 100 == 20) & (m == 3)\ndef signal(data):\n    s = data.series('A')\n    return s.where(crash(s.index.year))\n"
    assert rules(held.replace("{op}", "%")) == [("fixed_date", 2)]
    built = "def when(y):\n    return pd.Timestamp(y, 3, 16)\ndef signal(data):\n    s = data.series('A')\n    return s[s.index > when({y})]\n"
    assert ("fixed_date", 2) in rules(built.replace("{y}", "1010 * 2"))
    assert rules(built.replace("{y}", "data.now.year")) == []


def test_a_year_is_followed_out_of_the_codes_own_functions():
    code = ("def years(s):\n    return pd.Series(s.index.year, index=s.index)\n"
            "def signal(data):\n    s = data.series('A')\n    y = years(s)\n    return s.where({})\n")
    assert rules(code.format("y - y.min() == 3")) == [("fixed_date", 6)]
    assert rules(code.format("y - y.shift(1) == 1")) == []
    parts = ("def parts(d):\n    return d.year, d.month\n"
             "def signal(data):\n    s = data.series('A')\n    return s.where(parts(s.index)[{}] == {})\n")
    assert rules(parts.format(1, 12)) == [] and rules(parts.format(0, "1010 * 2")) == [("fixed_date", 5)]
    # functions that call each other, or themselves, end the search like any others
    assert rules("def f(y):\n    return g(y)\ndef g(y):\n    return f(y) if len(y) else y.year % 100\n"
                 "def signal(data):\n    return f(data.days) == 20\n") == [("fixed_date", 6)]


IN_ONE_CALL = {
    "calls": "abs(" * 150 + "y" + ")" * 150,
    "calls by keyword": "dict(a=" * 150 + "y" + ")" * 150,
    "lists": "[" * 150 + "y" + "]" * 150,
    "a long sum": "+".join(["y"] * 20_000),
    "a long text": "+".join(["'a'"] * 12_000),
    "joined texts": "''.join([" * 90 + "'a', 'b'" + "])" * 90,
    "a chain of methods": "y" + ".abs()" * 7_000,
    "a chain of entries": "y" + "[0]" * 12_000,
    "choices": "1 if y else " * 3_000 + "0",
    "a very long number": "f'{0x" + "f" * 45_000 + "}'",
}
IN_STEPS = {
    "names given to names": [f"a{i} = a{i + 1}" for i in range(2_300)],
    "each name twice the next": [f"a{i} = a{i + 1} + a{i + 1}" for i in range(1_800)],
    "each text four times the last": ["a0 = 'x'", *(f"a{i + 1} = f'{{a{i}}}{{a{i}}}{{a{i}}}' + a{i}" for i in range(1_100))],
    "tables in tables": [f"d{i} = {{'k': d{i + 1}['k']}}" for i in range(1_600)],
    "a table that holds itself": ["d = {'a': 1}", "d = {'a': d['a']}", "d['a'] += d['a']"],
    "a large table read often": ["d = {" + ", ".join(f"{i}: y" for i in range(1_800)) + "}", "x = [" + "d[9999], " * 2_500 + "]"],
}


@pytest.mark.parametrize("name", [*IN_ONE_CALL, *IN_STEPS])
def test_no_code_keeps_the_check_busy(name):
    """The check runs in the engine's own process, where no time limit holds."""
    import time
    lines = IN_STEPS.get(name) or [f"x = {IN_ONE_CALL[name]}"]
    code = "def signal(data):\n    s = data.series('A')\n    y = s.index.year\n" + "".join(f"    {n}\n" for n in lines) + "    return s\n"
    assert len(code) <= MAX_CODE_BYTES
    started = time.process_time()
    check_code(code)
    assert time.process_time() - started < 10             # about a second at most here


def test_a_year_is_still_found_under_deep_nesting():
    code = "def signal(data):\n    y = data.days.year\n    return " + "abs(" * 100 + "y" + ")" * 100 + " % 100 == 20\n"
    assert rules(code) == [("fixed_date", 3)]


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
