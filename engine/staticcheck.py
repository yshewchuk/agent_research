"""The static check on submitted code, applied before anything runs.

It rejects:

- code that does not parse;
- imports outside the allow-list (numpy, pandas, math, statistics, itertools, functools,
  collections), and the usual ways round an import check: `__import__`, `eval`, `exec`, `open`
  and their relatives, and attributes whose names begin with an underscore;
- the name `study` in code that is not for `explore` or `chart`: that library reads what came after
  each bar, which a signal or a strategy cannot know;
- fixed dates, which let a rule be shaped around remembered events:
    * a string that looks like a calendar date, a year and month, a quarter or a year;
    * `date`, `datetime`, `Timestamp`, `to_datetime` and similar called with a constant;
    * a comparison that involves `.year` and a constant, or `.year.isin(...)` with constants;
    * in a store whose days are numbers, any whole-number literal inside the store's own
      range of day numbers.

The check is a matter of hygiene and of honest counting, not the security boundary: that is
the runner's lockdown, which holds whatever the code does.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass

ALLOWED_IMPORTS = ("numpy", "pandas", "math", "statistics", "itertools", "functools", "collections")

FORBIDDEN_NAMES = {
    "__import__", "eval", "exec", "compile", "open", "input", "breakpoint", "globals", "locals", "vars",
    "getattr", "setattr", "delattr",
}

READABLE_PRIVATE = {"__name__"}      # underscore attributes that may be read (never set)

DATE_CALLS = {
    "date", "datetime", "Timestamp", "to_datetime", "Period", "PeriodIndex", "DatetimeIndex", "datetime64",
    "date_range", "period_range", "bdate_range", "fromisoformat", "strptime", "fromordinal", "fromtimestamp",
    "fromisocalendar", "DateOffset",
}

_MONTHS = (r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|"
           r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?")
_YEAR = r"(?:19|20)\d{2}"
_MM = r"(?:0?[1-9]|1[0-2])"
_DD = r"(?:0?[1-9]|[12]\d|3[01])"
_DATE_PATTERNS = [re.compile(p, re.IGNORECASE) for p in (
    rf"(?<!\d){_YEAR}[-/.]{_MM}(?:[-/.]{_DD})?(?!\d)",          # 2020-03-15, 2020/03, 2020.3.15
    rf"(?<!\d){_DD}[-/.]{_MM}[-/.]{_YEAR}(?!\d)",               # 15/03/2020
    rf"(?<!\d){_MM}[-/.]{_DD}[-/.]{_YEAR}(?!\d)",               # 03/15/2020
    rf"(?<!\d){_MM}[-/]{_YEAR}(?!\d)",                          # 03/2020
    rf"(?<!\d){_YEAR}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?!\d)",   # 20200315
    rf"(?<![a-z])(?:{_MONTHS})\.?,?\s+(?:{_DD}(?:st|nd|rd|th)?,?\s+)?{_YEAR}(?!\d)",   # March 2020, Mar 15, 2020
    rf"(?<!\d){_DD}(?:st|nd|rd|th)?\s+(?:{_MONTHS})\.?,?\s+{_YEAR}(?!\d)",            # 15 March 2020
    rf"(?<!\d){_YEAR}\s*(?:-\s*)?(?:{_MONTHS})(?![a-z])",           # 2020 March, 2020-Mar
    rf"(?<!\d){_YEAR}\s*(?:-\s*)?[qh][1-4](?!\d)",                  # 2020Q1, 2020-H2
    rf"(?<![a-z0-9])[qh][1-4]\s*(?:-\s*)?{_YEAR}(?!\d)",            # Q1 2020
)]
_YEAR_ONLY = re.compile(rf"\s*{_YEAR}s?\s*")
_YEAR_MONTH_ONLY = re.compile(rf"\s*{_YEAR}(?:0[1-9]|1[0-2])\s*")


@dataclass(frozen=True)
class Problem:
    line: int | None
    rule: str       # "syntax" | "import" | "restricted" | "fixed_date" | "reads_later"
    message: str

    def as_dict(self) -> dict:
        return {"line": self.line, "rule": self.rule, "message": self.message}


def looks_like_date(text: str) -> bool:
    if _YEAR_ONLY.fullmatch(text) or _YEAR_MONTH_ONLY.fullmatch(text):
        return True
    return any(p.search(text) for p in _DATE_PATTERNS)


def _whole_number_in(v, day_range: tuple[int, int]) -> bool:
    if isinstance(v, bool):
        return False
    if isinstance(v, int):
        return day_range[0] <= v <= day_range[1]
    if isinstance(v, float):
        return abs(v) < 1e15 and v.is_integer() and day_range[0] <= int(v) <= day_range[1]
    return False


def _aliases(tree: ast.AST) -> dict[str, str]:
    """Other names the code gives to things: {name used in the code: original name}.

    `from pandas import Timestamp as TS` makes TS a name for Timestamp, and so does
    `TS = pd.Timestamp`. Without this a date constructor could be called under another name.
    """
    found: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.asname:
                    found[alias.asname] = alias.name
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            value = node.value
            original = value.id if isinstance(value, ast.Name) else value.attr if isinstance(value, ast.Attribute) else None
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if original:
                for target in targets:
                    if isinstance(target, ast.Name) and target.id != original:
                        found[target.id] = original
    # a name for a name for a constructor: follow the chain, but not round a loop
    resolved = {}
    for name in found:
        seen, current = {name}, found[name]
        while current in found and current not in seen:
            seen.add(current)
            current = found[current]
        resolved[name] = current
    return resolved


def _call_name(node: ast.Call, aliases: dict[str, str] | None = None) -> str | None:
    """The name a call is made by: the last part of `a.b.c(...)`, with aliases resolved."""
    f = node.func
    if isinstance(f, ast.Name):
        return (aliases or {}).get(f.id, f.id)
    if isinstance(f, ast.Attribute):
        return f.attr
    return None


def _is_constant_number(node: ast.AST) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand
    return isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool)


def _has_constant(node: ast.AST) -> bool:
    return any(isinstance(n, ast.Constant) and isinstance(n.value, (int, float, str))
               and not isinstance(n.value, bool) for n in ast.walk(node))


def _mentions_year(node: ast.AST) -> bool:
    return any(isinstance(n, ast.Attribute) and n.attr == "year" for n in ast.walk(node))


def _names_given(tree: ast.AST) -> set[str | None]:
    """Every name the code itself gives to something: assigned, imported, defined, caught, matched or
    an argument."""
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            found.add(node.id)
        elif isinstance(node, ast.arg):
            found.add(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.ExceptHandler, ast.MatchAs,
                               ast.MatchStar)):
            found.add(node.name)
        elif isinstance(node, ast.MatchMapping):
            found.add(node.rest)
        elif isinstance(node, ast.alias):
            found.add(node.asname or node.name.split(".")[0])
    return found


def check_code(code: str, day_range: tuple[int, int] | None = None, reads_later: bool = False) -> list[Problem]:
    """Problems found in submitted code, in line order. An empty list means it may run.

    day_range: (first_day, last_day) of a store whose days are numbers; None for calendar dates.
    reads_later: the code is for explore or chart, which are given `study`. Anywhere else the name
    is refused, unless the code gives it to something of its own.
    """
    if not isinstance(code, str) or not code.strip():
        return [Problem(None, "syntax", "no code was submitted")]
    try:
        tree = ast.parse(code, filename="<submitted>")
    except SyntaxError as e:
        return [Problem(e.lineno, "syntax", f"line {e.lineno}: the code does not parse: {e.msg}")]
    except (ValueError, RecursionError, MemoryError) as e:
        return [Problem(None, "syntax", f"the code does not parse: {type(e).__name__}")]

    found: list[Problem] = []

    def add(node: ast.AST, rule: str, text: str) -> None:
        line = getattr(node, "lineno", None)
        found.append(Problem(line, rule, f"line {line}: {text}"))

    allowed = ", ".join(ALLOWED_IMPORTS)
    aliases = _aliases(tree)
    no_study = not reads_later and "study" not in _names_given(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    add(node, "import", f"import of '{alias.name}' is not allowed; only these may be imported: {allowed}")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level or module.split(".")[0] not in ALLOWED_IMPORTS:
                add(node, "import", f"import from '{'.' * node.level}{module}' is not allowed; "
                                    f"only these may be imported: {allowed}")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES or (node.id.startswith("__") and node.id.endswith("__")):
                add(node, "restricted", f"'{node.id}' may not be used in submitted code")
            elif no_study and node.id == "study":
                add(node, "reads_later", "'study' works in explore and chart only: it reads what came after each bar, "
                                         "which a signal or a strategy cannot know. Use ta and data here")
        elif isinstance(node, ast.Attribute):
            # one exception: reading `__name__`, as in `type(e).__name__`. It is a plain string
            # and leads nowhere. Setting or deleting it stays refused, like every other such name.
            readable = node.attr in READABLE_PRIVATE and isinstance(node.ctx, ast.Load)
            if node.attr.startswith("_") and not readable:
                add(node, "restricted", f"attribute '{node.attr}' may not be used: names that begin with an underscore are private")
        elif isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, str) and looks_like_date(v):
                shown = v if len(v) <= 30 else v[:27] + "..."
                add(node, "fixed_date", f"the text {shown!r} names a fixed date or period; code may not refer to specific dates")
            elif isinstance(v, bytes) and looks_like_date(v.decode("latin-1")):
                add(node, "fixed_date", "a bytes literal names a fixed date or period; code may not refer to specific dates")
            elif day_range is not None and _whole_number_in(v, day_range):
                add(node, "fixed_date", f"the number {v} lies inside this store's range of day numbers; "
                                        "code may not refer to specific days")
        elif isinstance(node, ast.Call):
            name = _call_name(node, aliases)
            if name in DATE_CALLS:
                args = list(node.args) + [k.value for k in node.keywords]
                if any(isinstance(a, ast.Constant) or _is_constant_number(a) for a in args):
                    add(node, "fixed_date", f"'{name}' is called with a constant, which names a fixed date; "
                                            "code may not refer to specific dates")
            elif name == "isin" and isinstance(node.func, ast.Attribute) and _mentions_year(node.func.value) \
                    and any(_has_constant(a) for a in [*node.args, *(k.value for k in node.keywords)]):
                add(node, "fixed_date", "'.year' is tested against constants, which names fixed years; "
                                        "code may not refer to specific dates")
        elif isinstance(node, ast.Compare):
            sides = [node.left, *node.comparators]
            if any(_mentions_year(s) for s in sides) and any(_has_constant(s) for s in sides):
                add(node, "fixed_date", "'.year' is compared with a constant, which names a fixed year; "
                                        "code may not refer to specific dates")
    found.sort(key=lambda p: (p.line if p.line is not None else 0, p.rule))
    return found


def rejection_message(problems: list[Problem]) -> str:
    shown = "; ".join(p.message for p in problems[:5])
    more = f"; and {len(problems) - 5} more" if len(problems) > 5 else ""
    return f"rejected by the static check: {shown}{more}"
