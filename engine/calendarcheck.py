"""Does submitted code single out one date or one year? Part of the static check (engine/staticcheck.py).

A rule that comes round every year is allowed: a month, a day of the month, the first days of each
year, a date built for every year in the data. A rule about one particular year or day is not, since
it can only be shaped around something remembered. What tells them apart is the year: where it comes
from, and what it is held against. So each expression is put in one class:

    FIXED      written into the code: numbers, texts, and anything made of those alone
    YEAR       a year (or a whole date as one number) read from the data, at any bar
    FIRST      the earliest year of the data: `.min()`, `[0]`
    COUNTED    a year reached by counting from the first, or by a position: `y.min() + 3`, `y[500]`
    OTHER      everything else. The difference of two years is here: it says how far apart they are

A YEAR held against something FIXED or COUNTED is refused, and so is a date built from a FIXED, FIRST
or COUNTED year. Names are followed through assignments, loops and calls of the code's own functions,
without regard to order. A year counted back from the last bar is let through: in a signal the
look-ahead test catches it, and in a strategy the last bar is the present.

Like the rest of the static check this keeps honest code honest and can be worked around. A cut-off
by position (`np.arange(n) > 800`) names a day too and is not seen (docs/measurements.md, "Known
limits of the checks").
"""
from __future__ import annotations

import ast
from collections.abc import Callable

FIXED, YEAR, FIRST, COUNTED, OTHER = "fixed", "year", "first", "counted", "other"
YEARS = (YEAR, FIRST, COUNTED)

YEAR_FIELDS = {"year", "asi8"}
YEAR_CALLS = {"toordinal", "timestamp", "to_julian_date"}
YEAR_IN_FORMAT = ("%Y", "%y", "%G", "%g", "%C", "%s", "%c", "%x", "%D", "%F")
# a year stays a year through these, as an attribute, a method, or a function of its first argument
SAME = {"values", "array", "str", "dt", "iloc", "iat", "loc", "at", "T",
        "astype", "to_numpy", "to_series", "to_list", "tolist", "item", "copy", "shift", "map", "apply", "transform",
        "ffill", "bfill", "fillna", "where", "mask", "reindex", "unique", "rename", "squeeze", "repeat", "round", "rank",
        "sort_values", "to_frame", "reset_index", "cummax", "max", "last", "zfill", "format",
        "int", "float", "abs", "list", "tuple", "set", "frozenset", "sorted", "reversed", "asarray", "Series",
        "Index", "DataFrame", "floor", "broadcast_to"}
COMPARING = {"isin", "in1d", "eq", "ne", "gt", "ge", "lt", "le", "between", "equals", "searchsorted", "get_loc", "contains",
             "startswith", "match", "fullmatch", "equal", "not_equal", "greater", "greater_equal", "less",
             "less_equal", "array_equal", "digitize", "cut", "isclose", "count", "index", "get", "replace"}
# a call of one of these on fixed values alone gives a fixed value
PURE = {"int", "float", "str", "abs", "round", "sum", "min", "max", "range", "list", "tuple", "set", "frozenset", "sorted",
        "reversed", "dict", "array", "asarray", "arange", "Series", "Index", "join", "format", "replace", "strip", "pow",
        "divmod", "next", "iter", "union", "get", "pop"}

# where a date constructor takes the moment it names: positions, and keywords. What else it takes (a
# format, a unit, a month, a day, a frequency) names no date by itself
MOMENT: dict[str, tuple[tuple[int, ...], tuple[str, ...]]] = {
    **{name: ((0,), ("year", "ts_input")) for name in ("date", "datetime", "Timestamp")},
    **{name: ((0,), ("year", "value", "ordinal", "data")) for name in ("Period", "PeriodIndex", "DatetimeIndex")},
    **{name: ((0, 1), ("start", "end")) for name in ("date_range", "period_range", "bdate_range")},
    "to_datetime": ((0,), ("arg", "origin")), "datetime64": ((0,), ()),
    "DateOffset": ((), ("year",)), "replace": ((), ("year",)),
    **{name: ((0,), ("year", "date_string")) for name in ("fromisoformat", "strptime", "fromordinal", "fromtimestamp",
                                                         "fromisocalendar")},
}
FIRST_ONLY = {"get", "index", "count", "map", "replace"}       # only their first argument is held against anything
LONGEST = 200                 # characters of a text put together from fixed parts


def _name_of(call: ast.Call, aliases: dict[str, str]) -> str | None:
    f = call.func
    if isinstance(f, ast.Name):
        return aliases.get(f.id, f.id)
    return f.attr if isinstance(f, ast.Attribute) else None


def _join(classes) -> str:
    """The class of a name given several values: a year if any is, fixed only if all are."""
    found = set(classes)
    if found & set(YEARS):
        return next(iter(found)) if len(found) == 1 else YEAR
    return FIXED if found == {FIXED} else OTHER


def _whole(node: ast.AST | None) -> int | None:
    """A whole number written out, a minus sign included."""
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        node, sign = node.operand, -1
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return sign * node.value
    return None


class Years:
    """What the names and expressions of one piece of code hold, as far as years go."""

    def __init__(self, tree: ast.AST, aliases: dict[str, str]):
        self.tree, self.aliases = tree, aliases
        self.given: dict[str, list] = {}        # name -> what it is given: expressions, or a class
        self._collect()
        self.names: dict[str, str] = {}
        for _ in range(8):                      # names given to names: until nothing changes
            now = {name: _join(v if isinstance(v, str) else self.of(v) for v in values)
                   for name, values in self.given.items()}
            if now == self.names:
                break
            self.names = now

    # ----- what each name is given -----

    def _give(self, target: ast.AST, value) -> None:
        if isinstance(target, ast.Starred):
            target = target.value
        if isinstance(target, ast.Name):
            self.given.setdefault(target.id, []).append(value)
        elif isinstance(target, (ast.Tuple, ast.List)):
            parts = value.elts if isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) == len(target.elts) else None
            for i, t in enumerate(target.elts):
                self._give(t, parts[i] if parts else OTHER)

    def _give_each(self, target: ast.AST, iterable: ast.AST) -> None:
        """A loop's target: one entry of what is looped over at a time."""
        if isinstance(target, (ast.Tuple, ast.List)) and isinstance(iterable, ast.Call):
            name = _name_of(iterable, self.aliases)
            if name == "enumerate" and iterable.args and len(target.elts) == 2:
                self._give(target.elts[0], OTHER)
                self._give_each(target.elts[1], iterable.args[0])
                return
            if name == "zip" and len(iterable.args) == len(target.elts):
                for t, a in zip(target.elts, iterable.args):
                    self._give_each(t, a)
                return
        self._give(target, iterable)            # an entry of a list of years is a year, of a fixed list fixed

    def _collect(self) -> None:
        functions = {n.name: n for n in ast.walk(self.tree) if isinstance(n, ast.FunctionDef)}
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    self._give(target, node.value)
            elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
                self._give(node.target, node.value)
            elif isinstance(node, ast.AugAssign):
                self._give(node.target, ast.BinOp(node.target, node.op, node.value))
            elif isinstance(node, (ast.For, ast.comprehension)):
                self._give_each(node.target, node.iter)
            elif isinstance(node, ast.arguments):
                positional = [*node.posonlyargs, *node.args]
                for arg, default in [*zip(positional[len(positional) - len(node.defaults):], node.defaults),
                                     *((a, d) for a, d in zip(node.kwonlyargs, node.kw_defaults) if d is not None)]:
                    self.given.setdefault(arg.arg, []).append(default)
                for arg in [*positional, *node.kwonlyargs]:
                    self.given.setdefault(arg.arg, [])
            elif isinstance(node, ast.Call):
                self._pass_on(node, functions)
        for name, values in self.given.items():
            if not values:                      # an argument nothing is seen to be passed to
                values.append(OTHER)

    def _pass_on(self, call: ast.Call, functions: dict) -> None:
        """The arguments of the code's own functions: from their calls, and from `.map` and `.apply`."""
        f = call.func
        own = functions.get(f.id) if isinstance(f, ast.Name) else f if isinstance(f, ast.Lambda) else None
        passed, named = list(call.args), {k.arg: k.value for k in call.keywords if k.arg}
        if own is None and isinstance(f, ast.Attribute) and f.attr in ("map", "apply", "transform") and call.args:
            first = call.args[0]
            own = functions.get(first.id) if isinstance(first, ast.Name) else first if isinstance(first, ast.Lambda) else None
            passed, named = [f.value], {}
        if own is None:
            return
        for arg, value in zip([*own.args.posonlyargs, *own.args.args], passed):
            self.given.setdefault(arg.arg, []).append(value)
        for arg in [*own.args.args, *own.args.kwonlyargs]:
            if arg.arg in named:
                self.given.setdefault(arg.arg, []).append(named[arg.arg])

    # ----- the class of an expression -----

    def of(self, node: ast.AST | None) -> str:
        if node is None or isinstance(node, ast.Constant):
            return FIXED
        if isinstance(node, ast.Name):
            return self.names.get(node.id, OTHER)
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            return _join(self.of(e) for e in node.elts) if node.elts else OTHER
        if isinstance(node, ast.Dict):
            return FIXED if node.keys and all(k is not None and self.of(k) == FIXED for k in node.keys) else OTHER
        if isinstance(node, ast.UnaryOp):
            return OTHER if isinstance(node.op, ast.Not) else self.of(node.operand)
        if isinstance(node, ast.BinOp):
            return self._arithmetic(self.of(node.left), self.of(node.right), isinstance(node.op, ast.Sub))
        if isinstance(node, ast.IfExp):
            return _join((self.of(node.body), self.of(node.orelse)))
        if isinstance(node, ast.JoinedStr):
            return _join(self.of(v) for v in node.values) if node.values else FIXED
        if isinstance(node, (ast.FormattedValue, ast.Starred, ast.NamedExpr)):
            return self.of(node.value)
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            return self.of(node.elt)
        if isinstance(node, ast.Attribute):
            return self._field(node)
        if isinstance(node, ast.Subscript):
            return self._entry(node)
        if isinstance(node, ast.Call):
            return self._call(node)
        return OTHER

    @staticmethod
    def _arithmetic(left: str, right: str, minus: bool) -> str:
        sides = {left, right}
        if not sides & set(YEARS):
            return FIXED if sides == {FIXED} else OTHER
        if minus and (sides == {YEAR} or (YEAR not in sides and sides <= {FIRST, COUNTED})):
            return OTHER                        # how far apart two years are
        if YEAR in sides:
            return YEAR
        return COUNTED                          # the first year, and so many more

    def _field(self, node: ast.Attribute) -> str:
        if node.attr in YEAR_FIELDS:
            place = node.value
            if isinstance(place, ast.Subscript):          # data.days[0].year, or [500], or [-1]
                return self._position(place.slice)
            if isinstance(place, ast.Call) and _name_of(place, self.aliases) == "min":
                return FIRST
            return YEAR
        held = self.of(node.value)
        return held if node.attr in SAME else OTHER

    @staticmethod
    def _position(at: ast.AST) -> str:
        n = _whole(at)
        return YEAR if n is None or n < 0 else FIRST if n == 0 else COUNTED

    def _entry(self, node: ast.Subscript) -> str:
        if isinstance(node.value, ast.Call) and _name_of(node.value, self.aliases) == "isocalendar":
            return YEAR if _whole(node.slice) == 0 else OTHER
        if isinstance(node.slice, ast.Slice) and self._is_text(node.value):
            first, stop = _whole(node.slice.lower) if node.slice.lower else 0, _whole(node.slice.upper)
            return YEAR if stop is not None and 0 < stop <= 4 and first in (0, 2) else OTHER       # "2031-05-06"[:4]
        held = self.of(node.value)
        if held in YEARS:
            return self._position(node.slice)
        return FIXED if held == FIXED and self.of(node.slice) == FIXED else OTHER

    def _is_text(self, node: ast.AST) -> bool:
        """A value cut as text: `str(day)`, `.str`, `.strftime(...)`."""
        return ((isinstance(node, ast.Attribute) and node.attr == "str")
                or (isinstance(node, ast.Call) and _name_of(node, self.aliases) in ("str", "strftime", "isoformat")))

    def _call(self, node: ast.Call) -> str:
        name, f = _name_of(node, self.aliases), node.func
        args = [*node.args, *(k.value for k in node.keywords)]
        if name in YEAR_CALLS:
            return YEAR
        if name == "strftime":
            return YEAR if any(isinstance(a, ast.Constant) and isinstance(a.value, str)
                               and any(part in a.value for part in YEAR_IN_FORMAT) for a in args) else OTHER
        # a method of a value, or a function of its first argument (np.asarray(y), int(y))
        held = self.of(f.value) if isinstance(f, ast.Attribute) else OTHER
        method = held != OTHER
        if not method and node.args:
            held = self.of(node.args[0])
        if held in YEARS:
            if name in ("min", "first"):
                return FIRST
            return held if name in SAME or name == "str" else OTHER
        if name in PURE and all(self.of(a) == FIXED for a in args) and (method or args):
            return FIXED
        return OTHER

    # ----- texts put together from fixed parts -----

    def text(self, node: ast.AST, depth: int = 0) -> str | None:
        """The text an expression of fixed parts makes, or None."""
        if depth > 20:
            return None
        if isinstance(node, ast.Constant):
            return node.value if isinstance(node.value, str) else None
        if isinstance(node, ast.Name):
            values = self.given.get(node.id) or []
            return self.text(values[0], depth + 1) if len(values) == 1 and isinstance(values[0], ast.AST) else None
        parts: list[str | None] = []
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            parts = [self.text(node.left, depth + 1), self.text(node.right, depth + 1)]
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            text, times = self.text(node.left, depth + 1), _whole(node.right)
            parts = [text] * times if text is not None and times is not None and 0 < times <= 10 else [None]
        elif isinstance(node, ast.JoinedStr):
            parts = [self._shown(v.value if isinstance(v, ast.FormattedValue) else v, depth) for v in node.values]
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "str" and len(node.args) == 1:
            parts = [self._shown(node.args[0], depth)]
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "join"
              and len(node.args) == 1 and isinstance(node.args[0], (ast.List, ast.Tuple))):
            between, each = self.text(node.func.value, depth + 1), [self.text(e, depth + 1) for e in node.args[0].elts]
            parts = [None if between is None or None in each else between.join(each)]
        if not parts or None in parts:
            return None
        made = "".join(parts)
        return made if len(made) <= LONGEST else None

    def _shown(self, node: ast.AST, depth: int) -> str | None:
        n = _whole(node)
        return str(n) if n is not None else self.text(node, depth + 1)


def singled_out(tree: ast.AST, aliases: dict[str, str], looks_like_date: Callable[[str], bool]):
    """[(node, message)] for every place in the code that singles out a year or a date."""
    years, found = Years(tree, aliases), []
    of = years.of
    reads_years = False

    def held_against(classes) -> bool:
        return (any(c in YEARS for c in classes) and FIXED in classes) or (YEAR in classes and COUNTED in classes)

    for node in ast.walk(tree):
        if isinstance(node, (ast.Attribute, ast.Call)) and not reads_years:
            reads_years = of(node) in YEARS or (isinstance(node, ast.Call) and _name_of(node, aliases) in MOMENT
                                                and _name_of(node, aliases) != "replace")
        if isinstance(node, ast.Compare):
            sides = [s for s in (node.left, *node.comparators) if not (isinstance(s, ast.Constant) and s.value is None)]
            if held_against([of(s) for s in sides]):
                found.append((node, "'.year' is compared with a constant, which names a fixed year"))
        elif isinstance(node, ast.Subscript) and of(node.value) == FIXED and of(node.slice) in YEARS:
            found.append((node, "a year is looked up in a table written into the code, which names fixed years"))
        elif isinstance(node, ast.Call):
            name = _name_of(node, aliases)
            if name in MOMENT:
                places, keywords = MOMENT[name]
                moment = [a for i, a in enumerate(node.args) if i in places]
                moment += [k.value for k in node.keywords if k.arg in keywords
                           and not (k.arg == "origin" and isinstance(k.value, ast.Constant) and k.value.value == "unix")]
                if any(of(a) in (FIXED, FIRST, COUNTED) and not (isinstance(a, ast.Constant) and a.value is None)
                       for a in moment):
                    found.append((node, f"'{name}' is called with a constant, which names a fixed date"))
                    continue
            if name in COMPARING or name == "map":
                receiver = [of(node.func.value)] if isinstance(node.func, ast.Attribute) else []
                given = [*node.args[:1 if name in FIRST_ONLY else None], *(k.value for k in node.keywords if k.arg in ("values", "other", "left", "right", "value",
                                                                                  "test_elements", "to_replace", "arg"))]
                if held_against([*receiver, *(of(a) for a in given)]):
                    found.append((node, "'.year' is tested against constants, which names fixed years"))
        if isinstance(node, (ast.BinOp, ast.JoinedStr, ast.Call)):
            made = years.text(node)
            if made is not None and looks_like_date(made):
                found.append((node, f"the text {made[:30]!r}, put together from parts, names a fixed date or period"))
    if reads_years:
        lines = {getattr(node, "lineno", None) for node, _ in found}
        for node in ast.walk(tree):
            v = node.value if isinstance(node, ast.Constant) else None
            if isinstance(v, (int, float)) and not isinstance(v, bool) and 1900 <= v <= 2100 and v == int(v) \
                    and node.lineno not in lines:
                found.append((node, f"the number {v} reads as a year in code that works with years. For a rule that holds in "
                                    "every year take the years from data.days; for a count of bars use another number"))
    return found
