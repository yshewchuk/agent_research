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
or COUNTED year. Names are followed through assignments, loops, and the arguments and results of the
code's own functions, without regard to order. A year counted back from the last bar is let through: in a signal the
look-ahead test catches it, and in a strategy the last bar is the present.

This runs in the engine's own process, before any time limit, so its work is bounded for any code:
each expression is classified once in a pass, from its parts up and without recursion, and there are
at most PASSES passes.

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
ARITHMETIC = {"add", "radd", "sub", "rsub", "subtract", "mul", "rmul", "multiply", "div", "rdiv", "divide", "truediv",
              "rtruediv", "true_divide", "floordiv", "rfloordiv", "floor_divide", "mod", "rmod", "remainder", "fmod", "divmod"}
MINUS = {"sub", "rsub", "subtract"}
CALLED_ON_EACH = {"map", "apply", "transform"}          # `y.map(f)`: the function gets the entries of y
MODULES = {"np", "numpy", "pd", "pandas", "math"}        # known in submitted code without an import too
COMPARING = {"isin", "in1d", "eq", "ne", "gt", "ge", "lt", "le", "between", "equals", "searchsorted", "get_loc", "contains",
             "startswith", "endswith", "match", "fullmatch", "equal", "not_equal", "greater", "greater_equal", "less",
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
PASSES = 12                   # through how many steps a year is followed from name to name
HOPS = 20                     # through how many names a table or a text is followed to where it is written
LONGEST = 200                 # characters of a text put together from fixed parts
YEAR_KEY = ast.Constant("year")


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
        # name -> what it is given: expressions, or a class. `f()` stands for what the function f
        # returns, and `d[]` for what is put into d under a key
        self.given: dict[str, list] = {}
        self.functions: dict[str, ast.FunctionDef | ast.Lambda] = {}
        self.modules = set(MODULES)
        self.made: list[ast.AST] = []           # expressions that are not in the tree: `y += 1` as y + 1
        self.entries: dict[int, dict] = {}      # a table written out -> its entries by constant key
        self.texts: dict[tuple[int, int], str | None] = {}
        self._collect()
        order = [*reversed(list(ast.walk(tree))), *self.made]          # parts before what they are part of
        self.names: dict[str, str] = {}
        self.before: dict[int, str] = {}        # the class of each expression, by the last pass and by this one
        self.known: dict[int, str] = {}
        for _ in range(PASSES):                 # names given to names: until nothing changes
            self.before, self.known, self.whole = self.known, {}, {}
            self.names = {name: _join(v if isinstance(v, str) else self._last(v) for v in values)
                          for name, values in self.given.items()}
            for node in order:
                self.known[id(node)] = self._class(node)
            if self.known == self.before:
                break

    def of(self, node: ast.AST | None) -> str:
        """The class of an expression of the code."""
        return FIXED if node is None else self.known.get(id(node), OTHER)

    def _last(self, node: ast.AST) -> str:
        """The same by the last pass: for what is reached through a name, which may lead back here."""
        return self.before.get(id(node), OTHER)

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
        elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            self.given.setdefault(target.value.id + "[]", []).append(value)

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
        for node in ast.walk(self.tree):
            if isinstance(node, ast.FunctionDef):
                self.functions[node.name] = node
                self.given.setdefault(node.name + "()", []).extend(_results(node))
            elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Lambda):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        self.functions[target.id] = node.value
                        self.given.setdefault(target.id + "()", []).append(node.value.body)
            elif isinstance(node, ast.Import):
                self.modules |= {a.asname or a.name.split(".")[0] for a in node.names if a.name.split(".")[0] in MODULES}
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    self._give(target, node.value)
            elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
                self._give(node.target, node.value)
            elif isinstance(node, ast.AugAssign):
                self.made.append(ast.BinOp(node.target, node.op, node.value))
                self._give(node.target, self.made[-1])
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
                self._pass_on(node)
        for name, values in self.given.items():
            if not values:                      # an argument nothing is seen to be passed to
                values.append(OTHER)

    def _own(self, node: ast.AST) -> ast.FunctionDef | ast.Lambda | None:
        """The function of the code's own that an expression names or is."""
        return self.functions.get(node.id) if isinstance(node, ast.Name) else node if isinstance(node, ast.Lambda) else None

    def _on_each(self, call: ast.Call) -> tuple[ast.AST, list[ast.AST]] | None:
        """(function, what it is given the entries of): `y.map(f)`, `map(f, y)`, `filter(f, y)`."""
        f = call.func
        if isinstance(f, ast.Attribute) and f.attr in CALLED_ON_EACH and call.args:
            return call.args[0], [f.value]
        if isinstance(f, ast.Name) and f.id in ("map", "filter") and f.id not in self.functions and len(call.args) > 1:
            return call.args[0], call.args[1:]
        return None

    def _pass_on(self, call: ast.Call) -> None:
        """The arguments of the code's own functions: from their calls, and from `map` and its like."""
        own, passed, named = self._own(call.func), list(call.args), {k.arg: k.value for k in call.keywords if k.arg}
        each = self._on_each(call) if own is None else None
        if each:
            own, passed, named = self._own(each[0]), each[1], {}
        if own is None:
            return
        for arg, value in zip([*own.args.posonlyargs, *own.args.args], passed):
            self.given.setdefault(arg.arg, []).append(value)
        for arg in [*own.args.args, *own.args.kwonlyargs]:
            if arg.arg in named:
                self.given.setdefault(arg.arg, []).append(named[arg.arg])

    # ----- the class of an expression -----

    def _class(self, node: ast.AST) -> str:
        """The class of an expression from those of its parts, which are known by now."""
        if isinstance(node, ast.Constant):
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
            if node.slice.upper is None and self.of(node.value) in YEARS:                          # "2031"[2:], "2031"[-2:]
                return YEAR if first in (0, 2) or (first == -2 and self._ends_in_year(node.value)) else OTHER
            return YEAR if stop is not None and 0 < stop <= 4 and first in (0, 2) else OTHER       # "2031-05-06"[:4]
        held = self.of(node.value)
        if held in YEARS:
            written, at = self._written(node.value)[0], _whole(node.slice)
            if isinstance(written, ast.Tuple) and at is not None and -len(written.elts) <= at < len(written.elts):
                return self._last(written.elts[at])                                                # (year, month)[1]
            return self._position(node.slice)
        return self._looked_up(node.value, node.slice) if held == FIXED and self.of(node.slice) == FIXED else OTHER

    def _written(self, node: ast.AST) -> tuple[ast.AST, list[str]]:
        """Where what a name holds, or a function of the code's own returns, is written out, if in one
        place; and the names on the way there."""
        names: list[str] = []
        while len(names) < HOPS:
            if isinstance(node, ast.Name):
                names.append(node.id)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in self.functions:
                names.append(node.func.id + "()")
            else:
                break
            given = self.given.get(names[-1]) or []
            if len(given) != 1 or not isinstance(given[0], ast.AST):
                break
            node = given[0]
        return node, names

    def _looked_up(self, table: ast.AST, key: ast.AST) -> str:
        """The class of what a table holds under a key, or of all it holds where the key is not one of
        its constants. The table itself is FIXED when its keys are: that is what a year is looked up in."""
        written, names = self._written(table)
        put = [self.names[n + "[]"] for n in names if n + "[]" in self.names]
        if not isinstance(written, ast.Dict):
            return _join([self._last(written), *put])
        if id(written) not in self.entries:
            self.entries[id(written)] = {k.value: v for k, v in zip(written.keys, written.values) if isinstance(k, ast.Constant)}
        entries = self.entries[id(written)]
        if isinstance(key, ast.Constant) and key.value in entries:
            return _join([self._last(entries[key.value]), *put])
        if id(written) not in self.whole:
            held = {self._last(v) for v in written.values}
            years = held & set(YEARS)
            self.whole[id(written)] = next(iter(years)) if len(years) == 1 else _join(held)
        return _join([self.whole[id(written)], *put])

    def moment(self, node: ast.AST) -> str:
        """The class of the moment a date is built from: of a table of year, month and day, its year."""
        return self._looked_up(node, YEAR_KEY) if self.of(node) == FIXED else self.of(node)

    def _ends_in_year(self, node: ast.AST) -> bool:
        """Whether a text holding a year ends with it. One made by `strftime` may end with the day."""
        for _ in range(HOPS):
            node = self._written(node)[0]
            if isinstance(node, ast.Call) and _name_of(node, self.aliases) == "strftime":
                return any(isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value.endswith(YEAR_IN_FORMAT)
                           for a in (*node.args, *(k.value for k in node.keywords)))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                inner = node.func.value
                node = node.args[0] if isinstance(inner, ast.Name) and inner.id in self.modules and node.args else inner
            elif isinstance(node, ast.Call) and node.args:
                node = node.args[0]
            elif isinstance(node, ast.Attribute):
                node = node.value
            else:
                break
        return True

    def _is_text(self, node: ast.AST) -> bool:
        """A value cut as text: `str(day)`, `.str`, `.strftime(...)`."""
        return ((isinstance(node, ast.Attribute) and node.attr == "str")
                or (isinstance(node, ast.Call) and _name_of(node, self.aliases) in ("str", "strftime", "isoformat")))

    def _call(self, node: ast.Call) -> str:
        name, f = _name_of(node, self.aliases), node.func
        args = [*node.args, *(k.value for k in node.keywords)]
        classes = [self.of(a) for a in args]
        each = self._on_each(node)
        own = self._own(f) or (self._own(each[0]) if each and name != "filter" else None)
        if own is not None:
            result = self._last(own.body) if isinstance(own, ast.Lambda) else self.names.get(own.name + "()", OTHER)
            # the same few values chosen by the data are not a value written into the code
            return OTHER if result == FIXED and (each or set(classes) - {FIXED}) else result
        if each and isinstance(f, ast.Name):    # `filter(f, y)` keeps years, and so does `map(int, y)`
            first = args[0].id if isinstance(args[0], ast.Name) else None
            return classes[1] if name == "filter" or first in SAME or first == "str" else OTHER
        if name in YEAR_CALLS:
            return YEAR
        if name == "strftime":
            return YEAR if any(isinstance(a, ast.Constant) and isinstance(a.value, str)
                               and any(part in a.value for part in YEAR_IN_FORMAT) for a in args) else OTHER
        # a method of a value, or a function of its first argument (np.asarray(y), int(y))
        held = self.of(f.value) if isinstance(f, ast.Attribute) else OTHER
        method = held != OTHER
        on_values = not isinstance(f, ast.Attribute) or (isinstance(f.value, ast.Name) and f.value.id in self.modules)
        if name in ARITHMETIC:                  # y.mod(100), np.mod(y, 100)
            sides = classes[:2] if on_values else [held, *classes[:1]]
            return self._arithmetic(*sides, name in MINUS) if len(sides) == 2 else OTHER
        if not method and node.args:
            held = classes[0]
        if held in YEARS:
            if name in ("min", "first"):
                return FIRST
            return held if name in SAME or name == "str" else OTHER
        # a method of anything that is not fixed gives something read from the data
        if name in PURE and set(classes) <= {FIXED} and (method or (on_values and args)):
            if name in ("get", "pop") and method and args:
                return _join([self._looked_up(f.value, args[0]), *classes[1:]])
            return FIXED
        return OTHER

    # ----- texts put together from fixed parts -----

    def text(self, node: ast.AST, depth: int = 0) -> str | None:
        """The text an expression of fixed parts makes, or None."""
        if depth > HOPS:
            return None
        at = (id(node), depth)
        if at not in self.texts:
            self.texts[at] = self._put_together(node, depth)
        return self.texts[at]

    def _put_together(self, node: ast.AST, depth: int) -> str | None:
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
        return str(n) if n is not None and abs(n) < 10 ** LONGEST else self.text(node, depth + 1)


def _results(function: ast.FunctionDef) -> list[ast.AST]:
    """What a function gives back, not what the functions written inside it do."""
    found, left = [], list(function.body)
    while left:
        node = left.pop()
        if isinstance(node, (ast.Return, ast.Yield)) and node.value is not None:
            found.append(node.value)
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            left.extend(ast.iter_child_nodes(node))
    return found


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
                if any(years.moment(a) in (FIXED, FIRST, COUNTED) and not (isinstance(a, ast.Constant) and a.value is None)
                       for a in moment):
                    found.append((node, f"'{name}' is called with a constant, which names a fixed date"))
                    continue
            if name == "endswith" and isinstance(node.func, ast.Attribute) and not years._ends_in_year(node.func.value):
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
