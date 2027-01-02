"""Two array expressions over anonymous stock columns, evaluated only after lockdown.

Interpret the small Python subset directly. In particular there is no Python namespace,
indexing, mutation, reduction across stocks or way to choose an axis. Even a full repeat
cannot pick out the same column by position. Only the engine combines columns. rank(x) sets the members
of one day against each other, always all of them, and is the same whatever the order of the columns.

With SCORES in place of a combination the second expression is score(s), and the result is the
score of each selected member: for each block a table with one row per day, one column per anonymous,
shuffled stock. They go to the engine alone (engine/stock_ranking.py), which holds the key to the columns.
"""
from __future__ import annotations

import ast
import math

import numpy as np

from .later import centred_ranks

COMBINE = ("mean", "median", "share_positive", "std", "weighted_mean")
FIELDS = ("open", "high", "low", "close", "volume", "traded_value", "close_return", "overnight_return",
          "intraday_return", "sessions_since", "date", "known_date", "is_member", "sample_part",
          "return_flagged", "flag_reason")
SCORES = "scores"                         # not one of COMBINE: see the module text
SCORE_FIELDS = (*FIELDS, "dividend")
BINARY = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide,
          ast.Pow: np.power, ast.Mod: np.remainder, ast.BitAnd: np.bitwise_and, ast.BitOr: np.bitwise_or,
          ast.Lt: np.less, ast.LtE: np.less_equal, ast.Gt: np.greater, ast.GtE: np.greater_equal,
          ast.Eq: np.equal, ast.NotEq: np.not_equal}
UNARY = {ast.USub: np.negative, ast.Invert: np.invert}
CALLS = {"abs": (np.abs, 1), "log": (np.log, 1), "sqrt": (np.sqrt, 1), "finite": (np.isfinite, 1),
         "minimum": (np.minimum, 2), "maximum": (np.maximum, 2), "where": (np.where, 3)}
HISTORY = ("lag", "mean", "std", "min", "max")
MAX_HISTORY = 252
MAX_CODE = 4000


def _past(name, x, n):
    if name == "lag":
        out = np.full(x.shape, np.nan)
        out[n:] = x[:-n]
        return out
    import pandas as pd

    window = pd.DataFrame(x).rolling(n)
    return (window.std(ddof=0) if name == "std" else getattr(window, name)()).to_numpy()


def _rank(x, members):
    """Each member's place among that day's members with a finite value: 0 the lowest, 1 the highest, ties
    sharing their average. Missing for everyone else. It depends on no column's position."""
    use = members & np.isfinite(x)
    others = np.maximum(use.sum(axis=1, keepdims=True) - 1, 1)
    return np.where(use, centred_ranks(x, use) / others + 0.5, np.nan)


class Program:
    """Parse once to find which columns and how much earlier history to supply. No eval or exec."""

    def __init__(self, code: str, combine: str):
        if len(code) > MAX_CODE or combine not in (*COMBINE, SCORES):
            raise ValueError("invalid code length or combination")
        self.combine = combine
        self.ranks_past = False            # whether a day's rank is read on a later day
        second = "score" if combine == SCORES else "value"
        tree = ast.parse(code)
        if sum(1 for _ in ast.walk(tree)) > 300:
            raise ValueError("use smaller expressions")
        functions = {}
        for fn in tree.body:
            if not (isinstance(fn, ast.FunctionDef) and fn.name in ("select", second)
                    and fn.name not in functions and not fn.decorator_list and not fn.returns
                    and not getattr(fn, "type_params", None) and len(fn.args.args) == 1
                    and fn.args.args[0].arg == "s" and not fn.args.args[0].annotation
                    and not (fn.args.posonlyargs or fn.args.defaults or fn.args.kwonlyargs
                             or fn.args.vararg or fn.args.kwarg)
                    and len(fn.body) == 1 and isinstance(fn.body[0], ast.Return)):
                raise ValueError(f"give just select(s) and {second}(s), each with a single return")
            functions[fn.name] = fn.body[0].value
        if len(functions) != 2:
            raise ValueError(f"both select(s) and {second}(s) are required")
        self.fields = set()
        self.history = 0
        value = functions[second]
        if combine == "weighted_mean":
            if not isinstance(value, ast.Tuple) or len(value.elts) != 2:
                raise ValueError("for weighted_mean return the pair of value and weight arrays")
            values = value.elts
        else:
            values = [value]
        self.expressions = [self._expression(node) for node in [functions["select"], *values]]

    def _expression(self, node, depth=0):
        """Build only calls to fixed operations. Literals and field reads are the leaves."""
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "s":
            if node.attr not in (SCORE_FIELDS if self.combine == SCORES else FIELDS):
                raise ValueError("unknown stock column")
            self.fields.add(node.attr)
            return lambda s: s[node.attr]
        if isinstance(node, ast.Constant):
            v = node.value
            if type(v) in (int, float) and math.isfinite(float(v)):
                return lambda s: float(v)
            if isinstance(v, str) and v.isascii() and len(v) <= 32:
                return lambda s: v.encode("ascii")
        if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY:
            op, args = UNARY[type(node.op)], [node.operand]
        elif isinstance(node, ast.BinOp) and type(node.op) in BINARY:
            op, args = BINARY[type(node.op)], [node.left, node.right]
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in BINARY:
            op, args = BINARY[type(node.ops[0])], [node.left, node.comparators[0]]
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name, args = node.func.id, node.args
            if name in HISTORY and len(args) == 2:
                n = args[1].value if isinstance(args[1], ast.Constant) else None
                if type(n) is not int or n < 1 or depth + n > MAX_HISTORY:
                    raise ValueError(f"use positive whole windows totalling at most {MAX_HISTORY} along each path")
                self.history = max(self.history, depth + n)
                inner = self._expression(args[0], depth + n)
                return lambda s: _past(name, inner(s), n)
            if name == "rank" and len(args) == 1:
                self.ranks_past |= depth > 0
                ranked = self._expression(args[0], depth)
                return lambda s: _rank(ranked(s), s["is_member"])
            if name not in CALLS or len(args) != CALLS[name][1]:
                raise ValueError("unknown function or wrong number of arguments")
            op = CALLS[name][0]
        else:
            raise ValueError("use only the listed array expressions, without indexing")
        parts = [self._expression(a, depth) for a in args]
        return lambda s: op(*(p(s) for p in parts))

    def arrays(self, panel):
        with np.errstate(all="ignore"):
            arrays = [fn(panel) for fn in self.expressions]
        for i, a in enumerate(arrays):
            if not (type(a) is np.ndarray and a.shape == panel["is_member"].shape
                    and a.dtype.kind in ("b" if i == 0 else "iuf")):
                raise ValueError("expected a boolean selector and numeric values of the input shape")
        return arrays


def _combine(method, minimum, selected, values, weights=None):
    keep = selected & np.isfinite(values)
    if weights is not None:
        keep &= np.isfinite(weights) & (weights > 0)
    out = np.full(len(values), np.nan)
    # Sum in a fixed order, independent of the shuffle, even when large values cancel.
    for i in np.flatnonzero(keep.sum(axis=1) >= minimum):
        v = values[i, keep[i]]
        if weights is not None:
            w = weights[i, keep[i]]
            w = w / w.max()
            total = np.sort(w).sum()
            if total ** 2 < minimum * np.sort(w ** 2).sum():
                continue                 # too few effective contributors
            out[i] = np.sort(v * (w / total)).sum()
        elif method == "share_positive":
            out[i] = (v > 0).mean()
        elif method == "median":
            out[i] = np.median(v)
        elif method == "std":
            out[i] = np.sort(v).std()
        else:
            out[i] = np.sort(v).mean()
    out[~np.isfinite(out)] = np.nan
    return out


def compute(code, job, panels):
    """Recompute each function on shorter histories before combining. A block includes
    its entire warm-up. A cut in one block cannot affect any earlier block. One array for
    all days, or with SCORES a list with the table of each block."""
    program = Program(code, job["combine"])
    scores = program.combine == SCORES
    tables, result = [], np.full(job["bars"], np.nan)
    for (start, warm), panel in zip(job["blocks"], panels, strict=True):
        arrays = program.arrays(panel)
        days = len(arrays[0]) - warm
        cuts = [warm + c - start + 1 for c in job["cutoffs"] if start <= c < start + days - 1]
        for stop in [warm + days, *cuts]:
            shorter = {k: a[:stop, ::-1].copy() for k, a in panel.items()}
            again = program.arrays(shorter)
            if any(not np.array_equal(a[:stop, ::-1], b, equal_nan=True) for a, b in zip(arrays, again)):
                raise ValueError("a stock function changed on repeat or shorter history")
        select, *values = [a[warm:] for a in arrays]
        select = select & panel["is_member"][warm:]
        if scores:
            keep = select & np.isfinite(values[0])
            table = np.full(keep.shape, np.nan)
            table[keep] = values[0][keep]
            tables.append(table)
            continue
        with np.errstate(all="ignore"):
            result[start:start + days] = _combine(program.combine, job["minimum"], select, *values)
    return tables if scores else result
