"""Report numbers a strategy uses outside its parameter declaration."""
from __future__ import annotations

import ast
import math
import re
from typing import NamedTuple


class Literal(NamedTuple):
    line: int
    value: int | float | complex


def undeclared_numbers(text: str) -> list[Literal]:
    """List literals in source order. Keep a leading minus with the number it signs."""
    found = []

    class Numbers(ast.NodeVisitor):
        def visit_Constant(self, node, sign=1):
            if isinstance(node.value, (int, float, complex)) and node.value not in (0, 1, -1):
                found.append((node.lineno, node.col_offset, sign * node.value))

        def visit_UnaryOp(self, node):
            arg = node.operand
            if isinstance(node.op, ast.USub) and isinstance(arg, ast.Constant):
                self.visit_Constant(arg, -1)
            else:
                self.generic_visit(node)

    visitor = Numbers()
    for statement in ast.parse(text).body:
        if isinstance(statement, (ast.Assign, ast.AnnAssign)):
            targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
            if any(isinstance(t, ast.Name) and t.id == "PARAMS" for t in targets):
                continue
        visitor.visit(statement)
    return [Literal(line, value) for line, _, value in sorted(found)]


SIGNAL_ID = re.compile(r"sig-\d{4,}")
MAX_PARAMS = 20
MAX_SIGNALS = 10


STAND_INS_FORM = ("STAND_INS must be a dict written out in the code that maps a signal id to the id of the signal "
                  "that stands in for it while it has no value, such as {\"sig-0002\": \"sig-0001\"}")


class DeclarationError(ValueError):
    """The text does not declare its parameters and signals in the form the engine reads."""


def _number(node) -> int | float:
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        sign = -1 if isinstance(node.op, ast.USub) else 1
        node = node.operand
    if not isinstance(node, ast.Constant) or isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
        raise DeclarationError("PARAMS values must be written out as numbers, such as 20 or 0.5")
    value = sign * node.value
    if abs(value) > 1e15 or not math.isfinite(value):
        raise DeclarationError("PARAMS values must be finite numbers of a sensible size")
    return value


def _top_level(tree: ast.Module, name: str) -> ast.expr | None:
    found = []
    for statement in tree.body:
        targets = statement.targets if isinstance(statement, ast.Assign) else \
            [statement.target] if isinstance(statement, ast.AnnAssign) else []
        if any(isinstance(t, ast.Name) and t.id == name for t in targets):
            if len(targets) != 1 or statement.value is None:
                raise DeclarationError(f"{name} must be assigned on its own, as `{name} = ...`")
            found.append(statement.value)
    if len(found) > 1:
        raise DeclarationError(f"{name} is assigned more than once at the top level; declare it once")
    return found[0] if found else None


def _signal_id(node) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and SIGNAL_ID.fullmatch(node.value):
        return node.value
    return None


def _stand_ins(tree: ast.Module, signals: list[str]) -> dict[str, str]:
    """STAND_INS as {signal id: the id of its stand-in}, checked against SIGNALS."""
    node = _top_level(tree, "STAND_INS")
    if node is None:
        return {}
    if not isinstance(node, ast.Dict):
        raise DeclarationError(STAND_INS_FORM)
    found: dict[str, str] = {}
    for key, value in zip(node.keys, node.values):
        signal, stand_in = _signal_id(key), _signal_id(value)
        if signal is None or stand_in is None:
            raise DeclarationError(STAND_INS_FORM)
        if signal in found:
            raise DeclarationError(f"STAND_INS names {signal!r} twice")
        if signal == stand_in:
            raise DeclarationError(f"STAND_INS makes {signal} its own stand-in; a stand-in is another signal")
        for sid in (signal, stand_in):
            if sid not in signals:
                raise DeclarationError(f"STAND_INS names {sid}, which SIGNALS does not list. A stand-in is a signal "
                                       "like any other: list both the signal and its stand-in in SIGNALS")
        found[signal] = stand_in
    for stand_in in found.values():
        if stand_in in found:
            raise DeclarationError(f"STAND_INS gives the stand-in {stand_in} a stand-in of its own; a stand-in "
                                   "covers the early bars itself")
    return found


def _parsed(text: str) -> ast.Module:
    try:
        return ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
        raise DeclarationError(f"the code does not parse: {getattr(e, 'msg', type(e).__name__)}") from None


def read_stand_ins(text: str) -> dict[str, str]:
    """STAND_INS, read from the text without executing it: {signal id: the id of the signal
    that stands in for it while it has no value}, and {} when the text declares none. Raises
    DeclarationError when any declaration is not in the form the engine reads."""
    _params, signals = read_declarations(text)
    return _stand_ins(_parsed(text), signals)


def read_declarations(text: str) -> tuple[dict[str, int | float], list[str]]:
    """PARAMS and SIGNALS, read from the text without executing it.

    PARAMS must be a top-level literal dict of names to finite numbers. SIGNALS is optional: a
    top-level literal list (or tuple) of registered signal ids, such as ["sig-0001"]. The text
    must also define `decide` at the top level. Raises DeclarationError naming what is wrong.

    STAND_INS is optional too, and is checked here so that every reader of a strategy refuses
    a malformed one: a top-level literal dict of signal ids, both sides listed in SIGNALS, in
    which no stand-in has a stand-in of its own. `read_stand_ins` returns it.
    """
    tree = _parsed(text)
    if not any(isinstance(s, ast.FunctionDef) and s.name == "decide" for s in tree.body):
        raise DeclarationError("the code must define decide(data, state, params) at the top level")
    node = _top_level(tree, "PARAMS")
    if node is None:
        raise DeclarationError("the code must declare its parameters at the top level as PARAMS = {...}, "
                               "even if empty: PARAMS = {}")
    if not isinstance(node, ast.Dict):
        raise DeclarationError("PARAMS must be a dict written out in the code, such as {\"window\": 20}")
    params: dict[str, int | float] = {}
    for key, value in zip(node.keys, node.values):
        if not isinstance(key, ast.Constant) or not isinstance(key.value, str) \
                or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,39}", key.value):
            raise DeclarationError("PARAMS keys must be names written out as text, such as \"window\"")
        if key.value in params:
            raise DeclarationError(f"PARAMS names {key.value!r} twice")
        params[key.value] = _number(value)
    if len(params) > MAX_PARAMS:
        raise DeclarationError(f"PARAMS declares {len(params)} parameters; at most {MAX_PARAMS} are allowed")
    signals: list[str] = []
    node = _top_level(tree, "SIGNALS")
    if node is not None:
        if not isinstance(node, (ast.List, ast.Tuple)):
            raise DeclarationError("SIGNALS must be a list of registered signal ids written out in the code, "
                                   "such as [\"sig-0001\"]")
        for item in node.elts:
            if not isinstance(item, ast.Constant) or not isinstance(item.value, str) \
                    or not SIGNAL_ID.fullmatch(item.value):
                raise DeclarationError("SIGNALS must hold registered signal ids such as \"sig-0001\"")
            if item.value in signals:
                raise DeclarationError(f"SIGNALS names {item.value!r} twice")
            signals.append(item.value)
        if len(signals) > MAX_SIGNALS:
            raise DeclarationError(f"SIGNALS names {len(signals)} signals; at most {MAX_SIGNALS} are allowed")
    _stand_ins(tree, signals)
    return params, signals
