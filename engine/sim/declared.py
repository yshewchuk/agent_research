"""Report numbers a strategy uses outside its parameter declaration."""
from __future__ import annotations

import ast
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
