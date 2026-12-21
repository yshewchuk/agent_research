"""Reading the ledger and writing Markdown for the owner's commands."""
from __future__ import annotations

import json
import re

from .config import Instance
from .ledger import Ledger, LedgerError, _check_id

MISSING = "not recorded"


def existing_ledger(inst: Instance) -> Ledger:
    # Ledger would initialise a new repository if the history were missing.
    if not (inst.ledger_dir / ".git").is_dir():
        raise LedgerError("the instance has no ledger history")
    return Ledger(inst.ledger_dir)


def display(value) -> str:
    if value is None or value == "":
        return MISSING
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (list, dict)):
        return json.dumps(_rounded(value), ensure_ascii=False)
    return str(value)


def _rounded(value):
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_rounded(v) for v in value]
    return float(f"{value:.4g}") if isinstance(value, float) else value


def quote_lines(piece: dict) -> str:
    count = len(piece["quote"].splitlines())
    return ", ".join(str(n) if count == 1 else f"{n}–{n + count - 1}" for n in piece["start_lines"])


class Page:
    def __init__(self, title: str):
        self.lines = ["# " + title, ""]

    def section(self, name: str, path: str | None = None, level: int = 2):
        self.lines.extend(["", "#" * level + " " + name, ""])
        if path:
            self.lines.extend([f"`ledger/{path}`", ""])

    def line(self, text: str):
        self.lines.append(text)

    def field(self, name: str, value):
        self.line(f"- **{name}**  {display(value)}")

    def block(self, text: str | None, language: str = ""):
        if not text:
            self.line(MISSING)
            return
        # A submitted program or assignment can itself contain Markdown fences.
        fence = "`" * max([3] + [len(s) + 1 for s in re.findall(r"`+", text)])
        self.lines.extend(["", fence + language, text.removesuffix("\n"), fence, ""])

    def data(self, value, *, exact=False):
        if value is None:
            self.line(MISSING)
        else:
            self.block(json.dumps(value if exact else _rounded(value), indent=2, ensure_ascii=False), "json")

    def publish(self, inst: Instance, folder: str, ident: str):
        dest = inst.reports_dir / folder / f"{_check_id(ident)}.md"
        if dest.resolve() != dest:
            raise ValueError("a report path cannot be a symbolic link")
        dest.parent.mkdir(parents=True, exist_ok=True)
        text = "\n".join(self.lines).strip() + "\n"
        dest.write_text(text, encoding="utf-8")
        print(dest)
        print(text, end="")
