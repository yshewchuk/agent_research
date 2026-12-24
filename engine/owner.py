"""Reading the ledger and writing Markdown for the owner's commands."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

import yaml

from .config import Instance
from .ledger import _check_id

MISSING = "not recorded"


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
    count = len(piece.get("quote", "").splitlines())
    starts = piece.get("start_lines") or []
    if not starts or not all(type(n) is int for n in starts):
        return MISSING
    return ", ".join(str(n) if count == 1 else f"{n}–{n + count - 1}" for n in starts)


@dataclass
class _Block:
    """Leave formatting large records until the ledger lock has been released."""
    value: object
    language: str

    def __str__(self):
        if self.language == "json":
            text = json.dumps(self.value, indent=2, ensure_ascii=False)
        elif self.language == "yaml":
            # Keep short rows of measurements together, as in the instance's settings.
            text = yaml.safe_dump(_rounded(self.value), default_flow_style=None, sort_keys=False,
                                  width=104, allow_unicode=True)
        else:
            text = str(self.value)
        # A submitted program or assignment can itself contain Markdown fences.
        fence = "`" * max([3] + [len(s) + 1 for s in re.findall(r"`+", text)])
        return "\n".join([fence + self.language, text.removesuffix("\n"), fence])


class Page:
    def __init__(self, title: str):
        self.lines: list[str | _Block] = ["# " + title]

    def blank(self):
        if self.lines[-1]:
            self.lines.append("")

    def section(self, name: str, path: str | None = None, level: int = 2):
        self.blank()
        self.lines.extend(["#" * level + " " + name, ""])
        if path:
            self.lines.extend([f"`ledger/{path}`", ""])

    def line(self, text: str):
        self.lines.append(text)

    def field(self, name: str, value):
        self.line(f"- **{name}**  {display(value)}")

    def block(self, value, language: str = ""):
        if value is None or value == "":
            self.line(MISSING)
            return
        self.blank()
        self.lines.extend([_Block(value, language), ""])

    def data(self, value, *, exact=False):
        self.block(value, "json" if exact else "yaml")

    def write(self, inst: Instance, folder: str, ident: str):
        dest = inst.reports_dir / folder / f"{_check_id(ident)}.md"
        if dest.resolve() != dest:
            raise ValueError("a report path cannot be a symbolic link")
        dest.parent.mkdir(parents=True, exist_ok=True)
        text = "\n".join(map(str, self.lines)).strip() + "\n"
        dest.write_text(text, encoding="utf-8")
        return dest, text

    def publish(self, inst: Instance, folder: str, ident: str):
        dest, text = self.write(inst, folder, ident)
        print(dest)
        print(text, end="")
