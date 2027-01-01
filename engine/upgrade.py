"""Bring an instance's configuration, roles and assignments up to the current templates.

By default (`inspect_instance` / `research upgrade-instance`) nothing is changed: the command
reports missing settings, retired and unknown settings, values matching a recorded old template
default, owner choices that differ from the template, missing config files, differing or missing
role texts (with a short diff), and missing template assignments.

With `--apply` (`apply_upgrade`):
- Before writing anything, `config/` and `roles/` (if present) are copied to a dated backup
  folder under `<instance>/backups/`.
- Each settings file that needs updating is rebuilt in the current template's layout and
  comments using `ruamel.yaml`, preserving every value the instance set (including nested maps
  and lists) and keeping any inline comment the owner wrote on that line.
- Settings only the instance has are kept under a marked section at the end of their mapping;
  retired settings known to the engine are moved to the end of the file as comments.
- Recorded changed defaults are left alone unless `take_new_defaults=True`.
- Missing settings files, missing template assignments and missing role texts are copied in.
  Existing role texts that differ from the templates are replaced only when `update_roles=True`.
- After writing, every settings file is checked with the engine's own readers; if any fails,
  the backup is restored and `UpgradeError` is raised with the error.
"""
from __future__ import annotations

import copy
import difflib
import io
import math
import os
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq
from ruamel.yaml.error import CommentMark, YAMLError
from ruamel.yaml.tokens import CommentToken

from .agents import AgentError
from .agents.scoring import load_answers
from .agents.settings import MODEL_KEYS, effort_for, load_agents_config, load_budget
from .assignments import FILE as ASSIGNMENT_SETS, load_sets
from .config import ConfigError, Instance
from .curated import FUNDS_SOURCES
from .evaluation import evaluation_config
from .gates.settings import NAME_MAPS as EVALUATION_NAME_MAPS
from .gates.settings import RETIRED as EVALUATION_RETIRED
from .instance import KINDS, TEMPLATES
from .ledger_copies import settings as ledger_copies_settings
from .runner import RunnerConfig, RunnerError
from .runs import research_settings
from .series import all_wanted, series_settings
from .simconfig import simulator_settings
from .storage.base import StorageError, normalize_key
from .util import parse_date

CHANGED_DEFAULTS_FILE = TEMPLATES / "changed_defaults.yaml"

INSTANCE_ONLY_TITLE = "Instance-only settings (not in the current template; kept as-is)"
RETIRED_HEADER = "# Retired settings (ignored by the engine)"
MAX_ROLE_DIFF_LINES = 30
MAX_VALUE_CHARS = 2000       # a longer mapping is shown in the report by the names it holds

# Known retired keys per config file (dotted paths or top-level names).
# evaluation.yaml's list is imported directly from engine.gates.settings.RETIRED.
RETIRED_KEYS: dict[str, tuple[str, ...]] = {
    "evaluation.yaml": tuple(EVALUATION_RETIRED),
}

# Settings whose value is a user-defined mapping (leaf setting, not a fixed schema section).
# Any setting whose template default is `{}` is also treated as a leaf value mapping automatically.
VALUE_MAP_SETTINGS: set[tuple[str, tuple[str, ...]]] = {
    ("costs.yaml", ("spread_bps_by_fund",)),
    ("universe.yaml", ("inverse_of",)),
    ("data.yaml", ("series", "prices", "codes")),
    (ASSIGNMENT_SETS, ("sets",)),
    (ASSIGNMENT_SETS, ("rounds",)),
    *(("evaluation.yaml", tuple(name.split("."))) for name in EVALUATION_NAME_MAPS),
}


class UpgradeError(Exception):
    """Raised when an instance cannot be inspected, upgraded or validated."""


# ---------- data types ----------

@dataclass(frozen=True)
class ChangedDefault:
    file: str
    setting: str
    old: Any
    new: Any
    why: str
    commit: str = ""


@dataclass(frozen=True)
class MissingSetting:
    path: str
    template_value: Any
    comment: str


@dataclass(frozen=True)
class ExtraSetting:
    path: str
    value: Any
    retired: bool


@dataclass(frozen=True)
class MisplacedSetting:
    path: str
    value: Any
    template_paths: tuple[str, ...]


@dataclass(frozen=True)
class ChangedDefaultMatch:
    path: str
    instance_value: Any
    template_value: Any
    why: str


@dataclass(frozen=True)
class OwnerChoice:
    path: str
    instance_value: Any
    template_value: Any


@dataclass(frozen=True)
class ConfigFileReport:
    name: str
    template_path: Path
    instance_path: Path
    missing_file: bool
    missing_settings: tuple[MissingSetting, ...] = ()
    extra_settings: tuple[ExtraSetting, ...] = ()
    misplaced_settings: tuple[MisplacedSetting, ...] = ()
    changed_defaults: tuple[ChangedDefaultMatch, ...] = ()
    owner_choices: tuple[OwnerChoice, ...] = ()
    layout_differs: bool = False

    def will_update(self, take_new_defaults: bool = False) -> bool:
        if self.missing_file:
            return True
        if self.missing_settings:
            return True
        if any(e.retired for e in self.extra_settings):
            return True
        if take_new_defaults and self.changed_defaults:
            return True
        if self.layout_differs:
            return True
        return False

    @property
    def has_findings(self) -> bool:
        return bool(
            self.missing_file
            or self.missing_settings
            or self.extra_settings
            or self.misplaced_settings
            or self.changed_defaults
            or self.owner_choices
            or self.layout_differs
        )


@dataclass(frozen=True)
class RoleReport:
    name: str
    template_path: Path
    instance_path: Path
    missing: bool
    diff: str = ""

    def will_update(self, update_roles: bool = False) -> bool:
        return self.missing or update_roles


@dataclass(frozen=True)
class UpgradePlan:
    instance: Path
    kind: str
    configs: tuple[ConfigFileReport, ...]
    roles: tuple[RoleReport, ...]
    missing_assignments: tuple[str, ...]

    def has_pending_changes(self, *, update_roles: bool = False, take_new_defaults: bool = False) -> bool:
        return (
            any(c.will_update(take_new_defaults=take_new_defaults) for c in self.configs)
            or any(r.will_update(update_roles=update_roles) for r in self.roles)
            or bool(self.missing_assignments)
        )

    @property
    def has_any_findings(self) -> bool:
        return (
            any(c.has_findings for c in self.configs)
            or bool(self.roles)
            or bool(self.missing_assignments)
        )


@dataclass(frozen=True)
class UpgradeResult:
    plan: UpgradePlan
    backup_dir: Path | None
    updated_configs: tuple[str, ...]
    copied_configs: tuple[str, ...]
    copied_roles: tuple[str, ...]
    updated_roles: tuple[str, ...]
    copied_assignments: tuple[str, ...]

    @property
    def changed(self) -> bool:
        return bool(
            self.updated_configs
            or self.copied_configs
            or self.copied_roles
            or self.updated_roles
            or self.copied_assignments
        )


# ---------- YAML and value helpers ----------

def _make_yaml() -> YAML:
    y = YAML(typ="rt")
    y.preserve_quotes = True
    y.width = 4096
    y.indent(mapping=2, sequence=4, offset=2)
    return y


def _dump_yaml(doc: Any) -> str:
    buf = io.StringIO()
    _make_yaml().dump(doc, buf)
    return buf.getvalue()


def _load_rt_mapping_text(text: str, where: Path) -> CommentedMap:
    try:
        doc = _make_yaml().load(text)
    except YAMLError as e:
        raise UpgradeError(f"{where} is not valid YAML: {' '.join(str(e).split())[:200]}") from None
    if doc is None:
        return CommentedMap()
    if not isinstance(doc, CommentedMap):
        raise UpgradeError(f"{where} must hold a YAML mapping")
    return doc


def _load_rt_mapping(path: Path) -> CommentedMap:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise UpgradeError(f"cannot read {path}: {e}") from None
    return _load_rt_mapping_text(text, path)


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if isinstance(value, str):
        return str(value)
    return value


def _values_equal(a: Any, b: Any) -> bool:
    a, b = _plain(a), _plain(b)
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if (isinstance(a, date) and not isinstance(a, datetime)) and isinstance(b, str):
        return a.isoformat() == b
    if (isinstance(b, date) and not isinstance(b, datetime)) and isinstance(a, str):
        return b.isoformat() == a
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_values_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_values_equal(x, y) for x, y in zip(a, b))
    return a == b


def _format_value(value: Any) -> str:
    p = _plain(value)
    if p is None:
        return "(empty)"
    if isinstance(p, bool):
        return "true" if p else "false"
    if isinstance(p, str):
        return repr(p) if (p == "" or p.strip() != p) else p
    if isinstance(p, (dict, list)):
        text = yaml.safe_dump(p, default_flow_style=True, sort_keys=False).strip()
        if isinstance(p, dict) and len(text) > MAX_VALUE_CHARS:
            return f"{', '.join(p)} (too long to show)"
        return text
    return str(p)


def _is_section_mapping(filename: str, path: tuple[str, ...], template_val: Any) -> bool:
    """True when `template_val` is a fixed-key nested settings section rather than a leaf value map."""
    if not isinstance(template_val, Mapping):
        return False
    if len(template_val) == 0:
        return False
    if (filename, path) in VALUE_MAP_SETTINGS:
        return False
    return True


def _is_retired(filename: str, dotted_path: str) -> bool:
    retired = RETIRED_KEYS.get(filename, ())
    for r in retired:
        if dotted_path == r or dotted_path.startswith(r + "."):
            return True
    return False


# ---------- comment helpers ----------

def _split_comment(text: str) -> tuple[str, str]:
    if "\n" in text:
        first, rest = text.split("\n", 1)
        return first, "\n" + rest
    return text, ""


def _get_inline_comment(mapping: CommentedMap, key: Any) -> tuple[str | None, int | None]:
    """Return (inline_comment_text, column) for `key` in `mapping`, or (None, None)."""
    item = mapping.ca.items.get(key)
    if item and len(item) > 2 and item[2] is not None:
        tok = item[2]
        first, _ = _split_comment(tok.value)
        stripped = first.strip()
        if stripped.startswith("#"):
            col = tok.start_mark.column if tok.start_mark is not None else None
            return stripped, col
    val = mapping.get(key)
    if isinstance(val, (CommentedMap, CommentedSeq)) and val.ca.comment and val.ca.comment[0] is not None:
        tok = val.ca.comment[0]
        first, _ = _split_comment(tok.value)
        stripped = first.strip()
        if stripped.startswith("#"):
            col = tok.start_mark.column if tok.start_mark is not None else None
            return stripped, col
    return None, None


def _set_inline_comment(mapping: CommentedMap, key: Any, comment: str, preferred_col: int | None = None) -> None:
    """Set or replace ONLY the inline comment on `key`'s line, keeping any following blank lines
    or comments that precede the next key."""
    item = mapping.ca.items.get(key)
    if item and len(item) > 2 and item[2] is not None:
        tok = item[2]
        first, rest = _split_comment(tok.value)
        if not rest:
            rest = "\n"
        # Use template's column when the template already had an inline comment; otherwise the owner's column.
        if first.strip().startswith("#") and tok.start_mark is not None and tok.start_mark.column >= 2:
            col = tok.start_mark.column
        elif preferred_col is not None and preferred_col >= 2:
            col = preferred_col
        else:
            col = 2
        item[2] = CommentToken(comment + rest, CommentMark(col), None)
    else:
        col = preferred_col if (preferred_col is not None and preferred_col >= 2) else 2
        mapping.ca.items[key] = [None, None, CommentToken(comment + "\n", CommentMark(col), None), None]
    # Clear duplicate inline comment stored on a flow collection value.
    val = mapping.get(key)
    if isinstance(val, (CommentedMap, CommentedSeq)) and val.ca.comment and val.ca.comment[0] is not None:
        val.ca.comment[0] = None


def _template_setting_comment(mapping: CommentedMap, key: Any, lines: list[str]) -> str:
    """Human-readable comment for a template key: inline comment if present, else contiguous
    comment lines immediately above the key."""
    inline, _ = _get_inline_comment(mapping, key)
    if inline:
        return inline.lstrip("#").strip()
    try:
        line_no, _ = mapping.lc.key(key)
    except (AttributeError, KeyError):
        return ""
    block: list[str] = []
    idx = line_no - 1
    while idx >= 0:
        stripped = lines[idx].strip()
        if stripped.startswith("#"):
            text = stripped.lstrip("#").strip()
            if text:
                block.append(text)
            idx -= 1
        else:
            break
    block.reverse()
    return " ".join(block)


def _split_retired_footer(text: str) -> tuple[str, list[str]]:
    """Split a trailing `# Retired settings (ignored by the engine)` comment block from `text`.
    Returns (body_text, existing_retired_comment_lines)."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line == RETIRED_HEADER:
            tail = lines[i + 1:]
            if all(not t.strip() or t.startswith("#") for t in tail):
                body = "\n".join(lines[:i]).rstrip("\n")
                body = (body + "\n") if body else ""
                return body, [t for t in tail if t.strip()]
    return text, []


def _strip_outer_lines(token: CommentToken, parent_indent: int) -> CommentToken | None:
    """Keep the inline comment on the first line (if any) and trailing comment lines indented
    deeper than `parent_indent`; drop outer-level comments that belonged to a following sibling."""
    first, rest = _split_comment(token.value)
    kept_rest: list[str] = []
    if rest:
        for line in rest[1:].splitlines():
            if not line.strip():
                kept_rest.append(line)
                continue
            lead = len(line) - len(line.lstrip(" "))
            if lead <= parent_indent:
                break
            kept_rest.append(line)
        while kept_rest and not kept_rest[-1].strip():
            kept_rest.pop()
    has_first = bool(first.strip())
    if not has_first and not kept_rest:
        return None
    if has_first and kept_rest:
        new_val = first + "\n" + "\n".join(kept_rest) + "\n"
    elif has_first:
        new_val = first + "\n"
    else:
        new_val = "\n" + "\n".join(kept_rest) + "\n"
    return CommentToken(new_val, token.start_mark, None)


def _extract_outer_lines(node: Any, parent_indent: int) -> str:
    """Extract trailing outer-level comment lines (at indentation <= `parent_indent`) attached
    to the last child of a block collection in the template, e.g. a comment before the next key."""
    if isinstance(node, CommentedMap) and node:
        last_key = list(node.keys())[-1]
        sub = _extract_outer_lines(node[last_key], parent_indent)
        if sub:
            return sub
        item = node.ca.items.get(last_key)
        if item and len(item) > 2 and item[2] is not None:
            _, rest = _split_comment(item[2].value)
            return _outer_tail(rest, parent_indent)
    elif isinstance(node, CommentedSeq) and node:
        last_idx = len(node) - 1
        sub = _extract_outer_lines(node[last_idx], parent_indent)
        if sub:
            return sub
        item = node.ca.items.get(last_idx)
        if item and item[0] is not None:
            _, rest = _split_comment(item[0].value)
            return _outer_tail(rest, parent_indent)
    return ""


def _outer_tail(rest: str, parent_indent: int) -> str:
    if not rest:
        return ""
    lines = rest[1:].splitlines()
    for i, line in enumerate(lines):
        if line.strip() and (len(line) - len(line.lstrip(" "))) <= parent_indent:
            # Include any blank lines immediately preceding this outer comment, and strip leading
            # `# ` because yaml_set_comment_before_after_key prefixes `# ` itself.
            start = i
            while start > 0 and not lines[start - 1].strip():
                start -= 1
            cleaned: list[str] = []
            for raw in lines[start:]:
                s = raw.strip()
                if not s:
                    cleaned.append("")
                elif s.startswith("# "):
                    cleaned.append(s[2:])
                elif s.startswith("#"):
                    cleaned.append(s[1:])
                else:
                    cleaned.append(s)
            return "\n".join(cleaned)
    return ""


def _clean_leaf_value(node: Any, parent_indent: int) -> Any:
    """Deep-copy `node` without duplicating a root flow comment or dragging trailing outer-level
    sibling comments from its last child."""
    copied = copy.deepcopy(node)

    def clean(obj: Any, is_root: bool) -> None:
        if isinstance(obj, CommentedMap):
            if is_root and obj.ca.comment and obj.ca.comment[0] is not None:
                obj.ca.comment[0] = None
            if obj.ca.end:
                obj.ca.end = []
            if obj:
                last_key = list(obj.keys())[-1]
                item = obj.ca.items.get(last_key)
                if item and len(item) > 2 and item[2] is not None:
                    item[2] = _strip_outer_lines(item[2], parent_indent)
                clean(obj[last_key], False)
        elif isinstance(obj, CommentedSeq):
            if is_root and obj.ca.comment and obj.ca.comment[0] is not None:
                obj.ca.comment[0] = None
            if obj.ca.end:
                obj.ca.end = []
            if obj:
                last_idx = len(obj) - 1
                item = obj.ca.items.get(last_idx)
                if item and item[0] is not None:
                    item[0] = _strip_outer_lines(item[0], parent_indent)
                clean(obj[last_idx], False)

    clean(copied, True)
    return copied


# ---------- template & changed-defaults discovery ----------

def template_config_files(kind: str, templates_dir: Path = TEMPLATES) -> list[tuple[str, Path]]:
    """Ordered (instance_filename, template_path) pairs for an instance of `kind`."""
    if kind not in KINDS:
        raise UpgradeError(f"unknown instance kind {kind!r}; expected one of {', '.join(KINDS)}")
    src = templates_dir / "config"
    if not src.is_dir():
        raise UpgradeError(f"templates config directory is missing: {src}")
    files: list[tuple[str, Path]] = []
    universe_src = src / f"universe.{kind}.yaml"
    if not universe_src.is_file():
        raise UpgradeError(f"missing universe template {universe_src}")
    files.append(("universe.yaml", universe_src))
    for path in sorted(src.glob("*.yaml")):
        name = path.name
        if name.startswith("universe."):
            continue
        if name == "known_answers.example.yaml" and kind != "calibration":
            continue
        files.append((name, path))
    return files


def load_changed_defaults(path: Path = CHANGED_DEFAULTS_FILE) -> list[ChangedDefault]:
    """Load the repository record of changed template defaults."""
    if not path.is_file():
        return []
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as e:
        raise UpgradeError(f"cannot read changed defaults record {path}: {e}") from None
    entries = raw.get("changes") or []
    if not isinstance(entries, list):
        raise UpgradeError(f"{path}: 'changes' must be a list")
    out: list[ChangedDefault] = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise UpgradeError(f"{path}: every entry in 'changes' must be a mapping")
        for req in ("file", "setting", "old", "new", "why"):
            if req not in entry:
                raise UpgradeError(f"{path}: entry is missing required field {req!r}")
        out.append(ChangedDefault(
            file=str(entry["file"]),
            setting=str(entry["setting"]),
            old=entry["old"],
            new=entry["new"],
            why=str(entry["why"]).strip(),
            commit=str(entry.get("commit") or "").strip(),
        ))
    return out


# ---------- inspection ----------

def _collect_missing_leaves(
    filename: str,
    tmpl_map: CommentedMap,
    tmpl_lines: list[str],
    prefix: tuple[str, ...],
    out: list[MissingSetting],
) -> None:
    for key, val in tmpl_map.items():
        path = prefix + (str(key),)
        if _is_section_mapping(filename, path, val):
            _collect_missing_leaves(filename, val, tmpl_lines, path, out)
        else:
            out.append(MissingSetting(
                path=".".join(path),
                template_value=_plain(val),
                comment=_template_setting_comment(tmpl_map, key, tmpl_lines),
            ))


def _compare_mappings(
    filename: str,
    tmpl_map: CommentedMap,
    tmpl_lines: list[str],
    inst_map: Mapping,
    changed_by_path: dict[str, list[ChangedDefault]],
    prefix: tuple[str, ...],
    missing: list[MissingSetting],
    extra: list[ExtraSetting],
    changed_matches: list[ChangedDefaultMatch],
    owner_choices: list[OwnerChoice],
) -> None:
    for key, tmpl_val in tmpl_map.items():
        path = prefix + (str(key),)
        dotted = ".".join(path)
        if key not in inst_map:
            if _is_section_mapping(filename, path, tmpl_val):
                _collect_missing_leaves(filename, tmpl_val, tmpl_lines, path, missing)
            else:
                missing.append(MissingSetting(
                    path=dotted,
                    template_value=_plain(tmpl_val),
                    comment=_template_setting_comment(tmpl_map, key, tmpl_lines),
                ))
            continue

        inst_val = inst_map[key]
        if _is_section_mapping(filename, path, tmpl_val):
            if inst_val is None:
                _collect_missing_leaves(filename, tmpl_val, tmpl_lines, path, missing)
            elif isinstance(inst_val, Mapping):
                _compare_mappings(
                    filename, tmpl_val, tmpl_lines, inst_val, changed_by_path,
                    path, missing, extra, changed_matches, owner_choices,
                )
            else:
                owner_choices.append(OwnerChoice(
                    path=dotted,
                    instance_value=_plain(inst_val),
                    template_value=_plain(tmpl_val),
                ))
            continue

        if not _values_equal(inst_val, tmpl_val):
            matched_default = None
            for cd in changed_by_path.get(dotted, ()):
                if _values_equal(inst_val, cd.old):
                    matched_default = cd
                    break
            if matched_default is not None:
                changed_matches.append(ChangedDefaultMatch(
                    path=dotted,
                    instance_value=_plain(inst_val),
                    template_value=_plain(tmpl_val),
                    why=matched_default.why,
                ))
            else:
                owner_choices.append(OwnerChoice(
                    path=dotted,
                    instance_value=_plain(inst_val),
                    template_value=_plain(tmpl_val),
                ))

    for key, inst_val in inst_map.items():
        if key not in tmpl_map:
            dotted = ".".join(prefix + (str(key),))
            extra.append(ExtraSetting(
                path=dotted,
                value=_plain(inst_val),
                retired=_is_retired(filename, dotted),
            ))


def _collect_template_leaf_paths(
    filename: str,
    tmpl_map: Mapping,
    prefix: tuple[str, ...],
    out: list[str],
) -> None:
    for key, val in tmpl_map.items():
        path = prefix + (str(key),)
        if _is_section_mapping(filename, path, val):
            _collect_template_leaf_paths(filename, val, path, out)
        else:
            out.append(".".join(path))


def _iter_extra_leaves(path: str, value: Any) -> list[tuple[str, Any]]:
    if isinstance(value, dict) and value:
        out: list[tuple[str, Any]] = []
        for k, v in value.items():
            out.extend(_iter_extra_leaves(f"{path}.{k}", v))
        return out
    return [(path, value)]


def _find_misplaced_settings(
    filename: str,
    tmpl_doc: Mapping,
    extra: list[ExtraSetting],
    missing: list[MissingSetting],
) -> list[MisplacedSetting]:
    """Identify unknown settings whose leaf name exists under another section in the template."""
    template_leaves: list[str] = []
    _collect_template_leaf_paths(filename, tmpl_doc, (), template_leaves)
    by_leaf: dict[str, list[str]] = {}
    for dotted in template_leaves:
        leaf = dotted.rsplit(".", 1)[-1]
        by_leaf.setdefault(leaf, []).append(dotted)

    missing_paths = {m.path for m in missing}
    misplaced: list[MisplacedSetting] = []
    for item in extra:
        if item.retired:
            continue
        direct_leaf = item.path.rsplit(".", 1)[-1]
        candidates = [(item.path, item.value)] if direct_leaf in by_leaf else _iter_extra_leaves(item.path, item.value)
        for cand_path, cand_val in candidates:
            leaf = cand_path.rsplit(".", 1)[-1]
            matches = [p for p in by_leaf.get(leaf, ()) if p != cand_path]
            if not matches:
                continue
            missing_matches = [p for p in matches if p in missing_paths]
            chosen = tuple(missing_matches or matches)
            misplaced.append(MisplacedSetting(path=cand_path, value=cand_val, template_paths=chosen))
    return misplaced


def _role_diff(name: str, inst_text: str, tmpl_text: str) -> str:
    lines = list(difflib.unified_diff(
        inst_text.splitlines(),
        tmpl_text.splitlines(),
        fromfile=f"instance/roles/{name}",
        tofile=f"template/roles/{name}",
        n=1,
        lineterm="",
    ))
    if len(lines) > MAX_ROLE_DIFF_LINES:
        extra_count = len(lines) - MAX_ROLE_DIFF_LINES
        lines = lines[:MAX_ROLE_DIFF_LINES] + [f"... ({extra_count} more diff lines)"]
    return "\n".join(lines)


# ---------- comment-preserving YAML rebuild ----------

def _serialize_retired_entries(entries: list[tuple[tuple[str, ...], Any, str | None, int | None]]) -> list[str]:
    """Render retired settings as commented YAML lines, preserving nested values and inline comments."""
    lines: list[str] = []
    for path, value, inline_comment, inline_col in entries:
        # Build nested CommentedMap for dotted paths so the YAML hierarchy stays readable.
        root = CommentedMap()
        cur = root
        for part in path[:-1]:
            child = CommentedMap()
            cur[part] = child
            cur = child
        leaf_key = path[-1]
        cur[leaf_key] = _clean_leaf_value(value, max(0, (len(path) - 1) * 2))
        if inline_comment:
            _set_inline_comment(cur, leaf_key, inline_comment, inline_col)
        dumped = _dump_yaml(root).splitlines()
        for line in dumped:
            lines.append(f"# {line}" if line else "#")
    return lines


def _merge_mapping(
    filename: str,
    tmpl_map: CommentedMap,
    inst_map: CommentedMap,
    prefix: tuple[str, ...],
    indent: int,
    take_paths: set[str],
    retired_entries: list[tuple[tuple[str, ...], Any, str | None, int | None]],
) -> None:
    """Mutate `tmpl_map` in place with values and inline comments from `inst_map`."""
    keys = list(tmpl_map.keys())
    for idx_k, key in enumerate(keys):
        if key not in inst_map:
            continue
        path = prefix + (str(key),)
        dotted = ".".join(path)
        tmpl_val = tmpl_map[key]
        inst_val = inst_map[key]

        inst_comment, inst_col = _get_inline_comment(inst_map, key)
        tmpl_comment, _ = _get_inline_comment(tmpl_map, key)

        if _is_section_mapping(filename, path, tmpl_val):
            if inst_comment and inst_comment != tmpl_comment:
                _set_inline_comment(tmpl_map, key, inst_comment, inst_col)
            if isinstance(inst_val, CommentedMap):
                _merge_mapping(filename, tmpl_val, inst_val, path, indent + 2, take_paths, retired_entries)
            elif inst_val is not None:
                tmpl_map[key] = _clean_leaf_value(inst_val, indent)
                if inst_comment and inst_comment != tmpl_comment:
                    _set_inline_comment(tmpl_map, key, inst_comment, inst_col)
            continue

        if dotted in take_paths:
            # Keep template's new default value, while still keeping any owner-written inline comment.
            if inst_comment and inst_comment != tmpl_comment:
                _set_inline_comment(tmpl_map, key, inst_comment, inst_col)
            continue

        # If replacing a block collection that held a trailing comment belonging to the next
        # template key (e.g. `relationships` before `# Optional: the windows...`), attach that
        # comment directly before the next key so it is not lost.
        outer_tail = _extract_outer_lines(tmpl_val, indent)
        tmpl_map[key] = _clean_leaf_value(inst_val, indent)
        if outer_tail and idx_k + 1 < len(keys):
            next_key = keys[idx_k + 1]
            tmpl_map.yaml_set_comment_before_after_key(next_key, before=outer_tail, indent=indent)
        if inst_comment and inst_comment != tmpl_comment:
            _set_inline_comment(tmpl_map, key, inst_comment, inst_col)

    # Collect keys only in the instance: retired keys go to the commented footer; unknown keys
    # stay active under a clearly marked section at the end of this mapping.
    unknown_keys: list[Any] = []
    for key in inst_map.keys():
        if key in tmpl_map:
            continue
        path = prefix + (str(key),)
        dotted = ".".join(path)
        inst_comment, inst_col = _get_inline_comment(inst_map, key)
        if _is_retired(filename, dotted):
            retired_entries.append((path, inst_map[key], inst_comment, inst_col))
        else:
            unknown_keys.append(key)

    if unknown_keys:
        for idx, key in enumerate(unknown_keys):
            tmpl_map[key] = _clean_leaf_value(inst_map[key], indent)
            inst_comment, inst_col = _get_inline_comment(inst_map, key)
            if inst_comment:
                _set_inline_comment(tmpl_map, key, inst_comment, inst_col)
            if idx == 0:
                header = f"\n{INSTANCE_ONLY_TITLE}" if indent == 0 else INSTANCE_ONLY_TITLE
                tmpl_map.yaml_set_comment_before_after_key(key, before=header, indent=indent)


def rebuild_config_text(
    filename: str,
    template_path: Path,
    instance_path: Path,
    take_default_paths: set[str] | None = None,
) -> str:
    """Rebuild one settings file in the template's layout and comments, keeping instance values
    and owner inline comments."""
    tmpl_doc = _load_rt_mapping(template_path)
    inst_text = instance_path.read_text(encoding="utf-8")
    body_text, existing_retired_lines = _split_retired_footer(inst_text)
    inst_doc = _load_rt_mapping_text(body_text, instance_path)

    retired_entries: list[tuple[tuple[str, ...], Any, str | None, int | None]] = []
    _merge_mapping(
        filename,
        tmpl_doc,
        inst_doc,
        prefix=(),
        indent=0,
        take_paths=set(take_default_paths or ()),
        retired_entries=retired_entries,
    )

    out = _dump_yaml(tmpl_doc)
    new_retired_lines = _serialize_retired_entries(retired_entries)
    all_retired_lines = existing_retired_lines + new_retired_lines
    if all_retired_lines:
        out = out.rstrip("\n") + "\n\n" + RETIRED_HEADER + "\n" + "\n".join(all_retired_lines) + "\n"
    return out


# ---------- inspect_instance ----------

def inspect_instance(
    inst: Instance,
    *,
    templates_dir: Path = TEMPLATES,
    changed_defaults_path: Path = CHANGED_DEFAULTS_FILE,
) -> UpgradePlan:
    """Compare an instance against the current templates without modifying anything."""
    kind = inst.kind
    if kind not in KINDS:
        raise UpgradeError(f"config/instance.yaml has unknown kind {kind!r}; expected one of {', '.join(KINDS)}")

    defaults = load_changed_defaults(changed_defaults_path)
    by_file: dict[str, dict[str, list[ChangedDefault]]] = {}
    for cd in defaults:
        by_file.setdefault(cd.file, {}).setdefault(cd.setting, []).append(cd)

    config_reports: list[ConfigFileReport] = []
    for name, tmpl_path in template_config_files(kind, templates_dir):
        inst_path = inst.config_dir / name
        if not inst_path.is_file():
            config_reports.append(ConfigFileReport(
                name=name,
                template_path=tmpl_path,
                instance_path=inst_path,
                missing_file=True,
            ))
            continue

        tmpl_text = tmpl_path.read_text(encoding="utf-8")
        tmpl_doc = _load_rt_mapping(tmpl_path)
        tmpl_lines = tmpl_text.splitlines()
        inst_text = inst_path.read_text(encoding="utf-8")
        inst_doc = _load_rt_mapping(inst_path)

        missing: list[MissingSetting] = []
        extra: list[ExtraSetting] = []
        changed_matches: list[ChangedDefaultMatch] = []
        owner_choices: list[OwnerChoice] = []

        _compare_mappings(
            name,
            tmpl_doc,
            tmpl_lines,
            inst_doc,
            by_file.get(name, {}),
            prefix=(),
            missing=missing,
            extra=extra,
            changed_matches=changed_matches,
            owner_choices=owner_choices,
        )

        misplaced = _find_misplaced_settings(name, tmpl_doc, extra, missing)

        # Check whether rebuilding into the template's comments and layout would change the file.
        # Skip the rebuild check only when the instance file is already byte-identical to the template.
        layout_differs = False
        if inst_text != tmpl_text:
            rebuilt = rebuild_config_text(name, tmpl_path, inst_path)
            layout_differs = (rebuilt != inst_text)

        config_reports.append(ConfigFileReport(
            name=name,
            template_path=tmpl_path,
            instance_path=inst_path,
            missing_file=False,
            missing_settings=tuple(missing),
            extra_settings=tuple(extra),
            misplaced_settings=tuple(misplaced),
            changed_defaults=tuple(changed_matches),
            owner_choices=tuple(owner_choices),
            layout_differs=layout_differs,
        ))

    role_reports: list[RoleReport] = []
    tmpl_roles_dir = templates_dir / "roles"
    inst_roles_dir = inst.path / "roles"
    if tmpl_roles_dir.is_dir():
        for tmpl_role in sorted(tmpl_roles_dir.iterdir()):
            if not tmpl_role.is_file():
                continue
            inst_role = inst_roles_dir / tmpl_role.name
            tmpl_text = tmpl_role.read_text(encoding="utf-8")
            if not inst_role.is_file():
                role_reports.append(RoleReport(
                    name=tmpl_role.name,
                    template_path=tmpl_role,
                    instance_path=inst_role,
                    missing=True,
                ))
            else:
                inst_text = inst_role.read_text(encoding="utf-8")
                if inst_text != tmpl_text:
                    role_reports.append(RoleReport(
                        name=tmpl_role.name,
                        template_path=tmpl_role,
                        instance_path=inst_role,
                        missing=False,
                        diff=_role_diff(tmpl_role.name, inst_text, tmpl_text),
                    ))

    missing_assignments: list[str] = []
    tmpl_assign_dir = templates_dir / "assignments"
    inst_assign_dir = inst.path / "assignments"
    if tmpl_assign_dir.is_dir():
        for tmpl_file in sorted(tmpl_assign_dir.iterdir()):
            if not tmpl_file.is_file():
                continue
            if not (inst_assign_dir / tmpl_file.name).is_file():
                missing_assignments.append(tmpl_file.name)

    return UpgradePlan(
        instance=inst.path,
        kind=kind,
        configs=tuple(config_reports),
        roles=tuple(role_reports),
        missing_assignments=tuple(missing_assignments),
    )


# ---------- validation (engine's own readers & checks) ----------

def _placeholder(value: object) -> bool:
    return not value or str(value).startswith("REPLACE_WITH")


def _validate_data_config(inst: Instance) -> None:
    data = inst.data_settings
    if not data.get("history_start"):
        raise ConfigError("history_start is not set in config/data.yaml")
    parse_date(data["history_start"])
    if data.get("market_days_start"):
        parse_date(data["market_days_start"])
    if data.get("cap_date"):
        parse_date(data["cap_date"])

    source = data.get("funds_source") or "massive"
    if source not in FUNDS_SOURCES:
        raise ConfigError(f"funds_source in config/data.yaml must be one of {', '.join(FUNDS_SOURCES)}, not {source!r}")

    cache_mb = data.get("cache_limit_mb", 2048)
    if (isinstance(cache_mb, bool) or not isinstance(cache_mb, (int, float))
            or not math.isfinite(cache_mb) or cache_mb <= 0):
        raise ConfigError("cache_limit_mb in config/data.yaml must be a finite positive number")
    _ = inst.cache_limit_bytes

    massive = data.get("massive")
    if massive is not None:
        if not isinstance(massive, dict):
            raise ConfigError("massive must be a mapping in config/data.yaml")
        conc = massive.get("max_concurrent_requests", 5)
        if isinstance(conc, bool) or not isinstance(conc, int) or conc < 1:
            raise ConfigError("massive.max_concurrent_requests must be at least 1 in config/data.yaml")

    yahoo = data.get("yahoo")
    if yahoo is not None:
        if not isinstance(yahoo, dict):
            raise ConfigError("yahoo must be a mapping in config/data.yaml")
        interval = yahoo.get("min_seconds_between_requests", 1.0)
        if (isinstance(interval, bool) or not isinstance(interval, (int, float))
                or not math.isfinite(interval) or interval < 0.5):
            raise ConfigError("yahoo.min_seconds_between_requests in config/data.yaml must be a number of at least 0.5")

    intraday = data.get("intraday")
    if intraday is not None:
        if not isinstance(intraday, dict):
            raise ConfigError("intraday must be a mapping in config/data.yaml")
        if not isinstance(intraday.get("extended_hours", False), bool):
            raise ConfigError("intraday.extended_hours must be true or false in config/data.yaml")
        parse_date(intraday.get("history_start", "2017-01-01"))
        from .intraday import developer_settings
        developer_settings(inst)

    quality = data.get("quality")
    if quality is not None:
        if not isinstance(quality, dict):
            raise ConfigError("quality must be a mapping in config/data.yaml")
        for key in ("jump_threshold", "intraday_price_tolerance", "intraday_volume_tolerance"):
            if key in quality and quality[key] is not None:
                val = quality[key]
                if (isinstance(val, bool) or not isinstance(val, (int, float))
                        or not math.isfinite(val) or val < 0):
                    raise ConfigError(f"quality.{key} in config/data.yaml must be a non-negative number")
        if "max_listed_items" in quality and quality["max_listed_items"] is not None:
            val = quality["max_listed_items"]
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ConfigError("quality.max_listed_items in config/data.yaml must be a whole number of at least 1")


def _validate_storage_config(inst: Instance) -> None:
    """Validate config/storage.yaml with the same rules as `open_storage`, without creating
    directories on disk or making network/credential calls."""
    cfg = inst.load_config("storage")
    backend = cfg.get("backend")
    if backend == "local":
        local = cfg.get("local")
        if not isinstance(local, dict):
            raise ConfigError("storage.local must be a mapping in config/storage.yaml")
        raw = local.get("lake_path")
        if _placeholder(raw):
            raise ConfigError("storage.local.lake_path is not set")
        root = Path(str(raw)).expanduser()
        if not root.is_absolute():
            root = inst.path / root
        root = root.resolve()
        if root == Path(root.anchor):
            raise ConfigError("the filesystem root cannot be a lake folder")
        if root == inst.path or root in inst.path.parents:
            raise ConfigError("the lake folder must not be the instance directory or contain it")
        for reserved in (inst.config_dir, inst.cache_dir, inst.ledger_dir, inst.reports_dir, inst.secrets_dir):
            if root == reserved or reserved in root.parents or root in reserved.parents:
                raise ConfigError("the lake folder must not overlap config, cache, ledger, reports or secrets")
        return
    if backend == "s3":
        s3 = cfg.get("s3")
        if not isinstance(s3, dict):
            raise ConfigError("storage.s3 must be a mapping in config/storage.yaml")
        for key in ("bucket", "lake_folder", "region"):
            if _placeholder(s3.get(key)):
                raise ConfigError(f"storage.s3.{key} is not set in {inst.config_dir / 'storage.yaml'}")
        try:
            normalize_key(s3["lake_folder"])
        except StorageError as e:
            raise ConfigError(f"storage.s3.lake_folder in {inst.config_dir / 'storage.yaml'}: {e}") from None
        if "use_sha256_checksum" in s3 and not isinstance(s3["use_sha256_checksum"], bool):
            raise ConfigError("storage.s3.use_sha256_checksum must be true or false in config/storage.yaml")
        return
    raise ConfigError("storage.backend must be 'local' or 's3'")


def validate_instance_configs(inst: Instance, *, templates_dir: Path = TEMPLATES) -> None:
    """Load and validate every settings file using the engine's own readers and checks."""
    fresh = Instance(inst.path)
    kind = fresh.kind
    if kind not in KINDS:
        raise ConfigError(f"config/instance.yaml: kind must be one of {', '.join(KINDS)}")

    # Ensure every template settings file parses cleanly as a YAML mapping.
    for name, _ in template_config_files(kind, templates_dir):
        fresh.load_config(name.removesuffix(".yaml"))

    # Engine readers and checks for each settings file.
    _ = fresh.universe
    all_wanted(fresh)                   # universe.yaml: series and more_series
    series_settings(fresh)              # data.yaml: series
    simulator_settings(fresh)           # costs.yaml, constraints.yaml, universe.yaml
    research_settings(fresh)            # research.yaml
    evaluation_config(fresh)            # evaluation.yaml (resolves gates thresholds & checks)
    RunnerConfig.from_instance(fresh)   # runner.yaml
    load_budget(fresh)                  # budgets.yaml (per_run)
    budgets_raw = fresh.load_config("budgets")
    if "models" in budgets_raw and budgets_raw["models"] is not None and not isinstance(budgets_raw["models"], dict):
        raise ConfigError("config/budgets.yaml: models must hold a mapping")
    for role in MODEL_KEYS:
        effort_for(fresh, role)         # budgets.yaml (efforts)
    load_agents_config(fresh)           # agents.yaml
    load_sets(fresh)                    # assignment_sets.yaml; what a set needs is checked when a round is drawn
    _validate_data_config(fresh)        # data.yaml
    _validate_storage_config(fresh)     # storage.yaml
    ledger_copies_settings(fresh)       # storage.yaml: ledger_copies

    answers_example = fresh.config_dir / "known_answers.example.yaml"
    if answers_example.is_file():
        load_answers(answers_example)


# ---------- backup, restore & apply ----------

def _create_backup(inst: Instance) -> tuple[Path, bool]:
    """Copy `config/` and (if present) `roles/` into a dated backup folder inside the instance.
    Returns (backup_dir, roles_existed)."""
    backups_root = inst.path / "backups"
    backups_root.mkdir(exist_ok=True)
    os.chmod(backups_root, 0o700)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_dir = backups_root / f"upgrade-{stamp}"
    n = 2
    while backup_dir.exists():
        backup_dir = backups_root / f"upgrade-{stamp}-{n}"
        n += 1
    backup_dir.mkdir(mode=0o700)

    shutil.copytree(inst.config_dir, backup_dir / "config")
    roles_dir = inst.path / "roles"
    roles_existed = roles_dir.is_dir()
    if roles_existed:
        shutil.copytree(roles_dir, backup_dir / "roles")
    return backup_dir, roles_existed


def _replace_dir_from_backup(backup_src: Path, target: Path) -> None:
    tmp = target.parent / f".{target.name}.restore-{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(backup_src, tmp)
    old = target.parent / f".{target.name}.failed-{os.getpid()}"
    if old.exists():
        shutil.rmtree(old)
    if target.exists():
        os.replace(target, old)
    os.replace(tmp, target)
    if old.exists():
        shutil.rmtree(old, ignore_errors=True)


def _restore_backup(
    inst: Instance,
    backup_dir: Path,
    roles_existed: bool,
    copied_assignments: list[Path],
    created_assignments_dir: bool,
) -> None:
    _replace_dir_from_backup(backup_dir / "config", inst.config_dir)
    roles_dir = inst.path / "roles"
    if roles_existed:
        _replace_dir_from_backup(backup_dir / "roles", roles_dir)
    elif roles_dir.exists():
        shutil.rmtree(roles_dir, ignore_errors=True)
    for path in copied_assignments:
        path.unlink(missing_ok=True)
    if created_assignments_dir:
        assign_dir = inst.path / "assignments"
        if assign_dir.is_dir() and not any(assign_dir.iterdir()):
            assign_dir.rmdir()


def _reject_symlinks(inst: Instance) -> None:
    """Refuse to apply upgrades when config/, roles/, assignments/ or entries inside them
    are symbolic links, since writing through a link modifies its target and rollback cannot
    restore external targets."""
    for folder in (inst.config_dir, inst.path / "roles", inst.path / "assignments"):
        if folder.is_symlink():
            raise UpgradeError(f"refusing to upgrade through symbolic link: {folder}")
        if not folder.is_dir():
            continue
        for root, dirs, files in os.walk(folder, followlinks=False):
            root_path = Path(root)
            for entry in (*dirs, *files):
                p = root_path / entry
                if p.is_symlink():
                    raise UpgradeError(f"refusing to upgrade through symbolic link: {p}")


def apply_upgrade(
    inst: Instance,
    *,
    update_roles: bool = False,
    take_new_defaults: bool = False,
    templates_dir: Path = TEMPLATES,
    changed_defaults_path: Path = CHANGED_DEFAULTS_FILE,
    on_backup: Any = None,
) -> UpgradeResult:
    """Apply the upgrade to `inst`. Returns `UpgradeResult`.

    Does nothing (and creates no backup) when the instance already has nothing to update.
    Raises `UpgradeError` (after restoring the backup) if post-write validation fails.
    """
    plan = inspect_instance(inst, templates_dir=templates_dir, changed_defaults_path=changed_defaults_path)
    if not plan.has_pending_changes(update_roles=update_roles, take_new_defaults=take_new_defaults):
        return UpgradeResult(
            plan=plan,
            backup_dir=None,
            updated_configs=(),
            copied_configs=(),
            copied_roles=(),
            updated_roles=(),
            copied_assignments=(),
        )

    _reject_symlinks(inst)
    backup_dir, roles_existed = _create_backup(inst)
    if on_backup is not None:
        on_backup(backup_dir)

    updated_configs: list[str] = []
    copied_configs: list[str] = []
    copied_roles: list[str] = []
    updated_roles: list[str] = []
    copied_assignment_paths: list[Path] = []
    created_assignments_dir = False

    try:
        for cfg in plan.configs:
            if not cfg.will_update(take_new_defaults=take_new_defaults):
                continue
            if cfg.missing_file:
                shutil.copyfile(cfg.template_path, cfg.instance_path)
                copied_configs.append(cfg.name)
            else:
                take_paths = {m.path for m in cfg.changed_defaults} if take_new_defaults else set()
                new_text = rebuild_config_text(cfg.name, cfg.template_path, cfg.instance_path, take_paths)
                old_text = cfg.instance_path.read_text(encoding="utf-8")
                if new_text != old_text:
                    cfg.instance_path.write_text(new_text, encoding="utf-8")
                    updated_configs.append(cfg.name)

        roles_to_write = [r for r in plan.roles if r.will_update(update_roles=update_roles)]
        if roles_to_write:
            (inst.path / "roles").mkdir(exist_ok=True)
            for role in roles_to_write:
                shutil.copyfile(role.template_path, role.instance_path)
                if role.missing:
                    copied_roles.append(role.name)
                else:
                    updated_roles.append(role.name)

        if plan.missing_assignments:
            assign_dir = inst.path / "assignments"
            if not assign_dir.exists():
                assign_dir.mkdir()
                created_assignments_dir = True
            for name in plan.missing_assignments:
                dest = assign_dir / name
                copied_assignment_paths.append(dest)
                shutil.copyfile(templates_dir / "assignments" / name, dest)

        validate_instance_configs(inst, templates_dir=templates_dir)
    except (ConfigError, RunnerError, AgentError, UpgradeError, yaml.YAMLError, ValueError, TypeError, OverflowError, OSError) as e:
        _restore_backup(inst, backup_dir, roles_existed, copied_assignment_paths, created_assignments_dir)
        raise UpgradeError(
            f"upgraded settings failed validation (restored backup from {backup_dir}): {e}"
        ) from None

    return UpgradeResult(
        plan=plan,
        backup_dir=backup_dir,
        updated_configs=tuple(updated_configs),
        copied_configs=tuple(copied_configs),
        copied_roles=tuple(copied_roles),
        updated_roles=tuple(updated_roles),
        copied_assignments=tuple(p.name for p in copied_assignment_paths),
    )


# ---------- report formatting ----------

def format_report(plan: UpgradePlan) -> str:
    """Format a human-readable dry-run report of everything that differs from the templates."""
    lines: list[str] = [f"Instance: {plan.instance} ({plan.kind})"]
    if not plan.has_any_findings:
        lines.append("Up to date: nothing differs from the current templates.")
        return "\n".join(lines) + "\n"

    config_with_findings = [c for c in plan.configs if c.has_findings]
    if config_with_findings:
        lines.append("")
        lines.append("config/:")
        for cfg in config_with_findings:
            if cfg.missing_file:
                lines.append(f"  {cfg.name}: missing file (will be copied from template on --apply)")
                continue
            lines.append(f"  {cfg.name}:")
            if cfg.missing_settings:
                lines.append("    Missing settings (in template, absent from instance):")
                for m in cfg.missing_settings:
                    suffix = f"  # {m.comment}" if m.comment else ""
                    lines.append(f"      + {m.path}: {_format_value(m.template_value)}{suffix}")
            retired = [e for e in cfg.extra_settings if e.retired]
            if retired:
                lines.append("    Retired settings (known retired; ignored by the engine):")
                for e in retired:
                    lines.append(f"      - {e.path}: {_format_value(e.value)} [retired]")
            if cfg.misplaced_settings:
                lines.append("    Settings in the wrong section (left where they are):")
                for ms in cfg.misplaced_settings:
                    targets = " or ".join(ms.template_paths)
                    lines.append(
                        f"      ! {ms.path}: {_format_value(ms.value)} "
                        f"({ms.path} is not a setting; the template has {targets})"
                    )
            misplaced_paths = {ms.path for ms in cfg.misplaced_settings}
            unknown = [e for e in cfg.extra_settings if not e.retired and e.path not in misplaced_paths]
            if unknown:
                lines.append("    Unknown settings (not in template; kept under instance-only section):")
                for e in unknown:
                    lines.append(f"      ? {e.path}: {_format_value(e.value)} [unknown]")
            if cfg.changed_defaults:
                lines.append("    Changed template defaults (kept unless --take-new-defaults is passed):")
                for cd in cfg.changed_defaults:
                    lines.append(
                        f"      ! {cd.path}: {_format_value(cd.instance_value)} (old default) "
                        f"-> {_format_value(cd.template_value)} (new template default)"
                    )
                    lines.append(f"        why: {cd.why}")
            if cfg.owner_choices:
                lines.append("    Owner's choices (kept as-is):")
                for oc in cfg.owner_choices:
                    lines.append(
                        f"      * {oc.path}: {_format_value(oc.instance_value)} "
                        f"(template: {_format_value(oc.template_value)})"
                    )
            if cfg.layout_differs and not cfg.missing_settings and not retired:
                lines.append("    Comments or layout differ from the template (will be rebuilt on --apply).")

    if plan.roles:
        lines.append("")
        lines.append("roles/:")
        for role in plan.roles:
            if role.missing:
                lines.append(f"  {role.name}: missing (will be copied from template on --apply)")
            else:
                lines.append(f"  {role.name}: differs from template (pass --apply --roles to replace)")
                for diff_line in role.diff.splitlines():
                    lines.append(f"    {diff_line}")

    if plan.missing_assignments:
        lines.append("")
        lines.append("assignments/ (missing template assignments):")
        for name in plan.missing_assignments:
            lines.append(f"  + {name}")

    lines.append("")
    hints: list[str] = []
    if plan.has_pending_changes():
        hints.append("Re-run with --apply to write template updates (a backup is saved first).")
    else:
        hints.append("No automatic template updates to apply.")
    if any(c.changed_defaults for c in plan.configs):
        hints.append("Add --take-new-defaults with --apply to adopt the new template defaults listed above.")
    if any(not r.missing for r in plan.roles):
        hints.append("Add --roles with --apply to replace differing role texts with the templates.")
    lines.extend(hints)
    return "\n".join(lines) + "\n"
