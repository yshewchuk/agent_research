"""Split test files into balanced CI groups by measured GitHub run time.

Every `tests/test_*.py` file is kept whole in one group so module-scoped fixtures are built once,
and files not listed in `ci_weights.json` still receive a default weight and a group.
"""
from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable, Mapping
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_FILE = Path(__file__).with_name("ci_weights.json")
DEFAULT_GROUPS = 4
DEFAULT_WEIGHT = 5.0


def discover_tests(root: Path = REPO_ROOT) -> list[str]:
    """Every test module under `tests/`, as sorted POSIX paths relative to the repository root."""
    tests_dir = root / "tests"
    return sorted(p.relative_to(root).as_posix() for p in tests_dir.rglob("test_*.py"))


def load_weights(path: Path = WEIGHTS_FILE) -> dict[str, float]:
    """Read per-file seconds from `ci_weights.json`."""
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must map test paths to seconds")
    weights: dict[str, float] = {}
    for key, value in raw.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid weight for {key!r}: {value!r}")
        weights[str(key)] = float(value)
    return weights


def assign_groups(
    files: Iterable[str],
    weights: Mapping[str, float],
    groups: int = DEFAULT_GROUPS,
    *,
    default_weight: float = DEFAULT_WEIGHT,
) -> list[list[str]]:
    """Assign each whole file to one of `groups` balanced buckets (longest processing time first)."""
    if isinstance(groups, bool) or not isinstance(groups, int) or groups < 1:
        raise ValueError(f"groups must be a positive integer, got {groups!r}")
    ordered = sorted(
        files,
        key=lambda path: (-float(weights.get(path, default_weight)), path),
    )
    buckets: list[list[str]] = [[] for _ in range(groups)]
    totals = [0.0] * groups
    for path in ordered:
        weight = float(weights.get(path, default_weight))
        target = min(range(groups), key=lambda i: (totals[i], len(buckets[i]), i))
        buckets[target].append(path)
        totals[target] += weight
    return buckets


def group_files(
    group: int,
    groups: int = DEFAULT_GROUPS,
    *,
    root: Path = REPO_ROOT,
    weights_path: Path = WEIGHTS_FILE,
) -> list[str]:
    """Files for 1-based `group` out of `groups`."""
    buckets = assign_groups(discover_tests(root), load_weights(weights_path), groups)
    if not 1 <= group <= len(buckets):
        raise ValueError(f"group must be between 1 and {len(buckets)}, got {group!r}")
    return buckets[group - 1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="List test files for a CI matrix group.")
    parser.add_argument("--group", type=int, help="1-based group index to print")
    parser.add_argument("--groups", type=int, default=DEFAULT_GROUPS, help="total number of groups")
    parser.add_argument("--summary", action="store_true", help="print group counts and total weights")
    args = parser.parse_args(argv)

    weights = load_weights()
    files = discover_tests()
    buckets = assign_groups(files, weights, args.groups)
    if args.summary:
        for i, bucket in enumerate(buckets, 1):
            total = sum(weights.get(f, DEFAULT_WEIGHT) for f in bucket)
            print(f"group {i}: {len(bucket)} files, {total:.1f}s")
        return 0
    if args.group is None:
        parser.error("pass --group N or --summary")
    if not 1 <= args.group <= len(buckets):
        parser.error(f"--group must be between 1 and {len(buckets)}")
    for path in buckets[args.group - 1]:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
