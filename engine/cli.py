"""Command-line entry point: `research`."""
from __future__ import annotations

import argparse
import sys

from .config import ConfigError, resolve_instance
from .instance import InitError, init_instance


def _add_instance(p: argparse.ArgumentParser) -> None:
    p.add_argument("--instance", metavar="PATH", help="instance directory (or set RESEARCH_INSTANCE)")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="research", description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init", help="create an instance directory from the templates")
    p.add_argument("path")
    p.add_argument("--kind", choices=["research", "calibration"], default="research")
    p.set_defaults(func=cmd_init)
    return ap


def cmd_init(args) -> int:
    target = init_instance(args.path, args.kind)
    print(f"Created {args.kind} instance at {target}")
    print("Next: edit .env and config/*.yaml (storage.yaml, universe.yaml, data.yaml).")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except (ConfigError, InitError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
