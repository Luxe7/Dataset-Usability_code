"""Command line entrypoint."""

from __future__ import annotations

import argparse
import sys

from l4ee.core.config import load_experiment_config
from l4ee.pipeline import STAGES, run_all, run_stage


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser."""

    parser = argparse.ArgumentParser(prog="l4ee")
    subparsers = parser.add_subparsers(dest="command", required=True)

    for command in list(STAGES) + ["run-all"]:
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--config", required=True, help="Path to experiment config.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI main."""

    parser = build_parser()
    args = parser.parse_args(argv)
    config = load_experiment_config(args.config)

    if args.command == "run-all":
        run_all(config)
    else:
        run_stage(config, args.command)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main(sys.argv[1:]))
