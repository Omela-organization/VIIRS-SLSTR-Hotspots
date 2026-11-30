"""CLI: запуск одного пролёта M0-M11 или одного шага."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from .config import load_config
from .logging import setup_logging
from .runner import Runner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="viirs_slstr_hotspots")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_flight = subparsers.add_parser("run-flight", help="Пройти все шаги M0-M11")
    run_flight.add_argument("--run-dir", type=Path, required=True)
    run_flight.add_argument("--config", type=Path, default=None)
    run_flight.add_argument("--polygon-file", type=Path, default=None)
    run_flight.add_argument("--force", action="store_true")

    run_step = subparsers.add_parser("run-step", help="Перезапустить один шаг")
    run_step.add_argument("--run-dir", type=Path, required=True)
    run_step.add_argument("--step", required=True)
    run_step.add_argument("--config", type=Path, default=None)
    run_step.add_argument("--force", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    runner = Runner(cfg, args.run_dir)
    runner.register_pipeline()

    if args.command == "run-flight":
        if args.polygon_file is not None:
            target = args.run_dir / "polygon.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            if args.polygon_file.resolve() != target.resolve():
                shutil.copyfile(args.polygon_file, target)
        runner.run(force=args.force)
    elif args.command == "run-step":
        runner.run_step(args.step)
    else:
        raise ValueError(f"Неизвестная команда: {args.command}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
