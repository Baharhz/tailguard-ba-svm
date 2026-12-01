"""Command-line interface: `tailguard run` and `tailguard report`."""
from __future__ import annotations

import argparse
from pathlib import Path

from .evaluation import profile_config, run_experiment
from .methods import ALL_METHODS
from .reporting import generate_reports


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TailGuard–BA–SVM reproducible WDBC experiments")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Run nested experiment and generate all CSVs/figures")
    run.add_argument("--profile", choices=("smoke", "pilot", "paper"), default="smoke")
    run.add_argument("--outdir", default="results/smoke")
    run.add_argument("--methods", nargs="+", choices=ALL_METHODS,
                     default=list(ALL_METHODS), metavar="METHOD")
    run.add_argument("--seed", type=int, default=20260812)
    run.add_argument("--risk-estimator", choices=("topk", "exact"), default="exact")
    run.add_argument("--bats", type=int)
    run.add_argument("--iterations", type=int)
    run.add_argument("--outer-folds", type=int)
    run.add_argument("--outer-repeats", type=int)
    run.add_argument("--inner-folds", type=int)
    run.add_argument("--inner-repeats", type=int)
    run.add_argument("--calibration-folds", type=int)
    run.add_argument("--max-outer-evals", type=int)
    run.add_argument("--no-report", action="store_true")
    report = sub.add_parser("report", help="Regenerate figures/tables from previous raw CSVs")
    report.add_argument("--outdir", required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "report":
        generate_reports(Path(args.outdir))
        print(f"Regenerated reports in {args.outdir}")
        return
    config = profile_config(args.profile, **{
        key: getattr(args, key) for key in
        ("seed", "risk_estimator", "bats", "iterations", "outer_folds", "outer_repeats",
         "inner_folds", "inner_repeats", "calibration_folds", "max_outer_evals")
    })
    out = run_experiment(args.outdir, config, args.methods, make_reports=not args.no_report)
    print(f"Finished. Raw artifacts and reports: {out.resolve()}")


if __name__ == "__main__":
    main()
