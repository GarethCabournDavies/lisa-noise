# Licensed under an apache style license -- see LICENSE.md

from __future__ import annotations

import argparse
import os
import sys

from lisa_noise.cli.schedulers import submit_condor, submit_slurm
from lisa_noise.config import Config


def cmd_submit(args: argparse.Namespace) -> None:
    """Count segments and submit jobs to the chosen scheduler."""
    config = Config(args.config)

    n_segments = config.n_segments
    print(f"Found {n_segments} segments.")

    if n_segments == 0:
        sys.exit("No segments found — check your config and data file.")

    os.makedirs(config.output_dir, exist_ok=True)

    if args.scheduler == "condor":
        submit_condor(config, n_segments, args.dry_run)
    elif args.scheduler == "slurm":
        submit_slurm(config, n_segments, args.dry_run)


def cmd_run(args: argparse.Namespace) -> None:
    """Worker mode: run inference for one segment."""
    from lisa_noise.cli.pipeline import Pipeline

    pipe = Pipeline.from_config(args.config, segment_idx=args.segment)
    pipe.initialise()
    pipe.run()
    pipe.save()


def cmd_collect(args: argparse.Namespace) -> None:
    """Collect per-segment PSD summaries into a (3, 3, Nf, Nt) array."""
    return None


SCHEDULERS = ["condor", "slurm"]


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="lisa-noise-pipe",
        description="LISA noise pipeline orchestrator.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # -- submit ----------------------------------------------------------------
    sp = subparsers.add_parser(
        "submit",
        help="Count segments and submit jobs to a scheduler.",
    )
    sp.add_argument("--config", required=True, metavar="CONFIG.yaml")
    sp.add_argument(
        "--scheduler",
        choices=SCHEDULERS,
        required=True,
        help="Job scheduler backend.",
    )
    sp.add_argument(
        "--dry-run",
        action="store_true",
        help="Write submit files but do not launch jobs.",
    )

    # -- run -------------------------------------------------------------------
    rp = subparsers.add_parser(
        "run",
        help="Run inference for one segment (worker mode).",
    )
    rp.add_argument("--config", required=True, metavar="CONFIG.yaml")
    rp.add_argument("--segment", type=int, required=True, metavar="N")

    # -- collect ---------------------------------------------------------------
    cp = subparsers.add_parser(
        "collect",
        help="Aggregate segment outputs into a (3, 3, Nf, Nt) covariance array.",
    )
    cp.add_argument("--config", required=True, metavar="CONFIG.yaml")

    args = parser.parse_args()

    dispatch = {
        "submit": cmd_submit,
        "run": cmd_run,
        "collect": cmd_collect,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
