# Licensed under an apache style license -- see LICENSE.md
from __future__ import annotations
import argparse
import logging
import os
import sys
from lisa_noise.cli.schedulers import build_condor, build_slurm
from lisa_noise.config import load_config, validate_config

logger = logging.getLogger(__name__)


def _resolve_n_segments(config: dict) -> int:
    """Resolve ``general.n_segments`` to a concrete count.

    Accepts an integer (process the first N segments) or the string ``"all"``
    (query the data file and use every segment). ``"all"`` is the safe default
    since it cannot drift out of sync with the file.
    """
    nseg = config["general"]["n_segments"]
    if isinstance(nseg, str) and nseg.strip().lower() == "all":
        from lisa_noise.io import count_segments

        return count_segments(config["general"]["input_file"])
    return int(nseg)


def _run_segment(config: dict, segment_idx: int) -> None:
    """Run inference for a single segment, skipping it if its output exists.

    Lets a killed ``run`` (or a re-submitted DAG) resume rather than redo
    already-finished segments.
    """
    from lisa_noise.pipeline.pipeline import Pipeline

    pipe = Pipeline.from_config(config, segment_idx=segment_idx)
    if pipe.output_path().exists():
        logger.info("[segment %d] Output already exists, skipping.", segment_idx)
        return
    result = pipe.execute()
    pipe.save(result)


def cmd_submit(args: argparse.Namespace) -> None:
    """Build DAG and submit files, then optionally submit to the scheduler."""
    config = load_config(args.config)
    validate_config(config)

    n_segments = _resolve_n_segments(config)
    logger.info("Found %d segments.", n_segments)

    if n_segments == 0:
        sys.exit("No segments found — check your config and data file.")

    os.makedirs(config["general"]["output_directory"], exist_ok=True)

    if args.scheduler == "condor":
        build_condor(config, args.config, n_segments, submit=args.submit)
    elif args.scheduler == "slurm":
        build_slurm(config, args.config, n_segments, submit=args.submit)


def cmd_run(args: argparse.Namespace) -> None:
    """Run one segment or all segments sequentially."""
    config = load_config(args.config)
    validate_config(config)

    if args.segment is not None:
        _run_segment(config, args.segment)
        return

    n_segments = _resolve_n_segments(config)
    if n_segments == 0:
        sys.exit("No segments found — check your config and data file.")

    os.makedirs(config["general"]["output_directory"], exist_ok=True)
    for segment_idx in range(n_segments):
        _run_segment(config, segment_idx)


def cmd_collect(args: argparse.Namespace) -> None:
    """Collect per-segment result files into a single combined HDF5 file."""
    from lisa_noise.io import collect_segments

    config = load_config(args.config)
    output_dir = config["general"]["output_directory"]
    out_path = os.path.join(output_dir, "combined_results.h5")

    logger.info("Collecting segment_*.h5 files from %s", output_dir)
    collect_segments(output_dir, out_path)
    logger.info("Combined results written to %s", out_path)


def main() -> None:
    SCHEDULERS = ["condor", "slurm"]

    parser = argparse.ArgumentParser(
        prog="lisa-noise-pipe",
        description="LISA noise pipeline orchestrator.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # -- submit ----------------------------------------------------------------
    sp = subparsers.add_parser(
        "submit",
        help="Build DAG and submit files for the chosen scheduler.",
    )
    sp.add_argument("--config", required=True, metavar="CONFIG.yaml")
    sp.add_argument(
        "--scheduler",
        choices=SCHEDULERS,
        required=True,
        help="Job scheduler backend.",
    )
    sp.add_argument(
        "--submit",
        action="store_true",
        help="Submit the DAG after writing files (default: write files only).",
    )

    # -- run -------------------------------------------------------------------
    rp = subparsers.add_parser(
        "run",
        help="Run all segments sequentially, or one segment in worker mode.",
    )
    rp.add_argument("--config", required=True, metavar="CONFIG.yaml")
    rp.add_argument("--segment", type=int, metavar="N")

    # -- collect ---------------------------------------------------------------
    cp = subparsers.add_parser(
        "collect",
        help="Merge per-segment result files into one combined HDF5 file.",
    )
    cp.add_argument("--config", required=True, metavar="CONFIG.yaml")

    args = parser.parse_args()
    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    dispatch = {
        "submit": cmd_submit,
        "run": cmd_run,
        "collect": cmd_collect,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
