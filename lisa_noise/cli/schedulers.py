# Licensed under an apache style license -- see LICENSE.md
from __future__ import annotations
import os
import subprocess
import sys
from typing import Any


def build_condor(
    config: dict[str, Any], config_path: str, n_segments: int, submit: bool
) -> None:
    """Write Condor submit files and a DAGMan DAG, then optionally submit."""
    output_dir = str(config["general"]["output_directory"])
    condor_memory = str(config["condor"]["request_memory"])
    condor_cpus = str(config["condor"]["request_cpus"])
    accounting_tag = str(config["condor"].get("accounting_tag", "")).strip()
    accounting_line = (
        [f"accounting_group      = {accounting_tag}"] if accounting_tag else []
    )
    submit_dir = os.path.join(output_dir, "submit")
    log_dir = os.path.join(output_dir, "logs")
    os.makedirs(submit_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    # -- Per-segment run submit file ------------------------------------------
    run_sub = os.path.join(submit_dir, "run.sub")
    with open(run_sub, "w") as f:
        f.write(
            "\n".join(
                [
                    "executable            = lisa-noise-pipe",
                    f"arguments             = run --config {config_path} --segment $(segment_idx)",
                    f"output                = {log_dir}/segment_$(segment_idx).out",
                    f"error                 = {log_dir}/segment_$(segment_idx).err",
                    f"log                   = {log_dir}/run.log",
                    f"request_memory        = {condor_memory}",
                    f"request_cpus          = {condor_cpus}",
                ]
                + accounting_line
                + ["", "queue 1"]
            )
            + "\n"
        )

    # -- Collect submit file --------------------------------------------------
    collect_sub = os.path.join(submit_dir, "collect.sub")
    with open(collect_sub, "w") as f:
        f.write(
            "\n".join(
                [
                    "executable            = lisa-noise-pipe",
                    f"arguments             = collect --config {config_path}",
                    f"output                = {log_dir}/collect.out",
                    f"error                 = {log_dir}/collect.err",
                    f"log                   = {log_dir}/collect.log",
                    f"request_memory        = {condor_memory}",
                    f"request_cpus          = {condor_cpus}",
                ]
                + accounting_line
                + ["", "queue 1"]
            )
            + "\n"
        )

    # -- DAG file -------------------------------------------------------------
    dag_path = os.path.join(submit_dir, "pipeline.dag")
    dag_lines = _build_condor_dag(n_segments, run_sub, collect_sub)
    with open(dag_path, "w") as f:
        f.write("\n".join(dag_lines) + "\n")

    print(f"Condor DAG → {dag_path}  ({n_segments} segment jobs + collect)")

    if submit:
        result = subprocess.run(
            ["condor_submit_dag", dag_path],
            check=False,
        )
        if result.returncode != 0:
            sys.exit(f"condor_submit_dag failed (return code {result.returncode})")


def _build_condor_dag(
    n_segments: int,
    run_sub: str,
    collect_sub: str,
) -> list[str]:
    """Build DAGMan lines: all segment jobs then a collect job."""
    lines: list[str] = []

    segment_names = []
    for i in range(n_segments):
        name = f"segment_{i}"
        segment_names.append(name)
        lines.append(f"JOB {name} {run_sub}")
        lines.append(f'VARS {name} segment_idx="{i}"')

    lines.append(f"JOB collect {collect_sub}")
    lines.append(f"PARENT {' '.join(segment_names)} CHILD collect")

    return lines


def build_slurm(
    config: dict[str, Any], config_path: str, n_segments: int, submit: bool
) -> None:
    """TODO: Slurm scheduler support."""
    return None
