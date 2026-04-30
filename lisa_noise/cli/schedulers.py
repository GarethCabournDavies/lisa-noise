# Licensed under an apache style license -- see LICENSE.md
from __future__ import annotations
import subprocess
import sys
from pathlib import Path
from typing import Any


def build_condor(
    config: dict[str, Any], config_path: str, n_segments: int, submit: bool
) -> None:
    """Write Condor submit files and a DAGMan DAG, then optionally submit."""
    config_abspath = Path(config_path).expanduser().resolve()
    config_dir = config_abspath.parent
    # set output directory
    output_dir_cfg = Path(str(config["general"]["output_directory"])).expanduser()
    output_dir = (
        output_dir_cfg
        if output_dir_cfg.is_absolute()
        else (config_dir / output_dir_cfg).resolve()
    )

    # find the python environement path
    env_path_cfg = str(config["condor"].get("environment_path", "")).strip()
    if env_path_cfg:
        env_path = Path(env_path_cfg).expanduser()
        env_path = (
            env_path if env_path.is_absolute() else (config_dir / env_path).resolve()
        )
        venv_root = env_path if env_path.name == ".venv" else env_path / ".venv"
        executable = str(venv_root / "bin" / "lisa-noise-pipe")
    else:
        executable = "lisa-noise-pipe"

    # set run and collect arguments
    run_arguments = f'run --config "{config_abspath}" --segment $(segment_idx)'
    collect_arguments = f'collect --config "{config_abspath}"'

    condor_memory = str(config["condor"]["request_memory"])
    condor_cpus = str(config["condor"]["request_cpus"])
    accounting_tag = str(config["condor"].get("accounting_tag", "")).strip()
    accounting_line = (
        [f"accounting_group      = {accounting_tag}"] if accounting_tag else []
    )

    # set outputs and logs directories
    submit_dir = output_dir / "submit"
    log_dir = output_dir / "logs"
    submit_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # -- Per-segment run submit file ------------------------------------------
    run_sub = submit_dir / "run.sub"
    with run_sub.open("w") as f:
        f.write(
            "\n".join(
                [
                    f"executable            = {executable}",
                    f"arguments             = {run_arguments}",
                    f"output                = {log_dir / 'segment_$(segment_idx).out'}",
                    f"error                 = {log_dir / 'segment_$(segment_idx).err'}",
                    f"log                   = {log_dir / 'run.log'}",
                    f"request_memory        = {condor_memory}",
                    f"request_cpus          = {condor_cpus}",
                ]
                + accounting_line
                + ["", "queue 1"]
            )
            + "\n"
        )

    # -- Collect submit file --------------------------------------------------
    collect_sub = submit_dir / "collect.sub"
    with collect_sub.open("w") as f:
        f.write(
            "\n".join(
                [
                    f"executable            = {executable}",
                    f"arguments             = {collect_arguments}",
                    f"output                = {log_dir / 'collect.out'}",
                    f"error                 = {log_dir / 'collect.err'}",
                    f"log                   = {log_dir / 'collect.log'}",
                    f"request_memory        = {condor_memory}",
                    f"request_cpus          = {condor_cpus}",
                ]
                + accounting_line
                + ["", "queue 1"]
            )
            + "\n"
        )

    # -- DAG file -------------------------------------------------------------
    dag_path = submit_dir / "pipeline.dag"
    dag_lines = _build_condor_dag(n_segments, run_sub, collect_sub)
    with dag_path.open("w") as f:
        f.write("\n".join(dag_lines) + "\n")

    print(f"Condor DAG → {dag_path}  ({n_segments} segment jobs + collect)")

    if submit:
        result = subprocess.run(
            ["condor_submit_dag", str(dag_path)],
            check=False,
        )
        if result.returncode != 0:
            sys.exit(f"condor_submit_dag failed (return code {result.returncode})")


def _build_condor_dag(
    n_segments: int,
    run_sub: Path,
    collect_sub: Path,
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
