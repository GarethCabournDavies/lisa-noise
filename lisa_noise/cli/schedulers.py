# Licensed under an apache style license -- see LICENSE.md
from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pycondor

logger = logging.getLogger(__name__)


# ── Shared job description ────────────────────────────────────────────────────


@dataclass
class JobSpec:
    """Scheduler-agnostic description of the pipeline jobs.

    Built once from config; consumed by each scheduler backend.
    """

    executable: str
    config_path: Path
    output_dir: Path
    log_dir: Path
    submit_dir: Path
    n_segments: int
    request_memory: str
    request_cpus: str
    accounting_tag: str  # empty string means no tag

    @classmethod
    def from_config(
        cls, config: dict[str, Any], config_path: str, n_segments: int
    ) -> JobSpec:
        config_abspath = Path(config_path).expanduser().resolve()
        config_dir = config_abspath.parent

        output_dir_cfg = Path(str(config["general"]["output_directory"])).expanduser()
        output_dir = (
            output_dir_cfg
            if output_dir_cfg.is_absolute()
            else (config_dir / output_dir_cfg).resolve()
        )

        scheduler_cfg = config.get("condor", config.get("slurm", {}))
        env_path_cfg = str(scheduler_cfg.get("environment_path", "")).strip()
        if env_path_cfg:
            env_path = Path(env_path_cfg).expanduser()
            env_path = (
                env_path
                if env_path.is_absolute()
                else (config_dir / env_path).resolve()
            )
            venv_root = env_path if env_path.name == ".venv" else env_path / ".venv"
            executable = str(venv_root / "bin" / "lisa-noise-pipe")
        else:
            executable = "lisa-noise-pipe"

        return cls(
            executable=executable,
            config_path=config_abspath,
            output_dir=output_dir,
            log_dir=output_dir / "logs",
            submit_dir=output_dir / "submit",
            n_segments=n_segments,
            request_memory=str(scheduler_cfg.get("request_memory", "4 GB")),
            request_cpus=str(scheduler_cfg.get("request_cpus", 1)),
            accounting_tag=str(scheduler_cfg.get("accounting_tag", "")).strip(),
        )

    def run_args(self, segment_idx: int) -> str:
        return f"run --config {self.config_path} --segment {segment_idx}"

    def collect_args(self) -> str:
        return f"collect --config {self.config_path}"


# ── Condor backend ────────────────────────────────────────────────────────────


def build_condor(
    config: dict[str, Any], config_path: str, n_segments: int, submit: bool
) -> None:
    """Write Condor submit files and a DAGMan DAG via pycondor, then optionally submit."""
    spec = JobSpec.from_config(config, config_path, n_segments)

    extra_lines = (
        [f"accounting_group = {spec.accounting_tag}"] if spec.accounting_tag else None
    )

    shared = dict(
        executable=spec.executable,
        request_memory=spec.request_memory,
        request_cpus=spec.request_cpus,
        extra_lines=extra_lines,
        submit=str(spec.submit_dir),
        log=str(spec.log_dir),
        output=str(spec.log_dir),
        error=str(spec.log_dir),
    )

    dag = pycondor.Dagman(name="pipeline", submit=str(spec.submit_dir))

    run_job = pycondor.Job(name="run", dag=dag, **shared)
    for i in range(spec.n_segments):
        run_job.add_arg(spec.run_args(i), name=f"segment_{i}")

    collect_job = pycondor.Job(
        name="collect", arguments=spec.collect_args(), dag=dag, **shared
    )

    collect_job.add_parent(run_job)
    dag.build(makedirs=True, fancyname=False)

    logger.info(
        "Condor DAG → %s  (%d segment jobs + collect)",
        spec.submit_dir / "pipeline.submit",
        n_segments,
    )

    if submit:
        result = dag.submit_dag(fancyname=False)
        if result.returncode != 0:
            sys.exit(f"condor_submit_dag failed (return code {result.returncode})")


# ── Slurm backend ─────────────────────────────────────────────────────────────


def build_slurm(
    config: dict[str, Any], config_path: str, n_segments: int, submit: bool
) -> None:
    """Write a Slurm array batch script, then optionally submit via sbatch."""
    # TODO: implement using spec = JobSpec.from_config(config, config_path, n_segments)
    raise NotImplementedError("Slurm backend not yet implemented.")
