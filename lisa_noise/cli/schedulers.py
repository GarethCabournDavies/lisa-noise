# Licensed under an apache style license -- see LICENSE.md
from __future__ import annotations

import logging
import re
import shlex
import subprocess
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
    scheduler_cfg: dict[str, Any]

    @classmethod
    def from_config(
        cls,
        config: dict[str, Any],
        config_path: str,
        n_segments: int,
        scheduler: str = "condor",
    ) -> JobSpec:
        config_abspath = Path(config_path).expanduser().resolve()
        config_dir = config_abspath.parent

        # already absolute: load_config resolves it against the config file
        output_dir = Path(str(config["general"]["output_directory"]))

        scheduler_cfg = dict(config.get(scheduler) or {})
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
            scheduler_cfg=scheduler_cfg,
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


_MEMORY = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([KMGT]?)(?:i?B)?\s*$", re.IGNORECASE)


def slurm_memory(request_memory: str) -> str:
    """Convert a memory request such as ``"4 GB"`` to Slurm's ``--mem`` form (``"4G"``).

    A bare number is taken as megabytes, as Slurm does. Fractional values are
    rounded up in the next smaller unit.
    """
    match = _MEMORY.match(str(request_memory))
    if not match:
        raise ValueError(f"Cannot convert memory request {request_memory!r} for Slurm")
    value, unit = float(match.group(1)), (match.group(2) or "M").upper()
    units = "KMGT"
    while not value.is_integer() and unit != "K":
        value, unit = value * 1024, units[units.index(unit) - 1]
    return f"{int(-(-value // 1))}{unit}"


def _sbatch_header(spec: JobSpec, job_name: str, log_name: str) -> list[str]:
    """Return the ``#SBATCH`` lines shared by the segment and collect jobs."""
    cfg = spec.scheduler_cfg
    lines = [
        f"#SBATCH --job-name={job_name}",
        f"#SBATCH --output={spec.log_dir / log_name}",
        f"#SBATCH --cpus-per-task={spec.request_cpus}",
        f"#SBATCH --mem={slurm_memory(spec.request_memory)}",
    ]
    if spec.accounting_tag:
        lines.append(f"#SBATCH --account={spec.accounting_tag}")
    for key in ("partition", "time"):
        value = str(cfg.get(key) or "").strip()
        if value:
            lines.append(f"#SBATCH --{key}={value}")
    lines += [f"#SBATCH {arg}" for arg in cfg.get("extra_args") or []]
    return lines


def _write_script(path: Path, header: list[str], command: str) -> None:
    path.write_text(
        "#!/bin/bash\n" + "\n".join(header) + "\nset -euo pipefail\n" + command + "\n",
        encoding="utf-8",
    )
    path.chmod(0o755)


def build_slurm(
    config: dict[str, Any], config_path: str, n_segments: int, submit: bool
) -> None:
    """Write a Slurm array job for the segments and a dependent collect job.

    ``<output_directory>/submit/`` receives ``run.sbatch`` (one array task per
    segment), ``collect.sbatch`` and ``submit.sh``, which submits the array and
    then ``collect`` with an ``afterok`` dependency on every array task. With
    ``submit=True`` ``submit.sh`` is run.
    """
    if n_segments < 1:
        raise ValueError("n_segments must be at least 1")
    spec = JobSpec.from_config(config, config_path, n_segments, scheduler="slurm")
    spec.submit_dir.mkdir(parents=True, exist_ok=True)
    spec.log_dir.mkdir(parents=True, exist_ok=True)

    array = f"0-{n_segments - 1}"
    max_concurrent = int(spec.scheduler_cfg.get("max_concurrent") or 0)
    if max_concurrent > 0:
        array += f"%{max_concurrent}"
    executable = shlex.quote(spec.executable)
    config_arg = shlex.quote(str(spec.config_path))

    run_script = spec.submit_dir / "run.sbatch"
    _write_script(
        run_script,
        _sbatch_header(spec, "lisa-noise-run", "run_%A_%a.out")
        + [f"#SBATCH --array={array}"],
        f'exec {executable} run --config {config_arg} --segment "$SLURM_ARRAY_TASK_ID"',
    )
    collect_script = spec.submit_dir / "collect.sbatch"
    _write_script(
        collect_script,
        _sbatch_header(spec, "lisa-noise-collect", "collect_%j.out"),
        f"exec {executable} collect --config {config_arg}",
    )
    submit_script = spec.submit_dir / "submit.sh"
    submit_script.write_text(
        "#!/bin/bash\n"
        "# Submit the segment array, then collect once every segment succeeded.\n"
        "set -euo pipefail\n"
        f"run_id=$(sbatch --parsable {shlex.quote(str(run_script))})\n"
        "run_id=${run_id%%;*}\n"
        "collect_id=$(sbatch --parsable --dependency=afterok:$run_id "
        f"{shlex.quote(str(collect_script))})\n"
        'echo "Submitted segment array ${run_id} and collect job ${collect_id%%;*}"\n',
        encoding="utf-8",
    )
    submit_script.chmod(0o755)

    logger.info(
        "Slurm jobs → %s  (array of %d segment tasks + collect)",
        submit_script,
        n_segments,
    )

    if submit:
        result = subprocess.run(["bash", str(submit_script)], check=False)
        if result.returncode != 0:
            sys.exit(f"Slurm submission failed (return code {result.returncode})")
