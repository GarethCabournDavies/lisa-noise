# Licensed under an apache style license -- see LICENSE.md

"""Tests for the CLI layer: config loading, DAG/submit file generation, and
pipeline dispatch. External processes (condor_submit_dag) and pipeline
internals (data loading, MCMC) are mocked out."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from omegaconf import OmegaConf

# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture
def cfg_path(tmp_path):
    """Minimal config YAML covering all keys accessed by the CLI."""
    cfg = {
        "general": {
            "n_segments": 3,
            "input_file": str(tmp_path / "input.h5"),
            "output_directory": str(tmp_path / "output"),
            "model": "modelled",
        },
        "condor": {
            "request_memory": "4GB",
            "request_cpus": 1,
            "accounting_tag": "group.test.lisa_noise",
        },
    }
    path = tmp_path / "config.yaml"
    OmegaConf.save(OmegaConf.create(cfg), path)
    return str(path)


# ── load_config ───────────────────────────────────────────────────────────────


class TestLoadConfig:
    def test_returns_dict(self, cfg_path):
        from lisa_noise.config import load_config

        cfg = load_config(cfg_path)
        assert isinstance(cfg, dict)

    def test_key_access(self, cfg_path):
        from lisa_noise.config import load_config

        cfg = load_config(cfg_path)
        assert cfg["general"]["model"] == "modelled"
        assert cfg["general"]["n_segments"] == 3
        assert cfg["general"]["output_directory"]
        assert cfg["general"]["input_file"]
        assert cfg["condor"]["request_memory"] == "4GB"

    def test_general_paths_accessible(self, cfg_path):
        from lisa_noise.config import load_config

        cfg = load_config(cfg_path)
        assert cfg["general"]["input_file"]
        assert cfg["general"]["output_directory"]

    def test_user_config_overrides_defaults(self, tmp_path):
        from lisa_noise.config import load_config

        override = tmp_path / "override.yaml"
        OmegaConf.save(OmegaConf.create({"prior": {"width_dex": 5.0}}), override)
        cfg = load_config(str(override))
        # user value wins over the package default
        assert cfg["prior"]["width_dex"] == 5.0
        # unrelated defaults remain in place
        assert cfg["general"]["model"] == "modelled"

    def test_later_path_overrides_earlier(self, tmp_path):
        from lisa_noise.config import load_config

        first = tmp_path / "first.yaml"
        second = tmp_path / "second.yaml"
        OmegaConf.save(OmegaConf.create({"prior": {"width_dex": 5.0}}), first)
        OmegaConf.save(OmegaConf.create({"prior": {"width_dex": 9.0}}), second)
        cfg = load_config(str(first), str(second))
        assert cfg["prior"]["width_dex"] == 9.0

    def test_unknown_key_rejected(self, tmp_path):
        from lisa_noise.config import load_config

        bad = tmp_path / "bad.yaml"
        # width_dx is a typo of width_dex — must be rejected, not silently dropped
        OmegaConf.save(OmegaConf.create({"prior": {"width_dx": 5.0}}), bad)
        with pytest.raises(ValueError, match="width_dx"):
            load_config(str(bad))

    def test_unknown_section_rejected(self, tmp_path):
        from lisa_noise.config import load_config

        bad = tmp_path / "bad.yaml"
        OmegaConf.save(OmegaConf.create({"nonsense": {"x": 1}}), bad)
        with pytest.raises(ValueError, match="nonsense"):
            load_config(str(bad))

    def test_windowed_covariance_block(self, tmp_path):
        from lisa_noise.config import load_config

        defaults = load_config()["modelled"]["windowed_covariance"]
        assert defaults["enabled"] is True
        assert defaults["method"] == "patches"
        assert defaults["window_kwargs"] is None

        good = tmp_path / "good.yaml"
        OmegaConf.save(
            OmegaConf.create(
                {
                    "modelled": {
                        "windowed_covariance": {
                            "enabled": False,
                            "method": "exact",
                            "window_kwargs": {"window": "tukey", "alpha": 0.05},
                        }
                    }
                }
            ),
            good,
        )
        cfg = load_config(str(good))["modelled"]["windowed_covariance"]
        assert cfg["enabled"] is False
        assert cfg["method"] == "exact"
        assert cfg["window_kwargs"] == {"window": "tukey", "alpha": 0.05}
        assert cfg["patch_tol"] == 1e-5  # untouched default

        bad = tmp_path / "bad.yaml"
        OmegaConf.save(
            OmegaConf.create({"modelled": {"windowed_covariance": {"n_max": 3}}}), bad
        )
        with pytest.raises(ValueError, match="n_max"):
            load_config(str(bad))


# ── build_condor ──────────────────────────────────────────────────────────────


class TestBuildCondor:
    def test_writes_all_three_files(self, cfg_path):
        from lisa_noise.cli.schedulers import build_condor
        from lisa_noise.config import load_config

        cfg = load_config(cfg_path)
        build_condor(cfg, cfg_path, n_segments=3, submit=False)

        submit_dir = Path(cfg["general"]["output_directory"]) / "submit"
        assert (submit_dir / "run.submit").exists()
        assert (submit_dir / "collect.submit").exists()
        assert (submit_dir / "pipeline.submit").exists()

    def test_dag_contains_all_segments(self, cfg_path):
        from lisa_noise.cli.schedulers import build_condor
        from lisa_noise.config import load_config

        cfg = load_config(cfg_path)
        n = 5
        build_condor(cfg, cfg_path, n_segments=n, submit=False)

        dag = (
            Path(cfg["general"]["output_directory"]) / "submit" / "pipeline.submit"
        ).read_text()
        for i in range(n):
            assert f"segment_{i}" in dag

    def test_dag_has_parent_child_collect(self, cfg_path):
        from lisa_noise.cli.schedulers import build_condor
        from lisa_noise.config import load_config

        cfg = load_config(cfg_path)
        build_condor(cfg, cfg_path, n_segments=3, submit=False)

        dag = (
            Path(cfg["general"]["output_directory"]) / "submit" / "pipeline.submit"
        ).read_text()
        assert "Parent" in dag
        assert "Child collect" in dag

    def test_run_submit_references_config_path(self, cfg_path):
        from lisa_noise.cli.schedulers import build_condor
        from lisa_noise.config import load_config

        cfg = load_config(cfg_path)
        build_condor(cfg, cfg_path, n_segments=2, submit=False)

        # The config path appears in the DAG VARS lines (via run_args), not in run.submit
        dag = (
            Path(cfg["general"]["output_directory"]) / "submit" / "pipeline.submit"
        ).read_text()
        assert cfg_path in dag

    def test_collect_submit_references_config_path(self, cfg_path):
        from lisa_noise.cli.schedulers import build_condor
        from lisa_noise.config import load_config

        cfg = load_config(cfg_path)
        build_condor(cfg, cfg_path, n_segments=2, submit=False)

        # pycondor puts arguments into DAG VARS lines in pipeline.submit
        dag = (
            Path(cfg["general"]["output_directory"]) / "submit" / "pipeline.submit"
        ).read_text()
        assert cfg_path in dag

    def test_accounting_tag_is_written_to_submit_files(self, cfg_path):
        from lisa_noise.cli.schedulers import build_condor
        from lisa_noise.config import load_config

        cfg = load_config(cfg_path)
        build_condor(cfg, cfg_path, n_segments=2, submit=False)

        submit_dir = Path(cfg["general"]["output_directory"]) / "submit"
        run_submit = (submit_dir / "run.submit").read_text()
        collect_submit = (submit_dir / "collect.submit").read_text()

        assert "accounting_group = group.test.lisa_noise" in run_submit
        assert "accounting_group = group.test.lisa_noise" in collect_submit

    def test_no_submit_does_not_call_condor(self, cfg_path):
        import pycondor

        from lisa_noise.cli.schedulers import build_condor
        from lisa_noise.config import load_config

        cfg = load_config(cfg_path)
        with patch.object(pycondor.Dagman, "submit_dag") as mock_submit:
            build_condor(cfg, cfg_path, n_segments=2, submit=False)
            mock_submit.assert_not_called()

    def test_submit_calls_submit_dag(self, cfg_path):
        import pycondor

        from lisa_noise.cli.schedulers import build_condor
        from lisa_noise.config import load_config

        cfg = load_config(cfg_path)
        mock_result = MagicMock()
        mock_result.returncode = 0
        with patch.object(
            pycondor.Dagman, "submit_dag", return_value=mock_result
        ) as mock_submit:
            build_condor(cfg, cfg_path, n_segments=2, submit=True)
            mock_submit.assert_called_once()

    def test_submit_dag_failure_exits(self, cfg_path):
        import pycondor

        from lisa_noise.cli.schedulers import build_condor
        from lisa_noise.config import load_config

        cfg = load_config(cfg_path)
        mock_result = MagicMock()
        mock_result.returncode = 1
        with patch.object(pycondor.Dagman, "submit_dag", return_value=mock_result):
            with pytest.raises(SystemExit):
                build_condor(cfg, cfg_path, n_segments=2, submit=True)


# ── Pipeline dispatch ─────────────────────────────────────────────────────────


class TestPipelineDispatch:
    def test_modelled_returns_modelled_pipeline(self, cfg_path):
        from lisa_noise.config import load_config
        from lisa_noise.pipeline import ModelledPipeline, Pipeline

        pipe = Pipeline.from_config(load_config(cfg_path), segment_idx=0)
        assert isinstance(pipe, ModelledPipeline)

    def test_segment_idx_stored_on_config(self, cfg_path):
        from lisa_noise.config import load_config
        from lisa_noise.pipeline.pipeline import Pipeline

        pipe = Pipeline.from_config(load_config(cfg_path), segment_idx=2)
        assert pipe.segment_idx == 2

    def test_unknown_model_raises_value_error(self):
        from lisa_noise.pipeline.pipeline import Pipeline

        with pytest.raises(ValueError, match="bogus"):
            Pipeline.from_config({"general": {"model": "bogus"}}, segment_idx=0)

    def test_error_message_lists_available_types(self):
        from lisa_noise.pipeline.pipeline import Pipeline

        with pytest.raises(ValueError, match="modelled"):
            Pipeline.from_config({"general": {"model": "bogus"}}, segment_idx=0)


# ── cmd_submit ────────────────────────────────────────────────────────────────


class TestCmdSubmit:
    def test_builds_dag_file(self, cfg_path):
        from lisa_noise.cli.lisa_noise_pipe import cmd_submit
        from lisa_noise.config import load_config

        args = argparse.Namespace(config=cfg_path, scheduler="condor", submit=False)
        cmd_submit(args)

        cfg = load_config(cfg_path)
        assert (
            Path(cfg["general"]["output_directory"]) / "submit" / "pipeline.submit"
        ).exists()

    def test_zero_segments_exits(self, tmp_path):
        from lisa_noise.cli.lisa_noise_pipe import cmd_submit

        path = tmp_path / "zero.yaml"
        OmegaConf.save(
            OmegaConf.create(
                {
                    "general": {
                        "n_segments": 0,
                        "input_file": str(tmp_path / "input.h5"),
                        "output_directory": str(tmp_path / "out"),
                        "model": "modelled",
                    },
                    "condor": {
                        "request_memory": "4GB",
                        "request_cpus": 1,
                    },
                }
            ),
            path,
        )
        args = argparse.Namespace(config=str(path), scheduler="condor", submit=False)
        with pytest.raises(SystemExit):
            cmd_submit(args)

    def test_invalid_config_rejected_before_building(self, tmp_path):
        from lisa_noise.cli.lisa_noise_pipe import cmd_submit

        path = tmp_path / "bad.yaml"
        OmegaConf.save(
            OmegaConf.create(
                {
                    "general": {
                        "n_segments": 3,
                        "input_file": "",  # required — must fail validation
                        "output_directory": str(tmp_path / "out"),
                        "model": "modelled",
                    },
                }
            ),
            path,
        )
        args = argparse.Namespace(config=str(path), scheduler="condor", submit=False)
        # Fails at the submit boundary, not later on the cluster, and writes nothing.
        with pytest.raises(ValueError):
            cmd_submit(args)
        assert not (tmp_path / "out" / "submit").exists()

    def test_submit_flag_propagated_to_condor(self, cfg_path):
        import pycondor

        from lisa_noise.cli.lisa_noise_pipe import cmd_submit

        args = argparse.Namespace(config=cfg_path, scheduler="condor", submit=True)
        mock_result = MagicMock()
        mock_result.returncode = 0
        with patch.object(
            pycondor.Dagman, "submit_dag", return_value=mock_result
        ) as mock_submit:
            cmd_submit(args)
            mock_submit.assert_called_once()


# ── cmd_run ───────────────────────────────────────────────────────────────────


class TestCmdRun:
    def test_calls_execute_then_save(self, cfg_path):
        from lisa_noise.cli.lisa_noise_pipe import cmd_run

        mock_pipe = MagicMock()
        mock_pipe.output_path.return_value.exists.return_value = False
        with patch(
            "lisa_noise.pipeline.pipeline.Pipeline.from_config",
            return_value=mock_pipe,
        ):
            args = argparse.Namespace(config=cfg_path, segment=1)
            cmd_run(args)

        mock_pipe.execute.assert_called_once()
        mock_pipe.save.assert_called_once_with(mock_pipe.execute.return_value)

    def test_skips_segment_when_output_exists(self, cfg_path):
        from lisa_noise.cli.lisa_noise_pipe import cmd_run

        mock_pipe = MagicMock()
        mock_pipe.output_path.return_value.exists.return_value = True
        with patch(
            "lisa_noise.pipeline.pipeline.Pipeline.from_config",
            return_value=mock_pipe,
        ):
            args = argparse.Namespace(config=cfg_path, segment=1)
            cmd_run(args)

        mock_pipe.execute.assert_not_called()
        mock_pipe.save.assert_not_called()

    def test_passes_loaded_config_and_segment_idx_to_from_config(self, cfg_path):
        from lisa_noise.cli.lisa_noise_pipe import cmd_run
        from lisa_noise.config import load_config

        mock_pipe = MagicMock()
        mock_pipe.output_path.return_value.exists.return_value = False
        with patch(
            "lisa_noise.pipeline.pipeline.Pipeline.from_config",
            return_value=mock_pipe,
        ) as mock_from_config:
            args = argparse.Namespace(config=cfg_path, segment=7)
            cmd_run(args)

        mock_from_config.assert_called_once_with(load_config(cfg_path), segment_idx=7)

    def test_without_segment_runs_all_segments_sequentially(self, cfg_path):
        from lisa_noise.cli.lisa_noise_pipe import cmd_run

        pipes = [MagicMock(), MagicMock(), MagicMock()]
        for pipe in pipes:
            pipe.output_path.return_value.exists.return_value = False
        with patch(
            "lisa_noise.pipeline.pipeline.Pipeline.from_config",
            side_effect=pipes,
        ) as mock_from_config:
            args = argparse.Namespace(config=cfg_path, segment=None)
            cmd_run(args)

        assert mock_from_config.call_count == 3
        assert mock_from_config.call_args_list[0].kwargs == {"segment_idx": 0}
        assert mock_from_config.call_args_list[1].kwargs == {"segment_idx": 1}
        assert mock_from_config.call_args_list[2].kwargs == {"segment_idx": 2}
        for pipe in pipes:
            pipe.execute.assert_called_once()
            pipe.save.assert_called_once_with(pipe.execute.return_value)


# ── n_segments resolution ─────────────────────────────────────────────────────


def _make_data_file(path, n):
    """Write a minimal Mojito-layout file with ``n`` processed segments."""
    import h5py

    with h5py.File(path, "w") as f:
        processed = f.create_group("processed")
        for i in range(n):
            processed.create_group(f"segment{i}")


class TestResolveNSegments:
    def test_explicit_int_used_verbatim(self, tmp_path):
        from lisa_noise.cli.lisa_noise_pipe import _resolve_n_segments

        config = {"general": {"n_segments": 4, "input_file": "ignored.h5"}}
        assert _resolve_n_segments(config) == 4

    def test_all_counts_segments_in_file(self, tmp_path):
        from lisa_noise.cli.lisa_noise_pipe import _resolve_n_segments

        data_file = tmp_path / "data.h5"
        _make_data_file(data_file, 5)
        config = {"general": {"n_segments": "all", "input_file": str(data_file)}}
        assert _resolve_n_segments(config) == 5

    def test_all_is_case_insensitive(self, tmp_path):
        from lisa_noise.cli.lisa_noise_pipe import _resolve_n_segments

        data_file = tmp_path / "data.h5"
        _make_data_file(data_file, 2)
        config = {"general": {"n_segments": "ALL", "input_file": str(data_file)}}
        assert _resolve_n_segments(config) == 2


def test_relative_paths_resolve_against_the_config_file(tmp_path, monkeypatch):
    """Not against the working directory, which differs between submit and job."""
    from lisa_noise.config import load_config

    conf = tmp_path / "conf"
    conf.mkdir()
    (conf / "c.yaml").write_text(
        "general:\n  input_file: ../data/in.h5\n  output_directory: out\n"
    )
    monkeypatch.chdir(tmp_path)
    general = load_config("conf/c.yaml")["general"]
    assert general["input_file"] == str(tmp_path.resolve() / "data" / "in.h5")
    assert general["output_directory"] == str(conf.resolve() / "out")


# ── build_slurm ───────────────────────────────────────────────────────────────


@pytest.fixture
def slurm_cfg(cfg_path):
    from lisa_noise.config import load_config

    cfg = load_config(cfg_path)
    cfg["slurm"].update(
        request_memory="3 GB",
        request_cpus=2,
        accounting_tag="lisa",
        partition="gpu.q",
        time="01:00:00",
        max_concurrent=10,
        extra_args=["--gres=gpu:1"],
    )
    return cfg


class TestSlurmMemory:
    @pytest.mark.parametrize(
        "memory, expected",
        [
            ("4 GB", "4G"),
            ("4GB", "4G"),
            ("4G", "4G"),
            ("1.5 GB", "1536M"),
            ("4096", "4096M"),
            ("500 MiB", "500M"),
            ("2 TB", "2T"),
        ],
    )
    def test_conversion(self, memory, expected):
        from lisa_noise.cli.schedulers import slurm_memory

        assert slurm_memory(memory) == expected

    def test_rejects_unknown_form(self):
        from lisa_noise.cli.schedulers import slurm_memory

        with pytest.raises(ValueError):
            slurm_memory("lots")


class TestBuildSlurm:
    def _submit_dir(self, cfg):
        return Path(cfg["general"]["output_directory"]) / "submit"

    def test_writes_scripts(self, cfg_path, slurm_cfg):
        from lisa_noise.cli.schedulers import build_slurm

        build_slurm(slurm_cfg, cfg_path, n_segments=3, submit=False)
        submit_dir = self._submit_dir(slurm_cfg)
        for name in ("run.sbatch", "collect.sbatch", "submit.sh"):
            assert (submit_dir / name).exists()

    def test_array_covers_segments_with_cap(self, cfg_path, slurm_cfg):
        from lisa_noise.cli.schedulers import build_slurm

        build_slurm(slurm_cfg, cfg_path, n_segments=5, submit=False)
        run = (self._submit_dir(slurm_cfg) / "run.sbatch").read_text()
        assert "#SBATCH --array=0-4%10" in run
        assert '--segment "$SLURM_ARRAY_TASK_ID"' in run

    def test_no_cap_by_default(self, cfg_path):
        from lisa_noise.cli.schedulers import build_slurm
        from lisa_noise.config import load_config

        cfg = load_config(cfg_path)
        build_slurm(cfg, cfg_path, n_segments=2, submit=False)
        run = (self._submit_dir(cfg) / "run.sbatch").read_text()
        assert "#SBATCH --array=0-1\n" in run
        assert "--partition" not in run and "--account" not in run

    def test_resources_from_slurm_section(self, cfg_path, slurm_cfg):
        from lisa_noise.cli.schedulers import build_slurm

        build_slurm(slurm_cfg, cfg_path, n_segments=2, submit=False)
        for name in ("run.sbatch", "collect.sbatch"):
            text = (self._submit_dir(slurm_cfg) / name).read_text()
            for line in (
                "--cpus-per-task=2",
                "--mem=3G",
                "--account=lisa",
                "--partition=gpu.q",
                "--time=01:00:00",
                "#SBATCH --gres=gpu:1",
            ):
                assert line in text, (name, line)

    def test_ignores_condor_section(self, cfg_path):
        from lisa_noise.cli.schedulers import build_slurm
        from lisa_noise.config import load_config

        cfg = load_config(cfg_path)
        build_slurm(cfg, cfg_path, n_segments=2, submit=False)
        run = (self._submit_dir(cfg) / "run.sbatch").read_text()
        assert "group.test.lisa_noise" not in run

    def test_collect_depends_on_array(self, cfg_path, slurm_cfg):
        from lisa_noise.cli.schedulers import build_slurm

        build_slurm(slurm_cfg, cfg_path, n_segments=2, submit=False)
        submit = (self._submit_dir(slurm_cfg) / "submit.sh").read_text()
        assert "--dependency=afterok:$run_id" in submit
        collect = (self._submit_dir(slurm_cfg) / "collect.sbatch").read_text()
        assert "collect --config" in collect

    def test_submit_runs_with_fake_sbatch(
        self, cfg_path, slurm_cfg, tmp_path, monkeypatch
    ):
        import os

        from lisa_noise.cli.schedulers import build_slurm

        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        calls = tmp_path / "calls"
        fake = bin_dir / "sbatch"
        fake.write_text(
            f'#!/bin/bash\necho "$@" >> {calls}\necho "$(wc -l < {calls} | tr -d \' \');cluster"\n'
        )
        fake.chmod(0o755)
        monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")

        build_slurm(slurm_cfg, cfg_path, n_segments=2, submit=True)
        lines = calls.read_text().splitlines()
        assert lines[0].endswith("run.sbatch")
        assert lines[1].startswith("--parsable --dependency=afterok:1 ")
        assert lines[1].endswith("collect.sbatch")

    def test_submit_failure_exits(self, cfg_path, slurm_cfg, tmp_path, monkeypatch):
        import os

        from lisa_noise.cli.schedulers import build_slurm

        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        (bin_dir / "sbatch").write_text("#!/bin/bash\nexit 1\n")
        (bin_dir / "sbatch").chmod(0o755)
        monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
        with pytest.raises(SystemExit):
            build_slurm(slurm_cfg, cfg_path, n_segments=2, submit=True)
