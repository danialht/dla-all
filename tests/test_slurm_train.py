"""Exercise Slurm submission and the batch worker without Slurm or a GPU."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from slurm_train import SlurmConfig, launch_training_jobs


class SlurmTests(unittest.TestCase):
    def test_array_dispatch(self):
        with tempfile.TemporaryDirectory(prefix="slurm test ") as directory:
            resources = SlurmConfig(scratch_dir=directory, max_parallel_runs=1)
            with patch.dict(os.environ, {"DL_ALCHEMY_TEMP_SCRIPT_DIR": directory}):
                with patch("slurm_train.subprocess.run") as submit:
                    submit.return_value.stdout = "123;cluster\n"
                    result = launch_training_jobs(["first", "second"], resources, worker=print)
                    self.assertEqual(submit.call_args.args[0], ["sbatch", "--parsable"])
                    script = submit.call_args.kwargs["input"]
            self.assertEqual(result["job_id"], "123")
            self.assertIn("#SBATCH --array=0-1%1", script)
            self.assertNotIn("--partition", script)
            self.assertNotIn("--account", script)
            self.assertNotIn("--qos", script)
            self.assertTrue(Path(result["manifest_path"]).exists())
            self.assertEqual(list(Path(directory).glob("train_123_*.pkl")), [Path(result["manifest_path"])])
            task = subprocess.run(
                ["bash"], input=script, text=True, capture_output=True, check=True,
                env={**os.environ, "SLURM_ARRAY_JOB_ID": "123", "SLURM_ARRAY_TASK_ID": "1"},
            )
            self.assertEqual(task.stdout.strip(), "second")

    def test_dry_run(self):
        options = SlurmConfig(dry_run=True, partition="example", qos="test", account="team")
        with patch("slurm_train.subprocess.run") as submit:
            result = launch_training_jobs([1], options, worker=print)
            submit.assert_not_called()
        self.assertFalse(Path(result["manifest_path"]).exists())
        for flag in ("--partition=example", "--qos=test", "--account=team"):
            self.assertIn(flag, result["script"])

    def test_failed_submission_removes_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            options = SlurmConfig(scratch_dir=directory)
            failure = subprocess.CalledProcessError(1, "sbatch", stderr="rejected")
            with patch.dict(os.environ, {"DL_ALCHEMY_TEMP_SCRIPT_DIR": directory}):
                with patch("slurm_train.subprocess.run", side_effect=failure):
                    with self.assertRaisesRegex(RuntimeError, "rejected"):
                        launch_training_jobs([1], options, worker=print)
            self.assertEqual(list(Path(directory).glob("*.pkl")), [])
