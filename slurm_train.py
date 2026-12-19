"""Submit independent Python training configurations as a Slurm array."""

import os
import pickle
import shlex
import subprocess
import sys
from dataclasses import dataclass, is_dataclass, replace
from pathlib import Path
from uuid import uuid4


ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class SlurmConfig:
    partition: str | None = None
    account: str | None = None
    qos: str | None = None
    exclude: str | None = None
    dependency: str | None = None
    job_name: str = "dla-train"
    time_limit: str = "12:00:00"
    cpus: int = 16
    mem_gb: int = 64
    gpus: int = 1
    max_parallel_runs: int | None = None
    python: str | Path = sys.executable
    scratch_dir: str | Path | None = None
    data_dir: str | Path | None = None
    wandb_key_file: str | Path | None = ROOT / ".wandb.key"
    dry_run: bool = False


def _job_manifest(path, job_id):
    return path.with_name(f"train_{job_id}_{path.name.removeprefix('train_')}")


def _run_manifest_entry(path, index):
    # A task can start before sbatch returns the array ID to the submitter.
    path = Path(path)
    try:
        stream = path.open("rb")
    except FileNotFoundError:
        job_id = os.environ.get("SLURM_ARRAY_JOB_ID")
        if not job_id:
            raise
        stream = _job_manifest(path, job_id).open("rb")
    with stream:
        worker, configs = pickle.load(stream)
    if not 0 <= index < len(configs):
        raise IndexError(f"Task {index} outside array of size {len(configs)}")
    config = configs[index]
    if worker is None:
        import torch
        from train import train

        if os.environ.get("SLURM_JOB_GPUS") and not torch.cuda.is_available():
            raise RuntimeError("Slurm allocated GPUs but CUDA initialization failed")
        worker = train

    # TrainConfig captures its model directory at submission time.
    if is_dataclass(config) and hasattr(config, "model_dir") and "DL_ALCHEMY_MODEL_DIR" in os.environ:
        config = replace(config, model_dir=os.environ["DL_ALCHEMY_MODEL_DIR"])
    worker(config)


def _script(options, count, manifest, logs, key_file):
    limit = options.max_parallel_runs
    array = f"0-{count - 1}"
    if limit is not None and limit < count:
        array += f"%{limit}"
    directives = {
        "job-name": options.job_name,
        "nodes": 1,
        "ntasks": 1,
        "cpus-per-task": options.cpus,
        "mem": f"{options.mem_gb}G",
        "gpus-per-node": options.gpus or None,
        "time": options.time_limit,
        "partition": options.partition,
        "account": options.account,
        "qos": options.qos,
        "exclude": options.exclude,
        "dependency": options.dependency,
        "array": array,
        "output": logs / "%A_%a.log",
    }
    lines = ["#!/bin/bash"]
    for name, value in directives.items():
        if value is None:
            continue
        if not str(value) or "\n" in str(value) or "\r" in str(value):
            raise ValueError(f"Invalid Slurm option {name}")
        lines.append(f"#SBATCH --{name}={shlex.quote(str(value))}")
    lines.extend([
        "#SBATCH --requeue",
        "#SBATCH --signal=B:TERM@120",
        "set -euo pipefail",
        f"cd {shlex.quote(str(ROOT))}",
    ])
    if options.data_dir is not None:
        data = Path(options.data_dir).expanduser().resolve()
        lines.append(f"export DL_ALCHEMY_DATA_DIR={shlex.quote(str(data))}")
    if options.scratch_dir is not None:
        models = Path(options.scratch_dir).expanduser().resolve() / "ckpts"
        lines.append(f"export DL_ALCHEMY_MODEL_DIR={shlex.quote(str(models))}")
    if key_file:
        lines.append(f'export WANDB_API_KEY="$(< {shlex.quote(str(key_file))})"')
        lines.append(": \"${WANDB_API_KEY:?Empty W&B key file}\"")
    # exec lets Slurm deliver the batch signal directly to the trainer.
    python = Path(options.python).expanduser().absolute()
    lines.append("exec " + shlex.join([str(python), "-u", "-m", "slurm_train", str(manifest)]))
    return "\n".join(lines) + "\n"


def launch_training_jobs(configs, slurm_config, *, worker=None):
    """Run one config per task. Custom workers must be importable module functions."""
    configs = list(configs)
    options = slurm_config
    if not configs:
        raise ValueError("At least one configuration is required")
    if min(options.cpus, options.mem_gb) < 1 or options.gpus < 0:
        raise ValueError("CPU and memory must be positive and GPUs nonnegative")
    if options.max_parallel_runs is not None and options.max_parallel_runs < 1:
        raise ValueError("max_parallel_runs must be positive")
    if worker is not None and (not callable(worker) or worker.__module__ == "__main__"):
        raise ValueError("Use a worker imported from a module")
    if worker is None:
        from train import TrainConfig

        if not all(isinstance(config, TrainConfig) for config in configs):
            raise TypeError("Pass TrainConfig instances or supply a custom worker")

    key_file = None
    if any(getattr(c, "wandb_online", False) for c in configs):
        if options.wandb_key_file and not os.environ.get("WANDB_API_KEY"):
            key_file = Path(options.wandb_key_file).expanduser().resolve()
            if not options.dry_run:
                if key_file.stat().st_mode & 0o077:
                    raise PermissionError(f"Run chmod 600 {key_file}")
                if not key_file.read_text().strip():
                    raise ValueError(f"Empty W&B key file: {key_file}")

    if options.scratch_dir is None:
        logs = Path(os.environ.get("DL_ALCHEMY_SLURM_LOG_DIR", ROOT / "slurmjobs"))
    else:
        logs = Path(options.scratch_dir) / "slurmjobs"
    logs = logs.expanduser().resolve()
    directory = Path(os.environ.get("DL_ALCHEMY_TEMP_SCRIPT_DIR", ROOT / "temp_scripts"))
    manifest = directory.expanduser().resolve() / f"train_{uuid4().hex}.pkl"
    payload = pickle.dumps((worker, configs))
    script = _script(options, len(configs), manifest, logs, key_file)
    result = {
        "job_id": None,
        "num_jobs": len(configs),
        "manifest_path": str(manifest),
        "log_dir": str(logs),
        "script": script,
        "dry_run": options.dry_run,
    }
    if options.dry_run:
        print(script)
        return result

    logs.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with manifest.open("xb") as stream:
            stream.write(payload)
        submission = subprocess.run(
            ["sbatch", "--parsable"], input=script, capture_output=True, text=True, check=True
        )
    except subprocess.CalledProcessError as error:
        manifest.unlink(missing_ok=True)
        raise RuntimeError(f"sbatch failed: {error.stderr.strip()}") from error
    except OSError:
        manifest.unlink(missing_ok=True)
        raise
    job_id = submission.stdout.strip().split(";")[0]
    try:
        if job_id.isdecimal():
            manifest = manifest.rename(_job_manifest(manifest, job_id))
    except OSError as error:
        # The job is already queued and can still use the original path.
        print(f"Could not rename manifest for job {job_id}: {error}", file=sys.stderr)
    result["manifest_path"] = str(manifest)
    print(f"Manifest: {manifest}")
    print(f"Submitted {len(configs)} runs as array {job_id}, logs in {logs}/%A_%a.log")
    result["job_id"] = job_id
    return result


if __name__ == "__main__":
    _run_manifest_entry(sys.argv[1], int(os.environ["SLURM_ARRAY_TASK_ID"]))
