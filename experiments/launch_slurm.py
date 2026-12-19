"""Slurm entry points for local experiment recipes. Run with python -m experiments.launch_slurm."""

import argparse
import os
from dataclasses import replace
from pathlib import Path

from slurm_train import SlurmConfig, launch_training_jobs


TORRALBA = SlurmConfig(
    partition="vision-torralba-h100,vision-torralba-h200",
    account="vision-torralba-urops-meng",
    qos="vision-torralba-urops-meng",
)
SHARED = replace(
    TORRALBA,
    partition="csail-shared-h100,csail-shared-h200",
    qos="lab-free",
    time_limit="04:00:00",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("default", "smoke", "lr", "a5", "a6"))
    parser.add_argument("--shared", action="store_true")
    parser.add_argument("--max-parallel", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    resources = replace(
        SHARED if args.shared else TORRALBA,
        job_name=f"dla-{args.experiment}",
        max_parallel_runs=args.max_parallel,
        dry_run=args.dry_run,
    )
    worker = None
    if args.experiment == "default":
        from train import TrainConfig

        root = Path(__file__).resolve().parents[1]
        resources = replace(
            resources,
            data_dir=os.environ.get("DL_ALCHEMY_DATA_DIR", root / "data"),
            scratch_dir=os.environ.get("DL_ALCHEMY_SCRATCH_ROOT", root),
        )
        configs = [TrainConfig()]
    elif args.experiment == "smoke":
        from train import TrainConfig

        extra = "csail-shared-rtx3090,csail-shared-rtx4090" if args.shared else "vision-torralba-rtx3090"
        resources = replace(
            resources, partition=f"{resources.partition},{extra}", time_limit="00:10:00", cpus=4, mem_gb=8
        )
        smoke = TrainConfig(
            num_train_sequences=256,
            num_micro_batches=8,
            num_evals=1,
            run_name_suffix="slurm-smoke",
            wandb_online=False,
        )
        configs = [smoke]
    elif args.experiment == "lr":
        from experiments.lr_tuning.launch_lr_tuning import build_runs

        configs = build_runs()
    elif args.experiment == "a5":
        from experiments.a5_capacity import sweeps

        configs = [sweeps.config("dense", wandb_online=False)]
        worker = sweeps.train
    else:
        from experiments.a6_generalization.common import Config
        from experiments.a6_generalization.training import train

        configs = [Config()]
        worker = train
    return launch_training_jobs(configs, resources, worker=worker)


if __name__ == "__main__":
    main()
