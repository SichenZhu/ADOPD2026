# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Initialize or resume RF-DETR training on prepared ADOPD COCO data."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

from .model import ARCHITECTURES, load_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Released checkpoint used to initialize weights")
    parser.add_argument("--architecture", choices=ARCHITECTURES, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task", choices=("detect", "segment"), required=True)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--resolution", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument(
        "--strategy",
        choices=("auto", "ddp", "fsdp"),
        default="auto",
        help="PyTorch Lightning distributed strategy",
    )
    parser.add_argument(
        "--use-ema",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Track exponential-moving-average weights during training",
    )
    args = parser.parse_args()
    expected_task = "segment" if args.architecture.startswith("seg-") else "detect"
    if args.task != expected_task:
        raise ValueError(
            f"architecture {args.architecture!r} requires --task {expected_task}"
        )
    if args.devices > 1 and "LOCAL_RANK" not in os.environ:
        environment = os.environ.copy()
        # The wrapper owns one-node process creation. Remove Slurm rank metadata
        # so Lightning selects torchrun's TorchElastic environment in children.
        for name in (
            "SLURM_LOCALID",
            "SLURM_NODEID",
            "SLURM_NNODES",
            "SLURM_NTASKS",
            "SLURM_PROCID",
        ):
            environment.pop(name, None)
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            f"--nproc_per_node={args.devices}",
            "-m",
            "adopd_rfdetr.train",
            *sys.argv[1:],
        ]
        subprocess.run(command, env=environment, check=True)
        return

    device = args.device
    if device == "cuda" and "LOCAL_RANK" in os.environ:
        device = f"cuda:{os.environ['LOCAL_RANK']}"
    model = load_model(args.checkpoint, args.architecture, device=device)
    options = {
        "dataset_dir": str(args.dataset_dir.resolve()),
        "output_dir": str(args.output_dir.resolve()),
        "dataset_file": "roboflow",
        "class_names": ["entity" if args.task == "segment" else "text"],
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "num_workers": args.workers,
        "lr": args.learning_rate,
        "segmentation_head": args.task == "segment",
        "tensorboard": True,
        "wandb": False,
        "run_test": False,
        "use_ema": args.use_ema,
        "devices": args.devices,
        "strategy": args.strategy,
        "resume": str(args.resume_checkpoint.resolve()) if args.resume_checkpoint else None,
    }
    if args.resolution:
        options["resolution"] = args.resolution
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.train(**options)


if __name__ == "__main__":
    main()
