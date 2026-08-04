# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Initialize or exactly resume YOLOv12 training on prepared ADOPD data."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Weights used for a new fine-tune")
    parser.add_argument("--resume-checkpoint", type=Path, help="A last.pt trainer checkpoint")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-name", default="train")
    parser.add_argument("--task", choices=("detect", "segment"), required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable mixed precision; use --no-amp to avoid the upstream AMP probe",
    )
    parser.add_argument(
        "--enable-integrations",
        action="store_true",
        help="Enable optional Ultralytics experiment trackers such as MLflow and ClearML",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Keep Ultralytics settings local to this run so installed tracking packages
    # cannot make otherwise self-contained training depend on user configuration.
    os.environ.setdefault(
        "YOLO_CONFIG_DIR", str((args.output_dir / ".ultralytics").resolve())
    )
    from ultralytics import YOLO, settings

    if not args.enable_integrations:
        integrations = (
            "clearml",
            "comet",
            "dvc",
            "hub",
            "mlflow",
            "neptune",
            "raytune",
            "tensorboard",
            "wandb",
        )
        settings.update({key: False for key in integrations if key in settings})

    if args.resume_checkpoint:
        model = YOLO(str(args.resume_checkpoint.resolve()))
        resume = True
    else:
        model = YOLO(args.checkpoint)
        resume = False
    model.train(
        data=str(args.data.resolve()),
        task=args.task,
        epochs=args.epochs,
        batch=args.batch_size,
        imgsz=args.image_size,
        device=args.device,
        workers=args.workers,
        project=str(args.output_dir.resolve()),
        name=args.run_name,
        exist_ok=False,
        resume=resume,
        single_cls=True,
        amp=args.amp,
        save=True,
        plots=False,
    )


if __name__ == "__main__":
    main()
