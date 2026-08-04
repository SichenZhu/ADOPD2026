# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Launch one-node SAM3.1 training from the release configuration."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import random


def _enable_trainable_vit_mlp() -> None:
    """Replace the upstream inference-only fused MLP with its trainable form."""
    from sam3.model import vitdet

    def forward(module, inputs):
        outputs = module.fc1(inputs)
        outputs = module.act(outputs)
        outputs = module.drop1(outputs)
        outputs = module.norm(outputs)
        outputs = module.fc2(outputs)
        return module.drop2(outputs)

    vitdet.Mlp.forward = forward


def _run_worker(
    local_rank: int, main_port: int, cfg, world_size: int, log_environment: bool
) -> None:
    """Initialize one SAM3 trainer process without a cluster-specific launcher."""
    os.environ.update(
        {
            "MASTER_ADDR": "localhost",
            "MASTER_PORT": str(main_port),
            "RANK": str(local_rank),
            "LOCAL_RANK": str(local_rank),
            "WORLD_SIZE": str(world_size),
        }
    )
    if os.environ.get("SAM3_DISABLE_ACT_CKPT") == "1":
        import torch.utils.checkpoint as checkpoint_module

        def direct_call(function, *args, use_reentrant=None, **kwargs):
            for key in ("context_fn", "determinism_check", "debug", "preserve_rng_state"):
                kwargs.pop(key, None)
            return function(*args, **kwargs)

        checkpoint_module.checkpoint = direct_call
    from hydra.utils import instantiate
    _enable_trainable_vit_mlp()
    if not log_environment:
        import sam3.train.trainer as trainer_module

        trainer_module.log_env_variables = lambda: None
    from sam3.train.utils.train_utils import register_omegaconf_resolvers

    register_omegaconf_resolvers()
    trainer = instantiate(cfg.trainer, _recursive_=False)
    trainer.run()


def _run_one_node(cfg, gpus: int, log_environment: bool) -> None:
    import torch

    port = random.randint(10000, 65000)
    if gpus == 1:
        _run_worker(0, port, cfg, 1, log_environment)
        return
    torch.multiprocessing.start_processes(
        _run_worker,
        args=(port, cfg, gpus, log_environment),
        nprocs=gpus,
        start_method="spawn",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--resolution", type=int, default=1008)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    checkpointing = parser.add_mutually_exclusive_group()
    checkpointing.add_argument(
        "--activation-checkpointing",
        dest="disable_activation_checkpointing",
        action="store_false",
        help=(
            "Enable upstream activation checkpointing. This is opt-in because "
            "current upstream recomputation metadata is incompatible with the "
            "trainable ViT path."
        ),
    )
    checkpointing.add_argument(
        "--disable-activation-checkpointing",
        dest="disable_activation_checkpointing",
        action="store_true",
        help="Use the verified differentiable training path (default)",
    )
    parser.set_defaults(disable_activation_checkpointing=True)
    parser.add_argument(
        "--log-environment",
        action="store_true",
        help="Allow the upstream trainer to log every environment variable",
    )
    args = parser.parse_args()
    if args.gpus <= 0:
        raise ValueError("--gpus must be positive")
    if args.resolution != 1008:
        raise ValueError(
            "--resolution must be 1008; the official SAM3 builder fixes the ViT RoPE grid"
        )
    for path, name in (
        (args.dataset_root, "dataset root"),
        (args.init_checkpoint, "initial checkpoint"),
    ):
        if not path.exists():
            raise FileNotFoundError(f"{name} does not exist: {path}")
    if args.resume_checkpoint and not args.resume_checkpoint.is_file():
        raise FileNotFoundError(args.resume_checkpoint)
    config = args.config or Path(__file__).resolve().parents[2] / "configs" / "train.yaml"
    if not config.is_file():
        raise FileNotFoundError(config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    values = {
        "ADOPD_DATASET_ROOT": args.dataset_root.resolve(),
        "SAM3_CHECKPOINT_PATH": args.init_checkpoint.resolve(),
        "SAM3_OUTPUT_DIR": args.output_dir.resolve(),
        "ADOPD_GPUS_PER_NODE": args.gpus,
        "SAM3_EPOCHS": args.epochs,
        "SAM3_TRAIN_BATCH_SIZE": args.batch_size,
        "SAM3_GRAD_ACCUM": args.grad_accum_steps,
        "SAM3_RESOLUTION": args.resolution,
        "ADOPD_MAX_TRAIN_SAMPLES": args.max_train_samples,
        "ADOPD_MAX_VAL_SAMPLES": args.max_val_samples,
        "SAM3_DISABLE_ACT_CKPT": int(args.disable_activation_checkpointing),
    }
    if args.max_train_samples > 0:
        values["ADOPD_TRAIN_ROWS"] = args.max_train_samples
    os.environ.update({key: str(value) for key, value in values.items()})

    from omegaconf import OmegaConf
    from sam3.train.utils.train_utils import register_omegaconf_resolvers

    register_omegaconf_resolvers()
    cfg = OmegaConf.load(config)
    cfg.launcher.gpus_per_node = args.gpus
    cfg.launcher.num_nodes = 1
    if args.resume_checkpoint:
        cfg.trainer.checkpoint.resume_from = str(args.resume_checkpoint.resolve())
    _run_one_node(cfg, args.gpus, args.log_environment)


if __name__ == "__main__":
    main()
