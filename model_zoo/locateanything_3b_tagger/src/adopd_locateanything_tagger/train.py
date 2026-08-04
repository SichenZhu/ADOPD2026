# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Launch LocateAnything dual-image tagger fine-tuning."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def _model_reference(value: str) -> str:
    path = Path(value).expanduser()
    return str(path.resolve()) if path.exists() else value


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _distributed_args(args: argparse.Namespace) -> tuple[list[str], str]:
    strategy = args.distributed_strategy
    if strategy == "auto":
        strategy = "ddp" if args.gpus == 1 or args.lora_rank > 0 else "fsdp"
    if strategy == "fsdp":
        if args.gpus < 2:
            raise ValueError("FSDP requires --gpus >= 2; use --distributed-strategy ddp for one GPU")
        return [
            "--fsdp", "full_shard auto_wrap",
            "--fsdp_config", str(_project_root() / "configs" / "fsdp.json"),
        ], strategy
    if strategy == "deepspeed-zero1":
        return [
            "--deepspeed", str(_project_root() / "configs" / "deepspeed_zero1.json"),
        ], strategy
    return [], strategy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-root", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument(
        "--distributed-strategy",
        choices=("auto", "ddp", "fsdp", "deepspeed-zero1"),
        default="auto",
        help="auto selects DDP for LoRA/one-GPU runs and FSDP for multi-GPU full fine-tuning",
    )
    parser.add_argument("--max-steps", type=int, default=40000)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--warmup-steps", type=int, default=1500)
    parser.add_argument("--gradient-accumulation", type=int, default=2)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    embodied = args.upstream_root.expanduser().resolve() / "Embodied"
    entrypoint = embodied / "eaglevl" / "train" / "locany_finetune_magi_stream.py"
    if not entrypoint.is_file():
        raise FileNotFoundError(entrypoint)
    distributed_args, strategy = _distributed_args(args)
    command = [
        sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={args.gpus}",
        str(entrypoint),
        "--model_name_or_path", _model_reference(args.model),
        "--meta_path", str(args.recipe.resolve()),
        "--output_dir", str(args.output_dir.resolve()),
        "--attn_implementation", "sdpa",
        "--bf16", "True", "--tf32", "True", "--do_train", "True",
        "--max_steps", str(args.max_steps),
        "--per_device_train_batch_size", "1",
        "--gradient_accumulation_steps", str(args.gradient_accumulation),
        "--learning_rate", str(args.learning_rate),
        "--warmup_steps", str(args.warmup_steps),
        "--lr_scheduler_type", "cosine", "--weight_decay", "0.01",
        "--logging_steps", "20", "--save_strategy", "steps", "--save_steps", "2000",
        "--save_total_limit", "4", "--dataloader_num_workers", str(args.workers),
        "--max_seq_length", "8192", "--max_num_tokens_per_sample", "8192",
        "--max_num_tokens", "8192", "--packing_buffer_size", "8", "--block_size", "1",
        "--causal_attn", "False", "--freeze_backbone", "True", "--freeze_mlp", "False",
        "--freeze_llm", "False", "--grad_checkpoint", "False" if strategy == "fsdp" else "True", "--unfreeze_lm_head", "True",
        "--report_to", "none", "--remove_unused_columns", "False",
    ] + distributed_args
    if args.lora_rank:
        command += ["--use_llm_lora", str(args.lora_rank)]
    if args.resume_checkpoint:
        command += ["--resume_from_checkpoint", str(args.resume_checkpoint.resolve())]
    if args.dry_run:
        print(json.dumps({"cwd": str(embodied), "command": command}, indent=2))
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.setdefault("LAUNCHER", "pytorch")
    environment.setdefault("TOKENIZERS_PARALLELISM", "true")
    environment.setdefault("DS_IGNORE_CUDA_DETECTION", "1")
    existing_pythonpath = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        str(embodied)
        if not existing_pythonpath
        else f"{embodied}{os.pathsep}{existing_pythonpath}"
    )
    subprocess.run(command, cwd=embodied, env=environment, check=True)


if __name__ == "__main__":
    main()
