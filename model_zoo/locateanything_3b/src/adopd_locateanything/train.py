# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Launch LocateAnything fine-tuning from an exported native recipe."""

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


def build_command(args: argparse.Namespace) -> tuple[list[str], Path]:
    embodied = args.upstream_root.expanduser().resolve() / "Embodied"
    entrypoint = embodied / "eaglevl" / "train" / "locany_finetune_magi_stream.py"
    if not entrypoint.is_file():
        raise FileNotFoundError(f"LocateAnything training entrypoint not found: {entrypoint}")
    launcher = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={args.gpus}"]
    distributed_args, strategy = _distributed_args(args)
    command = launcher + [
        str(entrypoint),
        "--model_name_or_path", _model_reference(args.model),
        "--meta_path", str(args.recipe.resolve()),
        "--output_dir", str(args.output_dir.resolve()),
        "--attn_implementation", args.attention,
        "--bf16", "True",
        "--tf32", "True",
        "--do_train", "True",
        "--max_steps", str(args.max_steps),
        "--per_device_train_batch_size", str(args.batch_size),
        "--gradient_accumulation_steps", str(args.gradient_accumulation),
        "--learning_rate", str(args.learning_rate),
        "--warmup_steps", str(args.warmup_steps),
        "--lr_scheduler_type", "cosine",
        "--weight_decay", "0.01",
        "--logging_steps", str(args.logging_steps),
        "--save_strategy", "steps",
        "--save_steps", str(args.save_steps),
        "--save_total_limit", "2",
        "--dataloader_num_workers", str(args.workers),
        "--max_seq_length", str(args.max_sequence_length),
        "--max_num_tokens_per_sample", str(args.max_sequence_length),
        "--max_num_tokens", str(args.max_sequence_length),
        "--packing_buffer_size", "4",
        "--block_size", str(args.block_size),
        "--causal_attn", "False",
        "--freeze_backbone", "True",
        "--freeze_mlp", "False",
        "--freeze_llm", "False",
        "--grad_checkpoint", "False" if strategy == "fsdp" else "True",
        "--unfreeze_lm_head", "True",
        "--report_to", "none",
        "--remove_unused_columns", "False",
    ] + distributed_args
    if args.lora_rank > 0:
        command += ["--use_llm_lora", str(args.lora_rank)]
    if args.resume_checkpoint:
        command += ["--resume_from_checkpoint", str(args.resume_checkpoint.resolve())]
    return command, embodied


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-root", type=Path, required=True, help="Pinned Eagle source root")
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
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--logging-steps", type=int, default=20)
    parser.add_argument("--save-steps", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--max-sequence-length",
        type=int,
        default=16384,
        help="Text-plus-image token budget; released checkpoints support up to 32768",
    )
    parser.add_argument("--block-size", type=int, default=6)
    parser.add_argument("--lora-rank", type=int, default=0)
    parser.add_argument("--attention", choices=("sdpa", "flash_attention_2"), default="sdpa")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    command, cwd = build_command(args)
    if args.dry_run:
        print(json.dumps({"cwd": str(cwd), "command": command}, indent=2))
        return
    environment = os.environ.copy()
    environment.setdefault("LAUNCHER", "pytorch")
    environment.setdefault("TOKENIZERS_PARALLELISM", "true")
    environment.setdefault("DS_IGNORE_CUDA_DETECTION", "1")
    existing_pythonpath = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        str(cwd)
        if not existing_pythonpath
        else f"{cwd}{os.pathsep}{existing_pythonpath}"
    )
    subprocess.run(command, cwd=cwd, env=environment, check=True)


if __name__ == "__main__":
    main()
