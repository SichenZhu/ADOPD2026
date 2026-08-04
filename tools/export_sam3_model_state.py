#!/usr/bin/env python3
# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0
"""Export a SAM3 trainer archive as an official image-model checkpoint."""

from __future__ import annotations

import argparse
from collections import OrderedDict
from pathlib import Path
import tempfile


def export_model_state(source: Path, destination: Path) -> tuple[int, int]:
    import torch

    archive = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    state = archive.get("model", archive) if isinstance(archive, dict) else archive
    if not isinstance(state, dict) or not state:
        raise TypeError("source must contain a non-empty model state dictionary")
    normalized = OrderedDict()
    total_bytes = 0
    for key, value in state.items():
        if not torch.is_tensor(value):
            raise TypeError(f"model entry {key!r} is not a tensor")
        public_key = key if key.startswith("detector.") else f"detector.{key}"
        normalized[public_key] = value
        total_bytes += value.numel() * value.element_size()

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent,
        prefix=destination.name + ".",
        suffix=".tmp",
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        torch.save({"model": normalized}, temporary_path)
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)
    return len(normalized), total_bytes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    count, total_bytes = export_model_state(args.source, args.destination)
    print(f"exported {count} tensors ({total_bytes} bytes) to {args.destination}")


if __name__ == "__main__":
    main()
