# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Framework-neutral target conversion for ADOPD annotations."""

from __future__ import annotations

import hashlib
from typing import Any

from .dataset import ADOPDSample
from .geometry import rasterize_masks


TARGET_ENTITY = "entity"
TARGET_TEXT = "text"
TARGETS = (TARGET_ENTITY, TARGET_TEXT)


def target_objects(sample: ADOPDSample, target: str):
    if target == TARGET_ENTITY:
        return sample.masks
    if target == TARGET_TEXT:
        return sample.ocr_blocks
    raise ValueError(f"Unsupported target {target!r}; expected one of {TARGETS}")


def target_source_field(target: str) -> str:
    if target == TARGET_ENTITY:
        return "human_annotated_masks"
    if target == TARGET_TEXT:
        return "ocr.grouped_blocks"
    raise ValueError(f"Unsupported target {target!r}; expected one of {TARGETS}")


def stable_image_id(sample_id: str) -> int:
    """Map a public string ID to a deterministic positive signed-64-bit ID."""
    digest = hashlib.sha256(sample_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def coco_target(
    sample: ADOPDSample,
    *,
    include_masks: bool,
    target: str = TARGET_ENTITY,
) -> dict[str, Any]:
    """Build a TorchVision/RF-DETR-style target for one release sample."""
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("coco_target requires PyTorch") from error

    if include_masks and target != TARGET_ENTITY:
        raise ValueError("Mask tensors are only available for the entity target")
    objects = target_objects(sample, target)
    boxes = [list(item.bbox_xyxy) for item in objects]
    output: dict[str, Any] = {
        "boxes": torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        "labels": torch.zeros((len(boxes),), dtype=torch.int64),
        "image_id": torch.as_tensor([stable_image_id(sample.sample_id)], dtype=torch.int64),
        "area": torch.as_tensor([item.area for item in objects], dtype=torch.float32),
        "iscrowd": torch.zeros((len(boxes),), dtype=torch.int64),
        "sample_id": sample.sample_id,
        "orig_size": torch.as_tensor([sample.height, sample.width], dtype=torch.int64),
        "size": torch.as_tensor([sample.height, sample.width], dtype=torch.int64),
        "target": target,
        "target_source": target_source_field(target),
    }
    if include_masks:
        output["masks"] = torch.from_numpy(
            rasterize_masks(sample.masks, width=sample.width, height=sample.height)
        )
    return output
