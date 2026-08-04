# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared public-data interfaces for ADOPD model training and evaluation."""

from .dataset import ADOPDParquetDataset, ADOPDSample
from .geometry import EntityMask, OCRBlock, rasterize_masks
from .targets import (
    TARGET_ENTITY,
    TARGET_TEXT,
    coco_target,
    stable_image_id,
    target_objects,
    target_source_field,
)

__all__ = [
    "ADOPDParquetDataset",
    "ADOPDSample",
    "EntityMask",
    "OCRBlock",
    "TARGET_ENTITY",
    "TARGET_TEXT",
    "coco_target",
    "rasterize_masks",
    "stable_image_id",
    "target_objects",
    "target_source_field",
]
