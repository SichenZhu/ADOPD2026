# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""YOLO result serialization."""

from __future__ import annotations


def result_to_dict(result) -> dict[str, object]:
    record: dict[str, object] = {
        "boxes_xyxy": result.boxes.xyxy.detach().cpu().tolist() if result.boxes is not None else [],
        "scores": result.boxes.conf.detach().cpu().tolist() if result.boxes is not None else [],
        "class_ids": result.boxes.cls.detach().cpu().to(dtype=int).tolist() if result.boxes is not None else [],
        "image_size": list(result.orig_shape[::-1]),
    }
    if result.masks is not None:
        record["mask_polygons"] = [polygon.tolist() for polygon in result.masks.xy]
    return record

