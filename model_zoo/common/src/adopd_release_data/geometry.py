# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Geometry normalization shared by the released model adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageDraw


def flatten_polygon(value: Any) -> tuple[float, ...]:
    """Normalize either flat coordinates or ``[[x, y], ...]`` points."""
    if not isinstance(value, (list, tuple)):
        return ()
    if value and all(isinstance(item, (int, float)) for item in value):
        coordinates = tuple(float(item) for item in value)
    elif value and all(
        isinstance(item, (list, tuple))
        and len(item) >= 2
        and isinstance(item[0], (int, float))
        and isinstance(item[1], (int, float))
        for item in value
    ):
        coordinates = tuple(float(axis) for item in value for axis in item[:2])
    else:
        return ()
    return coordinates if len(coordinates) >= 6 and len(coordinates) % 2 == 0 else ()


def clip_polygon(polygon: Iterable[float], width: int, height: int) -> tuple[float, ...]:
    limits = (max(width - 1, 0), max(height - 1, 0))
    return tuple(
        min(max(float(value), 0.0), float(limits[index % 2]))
        for index, value in enumerate(polygon)
    )


def polygon_area(polygon: tuple[float, ...]) -> float:
    xs = polygon[0::2]
    ys = polygon[1::2]
    if len(xs) < 3:
        return 0.0
    signed_twice_area = 0.0
    for index in range(len(xs)):
        nxt = (index + 1) % len(xs)
        signed_twice_area += xs[index] * ys[nxt] - xs[nxt] * ys[index]
    return abs(signed_twice_area) * 0.5


def polygon_bbox(polygon: tuple[float, ...]) -> tuple[float, float, float, float] | None:
    xs = polygon[0::2]
    ys = polygon[1::2]
    if not xs or not ys:
        return None
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


@dataclass(frozen=True)
class EntityMask:
    mask_index: int
    polygons: tuple[tuple[float, ...], ...]
    bbox_xyxy: tuple[float, float, float, float]
    area: float
    source_label: str
    tag: str | None = None
    tag_reason: str | None = None
    tag_model: str | None = None

    @classmethod
    def from_release_item(
        cls,
        item: dict[str, Any],
        *,
        width: int,
        height: int,
    ) -> "EntityMask | None":
        polygons = []
        boxes = []
        area = 0.0
        for raw_polygon in item.get("polygons") or []:
            polygon = clip_polygon(flatten_polygon(raw_polygon), width, height)
            box = polygon_bbox(polygon)
            component_area = polygon_area(polygon)
            if box is None or component_area <= 0:
                continue
            polygons.append(polygon)
            boxes.append(box)
            area += component_area
        if not polygons:
            return None

        x0 = min(box[0] for box in boxes)
        y0 = min(box[1] for box in boxes)
        x1 = max(box[2] for box in boxes)
        y1 = max(box[3] for box in boxes)
        annotation = item.get("vlm_annotation")
        if not isinstance(annotation, dict):
            annotation = {}

        return cls(
            mask_index=int(item.get("mask_index", -1)),
            polygons=tuple(polygons),
            bbox_xyxy=(x0, y0, x1, y1),
            area=area,
            source_label=str(item.get("source_label") or ""),
            tag=str(annotation["label"]) if annotation.get("label") else None,
            tag_reason=str(annotation["short_reason"]) if annotation.get("short_reason") else None,
            tag_model=str(annotation["model"]) if annotation.get("model") else None,
        )


@dataclass(frozen=True)
class OCRBlock:
    """One structured OCR block from ``ocr.grouped_blocks``."""

    group_index: int
    block_index: int
    polygon: tuple[float, ...]
    bbox_xyxy: tuple[float, float, float, float]
    area: float
    text: str
    confidence: float | None
    source_member_indices: tuple[int, ...]

    @classmethod
    def from_release_item(
        cls,
        item: dict[str, Any],
        *,
        width: int,
        height: int,
    ) -> "OCRBlock | None":
        raw_polygon = flatten_polygon(item.get("polygon"))
        raw_box = polygon_bbox(raw_polygon)
        if raw_box is None:
            return None
        raw_x0, raw_y0, raw_x1, raw_y1 = raw_box
        x0 = min(max(raw_x0, 0.0), float(max(width - 1, 0)))
        y0 = min(max(raw_y0, 0.0), float(max(height - 1, 0)))
        box_width = min(raw_x1 - raw_x0, max(float(width) - x0, 0.0))
        box_height = min(raw_y1 - raw_y0, max(float(height) - y0, 0.0))
        if box_width < 2.0 or box_height < 2.0:
            return None
        box = (x0, y0, x0 + box_width, y0 + box_height)
        polygon = clip_polygon(raw_polygon, width, height)
        area = box_width * box_height
        confidence = item.get("confidence")
        if confidence is not None:
            try:
                confidence = float(confidence)
            except (TypeError, ValueError):
                confidence = None
        member_indices = []
        for value in item.get("source_member_indices") or []:
            try:
                member_indices.append(int(value))
            except (TypeError, ValueError):
                continue
        return cls(
            group_index=int(item.get("group_index", -1)),
            block_index=int(item.get("block_index", -1)),
            polygon=polygon,
            bbox_xyxy=box,
            area=area,
            text=str(item.get("text") or ""),
            confidence=confidence,
            source_member_indices=tuple(member_indices),
        )


def rasterize_masks(
    masks: Iterable[EntityMask],
    *,
    width: int,
    height: int,
) -> np.ndarray:
    """Return one uint8 binary plane per entity mask."""
    planes = []
    for mask in masks:
        canvas = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(canvas)
        for polygon in mask.polygons:
            points = list(zip(polygon[0::2], polygon[1::2]))
            draw.polygon(points, fill=1)
        planes.append(np.asarray(canvas, dtype=np.uint8))
    if not planes:
        return np.zeros((0, height, width), dtype=np.uint8)
    return np.stack(planes, axis=0)
