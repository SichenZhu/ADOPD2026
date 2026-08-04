# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Dual-image prompt, preprocessing, and response parsing."""

from __future__ import annotations

import re
from typing import Sequence

from PIL import Image


_REF = re.compile(r"<ref>\s*(.*?)\s*</ref>", re.IGNORECASE | re.DOTALL)


def token_box(bbox: tuple[float, float, float, float], width: int, height: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = bbox
    values = (
        round(min(max(x0 / width, 0.0), 1.0) * 1000),
        round(min(max(y0 / height, 0.0), 1.0) * 1000),
        round(min(max(x1 / width, 0.0), 1.0) * 1000),
        round(min(max(y1 / height, 0.0), 1.0) * 1000),
    )
    return tuple(int(value) for value in values)


def build_prompt(box: tuple[int, int, int, int], classes: Sequence[str]) -> str:
    box_text = "<box>" + "".join(f"<{value}>" for value in box) + "</box>"
    choices = "</c>".join(classes)
    return (
        "<image-1><image-2> The first image is a document page with one region "
        "outlined in red; the second image is a close-up crop of that region. "
        f"Classify the content type of the region {box_text}. "
        f"Choose exactly one of: {choices}."
    )


def build_images(
    image: Image.Image,
    bbox: tuple[float, float, float, float],
    polygons: Sequence[Sequence[float]],
    *,
    marker_long_edge: int = 1024,
    crop_long_edge: int = 768,
) -> tuple[Image.Image, Image.Image]:
    import numpy as np

    from .region_crop import build_region_marker, build_region_roi_crop

    rgb = np.asarray(image.convert("RGB"))
    marker = build_region_marker(rgb, bbox, list(polygons), long_edge=marker_long_edge)
    crop = build_region_roi_crop(rgb, bbox, list(polygons), "", long_edge=crop_long_edge)
    if crop is None:
        x0, y0, x1, y1 = [int(round(value)) for value in bbox]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(rgb.shape[1], x1), min(rgb.shape[0], y1)
        crop = Image.fromarray(rgb[y0:y1, x0:x1]) if x1 > x0 + 1 and y1 > y0 + 1 else marker
    return marker, crop


def parse_tag(text: str, classes: Sequence[str]) -> str | None:
    match = _REF.search(text)
    candidate = match.group(1).strip() if match else text.strip()
    normalized = {label.casefold(): label for label in classes}
    if candidate.casefold() in normalized:
        return normalized[candidate.casefold()]
    matches = [label for key, label in normalized.items() if key in candidate.casefold()]
    return matches[0] if len(matches) == 1 else None
