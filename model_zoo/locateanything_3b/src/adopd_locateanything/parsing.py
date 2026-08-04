# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Parse LocateAnything coordinate-token responses."""

from __future__ import annotations

import re


_NUMBER = re.compile(r"<(-?\d+)>")
_BOX = re.compile(r"<box>((?:<-?\d+>)+)</box>")
_POLYGON = re.compile(r"<(?:quad|poly)>((?:<-?\d+>)+)</(?:quad|poly)>")


def parse_boxes(text: str, width: int, height: int) -> list[list[float]]:
    boxes = []
    for match in _BOX.finditer(text):
        values = [int(value) for value in _NUMBER.findall(match.group(1))]
        if len(values) != 4:
            continue
        x0, y0, x1, y1 = values
        boxes.append(
            [
                min(x0, x1) * width / 1000.0,
                min(y0, y1) * height / 1000.0,
                max(x0, x1) * width / 1000.0,
                max(y0, y1) * height / 1000.0,
            ]
        )
    return boxes


def parse_polygons(text: str, width: int, height: int) -> list[list[float]]:
    polygons = []
    for match in _POLYGON.finditer(text):
        values = [int(value) for value in _NUMBER.findall(match.group(1))]
        if len(values) < 6 or len(values) % 2:
            continue
        polygon = []
        for index in range(0, len(values), 2):
            polygon.extend(
                [values[index] * width / 1000.0, values[index + 1] * height / 1000.0]
            )
        polygons.append(polygon)
    return polygons

