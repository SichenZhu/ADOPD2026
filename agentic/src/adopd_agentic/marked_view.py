# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Set-of-Marks rendering for numbered detector proposals."""

from __future__ import annotations

import base64
from io import BytesIO
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont

from .geometry import Box


def render_marked_view(
    image: Image.Image,
    boxes: Sequence[Box],
    *,
    long_edge: int = 1400,
) -> bytes:
    if long_edge <= 0:
        raise ValueError("long_edge must be positive")
    scale = long_edge / max(image.width, image.height)
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    marked = image.convert("RGB").resize(size, Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(marked)
    font_size = max(14, round(18 * long_edge / 1400))
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", font_size)
    except OSError:
        font = ImageFont.load_default()
    line_width = max(2, round(2 * long_edge / 1400))
    for index, box in enumerate(boxes):
        coordinates = tuple(value * scale for value in box)
        draw.rectangle(coordinates, outline=(230, 20, 35), width=line_width)
        label = str(index)
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font, stroke_width=1)
        label_width = right - left + 6
        label_height = bottom - top + 4
        label_x = max(0.0, coordinates[0])
        label_y = max(0.0, coordinates[1] - label_height)
        draw.rectangle(
            (label_x, label_y, label_x + label_width, label_y + label_height),
            fill=(230, 20, 35),
        )
        draw.text(
            (label_x + 3, label_y + 1),
            label,
            fill=(255, 255, 255),
            font=font,
            stroke_width=1,
            stroke_fill=(110, 0, 10),
        )
    buffer = BytesIO()
    marked.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def png_data_url(payload: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(payload).decode("ascii")
