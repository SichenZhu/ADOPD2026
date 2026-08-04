# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from io import BytesIO

from PIL import Image

from adopd_agentic.marked_view import png_data_url, render_marked_view


def test_marked_view_has_stable_long_edge_and_png_data_url() -> None:
    source = Image.new("RGB", (100, 200), "white")
    payload = render_marked_view(source, [(10.0, 20.0, 90.0, 80.0)], long_edge=400)
    with Image.open(BytesIO(payload)) as rendered:
        assert rendered.size == (200, 400)
    assert png_data_url(payload).startswith("data:image/png;base64,")
