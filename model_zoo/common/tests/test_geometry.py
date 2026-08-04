# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from adopd_release_data.geometry import EntityMask, OCRBlock, rasterize_masks


def test_release_mask_normalization_and_rasterization() -> None:
    mask = EntityMask.from_release_item(
        {
            "mask_index": 7,
            "polygons": [[2, 3, 12, 3, 12, 9, 2, 9]],
            "source_label": "entity",
            "vlm_annotation": {
                "label": "Photograph",
                "short_reason": "A photographic region.",
                "model": "example/model",
            },
        },
        width=20,
        height=15,
    )
    assert mask is not None
    assert mask.mask_index == 7
    assert mask.bbox_xyxy == (2.0, 3.0, 12.0, 9.0)
    assert mask.tag == "Photograph"
    planes = rasterize_masks([mask], width=20, height=15)
    assert planes.shape == (1, 15, 20)
    assert planes.dtype.name == "uint8"
    assert int(planes.sum()) > 0


def test_release_ocr_block_normalization() -> None:
    block = OCRBlock.from_release_item(
        {
            "group_index": 2,
            "block_index": 4,
            "polygon": [[-1, 3], [12, 3], [12, 9], [-1, 9]],
            "bbox_xyxy": [-100, -100, 100, 100],
            "text": "example",
            "confidence": "0.8",
            "source_member_indices": [5, "7", "invalid"],
        },
        width=10,
        height=15,
    )
    assert block is not None
    assert block.bbox_xyxy == (0.0, 3.0, 10.0, 9.0)
    assert block.area == 60.0
    assert block.confidence == 0.8
    assert block.source_member_indices == (5, 7)
