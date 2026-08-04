# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from adopd_release_data.dataset import ADOPDSample
from adopd_release_data.geometry import EntityMask, OCRBlock
from adopd_release_data.targets import (
    TARGET_ENTITY,
    TARGET_TEXT,
    stable_image_id,
    target_objects,
    target_source_field,
)


def test_stable_image_id_is_deterministic_and_signed_64_bit() -> None:
    sample_id = "0000ac5f67f5f01e0b6518c892855f7b"
    first = stable_image_id(sample_id)
    assert first == stable_image_id(sample_id)
    assert 0 <= first < 2**63
    assert first != stable_image_id(sample_id + "1")


def test_sample_keeps_public_string_id() -> None:
    sample = ADOPDSample(
        sample_id="abc123",
        image_bytes=b"bytes",
        image_name="abc123.jpg",
        width=10,
        height=20,
        masks=(
            EntityMask(
                mask_index=3,
                polygons=((1.0, 1.0, 5.0, 1.0, 5.0, 6.0),),
                bbox_xyxy=(1.0, 1.0, 5.0, 6.0),
                area=10.0,
                source_label="entity",
            ),
        ),
        ocr_blocks=(
            OCRBlock(
                group_index=0,
                block_index=1,
                polygon=(2.0, 2.0, 8.0, 2.0, 8.0, 4.0, 2.0, 4.0),
                bbox_xyxy=(2.0, 2.0, 8.0, 4.0),
                area=12.0,
                text="example",
                confidence=0.9,
                source_member_indices=(1,),
            ),
        ),
    )
    assert sample.sample_id == "abc123"
    assert target_objects(sample, TARGET_ENTITY) == sample.masks
    assert target_objects(sample, TARGET_TEXT) == sample.ocr_blocks
    assert target_source_field(TARGET_ENTITY) == "human_annotated_masks"
    assert target_source_field(TARGET_TEXT) == "ocr.grouped_blocks"
