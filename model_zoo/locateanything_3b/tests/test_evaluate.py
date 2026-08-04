# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

from adopd_locateanything.evaluate import _ground_truth_record
from adopd_release_data import TARGET_ENTITY, TARGET_TEXT
from adopd_release_data.geometry import EntityMask, OCRBlock


def test_entity_ground_truth_preserves_polygons() -> None:
    mask = EntityMask(
        mask_index=7,
        polygons=((1.0, 2.0, 9.0, 2.0, 9.0, 8.0, 1.0, 8.0),),
        bbox_xyxy=(1.0, 2.0, 9.0, 8.0),
        area=48.0,
        source_label="Human_Entity_Masks",
    )

    assert _ground_truth_record((mask,), TARGET_ENTITY) == {
        "ground_truth_source": "human_annotated_masks",
        "ground_truth_boxes_xyxy": [[1.0, 2.0, 9.0, 8.0]],
        "ground_truth_polygons": [
            [[1.0, 2.0, 9.0, 2.0, 9.0, 8.0, 1.0, 8.0]]
        ],
    }


def test_text_ground_truth_does_not_emit_entity_polygons() -> None:
    block = OCRBlock(
        group_index=0,
        block_index=2,
        polygon=(3.0, 4.0, 13.0, 4.0, 13.0, 10.0, 3.0, 10.0),
        bbox_xyxy=(3.0, 4.0, 13.0, 10.0),
        area=60.0,
        text="example",
        confidence=0.99,
        source_member_indices=(2,),
    )

    assert _ground_truth_record((block,), TARGET_TEXT) == {
        "ground_truth_source": "ocr.grouped_blocks",
        "ground_truth_boxes_xyxy": [[3.0, 4.0, 13.0, 10.0]],
        "ground_truth_polygons": [],
    }
