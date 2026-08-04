# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

from adopd_agentic.detectors import DetectorOutput
from adopd_agentic.pipeline import finalize_page, prepare_page
from adopd_agentic.protocol import GroupingResponse


@dataclass(frozen=True)
class _OCRBlock:
    bbox_xyxy: tuple[float, float, float, float]


class _Sample:
    sample_id = "sample-1"
    width = 200
    height = 200
    ocr_blocks = (
        _OCRBlock((10.0, 10.0, 110.0, 50.0)),
    )

    @staticmethod
    def open_image() -> Image.Image:
        return Image.new("RGB", (200, 200), "white")


class _Detector:
    def __init__(self, name: str, x_offset: float) -> None:
        self.name = name
        self.x_offset = x_offset

    def predict(self, image: Image.Image) -> DetectorOutput:
        assert image.size == (200, 200)
        offset = self.x_offset
        return DetectorOutput(
            self.name,
            (
                (10.0 + offset, 10.0, 110.0 + offset, 30.0),
                (10.0 + offset, 30.0, 110.0 + offset, 50.0),
            ),
            (0.9, 0.8),
        )


def test_prepare_group_guard_and_output_contract() -> None:
    page = prepare_page(
        _Sample(),
        (_Detector("detector-a", 0.0), _Detector("detector-b", 1.0)),
    )
    assert len(page.numbered_boxes) == 2
    assert page.overlay_data_url is not None

    grouping = GroupingResponse(
        status="ok",
        groups=((0, 1),),
        reasoning="Adjacent lines form one block.",
        final_text="FINAL: [[0,1]]",
        attempts=1,
    )
    record = finalize_page(page, grouping)
    assert record["pipeline_status"] == "ok"
    assert len(record["agent_group_geo"]["boxes_xyxy"]) == 1
    assert record["ground_truth"]["source"] == "ocr.grouped_blocks"

    fallback = finalize_page(page, GroupingResponse.skipped("api_error"))
    assert fallback["pipeline_status"] == "grouping_fallback"
    assert fallback["agent_group_geo"]["boxes_xyxy"] == record["numbered_proposals"]["boxes_xyxy"]
