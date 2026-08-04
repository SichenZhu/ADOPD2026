# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Per-page detector fusion, marked-view grouping, and geometric fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from adopd_release_data import ADOPDSample

from .detectors import Detector, DetectorOutput
from .geometry import (
    Box,
    apply_groups,
    fuse_predictions,
    image_f1,
    non_maximum_suppression,
)
from .marked_view import png_data_url, render_marked_view
from .protocol import GroupingResponse


@dataclass(frozen=True)
class PreparedPage:
    sample_id: str
    width: int
    height: int
    detector_outputs: tuple[DetectorOutput, ...]
    fused_boxes: tuple[Box, ...]
    fused_scores: tuple[float, ...]
    numbered_boxes: tuple[Box, ...]
    numbered_scores: tuple[float, ...]
    ground_truth_boxes: tuple[Box, ...]
    overlay_data_url: str | None


def prepare_page(
    sample: ADOPDSample,
    detectors: Sequence[Detector],
    *,
    wbf_iou_threshold: float = 0.55,
    nms_iou_threshold: float = 0.6,
    max_numbered_boxes: int = 30,
    marked_view_long_edge: int = 1400,
) -> PreparedPage:
    image = sample.open_image()
    outputs: list[DetectorOutput] = []
    for detector in detectors:
        try:
            outputs.append(detector.predict(image))
        except Exception as error:  # noqa: BLE001 - model libraries raise varied errors
            outputs.append(
                DetectorOutput(
                    detector.name,
                    (),
                    (),
                    status="error",
                    error=f"{type(error).__name__}: {error}",
                )
            )
    fused_boxes, fused_scores = fuse_predictions(
        [(output.boxes, output.scores) for output in outputs],
        width=sample.width,
        height=sample.height,
        iou_threshold=wbf_iou_threshold,
    )
    keep = non_maximum_suppression(
        fused_boxes,
        fused_scores,
        threshold=nms_iou_threshold,
    )[:max_numbered_boxes]
    numbered_boxes = tuple(fused_boxes[index] for index in keep)
    numbered_scores = tuple(fused_scores[index] for index in keep)
    overlay_data_url = None
    if len(numbered_boxes) >= 2:
        overlay_data_url = png_data_url(
            render_marked_view(image, numbered_boxes, long_edge=marked_view_long_edge)
        )
    return PreparedPage(
        sample_id=sample.sample_id,
        width=sample.width,
        height=sample.height,
        detector_outputs=tuple(outputs),
        fused_boxes=tuple(fused_boxes),
        fused_scores=tuple(fused_scores),
        numbered_boxes=numbered_boxes,
        numbered_scores=numbered_scores,
        ground_truth_boxes=tuple(block.bbox_xyxy for block in sample.ocr_blocks),
        overlay_data_url=overlay_data_url,
    )


def finalize_page(page: PreparedPage, grouping: GroupingResponse) -> dict[str, object]:
    groups = grouping.groups if grouping.status == "ok" else ()
    unguarded = apply_groups(
        page.numbered_boxes,
        page.numbered_scores,
        groups,
        page_size=(page.width, page.height),
        geometric_guard=False,
    )
    guarded = apply_groups(
        page.numbered_boxes,
        page.numbered_scores,
        groups,
        page_size=(page.width, page.height),
        geometric_guard=True,
    )
    detector_successes = sum(output.status == "ok" for output in page.detector_outputs)
    if detector_successes == 0:
        pipeline_status = "detector_error"
    elif grouping.status in {"api_error", "invalid_response"}:
        pipeline_status = "grouping_fallback"
    else:
        pipeline_status = "ok"
    return {
        "sample_id": page.sample_id,
        "image_size": [page.width, page.height],
        "pipeline_status": pipeline_status,
        "detectors": [output.to_dict() for output in page.detector_outputs],
        "wbf": {
            "boxes_xyxy": [list(box) for box in page.fused_boxes],
            "scores": list(page.fused_scores),
        },
        "numbered_proposals": {
            "boxes_xyxy": [list(box) for box in page.numbered_boxes],
            "scores": list(page.numbered_scores),
        },
        "grouping": grouping.to_dict(),
        "agent_group": {
            "boxes_xyxy": [list(box) for box in unguarded.boxes],
            "scores": list(unguarded.scores),
            "decisions": list(unguarded.decisions),
        },
        "agent_group_geo": {
            "boxes_xyxy": [list(box) for box in guarded.boxes],
            "scores": list(guarded.scores),
            "decisions": list(guarded.decisions),
        },
        "ground_truth": {
            "source": "ocr.grouped_blocks",
            "boxes_xyxy": [list(box) for box in page.ground_truth_boxes],
        },
        "metrics": {
            "wbf_f1_50": image_f1(page.fused_boxes, page.ground_truth_boxes),
            "numbered_f1_50": image_f1(page.numbered_boxes, page.ground_truth_boxes),
            "agent_group_f1_50": image_f1(unguarded.boxes, page.ground_truth_boxes),
            "agent_group_geo_f1_50": image_f1(guarded.boxes, page.ground_truth_boxes),
        },
    }


def failure_record(sample_id: str, error: Exception) -> dict[str, object]:
    return {
        "sample_id": sample_id,
        "pipeline_status": "page_error",
        "error": f"{type(error).__name__}: {error}",
    }
