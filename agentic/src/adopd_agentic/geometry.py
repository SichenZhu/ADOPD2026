# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Geometry operations used by the detector-fusion and grouping stages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


Box = tuple[float, float, float, float]


def parseable_box(value: Sequence[float], *, width: int, height: int) -> Box | None:
    if len(value) != 4:
        return None
    x0, y0, x1, y1 = (float(item) for item in value)
    x0 = min(max(x0, 0.0), float(width))
    y0 = min(max(y0, 0.0), float(height))
    x1 = min(max(x1, 0.0), float(width))
    y1 = min(max(y1, 0.0), float(height))
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def intersection_over_union(left: Box, right: Box) -> float:
    x0 = max(left[0], right[0])
    y0 = max(left[1], right[1])
    x1 = min(left[2], right[2])
    y1 = min(left[3], right[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    intersection = (x1 - x0) * (y1 - y0)
    left_area = (left[2] - left[0]) * (left[3] - left[1])
    right_area = (right[2] - right[0]) * (right[3] - right[1])
    return intersection / max(left_area + right_area - intersection, 1e-12)


def non_maximum_suppression(
    boxes: Sequence[Box], scores: Sequence[float], *, threshold: float
) -> list[int]:
    if len(boxes) != len(scores):
        raise ValueError("boxes and scores must have the same length")
    keep: list[int] = []
    for index in sorted(range(len(boxes)), key=lambda item: (-scores[item], item)):
        if all(intersection_over_union(boxes[index], boxes[other]) <= threshold for other in keep):
            keep.append(index)
    return keep


def union_box(boxes: Sequence[Box]) -> Box:
    if not boxes:
        raise ValueError("cannot take the union of an empty box sequence")
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def fuse_predictions(
    predictions: Sequence[tuple[Sequence[Box], Sequence[float]]],
    *,
    width: int,
    height: int,
    iou_threshold: float = 0.55,
) -> tuple[list[Box], list[float]]:
    """Fuse one-class detector outputs with weighted boxes fusion."""
    from ensemble_boxes import weighted_boxes_fusion

    nonempty = [(boxes, scores) for boxes, scores in predictions if boxes]
    if not nonempty:
        return [], []
    boxes_list = [
        [
            [box[0] / width, box[1] / height, box[2] / width, box[3] / height]
            for box in boxes
        ]
        for boxes, _ in nonempty
    ]
    scores_list = [[float(score) for score in scores] for _, scores in nonempty]
    labels_list = [[0] * len(boxes) for boxes, _ in nonempty]
    fused_boxes, fused_scores, _ = weighted_boxes_fusion(
        boxes_list,
        scores_list,
        labels_list,
        iou_thr=iou_threshold,
        skip_box_thr=0.0,
    )
    boxes = [
        (float(box[0] * width), float(box[1] * height), float(box[2] * width), float(box[3] * height))
        for box in fused_boxes
    ]
    return boxes, [float(score) for score in fused_scores]


def geometric_merge_ok(
    boxes: Sequence[Box],
    *,
    page_size: tuple[int, int],
    fill_minimum: float = 0.55,
    x_overlap_minimum: float = 0.5,
    max_union_height_fraction: float = 0.9,
    max_union_area_fraction: float = 0.6,
    max_boxes: int = 20,
) -> bool:
    """Apply the five deterministic over-merge guards from the paper."""
    if len(boxes) < 2:
        return True
    if len(boxes) > max_boxes:
        return False
    union = union_box(boxes)
    union_width = max(union[2] - union[0], 1e-12)
    union_height = max(union[3] - union[1], 1e-12)
    union_area = union_width * union_height
    # Same-column groups must share a substantial horizontal interval. Comparing
    # a member with the union is vacuous because the union contains every member.
    member_widths = [max(box[2] - box[0], 1e-12) for box in boxes]
    shared_left = max(box[0] for box in boxes)
    shared_right = min(box[2] for box in boxes)
    shared_width = max(0.0, shared_right - shared_left)
    if shared_width / min(member_widths) < x_overlap_minimum:
        return False
    covered_area = sum((box[2] - box[0]) * (box[3] - box[1]) for box in boxes)
    if covered_area / union_area < fill_minimum:
        return False
    width, height = page_size
    if union_height > max_union_height_fraction * max(height, 1):
        return False
    if union_area > max_union_area_fraction * max(width * height, 1):
        return False
    return True


@dataclass(frozen=True)
class GroupingResult:
    boxes: tuple[Box, ...]
    scores: tuple[float, ...]
    decisions: tuple[dict[str, object], ...]


def apply_groups(
    boxes: Sequence[Box],
    scores: Sequence[float],
    groups: Sequence[Sequence[int]],
    *,
    page_size: tuple[int, int],
    geometric_guard: bool,
) -> GroupingResult:
    """Merge proposed groups and preserve every unmentioned box as a singleton."""
    if len(boxes) != len(scores):
        raise ValueError("boxes and scores must have the same length")
    output_boxes: list[Box] = []
    output_scores: list[float] = []
    decisions: list[dict[str, object]] = []
    consumed: set[int] = set()
    for raw_group in groups:
        group = [int(index) for index in raw_group]
        if not group:
            continue
        if len(set(group)) != len(group) or any(index in consumed for index in group):
            raise ValueError("group indices must be unique across all groups")
        if any(index < 0 or index >= len(boxes) for index in group):
            raise ValueError("group index is out of range")
        consumed.update(group)
        members = [boxes[index] for index in group]
        accepted = not geometric_guard or geometric_merge_ok(members, page_size=page_size)
        decisions.append({
            "indices": group,
            "accepted": accepted,
            "reason": "accepted" if accepted else "rejected_by_geometry",
        })
        if accepted:
            output_boxes.append(union_box(members))
            output_scores.append(max(float(scores[index]) for index in group))
        else:
            output_boxes.extend(members)
            output_scores.extend(float(scores[index]) for index in group)
    for index, box in enumerate(boxes):
        if index not in consumed:
            output_boxes.append(box)
            output_scores.append(float(scores[index]))
    return GroupingResult(tuple(output_boxes), tuple(output_scores), tuple(decisions))


def image_f1(predictions: Sequence[Box], targets: Sequence[Box], *, threshold: float = 0.5) -> float:
    used: set[int] = set()
    true_positives = 0
    for prediction in predictions:
        candidates = [
            (intersection_over_union(prediction, target), index)
            for index, target in enumerate(targets)
            if index not in used
        ]
        if not candidates:
            continue
        overlap, index = max(candidates)
        if overlap >= threshold:
            used.add(index)
            true_positives += 1
    precision = true_positives / len(predictions) if predictions else 0.0
    recall = true_positives / len(targets) if targets else 0.0
    return 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0


def mean_f1(values: Iterable[float]) -> float:
    collected = list(values)
    return sum(collected) / len(collected) if collected else 0.0
