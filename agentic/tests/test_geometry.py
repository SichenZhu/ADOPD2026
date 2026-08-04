# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest

from adopd_agentic.geometry import (
    apply_groups,
    geometric_merge_ok,
    image_f1,
    non_maximum_suppression,
)


def test_geometric_guard_accepts_compact_column_and_rejects_large_gap() -> None:
    compact = [(10.0, 10.0, 110.0, 30.0), (10.0, 30.0, 110.0, 50.0)]
    sparse = [(10.0, 10.0, 110.0, 30.0), (10.0, 100.0, 110.0, 120.0)]
    assert geometric_merge_ok(compact, page_size=(200, 200))
    assert not geometric_merge_ok(sparse, page_size=(200, 200))


def test_geometric_guard_rejects_compact_boxes_from_different_columns() -> None:
    cross_column = [(0.0, 10.0, 40.0, 30.0), (60.0, 10.0, 100.0, 30.0)]
    assert not geometric_merge_ok(cross_column, page_size=(120, 100))


def test_guarded_group_reverts_rejected_members_to_singletons() -> None:
    boxes = [(10.0, 10.0, 110.0, 30.0), (10.0, 100.0, 110.0, 120.0)]
    result = apply_groups(
        boxes,
        [0.8, 0.7],
        [[0, 1]],
        page_size=(200, 200),
        geometric_guard=True,
    )
    assert list(result.boxes) == boxes
    assert result.decisions[0]["reason"] == "rejected_by_geometry"


def test_apply_groups_preserves_unmentioned_boxes() -> None:
    boxes = [(0.0, 0.0, 10.0, 10.0), (0.0, 10.0, 10.0, 20.0), (20.0, 0.0, 30.0, 10.0)]
    result = apply_groups(
        boxes,
        [0.5, 0.8, 0.4],
        [[0, 1]],
        page_size=(100, 100),
        geometric_guard=False,
    )
    assert result.boxes == ((0.0, 0.0, 10.0, 20.0), boxes[2])
    assert result.scores == (0.8, 0.4)


def test_apply_groups_rejects_duplicate_indices() -> None:
    with pytest.raises(ValueError, match="unique"):
        apply_groups(
            [(0.0, 0.0, 10.0, 10.0)] * 2,
            [0.5, 0.4],
            [[0], [0, 1]],
            page_size=(100, 100),
            geometric_guard=False,
        )


def test_nms_and_f1() -> None:
    boxes = [(0.0, 0.0, 10.0, 10.0), (1.0, 1.0, 11.0, 11.0), (20.0, 20.0, 30.0, 30.0)]
    assert non_maximum_suppression(boxes, [0.9, 0.8, 0.7], threshold=0.6) == [0, 2]
    assert image_f1([boxes[0], boxes[2]], [boxes[0], boxes[2]]) == 1.0
