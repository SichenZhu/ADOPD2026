# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Agentic marked-view grouping for ADOPD text-block detection."""

from .geometry import apply_groups, geometric_merge_ok, mean_f1, parseable_box
from .protocol import GROUP_PROMPT, GroupingResponse, parse_groups

__all__ = [
    "GROUP_PROMPT",
    "GroupingResponse",
    "apply_groups",
    "geometric_merge_ok",
    "mean_f1",
    "parse_groups",
    "parseable_box",
]
