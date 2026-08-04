# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json

from adopd_agentic.score import aggregate


def test_aggregate_uses_latest_record_for_resume_outputs(tmp_path) -> None:
    path = tmp_path / "results.jsonl"
    rows = [
        {"sample_id": "a", "pipeline_status": "grouping_fallback", "metrics": {"wbf_f1_50": 0.2}},
        {"sample_id": "a", "pipeline_status": "ok", "metrics": {"wbf_f1_50": 0.8}},
        {"sample_id": "b", "pipeline_status": "ok", "metrics": {"wbf_f1_50": 0.4}},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    result = aggregate([path])
    assert result["unique_pages"] == 2
    assert result["statuses"] == {"ok": 2}
    assert result["metrics"]["wbf_f1_50"] == {"mean": 0.6000000000000001, "count": 2}
