# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Aggregate the latest per-page results from one or more agentic JSONL files."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from .geometry import mean_f1


METRICS = (
    "wbf_f1_50",
    "numbered_f1_50",
    "agent_group_f1_50",
    "agent_group_geo_f1_50",
)


def aggregate(paths: list[Path]) -> dict[str, object]:
    latest: dict[str, dict[str, object]] = {}
    malformed = 0
    for path in paths:
        with path.open(encoding="utf-8") as source:
            for line in source:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    malformed += 1
                    continue
                sample_id = str(row.get("sample_id") or "")
                if sample_id:
                    latest[sample_id] = row
    statuses = Counter(str(row.get("pipeline_status") or "unknown") for row in latest.values())
    metric_values = {
        name: [
            float(row["metrics"][name])
            for row in latest.values()
            if isinstance(row.get("metrics"), dict) and name in row["metrics"]
        ]
        for name in METRICS
    }
    return {
        "unique_pages": len(latest),
        "malformed_lines": malformed,
        "statuses": dict(sorted(statuses.items())),
        "metrics": {
            name: {"mean": mean_f1(values), "count": len(values)}
            for name, values in metric_values.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = aggregate(args.inputs)
    encoded = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")


if __name__ == "__main__":
    main()
