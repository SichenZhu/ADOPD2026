# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Run RF-DETR over a public split while preserving per-image predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from adopd_release_data import (
    ADOPDParquetDataset,
    TARGET_ENTITY,
    TARGET_TEXT,
    target_objects,
    target_source_field,
)

from .model import ARCHITECTURES, detections_to_dict, load_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--architecture", choices=ARCHITECTURES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "val", "test"), default="validation")
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    target = TARGET_ENTITY if args.architecture.startswith("seg-") else TARGET_TEXT
    dataset = ADOPDParquetDataset(
        args.dataset_root,
        split=args.split,
        include_ocr=target == TARGET_TEXT,
    )
    count = min(len(dataset), args.limit) if args.limit else len(dataset)
    model = load_model(args.checkpoint, args.architecture, device=args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        for index in range(count):
            sample = dataset.sample(index)
            record = detections_to_dict(model.predict(sample.open_image(), threshold=args.threshold))
            objects = target_objects(sample, target)
            record.update({
                "sample_id": sample.sample_id,
                "task": "segment" if target == TARGET_ENTITY else "detect",
                "ground_truth_source": target_source_field(target),
                "ground_truth_boxes_xyxy": [list(item.bbox_xyxy) for item in objects],
                "ground_truth_polygons": (
                    [[list(polygon) for polygon in item.polygons] for item in objects]
                    if target == TARGET_ENTITY
                    else []
                ),
            })
            output.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
