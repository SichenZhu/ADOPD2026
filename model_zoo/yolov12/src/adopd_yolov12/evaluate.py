# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Evaluate YOLOv12 on embedded ADOPD images and save raw numeric outputs."""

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

from .model import result_to_dict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=("detect", "segment"), required=True)
    parser.add_argument("--split", choices=("validation", "val", "test"), default="validation")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--confidence", type=float, default=0.001)
    parser.add_argument("--image-size", type=int, default=1024)
    args = parser.parse_args()
    from ultralytics import YOLO

    target = TARGET_TEXT if args.task == "detect" else TARGET_ENTITY
    dataset = ADOPDParquetDataset(
        args.dataset_root,
        split=args.split,
        include_ocr=target == TARGET_TEXT,
    )
    count = min(len(dataset), args.limit) if args.limit else len(dataset)
    model = YOLO(args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        for index in range(count):
            sample = dataset.sample(index)
            result = model.predict(
                sample.open_image(), conf=args.confidence, imgsz=args.image_size, verbose=False
            )[0]
            record = result_to_dict(result)
            objects = target_objects(sample, target)
            record.update({
                "sample_id": sample.sample_id,
                "task": args.task,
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
