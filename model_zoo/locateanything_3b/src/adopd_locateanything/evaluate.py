# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Evaluate LocateAnything text boxes or entity polygons on ADOPD."""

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

from .infer import LocateAnythingPredictor
from .prepare_data import PROMPTS, TASKS, TASK_TEXT_BOX


def _ground_truth_record(objects, target: str) -> dict[str, object]:
    """Serialize the public target geometry needed for reproducible scoring."""
    return {
        "ground_truth_source": target_source_field(target),
        "ground_truth_boxes_xyxy": [list(item.bbox_xyxy) for item in objects],
        "ground_truth_polygons": (
            [[list(polygon) for polygon in item.polygons] for item in objects]
            if target == TARGET_ENTITY
            else []
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "val", "test"), default="validation")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--max-image-tokens", type=int, default=1024)
    parser.add_argument("--generation-mode", choices=("slow", "hybrid", "fast"), default="hybrid")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    args = parser.parse_args()
    target = TARGET_TEXT if args.task == TASK_TEXT_BOX else TARGET_ENTITY
    dataset = ADOPDParquetDataset(
        args.dataset_root,
        split=args.split,
        include_ocr=target == TARGET_TEXT,
    )
    count = min(len(dataset), args.limit) if args.limit else len(dataset)
    predictor = LocateAnythingPredictor(
        args.checkpoint, max_image_tokens=args.max_image_tokens
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        for index in range(count):
            sample = dataset.sample(index)
            result = predictor.predict(
                sample.open_image(),
                prompt=PROMPTS[args.task],
                max_new_tokens=args.max_new_tokens,
                generation_mode=args.generation_mode,
                temperature=args.temperature,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
            )
            objects = target_objects(sample, target)
            result.update({
                "sample_id": sample.sample_id,
                "task": args.task,
                **_ground_truth_record(objects, target),
            })
            output.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
