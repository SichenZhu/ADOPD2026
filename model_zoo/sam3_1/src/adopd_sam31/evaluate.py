# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Evaluate SAM3.1 over a deterministic ADOPD split or shard."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from adopd_release_data import ADOPDParquetDataset, stable_image_id

from .runtime import Sam3EntityPredictor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "val", "test"), default="validation")
    parser.add_argument("--prompt", default="entity")
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()
    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("invalid shard configuration")
    dataset = ADOPDParquetDataset(args.dataset_root, split=args.split)
    total = min(len(dataset), args.limit) if args.limit else len(dataset)
    start = args.shard_index * total // args.num_shards
    stop = (args.shard_index + 1) * total // args.num_shards
    predictor = Sam3EntityPredictor(
        args.checkpoint, threshold=args.threshold, device=args.device
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        for index in range(start, stop):
            sample = dataset.sample(index)
            base = {
                "sample_id": sample.sample_id,
                "image_id": stable_image_id(sample.sample_id),
                "source_index": index,
                "ground_truth_boxes_xyxy": [list(mask.bbox_xyxy) for mask in sample.masks],
                "ground_truth_polygons": [
                    [list(polygon) for polygon in mask.polygons] for mask in sample.masks
                ],
            }
            try:
                base["prediction"] = predictor.predict(
                    sample.open_image(), prompt=args.prompt
                )
                base["status"] = "ok"
            except Exception as error:
                if not args.continue_on_error:
                    raise
                base.update({"status": "error", "error_type": type(error).__name__, "error": str(error)})
            output.write(json.dumps(base) + "\n")
            output.flush()


if __name__ == "__main__":
    main()

