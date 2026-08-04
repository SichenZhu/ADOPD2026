# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Evaluate every tagged public mask and retain raw model responses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from adopd_release_data import ADOPDParquetDataset

from .infer import RegionTagger
from .taxonomy import LEGACY_CLASSES, PUBLIC_CLASSES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "val", "test"), default="validation")
    parser.add_argument("--taxonomy", choices=("legacy", "public"), default="legacy")
    parser.add_argument("--limit-images", type=int, default=0)
    parser.add_argument("--max-image-tokens", type=int, default=1024)
    args = parser.parse_args()
    classes = LEGACY_CLASSES if args.taxonomy == "legacy" else PUBLIC_CLASSES
    dataset = ADOPDParquetDataset(args.dataset_root, split=args.split)
    count = min(len(dataset), args.limit_images) if args.limit_images else len(dataset)
    tagger = RegionTagger(
        args.checkpoint, classes, max_image_tokens=args.max_image_tokens
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        for index in range(count):
            sample = dataset.sample(index)
            image = sample.open_image()
            for mask in sample.masks:
                if not mask.tag:
                    continue
                result = tagger.predict(image, mask.bbox_xyxy, mask.polygons)
                comparable = mask.tag in classes
                result.update({
                    "sample_id": sample.sample_id,
                    "mask_index": mask.mask_index,
                    "ground_truth_tag": mask.tag,
                    "correct": result["tag"] == mask.tag if comparable else None,
                    "comparable": comparable,
                    "taxonomy": args.taxonomy,
                })
                output.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
