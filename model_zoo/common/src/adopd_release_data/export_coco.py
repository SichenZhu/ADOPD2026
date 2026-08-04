# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Export ADOPD text detection or entity segmentation data as COCO."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .dataset import ADOPDParquetDataset
from .targets import (
    TARGET_ENTITY,
    TARGET_TEXT,
    stable_image_id,
    target_objects,
    target_source_field,
)


def _write_image(path: Path, payload: bytes) -> None:
    if path.exists():
        if path.stat().st_size != len(payload):
            raise RuntimeError(f"Existing image size differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)


def export_coco(
    dataset_root: Path,
    output_root: Path,
    *,
    split: str,
    task: str,
    limit: int | None,
) -> dict[str, int | str]:
    if task not in {"detect", "segment"}:
        raise ValueError("task must be 'detect' or 'segment'")
    target = TARGET_TEXT if task == "detect" else TARGET_ENTITY
    dataset = ADOPDParquetDataset(
        dataset_root,
        split=split,
        include_ocr=target == TARGET_TEXT,
    )
    count = min(len(dataset), limit) if limit is not None else len(dataset)
    images = []
    annotations = []
    annotation_id = 1
    for index in range(count):
        sample = dataset.sample(index)
        image_id = stable_image_id(sample.sample_id)
        relative_image = Path("images") / dataset.split / sample.sample_id[:2] / sample.image_name
        _write_image(output_root / relative_image, sample.image_bytes)
        images.append({
            "id": image_id,
            "file_name": relative_image.as_posix(),
            "width": sample.width,
            "height": sample.height,
            "sample_id": sample.sample_id,
        })
        for item in target_objects(sample, target):
            x0, y0, x1, y1 = item.bbox_xyxy
            segmentation = (
                [list(polygon) for polygon in item.polygons]
                if task == "segment"
                else []
            )
            source_indices = (
                {"mask_index": item.mask_index}
                if task == "segment"
                else {
                    "group_index": item.group_index,
                    "block_index": item.block_index,
                }
            )
            annotations.append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": 1,
                "bbox": [x0, y0, x1 - x0, y1 - y0],
                "area": item.area,
                "segmentation": segmentation,
                "iscrowd": 0,
                **source_indices,
            })
            annotation_id += 1
    payload = {
        "info": {
            "description": f"ADOPD public {target} annotations",
            "split": dataset.split,
            "target": target,
            "target_source": target_source_field(target),
        },
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 1, "name": target, "supercategory": target}],
    }
    annotation_path = output_root / "annotations" / f"instances_{dataset.split}.json"
    annotation_path.parent.mkdir(parents=True, exist_ok=True)
    annotation_path.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    return {
        "split": dataset.split,
        "task": task,
        "target": target,
        "target_source": target_source_field(target),
        "images": len(images),
        "annotations": len(annotations),
        "annotation_file": str(annotation_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "val", "test"), required=True)
    parser.add_argument("--task", choices=("detect", "segment"), required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    print(json.dumps(export_coco(
        args.dataset_root,
        args.output_root,
        split=args.split,
        task=args.task,
        limit=args.limit,
    ), indent=2))


if __name__ == "__main__":
    main()
