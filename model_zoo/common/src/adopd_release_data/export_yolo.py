# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Export ADOPD text detection or entity segmentation targets in YOLO layout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .dataset import ADOPDParquetDataset
from .targets import TARGET_ENTITY, TARGET_TEXT, target_objects, target_source_field


def _normalized(value: float, denominator: int) -> float:
    return min(max(value / max(denominator, 1), 0.0), 1.0)


def _write_image(path: Path, payload: bytes) -> None:
    if path.exists():
        if path.stat().st_size != len(payload):
            raise RuntimeError(f"Existing image size differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)


def export_yolo(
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
    label_lines = 0
    multi_component_masks = 0
    for index in range(count):
        sample = dataset.sample(index)
        image_path = output_root / "images" / dataset.split / sample.sample_id[:2] / sample.image_name
        label_path = output_root / "labels" / dataset.split / sample.sample_id[:2] / f"{sample.sample_id}.txt"
        _write_image(image_path, sample.image_bytes)
        lines = []
        for item in target_objects(sample, target):
            if task == "detect":
                x0, y0, x1, y1 = item.bbox_xyxy
                lines.append(
                    "0 "
                    + " ".join(
                        f"{value:.8f}"
                        for value in (
                            _normalized((x0 + x1) / 2, sample.width),
                            _normalized((y0 + y1) / 2, sample.height),
                            _normalized(x1 - x0, sample.width),
                            _normalized(y1 - y0, sample.height),
                        )
                    )
                )
            else:
                mask = item
                if len(mask.polygons) > 1:
                    multi_component_masks += 1
                for polygon in mask.polygons:
                    values = [
                        normalized
                        for position in range(0, len(polygon), 2)
                        for normalized in (
                            _normalized(polygon[position], sample.width),
                            _normalized(polygon[position + 1], sample.height),
                        )
                    ]
                    lines.append("0 " + " ".join(f"{value:.8f}" for value in values))
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        label_lines += len(lines)
    yaml_path = output_root / f"{task}.yaml"
    class_name = "text" if task == "detect" else "entity"
    yaml_path.write_text(
        "\n".join([
            f"path: {output_root.resolve()}",
            "train: images/train",
            "val: images/validation",
            "test: images/test",
            "names:",
            f"  0: {class_name}",
            "nc: 1",
            "",
        ]),
        encoding="utf-8",
    )
    return {
        "split": dataset.split,
        "task": task,
        "target": target,
        "target_source": target_source_field(target),
        "images": count,
        "label_lines": label_lines,
        "multi_component_masks_expanded": multi_component_masks if task == "segment" else 0,
        "data_yaml": str(yaml_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "val", "test"), required=True)
    parser.add_argument("--task", choices=("detect", "segment"), required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    print(json.dumps(export_yolo(
        args.dataset_root,
        args.output_root,
        split=args.split,
        task=args.task,
        limit=args.limit,
    ), indent=2))


if __name__ == "__main__":
    main()
