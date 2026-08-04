# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Build native LocateAnything SFT data from public ADOPD Parquet rows."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable

from adopd_release_data import (
    ADOPDParquetDataset,
    TARGET_ENTITY,
    TARGET_TEXT,
    target_source_field,
)


TASK_TEXT_BOX = "text-box"
TASK_ENTITY_POLYGON = "entity-polygon"
TASKS = (TASK_TEXT_BOX, TASK_ENTITY_POLYGON)
PROMPTS = {
    TASK_TEXT_BOX: "Detect all the text in box format.",
    TASK_ENTITY_POLYGON: "Locate all the instances that matches the following description: entity.",
}


def _coordinate(value: float, denominator: int) -> int:
    return int(round(min(max(value / max(denominator, 1), 0.0), 1.0) * 1000.0))


def _distance(point: tuple[float, float], start: tuple[float, float], end: tuple[float, float]) -> float:
    if start == end:
        return math.dist(point, start)
    dx, dy = end[0] - start[0], end[1] - start[1]
    ratio = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / (dx * dx + dy * dy)
    ratio = min(max(ratio, 0.0), 1.0)
    projection = start[0] + ratio * dx, start[1] + ratio * dy
    return math.dist(point, projection)


def _douglas_peucker(points: list[tuple[float, float]], epsilon: float) -> list[tuple[float, float]]:
    if len(points) < 3:
        return points
    distances = [_distance(point, points[0], points[-1]) for point in points[1:-1]]
    if not distances or max(distances) <= epsilon:
        return [points[0], points[-1]]
    pivot = distances.index(max(distances)) + 1
    return _douglas_peucker(points[: pivot + 1], epsilon)[:-1] + _douglas_peucker(
        points[pivot:], epsilon
    )


def _simplify(polygon: tuple[float, ...], epsilon_fraction: float, max_points: int) -> list[tuple[float, float]]:
    points = list(zip(polygon[0::2], polygon[1::2]))
    if len(points) > 3 and epsilon_fraction > 0:
        xs, ys = polygon[0::2], polygon[1::2]
        epsilon = epsilon_fraction * min(max(xs) - min(xs), max(ys) - min(ys))
        closed = points + [points[0]]
        points = _douglas_peucker(closed, epsilon)
        if points and points[-1] == points[0]:
            points.pop()
    if max_points > 0 and len(points) > max_points:
        denominator = max(max_points - 1, 1)
        points = [points[round(index * (len(points) - 1) / denominator)] for index in range(max_points)]
    return points


def _target_text(
    item,
    *,
    width: int,
    height: int,
    target_format: str,
    epsilon_fraction: float,
    max_points: int,
    ref_label: str,
) -> str:
    x0, y0, x1, y1 = item.bbox_xyxy
    box = [_coordinate(x0, width), _coordinate(y0, height), _coordinate(x1, width), _coordinate(y1, height)]
    box_text = "<box>" + "".join(f"<{value}>" for value in box) + "</box>"
    if target_format == "bbox":
        return f"<ref>{ref_label}</ref>{box_text}"
    largest = max(item.polygons, key=lambda polygon: abs(sum(
        polygon[index] * polygon[(index + 3) % len(polygon)]
        - polygon[(index + 2) % len(polygon)] * polygon[index + 1]
        for index in range(0, len(polygon), 2)
    )))
    points = _simplify(largest, epsilon_fraction, max_points)
    polygon_values = [
        value
        for x, y in points
        for value in (_coordinate(x, width), _coordinate(y, height))
    ]
    polygon_text = "<quad>" + "".join(f"<{value}>" for value in polygon_values) + "</quad>"
    return f"<ref>{ref_label}</ref>{box_text}{polygon_text}"


def _atomic_image(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)


def prepare(
    dataset_root: Path,
    output_root: Path,
    *,
    split: str,
    task: str,
    target_format: str | None,
    limit: int | None,
    epsilon_fraction: float,
    max_points: int,
    max_targets: int,
    resize_max_long_edge: int = 2048,
) -> dict[str, object]:
    if task not in TASKS:
        raise ValueError(f"Unsupported task {task!r}; expected one of {TASKS}")
    if resize_max_long_edge < 0:
        raise ValueError("resize_max_long_edge must be non-negative")
    expected_format = "bbox" if task == TASK_TEXT_BOX else "box_polygon"
    target_format = target_format or expected_format
    if target_format != expected_format:
        raise ValueError(
            f"task {task!r} requires target format {expected_format!r}, "
            f"not {target_format!r}"
        )
    target = TARGET_TEXT if task == TASK_TEXT_BOX else TARGET_ENTITY
    ref_label = target
    dataset = ADOPDParquetDataset(
        dataset_root,
        split=split,
        include_ocr=target == TARGET_TEXT,
    )
    output_root.mkdir(parents=True, exist_ok=True)
    media_root = output_root / "media"
    jsonl_path = output_root / f"{dataset.split}_{task}.jsonl"
    recipe_path = output_root / f"{dataset.split}_{task}_recipe.json"
    count = min(len(dataset), limit) if limit is not None else len(dataset)
    rows_written = 0
    targets_written = 0
    with jsonl_path.open("w", encoding="utf-8") as output:
        for index in range(count):
            sample = dataset.sample(index)
            items = sample.ocr_blocks if target == TARGET_TEXT else sample.masks
            items = sorted(items, key=lambda item: (item.bbox_xyxy[1], item.bbox_xyxy[0]))
            if max_targets > 0:
                items = items[:max_targets]
            if not items:
                continue
            relative_image = Path(dataset.split) / sample.sample_id[:2] / sample.image_name
            image_path = media_root / relative_image
            if not image_path.exists():
                _atomic_image(image_path, sample.image_bytes)
            answer = "".join(
                _target_text(
                    item,
                    width=sample.width,
                    height=sample.height,
                    target_format=target_format,
                    epsilon_fraction=epsilon_fraction,
                    max_points=max_points,
                    ref_label=ref_label,
                )
                for item in items
            )
            row = {
                "id": sample.sample_id,
                "image": relative_image.as_posix(),
                "conversations": [
                    {"from": "human", "value": PROMPTS[task]},
                    {"from": "gpt", "value": answer},
                ],
                "metadata": {
                    "split": dataset.split,
                    "task": task,
                    "target": target,
                    "target_source": target_source_field(target),
                    "target_format": target_format,
                    "width": sample.width,
                    "height": sample.height,
                    "target_count": len(items),
                },
            }
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows_written += 1
            targets_written += len(items)
    recipe = {
        f"adopd_{dataset.split}_{task}": {
            "annotation": str(jsonl_path.resolve()),
            "root": str(media_root.resolve()),
            "repeat_time": 1.0,
            "data_augment": False,
            "resize_max_long_edge": resize_max_long_edge,
            "resize_augment_prob": 0.0,
            "locany_target_format": "box_polygon" if target_format == "box_polygon" else "bbox",
            "locany_polygon_tag": "quad",
        }
    }
    recipe_path.write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    return {
        "input_rows": count,
        "rows_written": rows_written,
        "task": task,
        "target": target,
        "target_source": target_source_field(target),
        "targets_written": targets_written,
        "resize_max_long_edge": resize_max_long_edge,
        "jsonl": str(jsonl_path),
        "recipe": str(recipe_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "val", "test"), default="train")
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--target-format", choices=("bbox", "box_polygon"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--polygon-epsilon", type=float, default=0.004)
    parser.add_argument("--polygon-max-points", type=int, default=16)
    parser.add_argument("--max-targets", "--max-masks", dest="max_targets", type=int, default=128)
    parser.add_argument(
        "--resize-max-long-edge",
        type=int,
        default=2048,
        help="Online training resize; 0 preserves source resolution",
    )
    args = parser.parse_args()
    print(json.dumps(prepare(
        args.dataset_root,
        args.output_root,
        split=args.split,
        task=args.task,
        target_format=args.target_format,
        limit=args.limit,
        epsilon_fraction=args.polygon_epsilon,
        max_points=args.polygon_max_points,
        max_targets=args.max_targets,
        resize_max_long_edge=args.resize_max_long_edge,
    ), indent=2))


if __name__ == "__main__":
    main()
