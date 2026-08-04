# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Export public tagged masks to the native dual-image SFT recipe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from adopd_release_data import ADOPDParquetDataset

from .protocol import build_prompt, token_box
from .taxonomy import PUBLIC_CLASSES


def _write_image(path: Path, payload: bytes) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)


def prepare(dataset_root: Path, output_root: Path, *, split: str, limit_images: int | None) -> dict[str, object]:
    dataset = ADOPDParquetDataset(dataset_root, split=split)
    media_root = output_root / "media"
    output_root.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_root / f"{dataset.split}_dual_tagger.jsonl"
    recipe_path = output_root / f"{dataset.split}_dual_tagger_recipe.json"
    image_count = min(len(dataset), limit_images) if limit_images is not None else len(dataset)
    rows_written = 0
    with jsonl_path.open("w", encoding="utf-8") as output:
        for index in range(image_count):
            sample = dataset.sample(index)
            relative_image = Path(dataset.split) / sample.sample_id[:2] / sample.image_name
            tagged_masks = [mask for mask in sample.masks if mask.tag in PUBLIC_CLASSES]
            if not tagged_masks:
                continue
            _write_image(media_root / relative_image, sample.image_bytes)
            for mask in tagged_masks:
                box = token_box(mask.bbox_xyxy, sample.width, sample.height)
                row = {
                    "id": f"{sample.sample_id}#{mask.mask_index}",
                    "image": relative_image.as_posix(),
                    "online_roi": {
                        "bbox_px": list(mask.bbox_xyxy),
                        "polygons_px": [list(polygon) for polygon in mask.polygons],
                        "tag": mask.tag,
                    },
                    "conversations": [
                        {"from": "human", "value": build_prompt(box, PUBLIC_CLASSES)},
                        {"from": "gpt", "value": f"<ref>{mask.tag}</ref>"},
                    ],
                    "metadata": {
                        "sample_id": sample.sample_id,
                        "mask_index": mask.mask_index,
                        "split": dataset.split,
                        "region_box": list(box),
                        "tag": mask.tag,
                    },
                }
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows_written += 1
    recipe = {
        f"adopd_{dataset.split}_dual_tagger": {
            "annotation": str(jsonl_path.resolve()),
            "root": str(media_root.resolve()),
            "repeat_time": 1.0,
            "data_augment": False,
            "online_roi": True,
            "online_roi_marker_long_edge": 1024,
            "online_roi_crop_long_edge": 768,
            "resize_augment_prob": 0.0,
        }
    }
    recipe_path.write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    return {
        "images_scanned": image_count,
        "rows_written": rows_written,
        "classes": list(PUBLIC_CLASSES),
        "jsonl": str(jsonl_path),
        "recipe": str(recipe_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "val", "test"), default="train")
    parser.add_argument("--limit-images", type=int)
    args = parser.parse_args()
    print(json.dumps(prepare(
        args.dataset_root, args.output_root, split=args.split, limit_images=args.limit_images
    ), indent=2))


if __name__ == "__main__":
    main()

