# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Materialize exact JPEG bytes for upstream loaders that require image paths."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from .dataset import ADOPDParquetDataset


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _manifest_row(sample: Any, relative_image: Path) -> dict[str, Any]:
    return {
        "sample_id": sample.sample_id,
        "image": relative_image.as_posix(),
        "width": sample.width,
        "height": sample.height,
        "image_md5": hashlib.md5(sample.image_bytes, usedforsecurity=False).hexdigest(),
        "human_annotated_masks": [
            {
                "mask_index": mask.mask_index,
                "polygons": [list(polygon) for polygon in mask.polygons],
                "bbox_xyxy": list(mask.bbox_xyxy),
                "source_label": mask.source_label,
                **(
                    {
                        "vlm_annotation": {
                            "label": mask.tag,
                            "short_reason": mask.tag_reason,
                            "model": mask.tag_model,
                        }
                    }
                    if mask.tag
                    else {"vlm_annotation": None}
                ),
            }
            for mask in sample.masks
        ],
    }


def materialize(
    dataset_root: Path,
    output_root: Path,
    *,
    split: str,
    limit: int | None = None,
    overwrite: bool = False,
) -> dict[str, int | str]:
    dataset = ADOPDParquetDataset(dataset_root, split=split)
    split_root = output_root / dataset.split
    manifest_path = split_root / "manifest.jsonl"
    split_root.mkdir(parents=True, exist_ok=True)
    count = min(len(dataset), limit) if limit is not None else len(dataset)
    written = 0
    reused = 0
    with manifest_path.open("w", encoding="utf-8") as manifest:
        for index in range(count):
            sample = dataset.sample(index)
            relative_image = Path("images") / sample.sample_id[:2] / sample.image_name
            image_path = split_root / relative_image
            if image_path.exists() and not overwrite:
                if image_path.read_bytes() != sample.image_bytes:
                    raise RuntimeError(f"Existing image differs: {image_path}")
                reused += 1
            else:
                _atomic_write(image_path, sample.image_bytes)
                written += 1
            manifest.write(json.dumps(_manifest_row(sample, relative_image), ensure_ascii=False) + "\n")
    summary: dict[str, int | str] = {
        "split": dataset.split,
        "rows": count,
        "images_written": written,
        "images_reused": reused,
        "manifest": str(manifest_path.relative_to(output_root)),
    }
    _atomic_write(
        split_root / "materialization_summary.json",
        (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "val", "test"), required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            materialize(
                args.dataset_root,
                args.output_root,
                split=args.split,
                limit=args.limit,
                overwrite=args.overwrite,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

