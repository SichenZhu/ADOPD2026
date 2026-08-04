# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Run a YOLOv12 checkpoint on one image."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from .model import result_to_dict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--confidence", type=float, default=0.001)
    parser.add_argument("--image-size", type=int, default=1024)
    args = parser.parse_args()
    from ultralytics import YOLO

    model = YOLO(args.checkpoint)
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    result = model.predict(image, conf=args.confidence, imgsz=args.image_size, verbose=False)[0]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result_to_dict(result), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

