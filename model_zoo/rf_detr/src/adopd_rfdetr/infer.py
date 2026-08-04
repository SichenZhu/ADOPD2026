# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Run an RF-DETR checkpoint on one image."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from .model import ARCHITECTURES, detections_to_dict, load_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--architecture", choices=ARCHITECTURES, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    model = load_model(args.checkpoint, args.architecture, device=args.device)
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    result = detections_to_dict(model.predict(image, threshold=args.threshold))
    result["image_size"] = [image.width, image.height]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
