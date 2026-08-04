# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Run SAM3.1 entity segmentation on one image."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from .runtime import Sam3EntityPredictor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", default="entity")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    predictor = Sam3EntityPredictor(
        args.checkpoint, threshold=args.threshold, device=args.device
    )
    with Image.open(args.image) as image:
        result = predictor.predict(image.convert("RGB"), prompt=args.prompt)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

