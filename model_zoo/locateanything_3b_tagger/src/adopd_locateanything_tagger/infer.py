# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Run dual-image region classification with one resident checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from PIL import Image

from .protocol import build_images, build_prompt, parse_tag, token_box
from .taxonomy import LEGACY_CLASSES, PUBLIC_CLASSES


def _response_text(output: Any, processor: Any, input_length: int) -> str:
    if isinstance(output, tuple):
        output = output[0]
    if isinstance(output, (list, tuple)):
        output = output[0]
    if isinstance(output, str):
        return output
    try:
        import torch

        if torch.is_tensor(output):
            token_ids = output[0] if output.ndim > 1 else output
            if token_ids.numel() > input_length:
                token_ids = token_ids[input_length:]
            return processor.tokenizer.decode(token_ids, skip_special_tokens=False)
    except (ImportError, TypeError, ValueError):
        pass
    return str(output)


class RegionTagger:
    def __init__(
        self, checkpoint: str, classes: Sequence[str], *, max_image_tokens: int = 1024
    ) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        if not torch.cuda.is_available():
            raise RuntimeError("LocateAnything tagger inference requires CUDA")
        self.torch = torch
        self.classes = tuple(classes)
        if max_image_tokens <= 0:
            raise ValueError("max_image_tokens must be positive")
        self.processor = AutoProcessor.from_pretrained(checkpoint, trust_remote_code=True)
        if not hasattr(self.processor, "image_processor") or not hasattr(
            self.processor.image_processor, "in_token_limit"
        ):
            raise RuntimeError("checkpoint processor does not expose in_token_limit")
        self.processor.image_processor.in_token_limit = max_image_tokens
        self.model = AutoModel.from_pretrained(
            checkpoint, trust_remote_code=True, dtype=torch.bfloat16
        ).cuda().eval()

    def predict(self, image: Image.Image, bbox: tuple[float, float, float, float], polygons: Sequence[Sequence[float]]) -> dict[str, Any]:
        marker, crop = build_images(image, bbox, polygons)
        prompt = build_prompt(token_box(bbox, image.width, image.height), self.classes)
        messages = [{"role": "user", "content": [
            {"type": "image", "image": marker},
            {"type": "image", "image": crop},
            {"type": "text", "text": prompt},
        ]}]
        text = self.processor.py_apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        images, videos = self.processor.process_vision_info(messages)
        inputs = self.processor(
            text=[text], images=images, videos=videos, return_tensors="pt"
        ).to("cuda")
        with self.torch.inference_mode():
            output = self.model.generate(
                pixel_values=inputs["pixel_values"].to(self.torch.bfloat16),
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                image_grid_hws=inputs.get("image_grid_hws"),
                tokenizer=self.processor.tokenizer,
                max_new_tokens=64,
                use_cache=True,
                generation_mode="slow",
                do_sample=False,
                verbose=False,
            )
        raw = _response_text(output, self.processor, inputs["input_ids"].shape[1])
        return {"tag": parse_tag(raw, self.classes), "raw_response": raw, "prompt": prompt}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--bbox", required=True, help="Pixel x0,y0,x1,y1")
    parser.add_argument("--polygons", type=Path, help="Optional JSON list of flat polygons")
    parser.add_argument("--taxonomy", choices=("legacy", "public"), default="legacy")
    parser.add_argument("--max-image-tokens", type=int, default=1024)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bbox = tuple(float(value) for value in args.bbox.split(","))
    if len(bbox) != 4:
        raise ValueError("--bbox must contain four comma-separated numbers")
    polygons = json.loads(args.polygons.read_text()) if args.polygons else []
    tagger = RegionTagger(
        args.checkpoint,
        LEGACY_CLASSES if args.taxonomy == "legacy" else PUBLIC_CLASSES,
        max_image_tokens=args.max_image_tokens,
    )
    with Image.open(args.image) as image:
        result = tagger.predict(image.convert("RGB"), bbox, polygons)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
