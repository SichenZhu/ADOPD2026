# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Run one LocateAnything checkpoint on an image."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image

from .parsing import parse_boxes, parse_polygons


def _text_output(output: Any, processor: Any, input_length: int) -> str:
    if isinstance(output, tuple):
        output = output[0]
    if isinstance(output, (list, tuple)):
        output = output[0]
    if isinstance(output, str):
        return output
    generated = output[:, input_length:] if getattr(output, "ndim", 0) == 2 else output
    return processor.batch_decode(generated, skip_special_tokens=True)[0]


class LocateAnythingPredictor:
    """Keep one model and processor resident across an evaluation run."""

    def __init__(self, checkpoint: str, *, max_image_tokens: int = 1024) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        if not torch.cuda.is_available():
            raise RuntimeError("LocateAnything inference requires a CUDA device")
        self.torch = torch
        if max_image_tokens <= 0:
            raise ValueError("max_image_tokens must be positive")
        self.processor = AutoProcessor.from_pretrained(checkpoint, trust_remote_code=True)
        if not hasattr(self.processor, "image_processor") or not hasattr(
            self.processor.image_processor, "in_token_limit"
        ):
            raise RuntimeError("checkpoint processor does not expose in_token_limit")
        self.processor.image_processor.in_token_limit = max_image_tokens
        self.model = AutoModel.from_pretrained(
            checkpoint,
            trust_remote_code=True,
            dtype=torch.bfloat16,
        ).cuda().eval()

    def predict(
        self,
        image: Image.Image,
        *,
        prompt: str,
        max_new_tokens: int,
        generation_mode: str,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
    ) -> dict[str, Any]:
        image = image.convert("RGB")
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ]}]
        if hasattr(self.processor, "py_apply_chat_template"):
            text = self.processor.py_apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        if hasattr(self.processor, "process_vision_info"):
            images, videos = self.processor.process_vision_info(messages)
            inputs = self.processor(
                text=[text], images=images, videos=videos, return_tensors="pt"
            )
        else:
            inputs = self.processor(text=[text], images=[image], return_tensors="pt")
        inputs = inputs.to("cuda")
        generation = {
            "max_new_tokens": max_new_tokens,
            "do_sample": True,
            "temperature": temperature,
            "top_p": top_p,
            "repetition_penalty": repetition_penalty,
            "use_cache": True,
            "tokenizer": self.processor.tokenizer,
        }
        if generation_mode:
            generation["generation_mode"] = generation_mode
        with self.torch.inference_mode():
            output = self.model.generate(
                pixel_values=inputs["pixel_values"].to(self.torch.bfloat16),
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                image_grid_hws=inputs.get("image_grid_hws"),
                **generation,
            )
        raw = _text_output(output, self.processor, inputs["input_ids"].shape[1])
        return {
            "raw_response": raw,
            "boxes_xyxy": parse_boxes(raw, image.width, image.height),
            "polygons": parse_polygons(raw, image.width, image.height),
            "image_size": [image.width, image.height],
            "prompt": prompt,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", default="Locate all the instances that matches the following description: entity.")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--max-image-tokens", type=int, default=1024)
    parser.add_argument("--generation-mode", choices=("slow", "hybrid", "fast"), default="hybrid")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    args = parser.parse_args()
    predictor = LocateAnythingPredictor(
        args.checkpoint, max_image_tokens=args.max_image_tokens
    )
    with Image.open(args.image) as image:
        result = predictor.predict(
            image,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            generation_mode=args.generation_mode,
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
