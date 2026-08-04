# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Resident SAM3.1 entity-segmentation inference."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def _uncompressed_rle(mask: Any) -> dict[str, object]:
    binary = np.asarray(mask, dtype=np.uint8)
    flat = binary.T.reshape(-1)
    if flat.size == 0:
        counts: list[int] = []
    else:
        changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
        boundaries = np.concatenate(([0], changes, [flat.size]))
        counts = np.diff(boundaries).astype(int).tolist()
        if flat[0] != 0:
            counts.insert(0, 0)
    return {"size": [int(binary.shape[0]), int(binary.shape[1])], "counts": counts}


class Sam3EntityPredictor:
    def __init__(
        self,
        checkpoint: str,
        *,
        threshold: float = 0.5,
        device: str = "cuda",
    ) -> None:
        import torch
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        self.torch = torch
        self.device = device
        checkpoint_path = Path(checkpoint)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        self.model = build_sam3_image_model(
            checkpoint_path=None,
            load_from_HF=False,
            enable_segmentation=True,
            device="cpu",
            eval_mode=True,
        )
        archive = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        state = archive.get("model", archive) if isinstance(archive, dict) else archive
        if not isinstance(state, dict):
            raise TypeError("SAM3 checkpoint must contain a model state dictionary")
        if any(key.startswith("detector.") for key in state):
            state = {
                key.removeprefix("detector."): value
                for key, value in state.items()
                if key.startswith("detector.")
            }
        self.model.load_state_dict(state, strict=True)
        del archive, state
        self.model = self.model.to(device).eval()
        self.processor = Sam3Processor(self.model, confidence_threshold=float(threshold))

    def _autocast(self):
        if self.device.startswith("cuda"):
            return self.torch.autocast(device_type="cuda", dtype=self.torch.bfloat16)
        return nullcontext()

    def predict(self, image: Image.Image, *, prompt: str = "entity") -> dict[str, object]:
        with self.torch.inference_mode(), self._autocast():
            state = self.processor.set_image(image.convert("RGB"))
            output = self.processor.set_text_prompt(state=state, prompt=prompt)
        boxes = output["boxes"].detach().float().cpu().reshape(-1, 4).tolist()
        scores = output["scores"].detach().float().cpu().reshape(-1).tolist()
        masks = output["masks"].detach().cpu().numpy()
        if masks.ndim == 4 and masks.shape[1] == 1:
            masks = masks[:, 0]
        return {
            "prompt": prompt,
            "boxes_xyxy": boxes,
            "scores": scores,
            "masks_rle": [_uncompressed_rle(mask) for mask in masks],
        }
