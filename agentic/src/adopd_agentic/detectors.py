# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Adapters that normalize RF-DETR and YOLOv12 predictions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from PIL import Image

from .geometry import Box, parseable_box


@dataclass(frozen=True)
class DetectorOutput:
    name: str
    boxes: tuple[Box, ...]
    scores: tuple[float, ...]
    status: str = "ok"
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "boxes_xyxy": [list(box) for box in self.boxes],
            "scores": list(self.scores),
            "status": self.status,
            "error": self.error,
        }


class Detector(Protocol):
    name: str

    def predict(self, image: Image.Image) -> DetectorOutput: ...


def _clean(
    name: str,
    boxes: list[list[float]],
    scores: list[float],
    *,
    width: int,
    height: int,
) -> DetectorOutput:
    if len(boxes) != len(scores):
        raise ValueError(f"{name} returned different numbers of boxes and scores")
    clean_boxes: list[Box] = []
    clean_scores: list[float] = []
    for raw_box, raw_score in zip(boxes, scores):
        box = parseable_box(raw_box, width=width, height=height)
        score = float(raw_score)
        if box is not None and 0.0 <= score <= 1.0:
            clean_boxes.append(box)
            clean_scores.append(score)
    return DetectorOutput(name, tuple(clean_boxes), tuple(clean_scores))


class RFDETRDetector:
    name = "rf_detr_large"

    def __init__(self, checkpoint: str, *, threshold: float, device: str = "cuda") -> None:
        from adopd_rfdetr.model import load_model

        self.threshold = threshold
        self.model = load_model(checkpoint, "large", device=device)

    def predict(self, image: Image.Image) -> DetectorOutput:
        detections = self.model.predict(image, threshold=self.threshold)
        boxes = detections.xyxy.tolist()
        scores = detections.confidence.tolist() if detections.confidence is not None else []
        return _clean(self.name, boxes, scores, width=image.width, height=image.height)


class YOLODetector:
    name = "yolov12_x"

    def __init__(
        self,
        checkpoint: str,
        *,
        threshold: float,
        image_size: int = 1024,
        device: str = "0",
    ) -> None:
        from ultralytics import YOLO

        self.threshold = threshold
        self.image_size = image_size
        self.device = device
        self.model = YOLO(checkpoint)

    def predict(self, image: Image.Image) -> DetectorOutput:
        result = self.model.predict(
            image,
            conf=self.threshold,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
        )[0]
        boxes = result.boxes.xyxy.detach().cpu().tolist() if result.boxes is not None else []
        scores = result.boxes.conf.detach().cpu().tolist() if result.boxes is not None else []
        return _clean(self.name, boxes, scores, width=image.width, height=image.height)
