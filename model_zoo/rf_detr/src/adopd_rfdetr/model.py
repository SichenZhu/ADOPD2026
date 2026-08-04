# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Load released RF-DETR Lightning checkpoints through the native API."""

from __future__ import annotations


ARCHITECTURES = ("large", "seg-2xlarge")


def load_model(checkpoint: str, architecture: str, *, device: str = "cuda"):
    """Instantiate the recorded architecture and restore its Lightning weights."""
    import torch

    from rfdetr.variants import RFDETRLarge, RFDETRSeg2XLarge

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"requested {device!r}, but CUDA is not available")

    classes = {
        "large": RFDETRLarge,
        "seg-2xlarge": RFDETRSeg2XLarge,
    }
    try:
        model_class = classes[architecture]
    except KeyError as error:
        raise ValueError(
            f"Unknown architecture {architecture!r}; expected one of {sorted(classes)}"
        ) from error
    model = model_class(
        pretrain_weights=checkpoint,
        num_classes=90,
        device=device,
        compile=False,
        gradient_checkpointing=False,
    )
    model.model.class_names = ["entity" if architecture.startswith("seg-") else "text"]
    return model


def detections_to_dict(detections) -> dict[str, object]:
    result: dict[str, object] = {
        "boxes_xyxy": detections.xyxy.tolist(),
        "scores": detections.confidence.tolist() if detections.confidence is not None else [],
        "class_ids": detections.class_id.tolist() if detections.class_id is not None else [],
    }
    if detections.mask is not None:
        result["masks_rle"] = [_uncompressed_rle(mask) for mask in detections.mask]
    return result


def _uncompressed_rle(mask) -> dict[str, object]:
    import numpy as np

    binary = np.asarray(mask, dtype=np.uint8)
    flat = binary.T.reshape(-1)
    counts = []
    previous = 0
    run = 0
    for value in flat:
        value = int(value != 0)
        if value == previous:
            run += 1
        else:
            counts.append(run)
            run = 1
            previous = value
    counts.append(run)
    return {"size": [int(binary.shape[0]), int(binary.shape[1])], "counts": counts}
