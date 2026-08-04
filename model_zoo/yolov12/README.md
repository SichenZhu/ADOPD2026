# YOLOv12 on ADOPD2026

This package supports the released YOLOv12-X text detection and
YOLOv12-Seg-X entity segmentation checkpoints.

| Checkpoint | `--task` | Target |
| --- | --- | --- |
| [YOLOv12-X-detection-ADOPD](https://huggingface.co/adopd/YOLOv12-X-detection-ADOPD) | `detect` | grouped OCR boxes |
| [YOLOv12-Seg-X-segmentation-ADOPD](https://huggingface.co/adopd/YOLOv12-Seg-X-segmentation-ADOPD) | `segment` | human entity polygons |

## Install

```bash
python -m pip install -e ../common
python -m pip install -e YOLOV12_SOURCE
python -m pip install -e .
```

Use the revision recorded in `upstream.json`. Generic Ultralytics installations
may not contain YOLOv12's `A2C2f` module and may fail to deserialize these
checkpoints.

## Prepare Data

Text detection reads `ocr.grouped_blocks`:

```bash
adopd-yolo-prepare \
  --dataset-root DATASET_ROOT \
  --output-root PREPARED_TEXT \
  --split train \
  --task detect
adopd-yolo-prepare \
  --dataset-root DATASET_ROOT \
  --output-root PREPARED_TEXT \
  --split validation \
  --task detect
```

Entity segmentation reads `human_annotated_masks`:

```bash
adopd-yolo-prepare \
  --dataset-root DATASET_ROOT \
  --output-root PREPARED_ENTITY \
  --split train \
  --task segment
adopd-yolo-prepare \
  --dataset-root DATASET_ROOT \
  --output-root PREPARED_ENTITY \
  --split validation \
  --task segment
```

Detection writes one `text` box per grouped OCR block. YOLO segmentation cannot
represent disconnected components as one instance, so the exporter writes one
`entity` label line per polygon component and reports the number of expanded
source masks.

## Train

```bash
adopd-yolo-train \
  --checkpoint RELEASED_CHECKPOINT/model.pt \
  --data PREPARED_TEXT/detect.yaml \
  --output-dir OUTPUT_DIR \
  --task detect \
  --device 0,1
```

For segmentation, use `PREPARED_ENTITY/segment.yaml` and `--task segment`.
A released best checkpoint initializes a new fine-tune. Exact trainer resume
requires `--resume-checkpoint` pointing to an Ultralytics `last.pt`.

The pinned launcher starts one-node DDP for multiple device IDs. Optional
experiment integrations are disabled by default; enable them only after their
credentials and storage have been configured intentionally.

## Inference And Evaluation

```bash
adopd-yolo-infer \
  --checkpoint CHECKPOINT/model.pt \
  --image INPUT.jpg \
  --output prediction.json

adopd-yolo-evaluate \
  --dataset-root DATASET_ROOT \
  --checkpoint CHECKPOINT/model.pt \
  --task detect \
  --split validation \
  --output responses.jsonl
```

Evaluation writes raw numeric predictions and task-specific ground truth. The
`ground_truth_source` field is `ocr.grouped_blocks` for detection and
`human_annotated_masks` for segmentation.

Both checkpoints completed native DDP training and released-weight inference
against the final Parquet schema before release.

## License

The original ADOPD2026 adapter code is licensed under
[Apache License 2.0](../../LICENSE). YOLOv12 and all base or fine-tuned
checkpoint weights retain their upstream terms; see the
[third-party notices](../../THIRD_PARTY_NOTICES.md) and `upstream.json`.
