# RF-DETR on ADOPD2026

This package supports the released RF-DETR Large text detection checkpoint and
RF-DETR-Seg 2XL entity segmentation checkpoint.

| Checkpoint | `--architecture` | `--task` | Target |
| --- | --- | --- | --- |
| [RF-DETR-Large-detection-ADOPD](https://huggingface.co/adopd/RF-DETR-Large-detection-ADOPD) | `large` | `detect` | grouped OCR boxes |
| [RF-DETR-Seg-2XL-segmentation-ADOPD](https://huggingface.co/adopd/RF-DETR-Seg-2XL-segmentation-ADOPD) | `seg-2xlarge` | `segment` | human entity polygons |

## Install

```bash
python -m pip install -e ../common
python -m pip install -e 'RFDETR_SOURCE[train,loggers]'
python -m pip install -e .
```

Use the RF-DETR revision in `upstream.json`. The released checkpoints were
tested with RF-DETR 1.7.0rc0. Commands default to CUDA and fail clearly when CUDA
is unavailable; pass `--device cpu` only for an intentional CPU run.

## Prepare Data

Use separate output roots for detection and segmentation. Detection reads
`ocr.grouped_blocks`; segmentation reads `human_annotated_masks`.

```bash
adopd-rfdetr-prepare \
  --dataset-root DATASET_ROOT \
  --output-root PREPARED_TEXT \
  --split train \
  --task detect
adopd-rfdetr-prepare \
  --dataset-root DATASET_ROOT \
  --output-root PREPARED_TEXT \
  --split validation \
  --task detect

adopd-rfdetr-prepare \
  --dataset-root DATASET_ROOT \
  --output-root PREPARED_ENTITY \
  --split train \
  --task segment
adopd-rfdetr-prepare \
  --dataset-root DATASET_ROOT \
  --output-root PREPARED_ENTITY \
  --split validation \
  --task segment
```

The result uses RF-DETR's Roboflow-COCO directory layout. Detection annotations
use class `text` and boxes only. Segmentation annotations use class `entity` and
preserve all polygon components.

## Train

Text detection:

```bash
adopd-rfdetr-train \
  --checkpoint RELEASED_CHECKPOINT/model.ckpt \
  --architecture large \
  --dataset-dir PREPARED_TEXT \
  --output-dir OUTPUT_DIR \
  --task detect \
  --devices 2 \
  --strategy ddp
```

Entity segmentation uses `--architecture seg-2xlarge`, `--task segment`, and
`PREPARED_ENTITY`. The wrapper rejects mismatched architecture/task pairs.

`--checkpoint` initializes weights. `--resume-checkpoint` restores a full
Lightning trainer checkpoint. When `--devices` is greater than one, the wrapper
launches one-node `torchrun` and binds each process to its local CUDA rank. DDP
is the release-tested default; Lightning FSDP remains available but is not the
default claim.

## Inference And Evaluation

```bash
adopd-rfdetr-infer \
  --checkpoint CHECKPOINT/model.ckpt \
  --architecture large \
  --image INPUT.jpg \
  --output prediction.json

adopd-rfdetr-evaluate \
  --dataset-root DATASET_ROOT \
  --checkpoint CHECKPOINT/model.ckpt \
  --architecture large \
  --split validation \
  --output responses.jsonl
```

Use `seg-2xlarge` for the segmentation checkpoint. Segmentation masks are saved
as uncompressed COCO-style RLE. Evaluation rows include `ground_truth_source`,
which is `ocr.grouped_blocks` for `large` and `human_annotated_masks` for
`seg-2xlarge`.

The staged files are PyTorch Lightning checkpoints, not RF-DETR's separate
`RFDETR.from_checkpoint()` export format. The architecture flag is required.

Both architecture/task pairs completed DDP training and released-weight
inference against the final Parquet schema before release.

## License

The original ADOPD2026 adapter code is licensed under
[Apache License 2.0](../../LICENSE). RF-DETR and all base or fine-tuned
checkpoint weights retain their upstream terms; see the
[third-party notices](../../THIRD_PARTY_NOTICES.md) and `upstream.json`.
