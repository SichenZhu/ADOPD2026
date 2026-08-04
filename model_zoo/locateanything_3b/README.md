# LocateAnything-3B on ADOPD2026

This package prepares ADOPD2026 Parquet rows for LocateAnything, launches the
pinned Eagle fine-tuning entrypoint, runs single-image inference, and writes
per-image evaluation JSONL.

## Released Checkpoints

| Checkpoint | Supervision | Default prompt |
| --- | --- | --- |
| [LocateAnything-3B-text-box-ADOPD](https://huggingface.co/adopd/LocateAnything-3B-text-box-ADOPD) | grouped OCR boxes | `Detect all the text in box format.` |
| [LocateAnything-3B-polygon-ADOPD](https://huggingface.co/adopd/LocateAnything-3B-polygon-ADOPD) | entity boxes and polygons | `Locate all the instances that matches the following description: entity.` |

## Tasks And Data Fields

| `--task` | Target format | Dataset field | Prompt |
| --- | --- | --- | --- |
| `text-box` | `bbox` | `ocr.grouped_blocks` | `Detect all the text in box format.` |
| `entity-polygon` | `box_polygon` | `human_annotated_masks` | entity localization prompt |

The task is required. The exporter rejects an incompatible target format rather
than substituting entity boxes for text boxes.

## Install

Clone Eagle, check out the revision in `upstream.json`, apply the compatibility
overlay, and install both packages:

```bash
git clone https://github.com/NVlabs/Eagle.git EAGLE_ROOT
git -C EAGLE_ROOT checkout 8442db3b79f7fd2357e468e6eecdd9b6a82049ff
python apply_overlay.py EAGLE_ROOT
python -m pip install -e ../common
python -m pip install -e .
```

Install the pinned Eagle requirements in the same environment. The overlay
checks the checkout revision before writing. Source archives without Git metadata
require the explicit `--allow-unverified-source` option.

The released remote code was tested with Python 3.12, PyTorch 2.10,
Transformers 5.14.1, and Accelerate 1.14.0.

## Prepare Data

Text-box data:

```bash
adopd-locany-prepare \
  --dataset-root DATASET_ROOT \
  --output-root PREPARED_ROOT/text \
  --split train \
  --task text-box
```

Entity polygon data:

```bash
adopd-locany-prepare \
  --dataset-root DATASET_ROOT \
  --output-root PREPARED_ROOT/polygon \
  --split train \
  --task entity-polygon
```

The polygon representation uses Douglas-Peucker tolerance `0.004`, at most 16
vertices, the largest polygon component, and at most 128 targets per image by
default. Override the cap with `--max-targets`. JPEG bytes are copied without
re-encoding because Eagle requires image paths. The generated recipe bounds the
training-time long edge at 2,048 pixels by default to keep visual attention
memory predictable; normalized targets remain unchanged. Pass
`--resize-max-long-edge 0` to preserve source resolution during training too.

Generated recipes are named `train_text-box_recipe.json` and
`train_entity-polygon_recipe.json`.

## Train

```bash
adopd-locany-train \
  --upstream-root EAGLE_ROOT \
  --recipe PREPARED_ROOT/polygon/train_entity-polygon_recipe.json \
  --model BASE_OR_RELEASED_CHECKPOINT \
  --output-dir OUTPUT_DIR \
  --gpus 8 \
  --distributed-strategy fsdp
```

Use DDP when complete per-rank state fits, such as a LoRA fine-tune of the
text-box checkpoint:

```bash
adopd-locany-train \
  --upstream-root EAGLE_ROOT \
  --recipe PREPARED_ROOT/text/train_text-box_recipe.json \
  --model TEXT_BOX_CHECKPOINT \
  --output-dir OUTPUT_DIR \
  --gpus 2 \
  --distributed-strategy ddp \
  --lora-rank 16
```

`auto` selects DDP for LoRA and FSDP for multi-GPU full-model tuning.
DeepSpeed ZeRO-1 is available when a CUDA-compatible DeepSpeed environment is
installed separately. DDP and FSDP do not require DeepSpeed. If the input
checkpoint contains a PEFT adapter, the overlay validates and reuses it rather
than nesting another adapter. Use `--resume-checkpoint` only with a trainer
checkpoint containing optimizer state; `--model` initializes a new fine-tune.

## Inference

Entity polygon checkpoint:

```bash
adopd-locany-infer \
  --checkpoint CHECKPOINT_DIR \
  --image INPUT.jpg \
  --output prediction.json
```

For the text-box checkpoint, pass its training prompt explicitly:

```bash
adopd-locany-infer \
  --checkpoint CHECKPOINT_DIR \
  --image INPUT.jpg \
  --prompt "Detect all the text in box format." \
  --output prediction.json
```

Output contains the unmodified generated response plus parsed pixel-space boxes
and polygons. Generation defaults to 1024 image tokens, hybrid mode,
temperature 0.7, top-p 0.9, and repetition penalty 1.1.

## Evaluation

```bash
adopd-locany-evaluate \
  --dataset-root DATASET_ROOT \
  --checkpoint CHECKPOINT_DIR \
  --task text-box \
  --split validation \
  --output responses.jsonl
```

Each row records the task, exact ground-truth source, raw response, parsed
prediction, ground-truth boxes, and entity polygons when the task is
`entity-polygon`. Full aggregate scoring is separate from raw response
generation.

## Verified Configurations

The release validation completed a rank-16 text-box LoRA optimizer step with
2-GPU DDP and a full polygon optimizer step with 2-GPU FSDP. Both released
checkpoints then produced JSONL directly from the final validation Parquet.

## License

The original ADOPD2026 adapter code is licensed under
[Apache License 2.0](../../LICENSE). Eagle/LocateAnything, compatibility
overlays, base models, and checkpoint weights retain their upstream terms; see
the [third-party notices](../../THIRD_PARTY_NOTICES.md) and `upstream.json`.
