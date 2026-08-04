# SAM3.1 on ADOPD2026

This package trains and evaluates class-agnostic entity segmentation directly
from the published ADOPD Parquet files. It uses the canonical
`human_annotated_masks` polygons and the text prompt `entity`.

Released checkpoint:
[adopd/SAM3.1-segmentation-ADOPD](https://huggingface.co/adopd/SAM3.1-segmentation-ADOPD).

## Install

Clone the SAM3 revision in `upstream.json`, install that source with its `train`
extra, and then install these SAM3.1 adapters:

```bash
git clone https://github.com/facebookresearch/sam3.git SAM3_SOURCE
git -C SAM3_SOURCE checkout 5dd401d1c5c1d5c3eedff06d41b77af824517619
python -m pip install -e 'SAM3_SOURCE[train]'
python -m pip install -e ../common
python -m pip install -e .
```

## Train

Run this command inside an allocated GPU node:

```bash
adopd-sam31-train \
  --dataset-root DATASET_ROOT \
  --init-checkpoint RELEASED_CHECKPOINT.pt \
  --output-dir OUTPUT_DIR \
  --gpus 8
```

`--init-checkpoint` initializes model weights for a new fine-tune.
`--resume-checkpoint` instead restores a native trainer checkpoint, including
optimizer and epoch state. The release config enables box, classification,
presence, focal-mask, and Dice-mask losses. Validation never substitutes a
different sample when a row fails to load.

The wrapper uses the pinned upstream one-node DDP launcher when `--gpus` is
greater than one. FSDP is not claimed for this adapter because the upstream
training stack has no release-tested FSDP path. Environment-variable logging is
disabled by default to keep credentials out of logs; `--log-environment` is an
explicit diagnostic opt-in.

## Inference

```bash
adopd-sam31-infer \
  --checkpoint RELEASED_CHECKPOINT.pt \
  --image INPUT.jpg \
  --threshold 0.5 \
  --output prediction.json
```

The JSON contains pixel-space boxes, scores, and uncompressed COCO RLE masks.
The wrapper uses CUDA BF16 autocast for the official SAM3.1 image processor.
The released `model.pt` contains only the official `detector.*` image-model
state. It does not contain optimizer state and is not a trainer-resume archive.

## Evaluation

```bash
adopd-sam31-evaluate \
  --dataset-root DATASET_ROOT \
  --checkpoint RELEASED_CHECKPOINT.pt \
  --split validation \
  --output predictions.jsonl
```

Use `--num-shards` and `--shard-index` for disjoint, deterministic evaluation.
Each output row retains the public `sample_id`, stable numeric image ID, ground
truth polygons, and complete predictions.

The released path completed a DDP optimizer step and loaded the released model
state for direct final-Parquet inference before release.

## License

The original ADOPD2026 adapter code is licensed under
[Apache License 2.0](../../LICENSE). SAM3/SAM3.1 and all base or fine-tuned
checkpoint weights retain their upstream terms; see the
[third-party notices](../../THIRD_PARTY_NOTICES.md) and `upstream.json`.
