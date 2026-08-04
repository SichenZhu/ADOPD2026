# LocateAnything-3B Dual-Image Region Tagger

This package implements the training and inference protocol used by the released
dual-image tagger: a full document page with one region marked in red, a close-up
crop of that region, and a closed-set classification prompt.

Released checkpoint:
[adopd/LocateAnything-3B-dual-image-tagger-ADOPD](https://huggingface.co/adopd/LocateAnything-3B-dual-image-tagger-ADOPD).

## Taxonomy Boundary

The released checkpoint uses its checkpoint-native 12-class taxonomy. The
public ADOPD Parquet release contains 13 observed labels: 12 current target
classes plus `Other / Not Target`. These taxonomies are explicitly named
`legacy` and `public` in code. The released checkpoint defaults to `legacy`;
preparing a new fine-tune defaults to the actual public labels.

## Install

```bash
git clone https://github.com/NVlabs/Eagle.git EAGLE_ROOT
git -C EAGLE_ROOT checkout 8442db3b79f7fd2357e468e6eecdd9b6a82049ff
python apply_overlay.py EAGLE_ROOT
python -m pip install -e ../common
python -m pip install -e .
```

Install the pinned Eagle dependencies in the same environment. The bundled
overlay tool checks the revision before changing the checkout. Source archives
without Git metadata require the explicit `--allow-unverified-source` option.

The checkpoint remote code was tested with Python 3.12, PyTorch 2.10, and
Transformers 5.14.1. The compatibility overlay rebuilds non-persistent RoPE
caches on first use when low-memory loading does not initialize them.

## Prepare A Public-Taxonomy Fine-Tune

```bash
adopd-locany-tagger-prepare \
  --dataset-root DATASET_ROOT \
  --output-root PREPARED_ROOT \
  --split train
```

One JSONL row is emitted per tagged human mask and keyed by
`sample_id#mask_index`. The two derived images are generated online from the
original image and polygon; crop files are not stored.

The model receives exactly two images per record: the full page with the
selected polygon marked in red, followed by a tight crop around the same
polygon. The assistant target is a single taxonomy label. Geometry constructs
the views but is not serialized into the label string.

## Train

```bash
adopd-locany-tagger-train \
  --upstream-root EAGLE_ROOT \
  --recipe PREPARED_ROOT/train_dual_tagger_recipe.json \
  --model BASE_OR_RELEASED_CHECKPOINT \
  --output-dir OUTPUT_DIR \
  --gpus 2 \
  --distributed-strategy ddp \
  --lora-rank 32
```

DDP is recommended for the released rank-32 LoRA checkpoint. The validated
two-GPU configuration used about 29 GB per H100 rank. FSDP is available for
full-model tuning, larger batches, or longer sequences. It wraps both Qwen
decoder and MoonViT encoder layers, enables activation checkpointing, and writes
a full Hugging Face state dict. `deepspeed-zero1` is also available. `auto`
selects DDP when `--lora-rank` is nonzero and FSDP for a multi-GPU non-LoRA run.

The released tagger already contains a rank-32 PEFT language adapter. The
training overlay validates and reuses it, freezes non-LoRA language parameters,
and avoids creating a nested adapter. Supplying a different nonzero
`--lora-rank` fails before training.

## Inference

```bash
adopd-locany-tagger-infer \
  --checkpoint CHECKPOINT_DIR \
  --taxonomy legacy \
  --image INPUT.jpg \
  --bbox X0,Y0,X1,Y1 \
  --output prediction.json
```

The result contains both the parsed tag and the unmodified model response.
The two image inputs each use the processor's bounded 1024-token default; change
this with `--max-image-tokens` only after checking GPU memory use.

## Evaluation

```bash
adopd-locany-tagger-evaluate \
  --dataset-root DATASET_ROOT \
  --checkpoint CHECKPOINT_DIR \
  --taxonomy legacy \
  --split validation \
  --output responses.jsonl
```

Comparing the legacy checkpoint directly with public-taxonomy labels is diagnostic,
not a valid public-taxonomy accuracy claim. Retrain on the public recipe before
reporting that metric.

Evaluation writes `correct: null` and `comparable: false` when a public label is
absent from the selected taxonomy. Those rows must not enter an accuracy denominator.

## Verified Configuration

The released rank-32 adapter completed a real optimizer step with 2-GPU DDP and
then produced mask-level records from the final validation Parquet schema.

## License

The original ADOPD2026 adapter code is licensed under
[Apache License 2.0](../../LICENSE). Eagle/LocateAnything, compatibility
overlays, base models, and checkpoint weights retain their upstream terms; see
the [third-party notices](../../THIRD_PARTY_NOTICES.md) and `upstream.json`.
