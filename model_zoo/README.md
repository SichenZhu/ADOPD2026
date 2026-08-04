# ADOPD Model Zoo

The ADOPD model zoo contains the public Parquet adapters, training launchers,
checkpoint loaders, single-image inference tools, and split-level JSONL writers
for nine checkpoints. Six family packages share one data contract and keep
upstream framework code pinned rather than vendored.

## Released Models

| Model | Task | Package | Public target | Checkpoint format |
| --- | --- | --- | --- | --- |
| [LocateAnything-3B Text Box](https://huggingface.co/adopd/LocateAnything-3B-text-box-ADOPD) | detection | [`locateanything_3b/`](locateanything_3b/README.md) | `ocr.grouped_blocks` | Hugging Face remote-code model |
| [LocateAnything-3B Polygon](https://huggingface.co/adopd/LocateAnything-3B-polygon-ADOPD) | grounding | [`locateanything_3b/`](locateanything_3b/README.md) | `human_annotated_masks` | Hugging Face remote-code model |
| [LocateAnything-3B Dual-Image Tagger](https://huggingface.co/adopd/LocateAnything-3B-dual-image-tagger-ADOPD) | classification | [`locateanything_3b_tagger/`](locateanything_3b_tagger/README.md) | `human_annotated_masks[].vlm_annotation` | Hugging Face remote-code model |
| [RF-DETR Large](https://huggingface.co/adopd/RF-DETR-Large-detection-ADOPD) | detection | [`rf_detr/`](rf_detr/README.md) | `ocr.grouped_blocks` | Lightning `.ckpt` |
| [RF-DETR-Seg 2XL](https://huggingface.co/adopd/RF-DETR-Seg-2XL-segmentation-ADOPD) | segmentation | [`rf_detr/`](rf_detr/README.md) | `human_annotated_masks` | Lightning `.ckpt` |
| [YOLOv12-X](https://huggingface.co/adopd/YOLOv12-X-detection-ADOPD) | detection | [`yolov12/`](yolov12/README.md) | `ocr.grouped_blocks` | Ultralytics `.pt` |
| [YOLOv12-Seg-X](https://huggingface.co/adopd/YOLOv12-Seg-X-segmentation-ADOPD) | segmentation | [`yolov12/`](yolov12/README.md) | `human_annotated_masks` | Ultralytics `.pt` |
| [SAM3](https://huggingface.co/adopd/SAM3-segmentation-ADOPD) | segmentation | [`sam3/`](sam3/README.md) | `human_annotated_masks` | SAM3 model state `.pt` |
| [SAM3.1](https://huggingface.co/adopd/SAM3.1-segmentation-ADOPD) | segmentation | [`sam3_1/`](sam3_1/README.md) | `human_annotated_masks` | SAM3.1 model state `.pt` |

## Installation Pattern

Create a clean environment for one family. Install the shared data package,
the pinned upstream implementation, and the family adapter:

```bash
python -m pip install -e common
python -m pip install -e UPSTREAM_SOURCE
python -m pip install -e FAMILY_DIRECTORY
```

Each family README gives the exact checkout and extras. LocateAnything requires
its compatibility overlay before Eagle is imported. Generic RF-DETR,
Ultralytics, or SAM installations are not assumed to be checkpoint-compatible.

## Shared Data Reader

The reader requests only the Parquet columns needed by a task and decodes the
embedded image lazily:

```python
from adopd_release_data import ADOPDParquetDataset

dataset = ADOPDParquetDataset(
    "data/adopd2026",
    split="validation",
    include_ocr=True,
)
sample = dataset.sample(0)
image = sample.open_image()
```

Framework adapters can materialize deterministic COCO, YOLO, or
LocateAnything recipes. Generated summaries state the logical task and exact
source field, preventing accidental use of legacy annotations.

## Distributed Training

| Family | Release-validated strategy |
| --- | --- |
| LocateAnything text-box LoRA | DDP |
| LocateAnything polygon full fine-tune | FSDP |
| LocateAnything dual-image tagger LoRA | DDP |
| RF-DETR detection / segmentation | DDP |
| YOLOv12 detection / segmentation | native one-node DDP |
| SAM3 / SAM3.1 | pinned upstream one-node DDP |

Use a trainer checkpoint for exact optimizer/scheduler resume. A released
model-only checkpoint initializes a new fine-tune.

## Evaluation Records

Single-image commands write JSON. Dataset commands write JSONL containing the
public sample identifier, model output, parsed prediction, task-specific ground
truth, and error information. Generative model responses remain unmodified in
the record. Aggregate metrics are computed separately so evaluation artifacts
remain inspectable and retryable.

All nine training and inference paths were exercised against the final public
Parquet schema before release.

## License

The original ADOPD2026 adapters are licensed under the repository's
[Apache License 2.0](../LICENSE). Upstream frameworks, compatibility overlays,
base models, and released checkpoints retain their own license and use terms.
See the [third-party notices](../THIRD_PARTY_NOTICES.md) and each adapter's
`upstream.json` before use or redistribution.
