<div align="center">
  <img src="assets/adopd-headline.png" width="100%" alt="ADOPD2026: From Page Decomposition to Grounded Document Reasoning">
  <p><strong>Model training, inference, and marked-view text-block refinement for ADOPD2026</strong></p>
  <p>
    <a href="https://arxiv.org/abs/2608.04424">arXiv</a> |
    <a href="https://sichenzhu.github.io/thinking-with-anchors/">Project</a> |
    <a href="https://huggingface.co/datasets/adopd/adopd2026">Dataset</a> |
    <a href="model_zoo/README.md">Model Zoo</a> |
    <a href="agentic/README.md">Agentic Refinement Workflow</a>
  </p>
</div>

ADOPD2026 connects document page decomposition to grounded document reasoning.
This repository provides the public software needed to read the released
Parquet dataset, train and evaluate nine released checkpoints, and reproduce
the VLM-guided marked-view text-block refinement stage from *Thinking with
Anchors: Grounded and Efficient Document Reasoning*.

The release is self-contained at the data boundary: every adapter reads the
public Hugging Face dataset, and every image is decoded from the original JPEG
bytes embedded in its Parquet row. No internal storage layout, annotation
service, or cluster-specific path is required.

## At A Glance

| 120,000 document pages | 1,222,592 human masks | 1,246,351 OCR groups | 9 released checkpoints |
| ---: | ---: | ---: | ---: |
| 80k train / 20k validation / 20k test | original polygon geometry | text-box supervision | detection, segmentation, grounding, tagging |

## What Is Included

| Path | Purpose |
| --- | --- |
| [`model_zoo/`](model_zoo/README.md) | Shared Parquet reader plus training, inference, and evaluation adapters for all released checkpoints |
| [Agentic Refinement Workflow](agentic/README.md) | RF-DETR + YOLO candidate fusion, marked-view VLM reasoning, and deterministic geometric guards for text-block refinement |
| [`tools/`](tools/) | Release auditing and checkpoint packaging utilities |

The upstream model implementations are not vendored. Each model-family package
pins the exact upstream revision in `upstream.json` and, where necessary,
includes a narrowly scoped compatibility overlay.

## Dataset Interface

Download the public dataset in native Hugging Face layout:

```bash
hf download adopd/adopd2026 \
  --repo-type dataset \
  --local-dir data/adopd2026
```

```text
data/adopd2026/
  README.md
  data/
    train-*.parquet
    validation-*.parquet
    test-*.parquet
```

Install the common reader and inspect a row without extracting the corpus:

```bash
python -m pip install -e model_zoo/common
```

```python
from adopd_release_data import ADOPDParquetDataset

dataset = ADOPDParquetDataset(
    "data/adopd2026",
    split="validation",
    include_ocr=True,
)
sample = dataset.sample(0)
image = sample.open_image()  # original-resolution JPEG
text_boxes = [block.bbox_xyxy for block in sample.ocr_blocks]
entity_polygons = [mask.polygons for mask in sample.masks]
```

Task adapters enforce the following target mapping:

| Task | Public field | Target |
| --- | --- | --- |
| Text detection | `ocr.grouped_blocks` | one box per grouped OCR block |
| Entity localization | `human_annotated_masks` | box and polygon coordinates |
| Entity segmentation | `human_annotated_masks` | rasterized or native polygons |
| Region tagging | `human_annotated_masks[].vlm_annotation` | closed-set semantic label |

`legacy_masks` and `legacy_role_masks` are independent historical layers. They
are retained for research but are never silently substituted for canonical
human masks.

## Model Zoo

| Checkpoint | Task | Training | Inference |
| --- | --- | --- | --- |
| [LocateAnything-3B Text Box](https://huggingface.co/adopd/LocateAnything-3B-text-box-ADOPD) | text localization | DDP LoRA | generated boxes |
| [LocateAnything-3B Polygon](https://huggingface.co/adopd/LocateAnything-3B-polygon-ADOPD) | grounded entity localization | FSDP full fine-tune | generated boxes + polygons |
| [LocateAnything-3B Dual-Image Tagger](https://huggingface.co/adopd/LocateAnything-3B-dual-image-tagger-ADOPD) | region tagging | DDP LoRA | closed-set class |
| [RF-DETR Large](https://huggingface.co/adopd/RF-DETR-Large-detection-ADOPD) | text detection | DDP | boxes + scores |
| [RF-DETR-Seg 2XL](https://huggingface.co/adopd/RF-DETR-Seg-2XL-segmentation-ADOPD) | entity segmentation | DDP | boxes + masks |
| [YOLOv12-X](https://huggingface.co/adopd/YOLOv12-X-detection-ADOPD) | text detection | native DDP | boxes + scores |
| [YOLOv12-Seg-X](https://huggingface.co/adopd/YOLOv12-Seg-X-segmentation-ADOPD) | entity segmentation | native DDP | boxes + polygons |
| [SAM3](https://huggingface.co/adopd/SAM3-segmentation-ADOPD) | prompted entity segmentation | DDP | boxes + masks |
| [SAM3.1](https://huggingface.co/adopd/SAM3.1-segmentation-ADOPD) | prompted entity segmentation | DDP | boxes + masks |

See the [model-zoo guide](model_zoo/README.md) for checkpoint formats and the
family READMEs for exact installation, data preparation, training, single-image
inference, and split-level evaluation commands.

## Quick Start

The following example prepares ADOPD text boxes for LocateAnything:

```bash
python -m pip install -e model_zoo/common
python -m pip install -e model_zoo/locateanything_3b

adopd-locany-prepare \
  --dataset-root data/adopd2026 \
  --output-root prepared/locany-text \
  --split train \
  --task text-box
```

Model training requires the family-specific pinned upstream source and a GPU.
Data preparation and output scoring can run on CPU. Commands never assume a
particular scheduler or filesystem.

## Agentic Text-Block Refinement

The paper's VLM-guided marked-view workflow converts high-recall detector
proposals into human-aligned text blocks:

```text
document page
  -> RF-DETR + YOLOv12 proposals
  -> weighted boxes fusion + NMS
  -> numbered marked view
  -> multimodal grouping
  -> deterministic GeoOk merge guard
  -> final text blocks
```

The VLM operates only on model proposals and a rendered marked view; ground
truth is reserved for evaluation. API and parser failures preserve the
unmerged proposals, so no selected page or detection disappears silently. See
the [Agentic Refinement Workflow guide](agentic/README.md) for the full
protocol, sharding, resumption, and output schema.

## Output Contract

Single-image commands write JSON. Dataset evaluation commands write JSONL with
one inspectable record per page (or per tagged region), including:

- public `sample_id` and task name;
- raw generative response or numeric prediction tensors;
- parsed predictions in pixel coordinates;
- ground truth from the explicit task field;
- status and failure details when processing cannot complete.

Aggregate scoring is intentionally separate from response generation. This
keeps model behavior auditable and allows failed samples to be retried without
discarding successful outputs. Before release, all nine training adapters and
checkpoint inference paths were exercised against the final ADOPD2026 Parquet
schema.

## License

Original ADOPD2026 source code in this repository is licensed under the
[Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution.

Third-party frameworks, compatibility overlays, model architectures, and model
checkpoints are not relicensed by this repository. They remain subject to their
respective upstream licenses and use terms; see
[Third-Party Software and Model Notices](THIRD_PARTY_NOTICES.md). The
[ADOPD2026 dataset](https://huggingface.co/datasets/adopd/adopd2026) is
distributed separately under the license stated in its dataset card.

## Citation

Please cite the ADOPD2026 and ADOPD 2024 papers.

```bibtex
@misc{zhu2026thinkinganchorsgroundedefficient,
  title={Thinking with Anchors: Grounded and Efficient Document Reasoning}, 
  author={Sichen Zhu and Yuchen Zhu and Wenzhuo Xu and Jason Kuen and Wanrong Zhu and Jing Shi and Xuan Shen and Quanyi Wang and Yiwei Wang and Yujun Cai and Bing Shuai and Qin Zhang and Yongxin Chen and Shilong Liu and Molei Tao and Jiuxiang Gu},
  year={2026},
  eprint={2608.04424},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2608.04424}, 
}
```

```bibtex
@inproceedings{gu2024adopd,
  title={{ADOPD}: A Large-Scale Document Page Decomposition Dataset},
  author={Jiuxiang Gu and Xiangxi Shi and Jason Kuen and Lu Qi and Ruiyi Zhang and Anqi Liu and Ani Nenkova and Tong Sun},
  booktitle={The Twelfth International Conference on Learning Representations},
  year={2024},
  url={https://openreview.net/forum?id=x1ptaXpOYa}
}
```

## Acknowledgements

This release builds on LocateAnything/Eagle, RF-DETR, YOLOv12, and SAM3. Their
upstream repositories and released checkpoints remain governed by their own
license and acceptable-use terms.
