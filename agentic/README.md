# Agentic Text-Block Refinement

This package reproduces the marked-view grouping stage described in
*Thinking with Anchors: Grounded and Efficient Document Reasoning*. It refines
over-segmented text detections without using ground-truth annotations in the
decision loop.

## Method

```mermaid
flowchart LR
    A[ADOPD page] --> B[RF-DETR at 0.05]
    A --> C[YOLOv12 at 0.05]
    B --> D[Weighted boxes fusion]
    C --> D
    D --> E[NMS at 0.6; keep 30]
    E --> F[Numbered marked view]
    F --> G[VLM grouping]
    G --> H[Union proposed groups]
    H --> I[GeoOk over-merge guard]
    I --> J[Final text blocks]
```

The default configuration in `configs/paper.json` records the paper workflow
and hyperparameters (with the same-column correction noted below):

1. RF-DETR Large and YOLOv12-X independently produce an over-recall candidate
   pool at confidence `0.05`.
2. Weighted boxes fusion combines the two detector outputs at IoU `0.55`.
3. NMS at IoU `0.6` removes duplicates, and the 30 highest-scoring boxes are
   drawn and numbered on a 1,400-pixel-long-edge page image.
4. A multimodal reasoning model groups fragments belonging to one human text
   block. The default two-pass protocol first obtains a reasoning trace, then
   reuses that trace with an assistant prefix beginning `FINAL: [[`.
5. Each proposed group is replaced by its union box only when it passes all
   deterministic GeoOk checks. Rejected members and boxes omitted because of an
   API failure remain separate; a failed VLM request never removes a detection.

GeoOk rejects a proposed merge when it crosses columns, contains too much empty
area, spans more than 90% of the page height, covers more than 60% of the page,
or contains more than 20 boxes.

## VLM Protocol

Only the marked-view image is sent to the grouping model. It contains the page
resized to a 1,400-pixel long edge and up to 30 red, zero-based numbered boxes.
The model is instructed to place every index in exactly one group and end with:

```text
FINAL: [[0,1,2],[3],[4,5]]
```

The default protocol uses two calls. The first call produces the grouping
reasoning. The second reuses that trace and prefills `FINAL: [[` so the model can
finish the strict grouping. If an endpoint does not support assistant
continuation, the client automatically retries the second pass as a standard
message. `--single-pass` is available for compatible models but is not the
paper-default protocol.

The parser rejects malformed JSON, booleans or non-integer indices, duplicate
indices, out-of-range indices, empty groups, and responses that omit any box.
Invalid outputs are retried with exponential backoff.

## Installation

Install the shared data reader, both detector adapters, and this package in the
same Python environment:

```bash
python -m pip install -e ../model_zoo/common
python -m pip install -e ../model_zoo/rf_detr
python -m pip install -e ../model_zoo/yolov12
python -m pip install -e .
```

Install the pinned RF-DETR and YOLOv12 upstream repositories as documented in
their model directories. The two released text-detection checkpoints are:

- [RF-DETR Large detection](https://huggingface.co/adopd/RF-DETR-Large-detection-ADOPD)
- [YOLOv12-X detection](https://huggingface.co/adopd/YOLOv12-X-detection-ADOPD)

The grouping model is accessed through an OpenAI-compatible multimodal endpoint.
The paper used Keye-VL-2.0-30B-A3B. Authentication is read from an environment
variable and is never accepted as a command-line value.

## Run

Download the public Parquet dataset and checkpoints, then start the grouping
model behind an OpenAI-compatible `/v1/chat/completions` endpoint. A validation
run is:

```bash
export OPENAI_API_KEY=YOUR_KEY_OR_LOCAL_PLACEHOLDER

adopd-agentic-evaluate \
  --dataset-root data/adopd2026 \
  --rf-detr-checkpoint checkpoints/rf-detr/model.ckpt \
  --yolo-checkpoint checkpoints/yolov12/model.pt \
  --api-base-url http://127.0.0.1:8000/v1 \
  --model Keye-VL-2.0-30B-A3B \
  --output runs/validation.jsonl \
  --split validation \
  --api-concurrency 12
```

The detector stage is GPU-serial. VLM requests run in a bounded rolling queue:
as soon as one request completes, the next detected page fills the open slot.
This overlaps detector inference with grouping without retaining the entire
dataset in memory.

API secrets are read only from `--api-key-env` (default `OPENAI_API_KEY`). The
key value is never accepted as a command-line argument or written to output.

For deterministic multi-job processing, assign disjoint shards:

```bash
adopd-agentic-evaluate ... --num-shards 8 --shard-index 0 \
  --output runs/validation-00000-of-00008.jsonl
```

Use one distinct output file per shard. Rerunning the same command resumes from
the existing JSONL. Add `--retry-failures` to append new attempts for pages whose
latest record is not `ok`; scoring always uses the latest record for each
`sample_id`.

## Output

Each JSONL row contains:

- normalized outputs from each detector, including detector-local failures;
- the complete WBF pool and post-NMS numbered proposals;
- raw first-pass reasoning, raw final response, parsed groups, attempt count,
  and API error text;
- ungated merged boxes and GeoOk-gated boxes with per-group decisions;
- `ocr.grouped_blocks` ground truth and per-page F1 at IoU 0.5.

The marked-view image is generated in memory and is not written to the release
output. If both detectors fail, the page receives `detector_error`. If the VLM
request or parser fails, the page receives `grouping_fallback` and the numbered
proposals are preserved as the final output. Unexpected page-level errors are
written as `page_error`; no selected page disappears silently.

The JSONL is append-only. Resume scans the latest status for each `sample_id`.
Without `--retry-failures`, every existing ID is skipped. With it, only IDs
whose latest status is not `ok` receive a new appended attempt; the scorer uses
the last record for each ID.

Aggregate one or more shard outputs with:

```bash
adopd-agentic-score runs/validation-*.jsonl \
  --output runs/validation-summary.json
```

## Paper Result

On the 19,382-page validation subset reported in the paper, mean F1 progressed
from 33.6 for raw RF-DETR to 34.2 after WBF, 39.6 after VLM grouping, and 47.7
after the geometric guard. The merge oracle was 61.4. These are paper results,
not values recomputed by this release package. The release implementation also
corrects the archived same-column check to compare the shared horizontal span
of group members; exact GeoOk outputs can therefore differ from the archived
run in cross-column edge cases.

## Tests

```bash
python -m pytest tests
```

The tests cover strict grouping parsing, retry after malformed output, marked
view rendering, NMS, merge acceptance and rejection, singleton fallback,
latest-attempt aggregation, and the complete per-page preparation-to-output
contract.

## License

The original Agentic Refinement Workflow code is licensed under the
[Apache License 2.0](../LICENSE). RF-DETR, YOLOv12, the grouping model, and all
associated checkpoints remain subject to their respective upstream terms. See
the repository's [third-party notices](../THIRD_PARTY_NOTICES.md).
