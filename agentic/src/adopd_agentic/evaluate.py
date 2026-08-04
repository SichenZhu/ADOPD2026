# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the paper's marked-view grouping pipeline over ADOPD Parquet rows."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import json
from pathlib import Path
from typing import Iterator

from adopd_release_data import ADOPDParquetDataset

from .detectors import RFDETRDetector, YOLODetector
from .pipeline import PreparedPage, failure_record, finalize_page, prepare_page
from .protocol import GroupingResponse, OpenAIGroupingClient


def _existing_statuses(path: Path) -> dict[str, str]:
    statuses: dict[str, str] = {}
    if not path.exists():
        return statuses
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from error
            sample_id = str(row.get("sample_id") or "")
            if sample_id:
                statuses[sample_id] = str(row.get("pipeline_status") or "unknown")
    return statuses


def _indices(
    length: int,
    *,
    shard_index: int,
    num_shards: int,
    limit: int,
) -> Iterator[int]:
    emitted = 0
    for index in range(shard_index, length, num_shards):
        if limit and emitted >= limit:
            break
        yield index
        emitted += 1


def _write(output, record: dict[str, object], statuses: Counter[str]) -> None:
    output.write(json.dumps(record, separators=(",", ":")) + "\n")
    output.flush()
    statuses[str(record.get("pipeline_status") or "unknown")] += 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--rf-detr-checkpoint", required=True)
    parser.add_argument("--yolo-checkpoint", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "val", "test"), default="validation")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--retry-failures", action="store_true")
    parser.add_argument("--api-base-url", required=True)
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-concurrency", type=int, default=12)
    parser.add_argument("--api-timeout", type=float, default=180.0)
    parser.add_argument("--request-retries", type=int, default=3)
    parser.add_argument("--retry-backoff-seconds", type=float, default=2.0)
    parser.add_argument("--token-parameter", choices=("max_completion_tokens", "max_tokens"), default="max_completion_tokens")
    parser.add_argument("--thinking-max-tokens", type=int, default=1600)
    parser.add_argument("--final-max-tokens", type=int, default=600)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--single-pass", action="store_true")
    parser.add_argument("--detector-device", default="cuda")
    parser.add_argument("--yolo-device", default="0")
    parser.add_argument("--yolo-image-size", type=int, default=1024)
    parser.add_argument("--detector-threshold", type=float, default=0.05)
    parser.add_argument("--wbf-iou-threshold", type=float, default=0.55)
    parser.add_argument("--nms-iou-threshold", type=float, default=0.6)
    parser.add_argument("--max-numbered-boxes", type=int, default=30)
    parser.add_argument("--marked-view-long-edge", type=int, default=1400)
    args = parser.parse_args()

    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        parser.error("shard-index must be in [0, num-shards)")
    if args.api_concurrency <= 0:
        parser.error("api-concurrency must be positive")

    dataset = ADOPDParquetDataset(args.dataset_root, split=args.split, include_ocr=True)
    detectors = [
        RFDETRDetector(
            args.rf_detr_checkpoint,
            threshold=args.detector_threshold,
            device=args.detector_device,
        ),
        YOLODetector(
            args.yolo_checkpoint,
            threshold=args.detector_threshold,
            image_size=args.yolo_image_size,
            device=args.yolo_device,
        ),
    ]
    client = OpenAIGroupingClient(
        base_url=args.api_base_url,
        model=args.model,
        api_key_env=args.api_key_env,
        timeout=args.api_timeout,
        retries=args.request_retries,
        backoff_seconds=args.retry_backoff_seconds,
        temperature=args.temperature,
        thinking_max_tokens=args.thinking_max_tokens,
        final_max_tokens=args.final_max_tokens,
        token_parameter=args.token_parameter,
        single_pass=args.single_pass,
    )
    previous = _existing_statuses(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    statuses: Counter[str] = Counter()
    submitted = 0
    skipped = 0
    pending: dict[Future[GroupingResponse], PreparedPage] = {}

    def drain_completed(output, *, block: bool) -> None:
        if not pending:
            return
        done, _ = wait(
            pending,
            return_when=FIRST_COMPLETED if block else FIRST_COMPLETED,
            timeout=None if block else 0,
        )
        for future in done:
            page = pending.pop(future)
            try:
                response = future.result()
                record = finalize_page(page, response)
            except Exception as error:  # noqa: BLE001 - preserve unexpected worker failures
                record = failure_record(page.sample_id, error)
            _write(output, record, statuses)

    with args.output.open("a", encoding="utf-8") as output, ThreadPoolExecutor(
        max_workers=args.api_concurrency
    ) as executor:
        for index in _indices(
            len(dataset),
            shard_index=args.shard_index,
            num_shards=args.num_shards,
            limit=args.limit,
        ):
            sample = dataset.sample(index)
            prior = previous.get(sample.sample_id)
            if prior and (not args.retry_failures or prior == "ok"):
                skipped += 1
                continue
            try:
                page = prepare_page(
                    sample,
                    detectors,
                    wbf_iou_threshold=args.wbf_iou_threshold,
                    nms_iou_threshold=args.nms_iou_threshold,
                    max_numbered_boxes=args.max_numbered_boxes,
                    marked_view_long_edge=args.marked_view_long_edge,
                )
                if page.overlay_data_url is None:
                    _write(output, finalize_page(page, GroupingResponse.skipped("not_needed")), statuses)
                else:
                    future = executor.submit(
                        client.group,
                        page.overlay_data_url,
                        len(page.numbered_boxes),
                    )
                    pending[future] = page
                    submitted += 1
                    if len(pending) >= args.api_concurrency:
                        drain_completed(output, block=True)
                    else:
                        drain_completed(output, block=False)
            except Exception as error:  # noqa: BLE001 - preserve every failed page
                _write(output, failure_record(sample.sample_id, error), statuses)
        while pending:
            drain_completed(output, block=True)

    summary = {
        "dataset_rows": len(dataset),
        "split": dataset.split,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "api_requests_submitted": submitted,
        "resume_skipped": skipped,
        "records_written": sum(statuses.values()),
        "statuses": dict(sorted(statuses.items())),
        "output": str(args.output),
    }
    summary_path = args.output.with_suffix(args.output.suffix + ".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
