# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare standard YOLO detection or segmentation data from ADOPD Parquet."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from adopd_release_data.export_yolo import export_yolo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "val", "test"), required=True)
    parser.add_argument("--task", choices=("detect", "segment"), required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    print(json.dumps(export_yolo(
        args.dataset_root,
        args.output_root,
        split=args.split,
        task=args.task,
        limit=args.limit,
    ), indent=2))


if __name__ == "__main__":
    main()

