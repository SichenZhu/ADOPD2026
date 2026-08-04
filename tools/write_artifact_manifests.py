#!/usr/bin/env python3
# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0
"""Write deterministic size and SHA-256 manifests for model repository trees."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


MANIFEST_NAME = "artifact_manifest.json"


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def write_manifest(root: Path) -> None:
    files = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == MANIFEST_NAME:
            continue
        files.append(
            {
                "path": path.relative_to(root).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": digest(path),
            }
        )
    payload = {"format_version": 1, "files": files}
    (root / MANIFEST_NAME).write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"{root}: {len(files)} files")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    repositories = sorted(
        path for path in args.root.iterdir() if path.is_dir() and not path.name.startswith(".")
    )
    if not repositories:
        raise ValueError(f"no model repositories under {args.root}")
    for repository in repositories:
        write_manifest(repository)


if __name__ == "__main__":
    main()
