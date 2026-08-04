#!/usr/bin/env python3
# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0
"""Copy a PyTorch ZIP checkpoint while redacting private pickle strings."""

from __future__ import annotations

import argparse
from pathlib import Path
import pickletools
import tempfile
import zipfile

from audit_release import TEXT_PATTERNS


def _is_private(value: str) -> bool:
    return any(pattern.search(value) for pattern in TEXT_PATTERNS.values())


def _replacement(size: int) -> bytes:
    marker = b"REDACTED_RELEASE_METADATA"
    if size < len(marker):
        marker = b"REDACTED"
    if size < len(marker):
        marker = b"X"
    return marker + b"_" * (size - len(marker))


def sanitize_pickle(payload: bytes) -> tuple[bytes, list[str]]:
    candidates = {
        argument
        for _, argument, _ in pickletools.genops(payload)
        if isinstance(argument, str) and _is_private(argument)
    }
    redacted = []
    # Replace longer strings first because one stored output directory may be a
    # prefix of another stored checkpoint path.
    for argument in sorted(candidates, key=lambda value: len(value.encode("utf-8")), reverse=True):
        encoded = argument.encode("utf-8")
        replacement = _replacement(len(encoded))
        count = payload.count(encoded)
        if count == 0:
            raise RuntimeError("could not locate a flagged pickle string in its payload")
        payload = payload.replace(encoded, replacement)
        redacted.append(argument)
    return payload, redacted


def sanitize_archive(source: Path, destination: Path) -> list[str]:
    if not zipfile.is_zipfile(source):
        raise ValueError(f"not a PyTorch ZIP archive: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    redacted = []
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, prefix=destination.name + ".", suffix=".tmp", delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        with zipfile.ZipFile(source, "r") as reader, zipfile.ZipFile(
            temporary_path, "w", allowZip64=True
        ) as writer:
            for info in reader.infolist():
                payload = reader.read(info.filename)
                if info.filename.endswith("/data.pkl"):
                    payload, removed = sanitize_pickle(payload)
                    redacted.extend(removed)
                writer.writestr(info, payload)
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)
    return redacted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    removed = sanitize_archive(args.source, args.destination)
    print(f"redacted {len(removed)} private metadata value(s)")


if __name__ == "__main__":
    main()
