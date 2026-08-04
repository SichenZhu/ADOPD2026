#!/usr/bin/env python3
# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0
"""Reject private paths, credentials, and non-release artifacts."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import sys
from typing import Iterable
import json
import pickletools
import struct
import zipfile


TEXT_SUFFIXES = {
    "",
    ".cfg",
    ".csv",
    ".ini",
    ".json",
    ".jsonl",
    ".md",
    ".py",
    ".sh",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
FORBIDDEN_NAMES = {".env", "__pycache__", ".pytest_cache", ".ruff_cache"}
FORBIDDEN_SUFFIXES = {".log", ".out", ".err", ".pyc", ".pyo"}
TORCH_ARCHIVE_SUFFIXES = {".ckpt", ".pt", ".pth"}
MANIFEST_NAME = "artifact_manifest.json"


def _joined(*parts: str) -> str:
    return "".join(parts)


TEXT_PATTERNS = {
    "internal filesystem path": re.compile(
        "|".join(
            re.escape(value)
            for value in (
                _joined("/", "lustre", "/"),
                _joined("/", "sensei", "-fs", "/"),
                _joined("/", "mnt", "/", "localssd"),
            )
        ),
        re.IGNORECASE,
    ),
    "private object-store URI": re.compile(_joined("s", "3", "://"), re.IGNORECASE),
    "user-specific home path": re.compile(r"/home/[A-Za-z0-9._-]+/"),
    "Hugging Face access token": re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    "cloud access key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "NVIDIA API token": re.compile(r"\bnvapi-[A-Za-z0-9_-]{16,}\b"),
    "literal bearer credential": re.compile(r"\bBearer\s+[A-Za-z0-9._-]{16,}"),
    "embedded secret assignment": re.compile(
        r"(?i)\b(?:api[_-]?key|access[_-]?key|secret[_-]?key|password|token)\b"
        r"\s*[:=]\s*['\"][^'\"$<{][^'\"]{7,}['\"]"
    ),
}


def iter_paths(roots: Iterable[Path]) -> Iterable[Path]:
    for root in roots:
        if not root.exists():
            continue
        if root.is_file() or root.is_symlink():
            yield root
            continue
        yield from root.rglob("*")


def _pattern_failures(text: str, location: str) -> list[str]:
    return [
        f"{label}: {location}"
        for label, pattern in TEXT_PATTERNS.items()
        if pattern.search(text)
    ]


def _audit_torch_archive(path: Path, relative: Path) -> list[str]:
    if not zipfile.is_zipfile(path):
        return []
    failures = []
    try:
        with zipfile.ZipFile(path) as archive:
            pickle_names = [name for name in archive.namelist() if name.endswith("/data.pkl")]
            for name in pickle_names:
                payload = archive.read(name)
                for opcode, argument, offset in pickletools.genops(payload):
                    if isinstance(argument, str):
                        failures.extend(
                            _pattern_failures(
                                argument,
                                f"{relative}:{name}:pickle-offset-{offset}",
                            )
                        )
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        failures.append(f"unreadable torch archive metadata: {relative}: {error}")
    return failures


def _audit_safetensors(path: Path, relative: Path) -> list[str]:
    try:
        with path.open("rb") as stream:
            size_bytes = stream.read(8)
            if len(size_bytes) != 8:
                return [f"invalid safetensors header: {relative}"]
            header_size = struct.unpack("<Q", size_bytes)[0]
            if header_size > 100_000_000:
                return [f"unreasonable safetensors header: {relative}"]
            header = stream.read(header_size).decode("utf-8")
        json.loads(header)
    except (OSError, UnicodeDecodeError, ValueError, json.JSONDecodeError) as error:
        return [f"invalid safetensors metadata: {relative}: {error}"]
    return _pattern_failures(header, f"{relative}:header")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _audit_manifest(path: Path, *, verify_hashes: bool) -> list[str]:
    failures = []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return [f"invalid artifact manifest: {path}: {error}"]
    if payload.get("format_version") != 1 or not isinstance(payload.get("files"), list):
        return [f"invalid artifact manifest structure: {path}"]

    root = path.parent
    expected_paths = {
        item.relative_to(root).as_posix()
        for item in root.rglob("*")
        if item.is_file() and item.name != MANIFEST_NAME
    }
    listed_paths = set()
    for index, item in enumerate(payload["files"]):
        if not isinstance(item, dict):
            failures.append(f"invalid manifest record {index}: {path}")
            continue
        relative_value = item.get("path")
        if not isinstance(relative_value, str):
            failures.append(f"invalid manifest path at record {index}: {path}")
            continue
        relative = Path(relative_value)
        if relative.is_absolute() or ".." in relative.parts:
            failures.append(f"unsafe manifest path {relative_value!r}: {path}")
            continue
        if relative_value in listed_paths:
            failures.append(f"duplicate manifest path {relative_value!r}: {path}")
            continue
        listed_paths.add(relative_value)
        artifact = root / relative
        if not artifact.is_file():
            failures.append(f"manifest file is missing: {artifact}")
            continue
        if item.get("size_bytes") != artifact.stat().st_size:
            failures.append(f"manifest size mismatch: {artifact}")
        digest = item.get("sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            failures.append(f"invalid manifest SHA-256: {artifact}")
        elif verify_hashes and digest != _sha256(artifact):
            failures.append(f"manifest SHA-256 mismatch: {artifact}")
    missing = expected_paths - listed_paths
    extra = listed_paths - expected_paths
    for relative_value in sorted(missing):
        failures.append(f"file omitted from artifact manifest: {root / relative_value}")
    for relative_value in sorted(extra):
        failures.append(f"nonexistent file listed in artifact manifest: {root / relative_value}")
    return failures


def audit(roots: list[Path], *, verify_manifest_hashes: bool = False) -> list[str]:
    failures = []
    for path in iter_paths(roots):
        relative = next(
            (path.relative_to(root) for root in roots if path == root or root in path.parents),
            path,
        )
        if any(part in FORBIDDEN_NAMES for part in path.parts):
            failures.append(f"forbidden artifact: {relative}")
            continue
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            failures.append(f"forbidden artifact: {relative}")
            continue
        if path.is_symlink():
            target = os.readlink(path)
            if os.path.isabs(target):
                failures.append(f"absolute symlink: {relative} -> {target}")
            continue
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix in TORCH_ARCHIVE_SUFFIXES:
            failures.extend(_audit_torch_archive(path, relative))
            continue
        if suffix == ".safetensors":
            failures.extend(_audit_safetensors(path, relative))
            continue
        if suffix not in TEXT_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            failures.append(f"non-text content with text suffix: {relative}")
            continue
        for label, pattern in TEXT_PATTERNS.items():
            match = pattern.search(text)
            if match:
                line = text.count("\n", 0, match.start()) + 1
                failures.append(f"{label}: {relative}:{line}")
    manifests = {
        path
        for root in roots
        if root.exists()
        for path in (
            [root] if root.is_file() and root.name == MANIFEST_NAME else root.rglob(MANIFEST_NAME)
        )
    }
    for manifest in sorted(manifests):
        failures.extend(
            _audit_manifest(manifest, verify_hashes=verify_manifest_hashes)
        )
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument(
        "--verify-manifest-hashes",
        action="store_true",
        help="recompute every artifact SHA-256 in addition to checking paths and sizes",
    )
    args = parser.parse_args()
    failures = audit(args.roots, verify_manifest_hashes=args.verify_manifest_hashes)
    if failures:
        print("Release audit failed:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1
    print(f"Release audit passed for {len(args.roots)} root(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
