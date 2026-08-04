#!/usr/bin/env python3
# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0
"""Apply the bundled LocateAnything compatibility files to pinned Eagle source."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess


def _git_revision(root: Path) -> str | None:
    if not (root / ".git").exists():
        return None
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream_root", type=Path, help="Root of an Eagle checkout")
    parser.add_argument("--allow-unverified-source", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    package_root = Path(__file__).resolve().parent
    metadata = json.loads((package_root / "upstream.json").read_text(encoding="utf-8"))
    expected = metadata["commit"]
    upstream_root = args.upstream_root.expanduser().resolve()
    if not upstream_root.is_dir():
        raise FileNotFoundError(upstream_root)
    revision = _git_revision(upstream_root)
    if revision != expected and not args.allow_unverified_source:
        found = revision or "no Git metadata"
        raise RuntimeError(
            f"Eagle revision mismatch: expected {expected}, found {found}. "
            "Use --allow-unverified-source only for an equivalent source archive."
        )

    overlay_root = package_root / metadata["overlay"]
    files = sorted(
        path
        for path in overlay_root.rglob("*")
        if path.is_file()
        and "__pycache__" not in path.parts
        and path.suffix not in {".pyc", ".pyo"}
    )
    if not files:
        raise RuntimeError(f"overlay is empty: {overlay_root}")
    for source in files:
        relative = source.relative_to(overlay_root)
        destination = upstream_root / relative
        print(f"{relative.as_posix()} -> {destination}")
        if not args.dry_run:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)


if __name__ == "__main__":
    main()
