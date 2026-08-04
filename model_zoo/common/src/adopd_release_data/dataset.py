# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Random-access and streaming readers for the published ADOPD Parquet files."""

from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import threading
from typing import Any, Iterator, Sequence

from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq

from .geometry import EntityMask, OCRBlock


PUBLIC_COLUMNS = (
    "sample_id",
    "image",
    "width",
    "height",
    "human_annotated_masks",
)
OCR_COLUMN = "ocr"
SPLIT_ALIASES = {"val": "validation"}
SUPPORTED_SPLITS = {"train", "validation", "test"}


@dataclass(frozen=True)
class _RowGroup:
    file_index: int
    row_group_index: int
    start: int
    stop: int


@dataclass(frozen=True)
class ADOPDSample:
    sample_id: str
    image_bytes: bytes
    image_name: str
    width: int
    height: int
    masks: tuple[EntityMask, ...]
    ocr_blocks: tuple[OCRBlock, ...] = ()

    def open_image(self) -> Image.Image:
        with Image.open(BytesIO(self.image_bytes)) as source:
            return source.convert("RGB")


class ADOPDParquetDataset(Sequence[dict[str, Any]]):
    """Map-style access without extracting the embedded JPEG files.

    Parquet metadata is indexed at construction time. Only the requested row
    group is decompressed, and a small LRU keeps repeated access inexpensive.
    The dataset contains no cluster-specific storage assumptions.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        split: str = "train",
        columns: Sequence[str] | None = None,
        include_ocr: bool = False,
        row_group_cache_size: int = 2,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.split = SPLIT_ALIASES.get(split, split)
        if self.split not in SUPPORTED_SPLITS:
            raise ValueError(
                f"Unsupported split {split!r}; expected train, validation, or test"
            )
        self.data_dir = self.root / "data" if (self.root / "data").is_dir() else self.root
        self.files = tuple(sorted(self.data_dir.glob(f"{self.split}-*.parquet")))
        if not self.files:
            raise FileNotFoundError(
                f"No {self.split!r} Parquet shards found under {self.data_dir}"
            )
        if columns is None:
            columns = PUBLIC_COLUMNS + ((OCR_COLUMN,) if include_ocr else ())
        self.columns = tuple(columns)
        self.include_ocr = include_ocr or OCR_COLUMN in self.columns
        self.row_group_cache_size = max(int(row_group_cache_size), 0)
        self._row_groups: list[_RowGroup] = []
        self._row_group_starts: list[int] = []
        self._cache: OrderedDict[tuple[int, int], list[dict[str, Any]]] = OrderedDict()
        self._cache_lock = threading.Lock()

        offset = 0
        for file_index, path in enumerate(self.files):
            parquet = pq.ParquetFile(path)
            available = set(parquet.schema_arrow.names)
            missing = set(self.columns) - available
            if missing:
                raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
            if self.include_ocr:
                ocr_type = parquet.schema_arrow.field(OCR_COLUMN).type
                if not pa.types.is_struct(ocr_type) or ocr_type.get_field_index("grouped_blocks") < 0:
                    raise ValueError(
                        f"{path.name} does not contain ADOPD2026 v2 "
                        "ocr.grouped_blocks required for text detection"
                    )
            for row_group_index in range(parquet.metadata.num_row_groups):
                count = parquet.metadata.row_group(row_group_index).num_rows
                self._row_group_starts.append(offset)
                self._row_groups.append(
                    _RowGroup(file_index, row_group_index, offset, offset + count)
                )
                offset += count
        self._length = offset

    def __len__(self) -> int:
        return self._length

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_cache"] = OrderedDict()
        state["_cache_lock"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._cache = OrderedDict()
        self._cache_lock = threading.Lock()

    def _normalize_index(self, index: int) -> int:
        if index < 0:
            index += self._length
        if index < 0 or index >= self._length:
            raise IndexError(index)
        return index

    def _location(self, index: int) -> tuple[_RowGroup, int]:
        index = self._normalize_index(index)
        group_index = bisect_right(self._row_group_starts, index) - 1
        group = self._row_groups[group_index]
        return group, index - group.start

    def _read_group(self, group: _RowGroup) -> list[dict[str, Any]]:
        key = (group.file_index, group.row_group_index)
        if self.row_group_cache_size:
            with self._cache_lock:
                cached = self._cache.get(key)
                if cached is not None:
                    self._cache.move_to_end(key)
                    return cached

        parquet = pq.ParquetFile(self.files[group.file_index])
        rows = parquet.read_row_group(
            group.row_group_index,
            columns=list(self.columns),
        ).to_pylist()
        if self.row_group_cache_size:
            with self._cache_lock:
                self._cache[key] = rows
                self._cache.move_to_end(key)
                while len(self._cache) > self.row_group_cache_size:
                    self._cache.popitem(last=False)
        return rows

    def __getitem__(self, index: int | slice) -> dict[str, Any] | list[dict[str, Any]]:
        if isinstance(index, slice):
            return [self[item] for item in range(*index.indices(self._length))]
        group, offset = self._location(index)
        return self._read_group(group)[offset]

    def sample(self, index: int) -> ADOPDSample:
        row = self[index]
        if not isinstance(row, dict):
            raise TypeError("Expected one Parquet row")
        image = row.get("image")
        if not isinstance(image, dict) or not image.get("bytes"):
            raise ValueError(f"Row {index} has no embedded image bytes")
        width = int(row.get("width") or 0)
        height = int(row.get("height") or 0)
        if width <= 0 or height <= 0:
            raise ValueError(f"Row {index} has invalid dimensions {width}x{height}")
        masks = []
        for item in row.get("human_annotated_masks") or []:
            if not isinstance(item, dict):
                continue
            mask = EntityMask.from_release_item(item, width=width, height=height)
            if mask is not None:
                masks.append(mask)
        ocr_blocks = []
        ocr = row.get(OCR_COLUMN)
        if isinstance(ocr, dict):
            for item in ocr.get("grouped_blocks") or []:
                if not isinstance(item, dict):
                    continue
                block = OCRBlock.from_release_item(item, width=width, height=height)
                if block is not None:
                    ocr_blocks.append(block)
        return ADOPDSample(
            sample_id=str(row.get("sample_id") or ""),
            image_bytes=bytes(image["bytes"]),
            image_name=str(image.get("path") or f"{row.get('sample_id', index)}.jpg"),
            width=width,
            height=height,
            masks=tuple(masks),
            ocr_blocks=tuple(ocr_blocks),
        )

    def iter_rows(self, *, rank: int = 0, world_size: int = 1) -> Iterator[dict[str, Any]]:
        """Stream disjoint row groups for distributed processing."""
        if world_size <= 0 or rank < 0 or rank >= world_size:
            raise ValueError(f"Invalid rank/world_size: {rank}/{world_size}")
        for group_index, group in enumerate(self._row_groups):
            if group_index % world_size != rank:
                continue
            yield from self._read_group(group)

    def iter_samples(self, *, rank: int = 0, world_size: int = 1) -> Iterator[ADOPDSample]:
        for group_index, group in enumerate(self._row_groups):
            if group_index % world_size != rank:
                continue
            for local_offset in range(group.stop - group.start):
                yield self.sample(group.start + local_offset)
