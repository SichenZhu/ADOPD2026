# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic SAM3.1 training view over ADOPD Parquet rows."""

from __future__ import annotations

from typing import Any

import torch
from PIL.Image import DecompressionBombError
from torch.utils.data import Dataset

from adopd_release_data import ADOPDParquetDataset, rasterize_masks, stable_image_id
from sam3.train.data.sam3_image_dataset import (
    Datapoint,
    FindQueryLoaded,
    Image,
    InferenceMetadata,
    Object,
)


def collate_fn_adopd(
    batch,
    num_chunks: int,
    dict_key: str,
    with_seg_masks: bool = False,
    input_points_embedding_dim: int = 257,
    repeats: int = 0,
    load_image_in_fp16: bool = False,
):
    """Match the batch container shape expected by the SAM3 trainer."""
    from sam3.train.data.collator import collate_fn_api, collate_fn_api_with_chunking

    if num_chunks == 1:
        return collate_fn_api(
            batch,
            dict_key,
            with_seg_masks,
            input_points_embedding_dim,
            repeats,
            load_image_in_fp16,
        )
    return collate_fn_api_with_chunking(
        batch,
        num_chunks,
        dict_key,
        with_seg_masks,
        input_points_embedding_dim,
        repeats,
        load_image_in_fp16,
    )


class ADOPDParquetSam3Dataset(Dataset):
    """Build native SAM3.1 datapoints from canonical human entity polygons."""

    def __init__(
        self,
        transforms: Any,
        max_ann_per_img: int,
        multiplier: int,
        training: bool,
        load_segmentation: bool = True,
        root: str | None = None,
        split: str = "train",
        max_samples: int = 0,
        max_train_queries: int = 81,
        max_val_queries: int = 300,
        query_text: str = "entity",
        limit_ids: int | None = None,
        num_shards: int = 1,
        shard_index: int = 0,
        max_retries: int = 8,
    ) -> None:
        if root is None:
            raise ValueError("root must point to the published Parquet dataset")
        if limit_ids is not None and not max_samples:
            max_samples = int(limit_ids)
        self.dataset = ADOPDParquetDataset(root, split=split)
        total = min(len(self.dataset), int(max_samples)) if max_samples else len(self.dataset)
        num_shards = max(int(num_shards), 1)
        shard_index = int(shard_index)
        if not 0 <= shard_index < num_shards:
            raise ValueError(f"shard_index={shard_index} is invalid for {num_shards} shards")
        start = shard_index * total // num_shards
        stop = (shard_index + 1) * total // num_shards
        self.indices = tuple(range(start, stop))
        self._transforms = tuple(transforms or ())
        self.training = bool(training)
        self.load_segmentation = bool(load_segmentation)
        self.max_ann_per_img = int(max_ann_per_img)
        self.max_train_queries = int(max_train_queries)
        self.max_val_queries = int(max_val_queries)
        self.query_text = str(query_text)
        self.max_retries = max(int(max_retries), 0) if self.training else 0
        self.repeat_factors = torch.full(
            (len(self.indices),), float(multiplier), dtype=torch.float32
        )
        self.curr_epoch = 0

    def __len__(self) -> int:
        return len(self.indices)

    def set_curr_epoch(self, epoch: int) -> None:
        self.curr_epoch = int(epoch)

    def set_epoch(self, epoch: int) -> None:
        self.set_curr_epoch(epoch)

    def _make_datapoint(self, source_index: int) -> Datapoint:
        sample = self.dataset.sample(source_index)
        if not sample.masks:
            raise DecompressionBombError("sample has no valid entity polygons")
        if len(sample.masks) > self.max_ann_per_img:
            raise DecompressionBombError(
                f"sample has {len(sample.masks)} entities; limit is {self.max_ann_per_img}"
            )
        planes = (
            rasterize_masks(sample.masks, width=sample.width, height=sample.height)
            if self.load_segmentation
            else None
        )
        objects = []
        for object_index, mask in enumerate(sample.masks):
            objects.append(
                Object(
                    bbox=torch.tensor(mask.bbox_xyxy, dtype=torch.float32),
                    area=float(mask.area),
                    object_id=object_index + 1,
                    frame_index=0,
                    segment=(torch.from_numpy(planes[object_index]) if planes is not None else None),
                    is_crowd=False,
                    source="adopd",
                )
            )
        image_id = stable_image_id(sample.sample_id)
        query = FindQueryLoaded(
            query_text=self.query_text,
            image_id=0,
            object_ids_output=list(range(len(objects))),
            is_exhaustive=True,
            query_processing_order=0,
            input_bbox=None,
            input_bbox_label=None,
            input_points=None,
            is_pixel_exhaustive=True,
            inference_metadata=InferenceMetadata(
                coco_image_id=-1 if self.training else image_id,
                original_image_id=-1 if self.training else image_id,
                original_category_id=1,
                original_size=(sample.height, sample.width),
                object_id=-1,
                frame_index=0,
            ),
        )
        image = sample.open_image()
        return Datapoint(
            find_queries=[query],
            images=[
                Image(
                    data=image,
                    objects=objects,
                    size=(sample.height, sample.width),
                    blurring_mask=None,
                )
            ],
            raw_images=[image.copy()],
        )

    def __getitem__(self, index: int) -> Datapoint:
        if index < 0:
            index += len(self.indices)
        if index < 0 or index >= len(self.indices):
            raise IndexError(index)
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            candidate = (index + attempt) % len(self.indices)
            source_index = self.indices[candidate]
            try:
                datapoint = self._make_datapoint(source_index)
                max_queries = self.max_train_queries if self.training else self.max_val_queries
                if len(datapoint.find_queries) > max_queries:
                    raise DecompressionBombError(
                        f"sample has {len(datapoint.find_queries)} queries; limit is {max_queries}"
                    )
                for transform in self._transforms:
                    datapoint = transform(datapoint, epoch=self.curr_epoch)
                if not datapoint.find_queries:
                    raise DecompressionBombError("transforms removed every query")
                return datapoint
            except (DecompressionBombError, OSError, ValueError) as error:
                last_error = error
                if not self.training:
                    raise
        raise RuntimeError(
            f"could not load training index {index} after {self.max_retries + 1} attempts"
        ) from last_error
