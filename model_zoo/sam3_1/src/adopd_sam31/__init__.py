# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

"""SAM3.1 adapters for the published ADOPD dataset."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .dataset import ADOPDParquetSam3Dataset

__all__ = ["ADOPDParquetSam3Dataset"]


def __getattr__(name: str):
    if name == "ADOPDParquetSam3Dataset":
        from .dataset import ADOPDParquetSam3Dataset

        return ADOPDParquetSam3Dataset
    raise AttributeError(name)
