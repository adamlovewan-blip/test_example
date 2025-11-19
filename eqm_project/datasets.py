"""Dataset builders for EqM experiments."""

from __future__ import annotations

from typing import Dict

from .config import DatasetConfig, PreprocessingConfig


def build_base_dataset(image_size: int = 512) -> DatasetConfig:
    """Return the default MS-COCO configuration used in stage one."""

    preprocessing = PreprocessingConfig(image_size=image_size)
    return DatasetConfig(
        name="MS-COCO",
        split="2017-train",
        preprocessing=preprocessing,
        extra_modalities=("text",),
    )


def build_multimodal_dataset(image_size: int = 512) -> DatasetConfig:
    """Return dataset with depth/edge annotations for multimodal composition."""

    preprocessing = PreprocessingConfig(
        image_size=image_size,
        extra_condition="depth-or-edge",
    )
    return DatasetConfig(
        name="MS-COCO + Depth/Edges",
        split="2017-train",
        preprocessing=preprocessing,
        extra_modalities=("text", "depth", "edges"),
    )


def describe_dataset_catalog() -> Dict[str, DatasetConfig]:
    """Return a quick lookup for all dataset configurations."""

    return {
        "base": build_base_dataset(),
        "hires": build_base_dataset(image_size=256),
        "multimodal": build_multimodal_dataset(),
    }
