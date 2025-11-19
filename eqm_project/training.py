"""Training stage definitions for EqM experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from .config import DatasetConfig, TrainingConfig


@dataclass
class TrainingStage:
    """A concrete experiment stage composed of dataset+training config."""

    name: str
    dataset: DatasetConfig
    config: TrainingConfig

    def describe(self) -> str:
        return f"Stage {self.name}: {self.dataset.describe()} | {self.config.describe()}"


def build_stage_one(dataset: DatasetConfig) -> List[TrainingStage]:
    """Return EqM-Base and EqM-Cond stages."""

    stages = [
        TrainingStage(
            name="EqM-Base",
            dataset=dataset,
            config=TrainingConfig(steps=500_000, batch_size=128),
        ),
        TrainingStage(
            name="EqM-Cond",
            dataset=dataset,
            config=TrainingConfig(
                steps=1_000_000,
                batch_size=128,
                learning_rate=5e-5,
                lr_schedule="cosine-warmup",
            ),
        ),
    ]
    return stages


def describe_training_schedule(dataset: DatasetConfig) -> Dict[str, TrainingStage]:
    stages = build_stage_one(dataset)
    return {stage.name: stage for stage in stages}
