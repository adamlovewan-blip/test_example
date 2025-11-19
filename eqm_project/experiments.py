"""Experiment builders for EqM project."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from .config import (
    MultiModalConstraint,
    MultiModalExperiment,
    OptimizerConfig,
    StopCriterion,
)


@dataclass
class EfficiencyExperiment:
    """Store inference optimizer/stop settings."""

    name: str
    optimizer: OptimizerConfig
    stop: StopCriterion
    metrics: List[str]

    def describe(self) -> str:
        return (
            f"{self.name}: {self.optimizer.describe()} | stop: {self.stop.describe()} | "
            f"metrics: {', '.join(self.metrics)}"
        )


def build_optimizer_suite(max_steps: int = 1000) -> Dict[str, OptimizerConfig]:
    return {
        "A-SGD": OptimizerConfig(name="SGD", step_size=1 / max_steps, adaptive=False, max_steps=max_steps),
        "B-NAG": OptimizerConfig(name="NAG-GD", step_size=1 / max_steps, adaptive=False, max_steps=max_steps),
        "C-Adam": OptimizerConfig(name="Adam", step_size=None, adaptive=True, max_steps=max_steps),
    }


def build_stop_criteria() -> Dict[str, StopCriterion]:
    return {
        "EqM": StopCriterion(name="EqM", gradient_threshold=1e-3),
        "ACS": StopCriterion(name="ACS", gradient_threshold=1e-3, clip_threshold=0.3, interval=50),
    }


def build_efficiency_experiments() -> List[EfficiencyExperiment]:
    optimizers = build_optimizer_suite()
    stops = build_stop_criteria()
    experiments = [
        EfficiencyExperiment(
            name="Baseline-A",
            optimizer=optimizers["A-SGD"],
            stop=stops["EqM"],
            metrics=["FID", "NFE", "SampleQuality"],
        ),
        EfficiencyExperiment(
            name="Baseline-B",
            optimizer=optimizers["B-NAG"],
            stop=stops["EqM"],
            metrics=["FID", "NFE", "SampleQuality"],
        ),
        EfficiencyExperiment(
            name="Adaptive-C",
            optimizer=optimizers["C-Adam"],
            stop=stops["EqM"],
            metrics=["FID", "NFE", "SampleQuality"],
        ),
        EfficiencyExperiment(
            name="ACS",
            optimizer=optimizers["C-Adam"],
            stop=stops["ACS"],
            metrics=["FID", "NFE-Distribution", "CLIP-Sim"],
        ),
    ]
    return experiments


def build_multimodal_experiments() -> List[MultiModalExperiment]:
    experiments = []
    weights = [0.5, 1.0, 2.0]
    for weight in weights:
        experiments.append(
            MultiModalExperiment(
                name=f"dual-text-w{weight}",
                constraints=[
                    MultiModalConstraint(label="Text-A", weight=1.0),
                    MultiModalConstraint(label="Text-B", weight=weight),
                ],
            )
        )

    for weight in [1.0, 5.0, 10.0]:
        experiments.append(
            MultiModalExperiment(
                name=f"text-depth-w{weight}",
                constraints=[
                    MultiModalConstraint(label="Text", weight=1.0),
                    MultiModalConstraint(label="Depth", weight=weight),
                ],
            )
        )

    return experiments
