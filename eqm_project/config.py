"""Dataclasses that capture the experiment specification from the prompt."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence


@dataclass
class PreprocessingConfig:
    """Image and condition preprocessing options."""

    image_size: int
    crop_method: str = "center_crop"
    text_encoder: str = "CLIP-ViT-L/14"
    extra_condition: Optional[str] = None

    def describe(self) -> str:
        return (
            f"Images resized to {self.image_size} with {self.crop_method}. "
            f"Text encoded via {self.text_encoder}."
            + (f" Extra condition: {self.extra_condition}." if self.extra_condition else "")
        )


@dataclass
class DatasetConfig:
    """High level dataset definition."""

    name: str
    split: str
    preprocessing: PreprocessingConfig
    extra_modalities: Sequence[str] = ()

    def describe(self) -> str:
        modalities = ", ".join(self.extra_modalities) if self.extra_modalities else "none"
        return f"Dataset {self.name} ({self.split}) with extra modalities: {modalities}."


@dataclass
class ModelConfig:
    """Configuration of the EqM gradient model."""

    base_arch: str = "U-Net"
    depth: int = 4
    base_channels: int = 128
    attention: str = "cross-attention"
    conditioning: Sequence[str] = ("text",)

    def describe(self) -> str:
        cond = ", ".join(self.conditioning)
        return (
            f"{self.base_arch} depth {self.depth} with {self.base_channels} base channels "
            f"using {self.attention} blocks conditioned on {cond}."
        )


@dataclass
class TrainingConfig:
    """Training loop parameters."""

    steps: int
    batch_size: int
    loss: str = "EqM"
    learning_rate: float = 1e-4
    lr_schedule: str = "cosine"
    optimizer: str = "AdamW"
    weight_decay: float = 0.01
    sigma_schedule: Optional[str] = "paper-default"

    def describe(self) -> str:
        return (
            f"Train {self.steps} steps with batch {self.batch_size} using {self.optimizer} "
            f"(lr={self.learning_rate}, schedule={self.lr_schedule})."
        )


@dataclass
class OptimizerConfig:
    """Optimizer comparison setup for inference experiments."""

    name: str
    step_size: Optional[float]
    adaptive: bool
    max_steps: int

    def describe(self) -> str:
        step = self.step_size if self.step_size is not None else "auto"
        return (
            f"{self.name} optimizer with step={step} (adaptive={self.adaptive}) up to {self.max_steps} steps"
        )


@dataclass
class StopCriterion:
    """Stopping rule for sampling."""

    name: str
    gradient_threshold: float
    clip_threshold: Optional[float] = None
    interval: Optional[int] = None

    def describe(self) -> str:
        base = f"Stop when ||f(x)||<{self.gradient_threshold}"
        if self.clip_threshold is not None:
            base += (
                f" and CLIP similarity>{self.clip_threshold} evaluated every {self.interval} steps"
            )
        return base


@dataclass
class MultiModalConstraint:
    """Represents a gradient constraint."""

    label: str
    weight: float


@dataclass
class MultiModalExperiment:
    """Combination of multiple constraints."""

    name: str
    constraints: List[MultiModalConstraint] = field(default_factory=list)
    baseline: str = "SD/LDM CFG"

    def describe(self) -> str:
        return (
            f"Experiment {self.name} combining: "
            + ", ".join(f"{c.label} (w={c.weight})" for c in self.constraints)
            + f" compared with {self.baseline}."
        )
