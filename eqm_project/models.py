"""Model architecture utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from .config import ModelConfig


@dataclass
class BlockSpec:
    """Represents an individual block configuration for clarity."""

    name: str
    channels: int
    with_attention: bool


class EqMUNet:
    """Lightweight description of the U-Net style gradient network."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.blocks = self._build_blocks()

    def _build_blocks(self) -> Dict[str, BlockSpec]:
        blocks: Dict[str, BlockSpec] = {}
        channels = self.config.base_channels
        for stage in range(self.config.depth):
            name = f"down_{stage}"
            blocks[name] = BlockSpec(
                name=name,
                channels=channels,
                with_attention=True,
            )
            channels *= 2
        blocks["bottleneck"] = BlockSpec(
            name="bottleneck",
            channels=channels,
            with_attention=True,
        )
        return blocks

    def summary(self) -> str:
        lines = ["EqM U-Net specification:"]
        lines.append(self.config.describe())
        for block in self.blocks.values():
            attn = "cross-attn" if block.with_attention else ""
            lines.append(f" - {block.name}: {block.channels}ch {attn}")
        return "\n".join(lines)


def build_default_model() -> EqMUNet:
    """Construct the canonical EqM conditional model."""

    return EqMUNet(ModelConfig())
