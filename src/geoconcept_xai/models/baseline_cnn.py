"""Conventional CNN baseline for 13-band, 64x64 EuroSAT-MS samples."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn


class ConvStage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs)


class EuroSATCNNBaseline(nn.Module):
    """Three-stage lightweight CNN baseline returning unnormalized class logits."""

    def __init__(
        self,
        input_channels: int = 13,
        num_classes: int = 10,
        channels: tuple[int, int, int] = (8, 16, 32),
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        if input_channels != 13:
            raise ValueError("EuroSAT-MS baseline requires all 13 input channels")
        if num_classes != 10:
            raise ValueError("EuroSAT-MS baseline expects ten output classes")
        if len(channels) != 3 or any(channel <= 0 for channel in channels):
            raise ValueError("channels must contain three positive widths")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.input_channels = input_channels
        self.num_classes = num_classes
        self.channels = channels
        self.dropout_probability = dropout
        stages = []
        in_channels = input_channels
        for out_channels in channels:
            stages.append(ConvStage(in_channels, out_channels))
            in_channels = out_channels
        self.features = nn.Sequential(*stages)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(channels[-1], num_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 4 or inputs.shape[1:] != (13, 64, 64):
            raise ValueError(
                f"Expected input shape (N, 13, 64, 64), got {tuple(inputs.shape)}"
            )
        return self.classifier(self.features(inputs))

    def model_config(self) -> dict[str, Any]:
        return {
            "input_channels": self.input_channels,
            "num_classes": self.num_classes,
            "channels": list(self.channels),
            "dropout": self.dropout_probability,
        }


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def load_baseline_checkpoint(
    checkpoint_path: Path | str,
) -> tuple[EuroSATCNNBaseline, dict[str, Any]]:
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    if checkpoint.get("model_name") != "EuroSATCNNBaseline":
        raise ValueError("Checkpoint does not contain a EuroSATCNNBaseline")
    model = EuroSATCNNBaseline(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, checkpoint
