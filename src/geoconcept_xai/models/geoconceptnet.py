"""Compact, untrained GeoConceptNet architecture for 13-band EuroSAT-MS."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class GeoConceptNetConfig:
    """Shape and capacity settings for the fixed 13x64x64 input contract."""

    input_channels: int = 13
    num_classes: int = 10
    embedding_dim: int = 64
    attention_heads: int = 4
    transformer_depth: int = 2
    dropout: float = 0.1
    spectral_channels: int = 16
    spatial_widths: tuple[int, int, int, int] = (16, 32, 64, 96)

    def __post_init__(self) -> None:
        if self.input_channels != 13:
            raise ValueError("GeoConceptNet requires all 13 input bands")
        if self.num_classes != 10:
            raise ValueError("GeoConceptNet requires the ten EuroSAT-MS classes")
        if self.embedding_dim <= 0 or self.attention_heads <= 0:
            raise ValueError("Embedding dimension and attention heads must be positive")
        if self.embedding_dim % self.attention_heads:
            raise ValueError("embedding_dim must be divisible by attention_heads")
        if self.transformer_depth < 1:
            raise ValueError("transformer_depth must be at least one")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.spectral_channels <= 0:
            raise ValueError("spectral_channels must be positive")
        if len(self.spatial_widths) != 4 or any(
            width <= 0 for width in self.spatial_widths
        ):
            raise ValueError("spatial_widths must contain four positive widths")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON- and weights-only-checkpoint-compatible configuration."""
        return {
            "input_channels": self.input_channels,
            "num_classes": self.num_classes,
            "embedding_dim": self.embedding_dim,
            "attention_heads": self.attention_heads,
            "transformer_depth": self.transformer_depth,
            "dropout": self.dropout,
            "spectral_channels": self.spectral_channels,
            "spatial_widths": list(self.spatial_widths),
        }

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> GeoConceptNetConfig:
        """Build a validated configuration from a plain mapping."""
        expected = {
            "input_channels",
            "num_classes",
            "embedding_dim",
            "attention_heads",
            "transformer_depth",
            "dropout",
            "spectral_channels",
            "spatial_widths",
        }
        if set(values) != expected:
            raise ValueError(
                f"Configuration fields must be exactly {sorted(expected)}"
            )
        return cls(
            input_channels=int(values["input_channels"]),
            num_classes=int(values["num_classes"]),
            embedding_dim=int(values["embedding_dim"]),
            attention_heads=int(values["attention_heads"]),
            transformer_depth=int(values["transformer_depth"]),
            dropout=float(values["dropout"]),
            spectral_channels=int(values["spectral_channels"]),
            spatial_widths=tuple(int(width) for width in values["spatial_widths"]),
        )


@dataclass(frozen=True)
class GeoConceptNetOutput:
    """Classifier outputs; intermediate tensors are populated on request only."""

    logits: torch.Tensor
    probabilities: torch.Tensor
    features: dict[str, torch.Tensor] | None = None


class SpectralBranch(nn.Module):
    """Per-pixel 1D spectral CNN with normalized, learned band attention."""

    def __init__(
        self,
        spectral_channels: int,
        embedding_dim: int,
    ) -> None:
        super().__init__()
        self.spectral_channels = spectral_channels
        self.encoder = nn.Sequential(
            nn.Conv1d(1, spectral_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(spectral_channels),
            nn.GELU(),
            nn.Conv1d(
                spectral_channels,
                spectral_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm1d(spectral_channels),
            nn.GELU(),
        )
        self.band_score = nn.Conv1d(spectral_channels, 1, kernel_size=1)
        self.embedding_projection = nn.Conv2d(
            spectral_channels * 13, embedding_dim, kernel_size=1, bias=False
        )

    def forward(
        self,
        inputs: torch.Tensor,
        grid_size: tuple[int, int],
        return_features: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        batch, bands, height, width = inputs.shape
        pixel_spectra = inputs.permute(0, 2, 3, 1).reshape(
            batch * height * width, 1, bands
        )
        band_features = self.encoder(pixel_spectra)
        band_attention = torch.softmax(self.band_score(band_features), dim=-1)
        attended_features = band_features * band_attention

        attended_map = attended_features.reshape(
            batch,
            height,
            width,
            self.spectral_channels,
            bands,
        ).permute(0, 3, 4, 1, 2)
        attended_map = attended_map.reshape(
            batch, self.spectral_channels * bands, height, width
        )
        aligned_band_features = F.adaptive_avg_pool2d(attended_map, grid_size)
        embeddings = self.embedding_projection(aligned_band_features)

        if not return_features:
            return embeddings, None, None

        grid_height, grid_width = grid_size
        feature_grid = aligned_band_features.reshape(
            batch,
            self.spectral_channels,
            bands,
            grid_height,
            grid_width,
        )
        attention_map = band_attention.squeeze(1).reshape(
            batch, height, width, bands
        ).permute(0, 3, 1, 2)
        attention_grid = F.adaptive_avg_pool2d(attention_map, grid_size)
        return embeddings, feature_grid, attention_grid


class ResidualBlock(nn.Module):
    """Two-convolution ResNet basic block with an optional projection shortcut."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.activation = nn.ReLU(inplace=True)
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, kernel_size=1, stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(inputs)
        outputs = self.activation(self.bn1(self.conv1(inputs)))
        outputs = self.bn2(self.conv2(outputs))
        return self.activation(outputs + residual)


class SpatialAttention(nn.Module):
    """CBAM-style spatial attention from channel-average and channel-max maps."""

    def __init__(self) -> None:
        super().__init__()
        self.score = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        average = inputs.mean(dim=1, keepdim=True)
        maximum = inputs.amax(dim=1, keepdim=True)
        attention = torch.sigmoid(self.score(torch.cat((average, maximum), dim=1)))
        return inputs * attention, attention


class SpatialBranch(nn.Module):
    """Lightweight ResNet-18-inspired encoder retaining a 16x16 feature map."""

    def __init__(self, widths: tuple[int, int, int, int]) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(13, widths[0], kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.ReLU(inplace=True),
        )
        stage_strides = (1, 2, 2, 1)
        stages: list[nn.Module] = []
        in_channels = widths[0]
        for width, stride in zip(widths, stage_strides):
            stages.append(
                nn.Sequential(
                    ResidualBlock(in_channels, width, stride=stride),
                    ResidualBlock(width, width),
                )
            )
            in_channels = width
        self.stages = nn.Sequential(*stages)
        self.spatial_attention = SpatialAttention()
        self.output_channels = widths[-1]

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.stages(self.stem(inputs))
        return self.spatial_attention(features)


class GatedCrossAttentionFusion(nn.Module):
    """Bidirectional token attention with a feature-wise learned fusion gate."""

    def __init__(
        self,
        embedding_dim: int,
        attention_heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.spectral_queries_spatial = nn.MultiheadAttention(
            embedding_dim,
            attention_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.spatial_queries_spectral = nn.MultiheadAttention(
            embedding_dim,
            attention_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.gate = nn.Linear(embedding_dim * 2, embedding_dim)
        self.normalization = nn.LayerNorm(embedding_dim)

    def forward(
        self,
        spectral_tokens: torch.Tensor,
        spatial_tokens: torch.Tensor,
        return_attention: bool,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        spectral_context, spectral_attention = self.spectral_queries_spatial(
            spectral_tokens,
            spatial_tokens,
            spatial_tokens,
            need_weights=return_attention,
            average_attn_weights=False,
        )
        spatial_context, spatial_attention = self.spatial_queries_spectral(
            spatial_tokens,
            spectral_tokens,
            spectral_tokens,
            need_weights=return_attention,
            average_attn_weights=False,
        )
        gate = torch.sigmoid(
            self.gate(torch.cat((spectral_tokens, spatial_tokens), dim=-1))
        )
        fused = self.normalization(
            spectral_tokens
            + spatial_tokens
            + gate * spectral_context
            + (1.0 - gate) * spatial_context
        )
        return fused, gate, spectral_attention, spatial_attention


class GeoConceptNet(nn.Module):
    """Untrained spectral-spatial classifier; attention is not an explanation."""

    token_grid_size = (16, 16)

    def __init__(self, config: GeoConceptNetConfig | None = None) -> None:
        super().__init__()
        self.config = config or GeoConceptNetConfig()
        self.spectral_branch = SpectralBranch(
            self.config.spectral_channels,
            self.config.embedding_dim,
        )
        self.spatial_branch = SpatialBranch(self.config.spatial_widths)
        self.spatial_projection = nn.Conv2d(
            self.spatial_branch.output_channels,
            self.config.embedding_dim,
            kernel_size=1,
            bias=False,
        )
        self.fusion = GatedCrossAttentionFusion(
            self.config.embedding_dim,
            self.config.attention_heads,
            self.config.dropout,
        )
        token_count = self.token_grid_size[0] * self.token_grid_size[1]
        self.position_embedding = nn.Parameter(
            torch.empty(1, token_count, self.config.embedding_dim)
        )
        nn.init.trunc_normal_(self.position_embedding, std=0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.config.embedding_dim,
            nhead=self.config.attention_heads,
            dim_feedforward=self.config.embedding_dim * 4,
            dropout=self.config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=self.config.transformer_depth,
            norm=nn.LayerNorm(self.config.embedding_dim),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(self.config.dropout),
            nn.Linear(self.config.embedding_dim, self.config.num_classes),
        )

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        return_features: bool = False,
    ) -> GeoConceptNetOutput:
        if inputs.ndim != 4 or tuple(inputs.shape[1:]) != (13, 64, 64):
            raise ValueError(
                f"Expected input shape (N, 13, 64, 64), got {tuple(inputs.shape)}"
            )
        if inputs.shape[0] < 1:
            raise ValueError("Input batch must contain at least one sample")
        if inputs.dtype != torch.float32:
            raise ValueError(f"Expected float32 input, got {inputs.dtype}")

        spatial_features, spatial_attention = self.spatial_branch(inputs)
        grid_size = tuple(spatial_features.shape[-2:])
        if grid_size != self.token_grid_size:
            raise RuntimeError(
                f"Spatial encoder produced {grid_size}, expected {self.token_grid_size}"
            )

        spectral_map, spectral_features, band_attention = self.spectral_branch(
            inputs,
            grid_size,
            return_features,
        )
        spatial_map = self.spatial_projection(spatial_features)
        spectral_tokens = spectral_map.flatten(2).transpose(1, 2)
        spatial_tokens = spatial_map.flatten(2).transpose(1, 2)

        fused_tokens, fusion_gate, spectral_attention, spatial_cross_attention = (
            self.fusion(spectral_tokens, spatial_tokens, return_features)
        )
        positioned_tokens = fused_tokens + self.position_embedding
        spatial_tokens_out = self.transformer(positioned_tokens)
        pooled = spatial_tokens_out.mean(dim=1)
        logits = self.classifier(pooled)
        probabilities = torch.softmax(logits, dim=-1)

        features = None
        if return_features:
            if (
                spectral_features is None
                or band_attention is None
                or spectral_attention is None
                or spatial_cross_attention is None
            ):
                raise RuntimeError("Requested intermediate features were not produced")
            features = {
                "spectral_features": spectral_features,
                "spectral_embeddings": spectral_tokens,
                "band_attention": band_attention,
                "spatial_features": spatial_features,
                "spatial_attention": spatial_attention,
                "aligned_spatial_tokens": spatial_tokens,
                "fusion_gate": fusion_gate,
                "fusion_attention_spectral_queries_spatial": spectral_attention,
                "fusion_attention_spatial_queries_spectral": spatial_cross_attention,
                "fused_tokens": fused_tokens,
                "spatial_tokens": spatial_tokens_out,
            }
        return GeoConceptNetOutput(logits, probabilities, features)

    def model_config(self) -> dict[str, Any]:
        """Return the configuration needed to reconstruct this model."""
        return self.config.to_dict()


def count_trainable_parameters(model: nn.Module) -> int:
    """Count parameters that receive gradients."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def parameter_count_by_module(model: nn.Module) -> dict[str, int]:
    """Report trainable parameter counts by top-level architecture component."""
    counts: dict[str, int] = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        component = name.split(".", maxsplit=1)[0]
        counts[component] = counts.get(component, 0) + parameter.numel()
    return counts


def save_geoconceptnet_checkpoint(
    model: GeoConceptNet,
    checkpoint_path: Path | str,
) -> None:
    """Atomically save architecture weights and the validated model config."""
    path = Path(checkpoint_path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb",
        dir=path.parent,
        prefix=path.name + ".",
        suffix=".tmp",
        delete=False,
    ) as stream:
        temporary_path = Path(stream.name)
    try:
        torch.save(
            {
                "model_name": "GeoConceptNet",
                "model_config": model.model_config(),
                "model_state_dict": model.state_dict(),
            },
            temporary_path,
        )
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def load_geoconceptnet_checkpoint(
    checkpoint_path: Path | str,
) -> tuple[GeoConceptNet, dict[str, Any]]:
    """Load a local weights-only checkpoint and restore evaluation mode."""
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must contain a dictionary")
    if checkpoint.get("model_name") != "GeoConceptNet":
        raise ValueError("Checkpoint does not contain GeoConceptNet")
    if not isinstance(checkpoint.get("model_config"), dict):
        raise ValueError("Checkpoint is missing a model configuration")
    config = GeoConceptNetConfig.from_dict(checkpoint["model_config"])
    model = GeoConceptNet(config)
    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError("Checkpoint is missing a model state dictionary")
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model, checkpoint
