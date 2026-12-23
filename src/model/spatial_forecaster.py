"""
Spatial Condition Predictor (pre-test): forecasts the weather of the target
frames from the raw weather grid of the context days.

    (B, L days, G, G, C)
      -> DayEncoder, the same CNN on every day        (B, L, d_model)
      -> + learned day position, temporal model over the L days (Mamba or Transformer)
      -> head on [last day, mean over the days]       (B, n_predict, C)

The CNN keeps a coarse map (pooled_size x pooled_size) before the day
embedding instead of a global average: the target is the weather of the
central cells, so the model has to know where things are on the grid.

With target="map" the head gives the weather map of the target frames,
(B, n_predict, G, G, C), as a correction of the mean map of the context days:
the large-scale pattern (relief, coasts) stays in the context, the head only
has to learn how every cell departs from it in every target frame.

Shapes: B batch, L context days, G grid side, C weather variables.
"""

import math

import torch
import torch.nn as nn
from mamba_ssm import Mamba


class DayEncoder(nn.Module):
    """(N, C, G, G) -> (N, d_model): stride-2 conv stages, adaptive pooling, linear."""

    def __init__(self,
                 in_channels: int,
                 channels: list,
                 pooled_size: int,
                 d_model: int):
        super().__init__()
        layers = []
        previous = in_channels
        for width in channels:
            layers += [nn.Conv2d(previous,
                                 width,
                                 kernel_size=3,
                                 stride=2,
                                 padding=1),
                       nn.GroupNorm(math.gcd(8, width),
                                    width),
                       nn.GELU()]
            previous = width
        self.convs = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(pooled_size)
        self.project = nn.Linear(previous * pooled_size * pooled_size,
                                 d_model)

    def forward(self,
                x: torch.Tensor) -> torch.Tensor:
        return self.project(self.pool(self.convs(x)).flatten(1))


class MambaBlock(nn.Module):
    """Pre-norm residual Mamba block over the days: (B, L, d_model) -> (B, L, d_model)."""

    def __init__(self,
                 d_model: int,
                 d_state: int,
                 d_conv: int,
                 expand: int,
                 dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mamba = Mamba(d_model=d_model,
                           d_state=d_state,
                           d_conv=d_conv,
                           expand=expand)
        self.dropout = nn.Dropout(dropout)

    def forward(self,
                x: torch.Tensor) -> torch.Tensor:
        return x + self.dropout(self.mamba(self.norm(x)))


def temporal_model(temporal: str,
                   d_model: int,
                   n_layers: int,
                   n_heads: int,
                   d_state: int,
                   d_conv: int,
                   expand: int,
                   dropout: float) -> nn.Module:
    """The model over the days: n_layers Mamba blocks, or a pre-norm Transformer encoder."""
    if temporal == "mamba":
        return nn.Sequential(*[MambaBlock(d_model,
                                          d_state,
                                          d_conv,
                                          expand,
                                          dropout) for _ in range(n_layers)])
    if temporal == "transformer":
        layer = nn.TransformerEncoderLayer(d_model,
                                           n_heads,
                                           dim_feedforward=4 * d_model,
                                           dropout=dropout,
                                           activation="gelu",
                                           batch_first=True,
                                           norm_first=True)
        return nn.TransformerEncoder(layer,
                                     n_layers,
                                     enable_nested_tensor=False)
    raise ValueError(f"temporal={temporal!r} unknown, values: mamba, transformer")


class SpatialForecaster(nn.Module):
    """
    (B, n_days, G, G, n_channels) raw weather grid ->
        target="series"  (B, n_predict, n_channels) frame forecast of the central cells
        target="map"     (B, n_predict, G, G, n_channels) map forecast, grid_size = G fixed
    """

    def __init__(self,
                 n_channels: int,
                 n_days: int,
                 n_predict: int,
                 encoder_channels: list,
                 pooled_size: int,
                 d_model: int,
                 temporal: str,
                 n_layers: int,
                 n_heads: int,
                 d_state: int,
                 d_conv: int,
                 expand: int,
                 dropout: float,
                 target: str = "series",
                 grid_size: int = 0):
        super().__init__()
        if target not in ("series", "map"):
            raise ValueError(f"target={target!r} unknown, values: series, map")
        if target == "map" and grid_size < 1:
            raise ValueError("target=map needs the grid_size of the raw series")
        self.n_channels = n_channels
        self.n_predict = n_predict
        self.target = target
        self.grid_size = grid_size
        self.encoder = DayEncoder(n_channels,
                                  encoder_channels,
                                  pooled_size,
                                  d_model)
        self.day_position = nn.Parameter(torch.randn(1, n_days, d_model) * 0.02)
        self.temporal = temporal_model(temporal,
                                       d_model,
                                       n_layers,
                                       n_heads,
                                       d_state,
                                       d_conv,
                                       expand,
                                       dropout)
        self.norm = nn.LayerNorm(d_model)
        outputs = n_predict * n_channels
        if target == "map":
            outputs *= grid_size * grid_size
        self.head = nn.Sequential(nn.Linear(2 * d_model,
                                            d_model),
                                  nn.GELU(),
                                  nn.Dropout(dropout),
                                  nn.Linear(d_model,
                                            outputs))

    def forward(self,
                grid: torch.Tensor) -> torch.Tensor:
        batch, days, height, width, channels = grid.shape
        x = grid.permute(0, 1, 4, 2, 3).reshape(batch * days, channels, height, width)
        x = self.encoder(x).reshape(batch, days, -1) + self.day_position[:, :days]
        x = self.norm(self.temporal(x))
        summary = torch.cat([x[:, -1], x.mean(dim=1)],
                            dim=-1)
        if self.target == "map":
            if (height, width) != (self.grid_size, self.grid_size):
                raise ValueError(f"grid of {height}x{width} cells, the map head was built for "
                                 f"{self.grid_size}x{self.grid_size}")
            change = self.head(summary).reshape(batch,
                                                self.n_predict,
                                                height,
                                                width,
                                                channels)
            # correction of the mean map of the context days, the same for every target frame
            return grid.mean(dim=1, keepdim=True) + change
        return self.head(summary).reshape(batch, self.n_predict, self.n_channels)


def spatial_arch(cfg,
                 n_days: int,
                 grid_size: int = 0) -> dict:
    """
    The architecture of cfg.spatial_condition, as stored in the checkpoints.
    grid_size (the side of the raw series) is needed by target=map only.
    """
    spatial = cfg.spatial_condition
    target = str(spatial.target)
    return {"n_channels": int(cfg.condition.n_channels),
            "n_days": int(n_days),
            "n_predict": int(cfg.condition.n_predict),
            "encoder_channels": [int(c) for c in spatial.encoder_channels],
            "pooled_size": int(spatial.pooled_size),
            "d_model": int(spatial.d_model),
            "temporal": str(spatial.temporal),
            "n_layers": int(spatial.n_layers),
            "n_heads": int(spatial.n_heads),
            "d_state": int(spatial.d_state),
            "d_conv": int(spatial.d_conv),
            "expand": int(spatial.expand),
            "dropout": float(spatial.dropout),
            "target": target,
            "grid_size": int(grid_size) if target == "map" else 0}


def build_spatial_forecaster(arch: dict) -> SpatialForecaster:
    return SpatialForecaster(**arch)
