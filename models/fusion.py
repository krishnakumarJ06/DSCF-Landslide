"""
fusion.py

Feature Fusion Module
DSCF-LDNet

This module fuses:

1. Spatial Encoder Features
2. Sequential LSTM Features

Pipeline

Spatial Feature
        │
1×1 Projection
        │
512 Channels
        │
        ├──────────────┐
        │              │
        ▼              ▼
 Spatial       LSTM Projection
 Feature             │
                     ▼
              Broadcast to H×W
                     │
                     ▼
             Element-wise Add
                     │
             Residual Refinement
                     │
              Fused Feature Map

"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ConvBNReLU

# Spatial Projection

class SpatialProjection(nn.Module):
    """
    Projects encoder features to a fixed fusion dimension.

    Example:
        2048 -> 512
    """

    def __init__(
        self,
        in_channels: int = 2048,
        out_channels: int = 512,
    ):

        super().__init__()

        self.project = ConvBNReLU(
            in_channels,
            out_channels,
            kernel_size=1,
            padding=0,
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        return self.project(x)

# Context Projection

class ContextProjection(nn.Module):
    """
    Converts the global LSTM feature vector into a feature map
    compatible with the spatial branch.
    """

    def __init__(
        self,
        input_dim: int = 512,
        output_dim: int = 512,
    ):

        super().__init__()

        self.fc = nn.Sequential(

            nn.Linear(
                input_dim,
                output_dim,
            ),

            nn.ReLU(inplace=True),

            nn.Linear(
                output_dim,
                output_dim,
            ),

        )

    def forward(
        self,
        x: torch.Tensor,
        spatial_size: Tuple[int, int],
    ) -> torch.Tensor:

        """
        Parameters
        ----------
        x : (B,512)

        spatial_size :
            (height,width)

        Returns
        -------
        (B,512,H,W)
        """

        x = self.fc(x)

        x = x.unsqueeze(-1).unsqueeze(-1)

        h, w = spatial_size

        x = x.expand(-1, -1, h, w)

        return x

# Residual Fusion Block

class ResidualFusionBlock(nn.Module):
    """
    Residual refinement after feature fusion.

          Input
            │
        Conv 3×3
            │
        Conv 3×3
            │
           Add
            │
         ReLU
    """

    def __init__(
        self,
        channels: int = 512,
    ):

        super().__init__()

        self.conv1 = ConvBNReLU(
            channels,
            channels,
            kernel_size=3,
            padding=1,
        )

        self.conv2 = nn.Sequential(

            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),

            nn.BatchNorm2d(
                channels,
            ),

        )

        self.activation = nn.ReLU(inplace=True)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        identity = x

        out = self.conv1(x)

        out = self.conv2(out)

        out = out + identity

        out = self.activation(out)

        return out

# Feature Fusion

class FeatureFusion(nn.Module):
    """
    Dual-stream feature fusion.

    Inputs
    ------
    spatial_feature : (B,2048,H,W)
        Feature map from Spatial Encoder

    lstm_feature : (B,512)
        Global context vector from LSTM Branch

    Outputs
    -------
    fused_feature : (B,512,H,W)

    Pipeline
    --------
    Spatial Feature
            │
      SpatialProjection
            │
            ▼
       (B,512,H,W)

            +

      ContextProjection
            │
            ▼
       (B,512,H,W)

            │
            ▼
    Residual Refinement

            │
            ▼
      Output Feature
    """

    def __init__(
        self,
        spatial_channels: int = 2048,
        lstm_channels: int = 512,
        fusion_channels: int = 512,
        dropout: float = 0.10,
    ):

        super().__init__()

        self.spatial_projection = SpatialProjection(
            in_channels=spatial_channels,
            out_channels=fusion_channels,
        )

        self.context_projection = ContextProjection(
            input_dim=lstm_channels,
            output_dim=fusion_channels,
        )

        self.dropout = nn.Dropout2d(
            p=dropout,
        )

        self.refinement = ResidualFusionBlock(
            channels=fusion_channels,
        )

    def forward(
        self,
        spatial_feature: torch.Tensor,
        lstm_feature: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        spatial_feature
            Shape:
                (B,2048,H,W)

        lstm_feature
            Shape:
                (B,512)

        Returns
        -------
        Tensor
            Shape:
                (B,512,H,W)
        """

        if spatial_feature.ndim != 4:
            raise ValueError(
                "spatial_feature must be a 4D tensor "
                "(B,C,H,W)."
            )

        if lstm_feature.ndim != 2:
            raise ValueError(
                "lstm_feature must be a 2D tensor "
                "(B,C)."
            )

        if spatial_feature.size(0) != lstm_feature.size(0):
            raise ValueError(
                "Batch sizes do not match."
            )

        _, _, height, width = spatial_feature.shape

        # Spatial branch

        spatial = self.spatial_projection(
            spatial_feature,
        )

        # Sequential branch

        context = self.context_projection(
            lstm_feature,
            (height, width),
        )

        # Residual Fusion

        fused = spatial + context

        fused = self.dropout(
            fused,
        )

        fused = self.refinement(
            fused,
        )

        return fused

    @staticmethod
    def output_channels() -> int:
        """
        Returns the number of output channels.
        """

        return 512

    def extra_repr(self) -> str:

        return (
            f"fusion_channels={self.output_channels()}"
        )
# Self Attention Refinement (Optional)

class SelfAttentionRefinement(nn.Module):
    """
    Lightweight Multi-Head Self Attention.

    This module is optional and is disabled by default.
    It can be enabled later for experimentation.
    """

    def __init__(
        self,
        channels: int = 512,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):

        super().__init__()

        if channels % num_heads != 0:
            raise ValueError(
                "channels must be divisible by num_heads."
            )

        self.channels = channels
        self.num_heads = num_heads

        self.norm = nn.LayerNorm(channels)

        self.attention = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B,C,H,W)

        Returns
        -------
        (B,C,H,W)
        """

        b, c, h, w = x.shape

        identity = x

        sequence = (
            x.flatten(2)
             .transpose(1, 2)
        )                       # (B,HW,C)

        sequence = self.norm(sequence)

        attended, _ = self.attention(
            sequence,
            sequence,
            sequence,
            need_weights=False,
        )

        attended = self.dropout(attended)

        attended = (
            attended
            .transpose(1, 2)
            .reshape(b, c, h, w)
        )

        return attended + identity

# Shape Helper

def print_fusion_shapes(
    spatial: torch.Tensor,
    lstm: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """
    Prints tensor shapes.
    """

    print("\nFusion Module")

    print("-" * 60)

    print(
        f"Spatial Feature : {tuple(spatial.shape)}"
    )

    print(
        f"LSTM Feature    : {tuple(lstm.shape)}"
    )

    print(
        f"Output Feature  : {tuple(output.shape)}"
    )

# Model Summary

def fusion_summary(
    model: nn.Module,
) -> None:
    """
    Prints model architecture and parameter count.
    """

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\n" + "=" * 70)

    print(model)

    print(
        f"\nTrainable Parameters : {parameters:,}"
    )

    print("=" * 70)

# Unit Tests

def _test_spatial_projection() -> None:

    print("\nTesting SpatialProjection")

    model = SpatialProjection(
        in_channels=2048,
        out_channels=512,
    )

    x = torch.randn(
        2,
        2048,
        8,
        8,
    )

    with torch.no_grad():

        y = model(x)

    assert y.shape == (
        2,
        512,
        8,
        8,
    )

    print("✓ SpatialProjection Passed")

def _test_context_projection() -> None:

    print("\nTesting ContextProjection")

    model = ContextProjection(
        input_dim=512,
        output_dim=512,
    )

    x = torch.randn(
        2,
        512,
    )

    with torch.no_grad():

        y = model(
            x,
            (8, 8),
        )

    assert y.shape == (
        2,
        512,
        8,
        8,
    )

    print("✓ ContextProjection Passed")

def _test_residual_fusion() -> None:

    print("\nTesting ResidualFusionBlock")

    model = ResidualFusionBlock(
        channels=512,
    )

    x = torch.randn(
        2,
        512,
        8,
        8,
    )

    with torch.no_grad():

        y = model(x)

    assert y.shape == x.shape

    print("✓ ResidualFusionBlock Passed")

def _test_feature_fusion() -> None:

    print("\nTesting FeatureFusion")

    model = FeatureFusion()

    spatial = torch.randn(
        2,
        2048,
        8,
        8,
    )

    lstm = torch.randn(
        2,
        512,
    )

    with torch.no_grad():

        output = model(
            spatial,
            lstm,
        )

    print_fusion_shapes(
        spatial,
        lstm,
        output,
    )

    assert output.shape == (
        2,
        512,
        8,
        8,
    )

    print("✓ FeatureFusion Passed")

def _test_self_attention() -> None:

    print("\nTesting SelfAttentionRefinement")

    model = SelfAttentionRefinement(
        channels=512,
        num_heads=8,
    )

    x = torch.randn(
        2,
        512,
        8,
        8,
    )

    with torch.no_grad():

        y = model(x)

    assert y.shape == x.shape

    print("✓ SelfAttentionRefinement Passed")

# Example Usage

def example_usage() -> None:

    model = FeatureFusion()

    spatial = torch.randn(
        1,
        2048,
        8,
        8,
    )

    lstm = torch.randn(
        1,
        512,
    )

    with torch.no_grad():

        output = model(
            spatial,
            lstm,
        )

    print_fusion_shapes(
        spatial,
        lstm,
        output,
    )

    fusion_summary(model)

# Test Runner

def run_all_tests() -> None:

    print("=" * 70)
    print("Fusion Module Test Suite")
    print("=" * 70)

    _test_spatial_projection()

    _test_context_projection()

    _test_residual_fusion()

    _test_feature_fusion()

    _test_self_attention()

    print("\nAll Fusion tests passed successfully.")

# Main

if __name__ == "__main__":

    run_all_tests()

    example_usage()

    print("\nfusion.py executed successfully.")

