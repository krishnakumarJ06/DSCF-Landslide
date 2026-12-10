"""
attention.py

Attention Module
DSCF-LDNet

Implements:

1. Attention Gate
2. Channel Attention
3. Spatial Attention

Paper:
A Dual-Stream Coding Fusion Network for Landslide Mapping
Based on Multisource Remote Sensing Images

"""

from typing import Optional

import torch
import torch.nn as nn

# Attention Gate

class AttentionGate(nn.Module):
    """
    Additive Attention Gate.

    Skip Feature
           │
           ▼

      1x1 Conv

           │

    +  Decoder Feature

           │

        ReLU

           │

       1x1 Conv

           │

      Sigmoid

           │

     Attention Map

           │

Skip × Attention
    """

    def __init__(
        self,
        skip_channels: int,
        gating_channels: int,
        inter_channels: Optional[int] = None,
    ):

        super().__init__()

        if inter_channels is None:

            inter_channels = min(
                skip_channels,
                gating_channels,
            ) // 2

            inter_channels = max(
                inter_channels,
                32,
            )

        self.theta = nn.Sequential(

            nn.Conv2d(
                skip_channels,
                inter_channels,
                kernel_size=1,
                bias=False,
            ),

            nn.BatchNorm2d(
                inter_channels,
            )

        )

        self.phi = nn.Sequential(

            nn.Conv2d(
                gating_channels,
                inter_channels,
                kernel_size=1,
                bias=False,
            ),

            nn.BatchNorm2d(
                inter_channels,
            )

        )

        self.psi = nn.Sequential(

            nn.ReLU(inplace=True),

            nn.Conv2d(
                inter_channels,
                1,
                kernel_size=1,
                bias=True,
            ),

            nn.Sigmoid()

        )

    def forward(
        self,
        skip: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:

        theta_x = self.theta(skip)

        phi_g = self.phi(gate)

        attention = self.psi(
            theta_x + phi_g
        )

        return skip * attention

# Channel Attention

class ChannelAttention(nn.Module):
    """
    Squeeze-and-Excitation style
    channel attention.
    """

    def __init__(
        self,
        channels: int,
        reduction: int = 16,
    ):

        super().__init__()

        hidden = max(
            channels // reduction,
            8,
        )

        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.mlp = nn.Sequential(

            nn.Conv2d(
                channels,
                hidden,
                1,
                bias=False,
            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                hidden,
                channels,
                1,
                bias=False,
            )

        )

        self.activation = nn.Sigmoid()

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        avg = self.mlp(
            self.avg_pool(x)
        )

        maximum = self.mlp(
            self.max_pool(x)
        )

        weight = self.activation(
            avg + maximum
        )

        return x * weight

# Spatial Attention

class SpatialAttention(nn.Module):
    """
    Spatial Attention

    Average Pool

          +

    Max Pool

          ↓

      7x7 Conv

          ↓

      Sigmoid

          ↓

Spatial Weight
    """

    def __init__(
        self,
        kernel_size: int = 7,
    ):

        super().__init__()

        padding = kernel_size // 2

        self.conv = nn.Conv2d(

            2,

            1,

            kernel_size,

            padding=padding,

            bias=False,

        )

        self.activation = nn.Sigmoid()

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        avg = torch.mean(
            x,
            dim=1,
            keepdim=True,
        )

        maximum, _ = torch.max(
            x,
            dim=1,
            keepdim=True,
        )

        feature = torch.cat(
            [
                avg,
                maximum,
            ],
            dim=1,
        )

        weight = self.activation(
            self.conv(feature)
        )

        return x * weight

# CBAM Block (Optional)

class CBAMBlock(nn.Module):
    """
    Convolutional Block Attention Module.

    This is optional and is not used in the
    default DSCF-LDNet forward path.

    It is included for future experimentation.
    """

    def __init__(
        self,
        channels: int,
    ):

        super().__init__()

        self.channel = ChannelAttention(
            channels
        )

        self.spatial = SpatialAttention()

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        x = self.channel(x)

        x = self.spatial(x)

        return x

# Shape Helper

def print_attention_shapes(
    input_tensor: torch.Tensor,
    output_tensor: torch.Tensor,
    module_name: str,
) -> None:
    """
    Print input and output tensor shapes.
    """

    print(f"\n{module_name}")

    print("-" * 60)

    print(f"Input Shape  : {tuple(input_tensor.shape)}")

    print(f"Output Shape : {tuple(output_tensor.shape)}")

# Model Summary

def attention_summary(model: nn.Module) -> None:
    """
    Print model summary.
    """

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\n" + "=" * 70)

    print(model)

    print(f"\nTrainable Parameters : {parameters:,}")

    print("=" * 70)

# Unit Tests

def _test_attention_gate() -> None:

    print("\nTesting AttentionGate")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = AttentionGate(
        skip_channels=512,
        gating_channels=512,
    ).to(device)

    skip = torch.randn(
        2,
        512,
        32,
        32,
        device=device,
    )

    gate = torch.randn(
        2,
        512,
        32,
        32,
        device=device,
    )

    with torch.no_grad():

        output = model(
            skip,
            gate,
        )

    print_attention_shapes(
        skip,
        output,
        "Attention Gate",
    )

    assert output.shape == skip.shape

    print("✓ AttentionGate Passed")

def _test_channel_attention() -> None:

    print("\nTesting ChannelAttention")

    model = ChannelAttention(
        channels=256,
    )

    x = torch.randn(
        2,
        256,
        32,
        32,
    )

    with torch.no_grad():

        y = model(x)

    print_attention_shapes(
        x,
        y,
        "Channel Attention",
    )

    assert y.shape == x.shape

    print("✓ ChannelAttention Passed")

def _test_spatial_attention() -> None:

    print("\nTesting SpatialAttention")

    model = SpatialAttention()

    x = torch.randn(
        2,
        128,
        64,
        64,
    )

    with torch.no_grad():

        y = model(x)

    print_attention_shapes(
        x,
        y,
        "Spatial Attention",
    )

    assert y.shape == x.shape

    print("✓ SpatialAttention Passed")

def _test_cbam() -> None:

    print("\nTesting CBAMBlock")

    model = CBAMBlock(
        channels=256,
    )

    x = torch.randn(
        2,
        256,
        32,
        32,
    )

    with torch.no_grad():

        y = model(x)

    print_attention_shapes(
        x,
        y,
        "CBAM Block",
    )

    assert y.shape == x.shape

    print("✓ CBAM Passed")

# Example Usage

def example_usage() -> None:

    gate = AttentionGate(
        skip_channels=512,
        gating_channels=512,
    )

    skip = torch.randn(
        1,
        512,
        32,
        32,
    )

    decoder = torch.randn(
        1,
        512,
        32,
        32,
    )

    with torch.no_grad():

        output = gate(
            skip,
            decoder,
        )

    print_attention_shapes(
        skip,
        output,
        "Example Attention Gate",
    )

    attention_summary(gate)

# Test Runner

def run_all_tests() -> None:

    print("=" * 70)

    print("Attention Module Test Suite")

    print("=" * 70)

    _test_attention_gate()

    _test_channel_attention()

    _test_spatial_attention()

    _test_cbam()

    print("\nAll attention tests passed successfully.")

# Main

if __name__ == "__main__":

    run_all_tests()

    example_usage()

    print("\nattention.py executed successfully.")

