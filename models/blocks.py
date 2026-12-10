"""
blocks.py

Reusable Building Blocks for DSCF-LDNet

Paper:
A Dual-Stream Coding Fusion Network for Landslide Mapping
Based on Multisource Remote Sensing Images
IEEE TGRS 2025

This file contains only reusable neural network blocks.

Framework : PyTorch

"""

from typing import Optional

import torch
import torch.nn as nn

# Weight Initialization

def initialize_weights(module: nn.Module) -> None:
    """
    Initialize all network weights.

    Conv2D
        Kaiming Normal

    BatchNorm
        weight = 1
        bias = 0

    Linear
        Xavier Uniform
    """

    for m in module.modules():

        if isinstance(m, nn.Conv2d):

            nn.init.kaiming_normal_(
                m.weight,
                mode="fan_out",
                nonlinearity="relu"
            )

            if m.bias is not None:

                nn.init.zeros_(m.bias)

        elif isinstance(m, nn.BatchNorm2d):

            nn.init.ones_(m.weight)

            nn.init.zeros_(m.bias)

        elif isinstance(m, nn.Linear):

            nn.init.xavier_uniform_(m.weight)

            if m.bias is not None:

                nn.init.zeros_(m.bias)

# Activation Factory

def get_activation(name: str = "relu") -> nn.Module:
    """
    Returns activation layer.

    Supported

    relu

    leakyrelu

    gelu

    silu

    elu
    """

    name = name.lower()

    if name == "relu":

        return nn.ReLU(inplace=True)

    elif name == "leakyrelu":

        return nn.LeakyReLU(
            0.01,
            inplace=True
        )

    elif name == "gelu":

        return nn.GELU()

    elif name == "silu":

        return nn.SiLU(inplace=True)

    elif name == "elu":

        return nn.ELU(inplace=True)

    raise ValueError(
        f"Unsupported activation : {name}"
    )

# Conv -> BN -> ReLU

class ConvBNReLU(nn.Module):
    """
    Standard convolution block.

    Conv

        ↓

    BatchNorm

        ↓

    ReLU
    """

    def __init__(

        self,

        in_channels: int,

        out_channels: int,

        kernel_size: int = 3,

        stride: int = 1,

        padding: Optional[int] = None,

        dilation: int = 1,

        groups: int = 1,

        bias: bool = False,

        activation: str = "relu"

    ):

        super().__init__()

        if padding is None:

            padding = (
                (kernel_size - 1) // 2
            ) * dilation

        self.block = nn.Sequential(

            nn.Conv2d(

                in_channels,

                out_channels,

                kernel_size,

                stride,

                padding,

                dilation,

                groups,

                bias

            ),

            nn.BatchNorm2d(

                out_channels

            ),

            get_activation(

                activation

            )

        )

        initialize_weights(self)

    def forward(

        self,

        x: torch.Tensor

    ) -> torch.Tensor:

        return self.block(x)

# Conv -> BN

class ConvBN(nn.Module):
    """
    Convolution + BatchNorm

    Used as the last layer
    inside residual blocks.
    """

    def __init__(

        self,

        in_channels: int,

        out_channels: int,

        kernel_size: int = 3,

        stride: int = 1,

        padding: Optional[int] = None,

        dilation: int = 1,

        groups: int = 1,

        bias: bool = False

    ):

        super().__init__()

        if padding is None:

            padding = (
                (kernel_size - 1) // 2
            ) * dilation

        self.block = nn.Sequential(

            nn.Conv2d(

                in_channels,

                out_channels,

                kernel_size,

                stride,

                padding,

                dilation,

                groups,

                bias

            ),

            nn.BatchNorm2d(

                out_channels

            )

        )

        initialize_weights(self)

    def forward(

        self,

        x: torch.Tensor

    ) -> torch.Tensor:

        return self.block(x)

# Parameter Counter

def count_parameters(
    model: nn.Module
) -> int:
    """
    Count trainable parameters.
    """

    return sum(

        p.numel()

        for p in model.parameters()

        if p.requires_grad

    )

# FLOP Helper (Placeholder)

def model_summary(model: nn.Module) -> None:
    """
    Print basic model information.
    """

    print("=" * 70)

    print(model)

    print()

    print(
        "Trainable Parameters :",
        f"{count_parameters(model):,}"
    )

    print("=" * 70)
# Basic Residual Block
# Used in Sequential Encoder (MSRNet)

class BasicResBlock(nn.Module):
    """
    Basic Residual Block

    Architecture

        Input
          │
          ▼
      3x3 Conv
          │
         BN
          │
        ReLU
          │
      3x3 Conv
          │
         BN
          │
      Residual Add
          │
        ReLU

    Used in the Sequential Encoder (MSRNet).
    """

    expansion = 1

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        activation: str = "relu",
    ) -> None:

        super().__init__()

        # Main Branch

        self.conv1 = ConvBNReLU(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=stride,
            activation=activation,
        )

        self.conv2 = ConvBN(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=1,
        )

        # Shortcut

        if stride != 1 or in_channels != out_channels:

            self.shortcut = ConvBN(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1,
                stride=stride,
                padding=0,
            )

        else:

            self.shortcut = nn.Identity()

        self.activation = get_activation(activation)

        initialize_weights(self)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        identity = self.shortcut(x)

        out = self.conv1(x)

        out = self.conv2(out)

        out += identity

        out = self.activation(out)

        return out

# Basic Residual Stage Builder

def make_basic_layer(
    in_channels: int,
    out_channels: int,
    blocks: int,
    stride: int = 1,
    activation: str = "relu",
) -> nn.Sequential:
    """
    Build one stage consisting of multiple BasicResBlocks.

    Parameters
    ----------
    in_channels : int
        Number of input channels.

    out_channels : int
        Number of output channels.

    blocks : int
        Number of residual blocks.

    stride : int
        Stride of the first block.

    activation : str
        Activation function.
    """

    layers = []

    # First block (may downsample)

    layers.append(

        BasicResBlock(
            in_channels=in_channels,
            out_channels=out_channels,
            stride=stride,
            activation=activation,
        )

    )

    # Remaining blocks

    for _ in range(1, blocks):

        layers.append(

            BasicResBlock(
                in_channels=out_channels,
                out_channels=out_channels,
                stride=1,
                activation=activation,
            )

        )

    return nn.Sequential(*layers)

# Quick Test

def _test_basic_block() -> None:

    print("\nTesting BasicResBlock")

    x = torch.randn(2, 64, 128, 128)

    model = BasicResBlock(
        in_channels=64,
        out_channels=64,
    )

    y = model(x)

    print(f"Input Shape  : {tuple(x.shape)}")
    print(f"Output Shape : {tuple(y.shape)}")
    print(f"Parameters   : {count_parameters(model):,}")

    assert y.shape == x.shape

    print("✓ BasicResBlock Passed")

def _test_basic_downsample() -> None:

    print("\nTesting Downsampling")

    x = torch.randn(2, 64, 128, 128)

    model = BasicResBlock(
        in_channels=64,
        out_channels=128,
        stride=2,
    )

    y = model(x)

    print(f"Input Shape  : {tuple(x.shape)}")
    print(f"Output Shape : {tuple(y.shape)}")

    assert y.shape == (2, 128, 64, 64)

    print("✓ Downsampling Passed")

# Bottleneck Residual Block
# Used in Spatial Encoder

class BottleneckResBlock(nn.Module):
    """
    Bottleneck Residual Block

    Architecture

        Input
          │
          ▼
      1×1 Conv
          │
         BN
          │
        ReLU
          │
      3×3 Conv
          │
         BN
          │
        ReLU
          │
      1×1 Conv
          │
         BN
          │
      Residual Add
          │
        ReLU

    Expansion = 4
    """

    expansion = 4

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        activation: str = "relu",
    ) -> None:

        super().__init__()

        width = out_channels

        # Main Branch

        self.conv1 = ConvBNReLU(
            in_channels=in_channels,
            out_channels=width,
            kernel_size=1,
            stride=1,
            padding=0,
            activation=activation,
        )

        self.conv2 = ConvBNReLU(
            in_channels=width,
            out_channels=width,
            kernel_size=3,
            stride=stride,
            activation=activation,
        )

        self.conv3 = ConvBN(
            in_channels=width,
            out_channels=width * self.expansion,
            kernel_size=1,
            stride=1,
            padding=0,
        )

        # Shortcut

        if stride != 1 or in_channels != width * self.expansion:

            self.shortcut = ConvBN(
                in_channels=in_channels,
                out_channels=width * self.expansion,
                kernel_size=1,
                stride=stride,
                padding=0,
            )

        else:

            self.shortcut = nn.Identity()

        self.activation = get_activation(activation)

        initialize_weights(self)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        identity = self.shortcut(x)

        out = self.conv1(x)

        out = self.conv2(out)

        out = self.conv3(out)

        out += identity

        out = self.activation(out)

        return out

# Bottleneck Stage Builder

def make_bottleneck_layer(
    in_channels: int,
    out_channels: int,
    blocks: int,
    stride: int = 1,
    activation: str = "relu",
) -> nn.Sequential:
    """
    Build one bottleneck stage.

    Parameters
    ----------
    in_channels : int
        Input feature channels.

    out_channels : int
        Bottleneck width.

    blocks : int
        Number of BottleneckResBlocks.

    stride : int
        Downsampling stride for the first block.

    activation : str
        Activation function.
    """

    layers = []

    layers.append(

        BottleneckResBlock(
            in_channels=in_channels,
            out_channels=out_channels,
            stride=stride,
            activation=activation,
        )

    )

    current_channels = out_channels * BottleneckResBlock.expansion

    for _ in range(1, blocks):

        layers.append(

            BottleneckResBlock(
                in_channels=current_channels,
                out_channels=out_channels,
                stride=1,
                activation=activation,
            )

        )

    return nn.Sequential(*layers)

# Quick Test

def _test_bottleneck() -> None:

    print("\nTesting BottleneckResBlock")

    x = torch.randn(2, 64, 128, 128)

    model = BottleneckResBlock(
        in_channels=64,
        out_channels=64,
    )

    y = model(x)

    print(f"Input Shape  : {tuple(x.shape)}")
    print(f"Output Shape : {tuple(y.shape)}")
    print(f"Parameters   : {count_parameters(model):,}")

    assert y.shape == (2, 256, 128, 128)

    print("✓ BottleneckResBlock Passed")

def _test_bottleneck_downsample() -> None:

    print("\nTesting Bottleneck Downsampling")

    x = torch.randn(2, 256, 64, 64)

    model = BottleneckResBlock(
        in_channels=256,
        out_channels=128,
        stride=2,
    )

    y = model(x)

    print(f"Input Shape  : {tuple(x.shape)}")
    print(f"Output Shape : {tuple(y.shape)}")

    assert y.shape == (2, 512, 32, 32)

    print("✓ Bottleneck Downsampling Passed")

# Complete Block Test Suite

def run_all_tests() -> None:
    """
    Run all block tests.

    This function validates the correctness of the
    reusable building blocks before they are used
    inside the full DSCF-LDNet architecture.
    """

    print("\n" + "=" * 70)
    print("Running blocks.py Test Suite")
    print("=" * 70)

    _test_basic_block()

    _test_basic_downsample()

    _test_bottleneck()

    _test_bottleneck_downsample()

    print("\n" + "=" * 70)
    print("All Tests Passed Successfully")
    print("=" * 70)

# Model Information

def print_model_info(model: nn.Module) -> None:
    """
    Print useful information about a model.

    Parameters
    ----------
    model : nn.Module
        PyTorch model.
    """

    print("\n" + "=" * 70)

    print("Model Summary")

    print("=" * 70)

    print(model)

    print()

    total_params = count_parameters(model)

    print(f"Trainable Parameters : {total_params:,}")

    total_memory = total_params * 4 / (1024 ** 2)

    print(f"Estimated Parameter Memory : {total_memory:.2f} MB")

    print("=" * 70)

# Example Usage

def example_usage() -> None:
    """
    Demonstrate the usage of each block.
    """

    print("\nExample Usage")

    # ConvBNReLU

    conv = ConvBNReLU(3, 32)

    x = torch.randn(1, 3, 256, 256)

    y = conv(x)

    print(f"ConvBNReLU Output : {tuple(y.shape)}")

    # Basic Block

    basic = BasicResBlock(
        in_channels=64,
        out_channels=64,
    )

    x = torch.randn(1, 64, 128, 128)

    y = basic(x)

    print(f"BasicResBlock Output : {tuple(y.shape)}")

    # Bottleneck Block

    bottle = BottleneckResBlock(
        in_channels=64,
        out_channels=64,
    )

    x = torch.randn(1, 64, 128, 128)

    y = bottle(x)

    print(f"Bottleneck Output : {tuple(y.shape)}")

    print_model_info(bottle)

# Main

if __name__ == "__main__":

    print("\n")

    print("=" * 70)
    print("DSCF-LDNet Building Blocks")
    print("=" * 70)

    run_all_tests()

    example_usage()

    print("\nblocks.py executed successfully.")

    