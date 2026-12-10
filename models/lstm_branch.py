"""
lstm_branch.py

Sequential Encoder (MSRNet + LSTM)

Paper:
A Dual-Stream Coding Fusion Network for Landslide Mapping
Based on Multisource Remote Sensing Images

This module extracts sequential contextual information from spatial
feature maps using a CNN followed by a multi-layer LSTM.

"""

from typing import Tuple

import torch
import torch.nn as nn

from .blocks import (
    ConvBNReLU,
    BasicResBlock,
    make_basic_layer,
)

# Sequential Encoder

class LSTMBranch(nn.Module):
    """
    Sequential Encoder

    Architecture

        Input
          │
          ▼

      Initial Conv

          │

      Stage 1

          │

      Stage 2

          │

      Stage 3

          │

      Stage 4

          │

      Flatten Spatial Features

          │

      3-Layer LSTM

          │

      Fully Connected Projection

    Returns
    -------
    CNN feature map
    LSTM feature vector
    """

    def __init__(
        self,
        in_channels: int = 4,
        base_channels: int = 64,
        hidden_size: int = 512,
        lstm_layers: int = 3,
        dropout: float = 0.3,
    ) -> None:

        super().__init__()

        self.hidden_size = hidden_size
        self.lstm_layers = lstm_layers

        # Initial Convolution

        self.stem = ConvBNReLU(
            in_channels=in_channels,
            out_channels=base_channels,
            kernel_size=7,
            stride=2,
            padding=3,
        )

        self.pool = nn.MaxPool2d(
            kernel_size=3,
            stride=2,
            padding=1,
        )

        # Basic Residual Stages

        self.stage1 = make_basic_layer(
            in_channels=64,
            out_channels=64,
            blocks=2,
            stride=1,
        )

        self.stage2 = make_basic_layer(
            in_channels=64,
            out_channels=128,
            blocks=2,
            stride=2,
        )

        self.stage3 = make_basic_layer(
            in_channels=128,
            out_channels=256,
            blocks=2,
            stride=2,
        )

        self.stage4 = make_basic_layer(
            in_channels=256,
            out_channels=512,
            blocks=2,
            stride=2,
        )

        # Global Average Pooling

        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Three-layer LSTM

        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout,
        )

        # Output Projection

        self.projection = nn.Sequential(

            nn.Linear(
                hidden_size,
                1024,
            ),

            nn.ReLU(inplace=True),

            nn.Dropout(dropout),

            nn.Linear(
                1024,
                hidden_size,
            )

        )

    @property
    def output_channels(self) -> int:
        """
        Output feature dimension.
        """

        return self.hidden_size

    def freeze(self) -> None:
        """
        Freeze branch parameters.
        """

        for parameter in self.parameters():
            parameter.requires_grad = False

    def unfreeze(self) -> None:
        """
        Unfreeze branch parameters.
        """

        for parameter in self.parameters():
            parameter.requires_grad = True
# Forward

    def forward(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Parameters
        ----------
        x : Tensor
            Shape (B, 4, H, W)

        Returns
        -------
        cnn_features : Tensor
            Shape (B, 512, H', W')

        lstm_features : Tensor
            Shape (B, hidden_size)
        """

        # CNN Feature Extraction

        x = self.stem(x)

        x = self.pool(x)

        x = self.stage1(x)

        x = self.stage2(x)

        x = self.stage3(x)

        cnn_features = self.stage4(x)

        # Convert Feature Map to Sequence
        #
        # (B,C,H,W)
        #      ↓
        # (B,H,W,C)
        #      ↓
        # (B,H×W,C)

        sequence = cnn_features.flatten(2)

        sequence = sequence.transpose(1, 2)

        # LSTM

        _, (hidden_state, _) = self.lstm(sequence)

        # Last layer hidden state

        features = hidden_state[-1]

        # Projection

        features = self.projection(features)

        return cnn_features, features

# Shape Helper

def print_shapes(
    cnn_feature: torch.Tensor,
    lstm_feature: torch.Tensor,
) -> None:

    print("\nSequential Encoder Output")

    print("-" * 60)

    print(f"CNN Feature  : {tuple(cnn_feature.shape)}")

    print(f"LSTM Feature : {tuple(lstm_feature.shape)}")

# Test

def _test_lstm_branch() -> None:

    print("\nTesting LSTMBranch")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = LSTMBranch().to(device)

    x = torch.randn(
        2,
        4,
        256,
        256,
        device=device,
    )

    with torch.no_grad():

        cnn_feature, lstm_feature = model(x)

    print_shapes(
        cnn_feature,
        lstm_feature,
    )

    assert cnn_feature.shape == (
        2,
        512,
        8,
        8,
    )

    assert lstm_feature.shape == (
        2,
        512,
    )

    print("\nOutput Dimension")

    print(model.output_channels)

    print("\n✓ LSTMBranch Passed")

# Example

def example_usage() -> None:

    model = LSTMBranch()

    x = torch.randn(
        1,
        4,
        256,
        256,
    )

    with torch.no_grad():

        cnn_feature, lstm_feature = model(x)

    print_shapes(
        cnn_feature,
        lstm_feature,
    )

# Main

if __name__ == "__main__":

    print("=" * 70)

    print("Sequential Encoder")

    print("=" * 70)

    _test_lstm_branch()

    example_usage()

    print("\nlstm_branch.py executed successfully.")
