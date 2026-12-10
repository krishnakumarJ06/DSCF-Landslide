"""
decoder.py

Attention Decoder
DSCF-LDNet

Pipeline

Fusion Feature (512x8x8)
        │
        ▼
 Decoder Block 3
        │
 Skip Feature f3
        ▼
      512

        ▼
 Decoder Block 2
        │
 Skip Feature f2
        ▼
      256

        ▼
 Decoder Block 1
        │
 Skip Feature f1
        ▼
      128

        ▼
Segmentation Head

"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import AttentionGate
from .blocks import ConvBNReLU

# Double Convolution

class DoubleConv(nn.Module):
    """
    Two consecutive 3×3 convolutions.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
    ):

        super().__init__()

        self.block = nn.Sequential(

            ConvBNReLU(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
            ),

            ConvBNReLU(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
            ),

        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        return self.block(x)

# UpSample Block

class UpSampleBlock(nn.Module):
    """
    Bilinear upsampling followed by a 1×1 projection.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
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

        x = F.interpolate(
            x,
            scale_factor=2,
            mode="bilinear",
            align_corners=False,
        )

        return self.project(x)

# Decoder Block

class DecoderBlock(nn.Module):
    """
    Decoder Stage

        Input
          │
     Bilinear Upsample
          │
     1×1 Projection
          │
    Attention Gate
          │
      Skip Feature
          │
      Concatenate
          │
      Double Conv
          │
        Output
    """

    def __init__(
        self,
        decoder_channels: int,
        skip_channels: int,
        output_channels: int,
    ):

        super().__init__()

        self.upsample = UpSampleBlock(
            decoder_channels,
            output_channels,
        )

        self.attention = AttentionGate(
            skip_channels=skip_channels,
            gating_channels=output_channels,
        )

        self.refine = DoubleConv(
            in_channels=output_channels + skip_channels,
            out_channels=output_channels,
        )

    def forward(
        self,
        decoder_feature: torch.Tensor,
        skip_feature: torch.Tensor,
    ) -> torch.Tensor:

        decoder_feature = self.upsample(
            decoder_feature,
        )

        skip_feature = self.attention(
            skip_feature,
            decoder_feature,
        )

        fused = torch.cat(
            [
                decoder_feature,
                skip_feature,
            ],
            dim=1,
        )

        return self.refine(fused)
# Decoder

class Decoder(nn.Module):
    """
    Attention Decoder for DSCF-LDNet.

    Input
    -----
    Fusion Feature
        (B,512,8,8)

    Skip Features
        f3 : (B,1024,16,16)
        f2 : (B,512,32,32)
        f1 : (B,256,64,64)

    Output
    ------
        (B,1,256,256)
    """

    def __init__(
        self,
        fusion_channels: int = 512,
        deep_supervision: bool = False,
    ):

        super().__init__()

        self.deep_supervision = deep_supervision

        # Decoder Stage 3

        self.decoder3 = DecoderBlock(
            decoder_channels=fusion_channels,
            skip_channels=1024,
            output_channels=512,
        )

        # Decoder Stage 2

        self.decoder2 = DecoderBlock(
            decoder_channels=512,
            skip_channels=512,
            output_channels=256,
        )

        # Decoder Stage 1

        self.decoder1 = DecoderBlock(
            decoder_channels=256,
            skip_channels=256,
            output_channels=128,
        )

        # Segmentation Head

        self.segmentation_head = nn.Sequential(

            ConvBNReLU(
                in_channels=128,
                out_channels=64,
                kernel_size=3,
                padding=1,
            ),

            nn.Conv2d(
                in_channels=64,
                out_channels=1,
                kernel_size=1,
            ),

        )

        # Deep Supervision

        if self.deep_supervision:

            self.ds3 = nn.Conv2d(
                512,
                1,
                kernel_size=1,
            )

            self.ds2 = nn.Conv2d(
                256,
                1,
                kernel_size=1,
            )

            self.ds1 = nn.Conv2d(
                128,
                1,
                kernel_size=1,
            )

    # Freeze / Unfreeze

    def freeze(self):

        for parameter in self.parameters():

            parameter.requires_grad = False

    def unfreeze(self):

        for parameter in self.parameters():

            parameter.requires_grad = True

    # Utility

    @staticmethod
    def output_channels():

        return 128

    def extra_repr(self):

        return (
            f"deep_supervision={self.deep_supervision}"
        )
    # Forward

    def forward(
        self,
        fusion_feature: torch.Tensor,
        f3: torch.Tensor,
        f2: torch.Tensor,
        f1: torch.Tensor,
    ):
        """
        Forward pass.

        Parameters
        ----------
        fusion_feature : Tensor
            Shape (B,512,8,8)

        f3 : Tensor
            Shape (B,1024,16,16)

        f2 : Tensor
            Shape (B,512,32,32)

        f1 : Tensor
            Shape (B,256,64,64)

        Returns
        -------
        prediction : Tensor

            Shape (B,1,256,256)

        If deep supervision is enabled:

            (
                prediction,
                ds3,
                ds2,
                ds1,
            )
        """

        # Decoder Stage 3

        x3 = self.decoder3(
            fusion_feature,
            f3,
        )

        # Decoder Stage 2

        x2 = self.decoder2(
            x3,
            f2,
        )

        # Decoder Stage 1

        x1 = self.decoder1(
            x2,
            f1,
        )

        # Segmentation Head

        prediction = self.segmentation_head(
            x1,
        )

        prediction = F.interpolate(
            prediction,
            scale_factor=2,
            mode="bilinear",
            align_corners=False,
        )

        prediction = F.interpolate(
            prediction,
            scale_factor=2,
            mode="bilinear",
            align_corners=False,
        )

        # Deep Supervision

        if self.deep_supervision:

            ds3 = self.ds3(
                x3,
            )

            ds2 = self.ds2(
                x2,
            )

            ds1 = self.ds1(
                x1,
            )

            ds3 = F.interpolate(
                ds3,
                size=prediction.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

            ds2 = F.interpolate(
                ds2,
                size=prediction.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

            ds1 = F.interpolate(
                ds1,
                size=prediction.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

            return (
                prediction,
                ds3,
                ds2,
                ds1,
            )

        return prediction
    # Decoder Information

    @staticmethod
    def output_resolution():
        """
        Final output resolution.
        """

        return (
            256,
            256,
        )

    def get_decoder_info(self):
        """
        Returns decoder configuration.
        """

        return {

            "Fusion Channels": 512,

            "Output Channels": self.output_channels(),

            "Output Resolution": self.output_resolution(),

            "Deep Supervision": self.deep_supervision,

        }

    def __repr__(self):

        info = self.get_decoder_info()

        return (
            "Decoder("
            f"fusion_channels={info['Fusion Channels']}, "
            f"output_channels={info['Output Channels']}, "
            f"deep_supervision={self.deep_supervision})"
        )
# Shape Helper

def print_decoder_shapes(
    prediction: torch.Tensor,
):

    print("\nDecoder Output")

    print("-" * 60)

    print(
        f"Prediction : {tuple(prediction.shape)}"
    )
# Unit Test

def _test_decoder():

    print("\nTesting Decoder")

    device = torch.device(

        "cuda"

        if torch.cuda.is_available()

        else "cpu"

    )

    model = Decoder(

        fusion_channels=512,

        deep_supervision=False,

    ).to(device)

    fusion = torch.randn(

        2,

        512,

        8,

        8,

        device=device,

    )

    f3 = torch.randn(

        2,

        1024,

        16,

        16,

        device=device,

    )

    f2 = torch.randn(

        2,

        512,

        32,

        32,

        device=device,

    )

    f1 = torch.randn(

        2,

        256,

        64,

        64,

        device=device,

    )

    with torch.no_grad():

        prediction = model(

            fusion,

            f3,

            f2,

            f1,

        )

    if isinstance(

        prediction,

        tuple,

    ):

        prediction = prediction[0]

    print_decoder_shapes(

        prediction,

    )

    assert prediction.shape == (

        2,

        1,

        256,

        256,

    )

    print("\nDecoder Test Passed")
# Example Usage

def example_usage():

    print("\nExample Usage")

    device = torch.device(

        "cuda"

        if torch.cuda.is_available()

        else "cpu"

    )

    model = Decoder().to(device)

    fusion = torch.randn(

        1,

        512,

        8,

        8,

        device=device,

    )

    f3 = torch.randn(

        1,

        1024,

        16,

        16,

        device=device,

    )

    f2 = torch.randn(

        1,

        512,

        32,

        32,

        device=device,

    )

    f1 = torch.randn(

        1,

        256,

        64,

        64,

        device=device,

    )

    with torch.no_grad():

        prediction = model(

            fusion,

            f3,

            f2,

            f1,

        )

    if isinstance(

        prediction,

        tuple,

    ):

        prediction = prediction[0]

    print_decoder_shapes(

        prediction,

    )

# Main

if __name__ == "__main__":

    print("=" * 70)

    print("Decoder")

    print("=" * 70)

    _test_decoder()

    example_usage()

    print("\ndecoder.py executed successfully.")
    