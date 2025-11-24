"""
Attention U-Net Implementation

This module implements the Attention U-Net architecture which adds attention gates
to the standard U-Net, enabling the model to focus on relevant features while
suppressing irrelevant ones for improved segmentation accuracy.
"""

import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .unet import UNet, UNetConfig

logger = logging.getLogger(__name__)


class AttentionGate(nn.Module):
    """
    Attention Gate module for Attention U-Net.

    The attention gate learns to suppress irrelevant regions in the feature maps
    while highlighting salient features for better segmentation.
    """

    def __init__(
        self,
        F_g: int,  # Number of feature maps (gating signal) from previous layer
        F_l: int,  # Number of feature maps (lower connection) from the encoder
        F_int: int,  # Number of feature maps (intermediate) in attention gate
    ) -> None:
        super().__init__()

        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int),
        )

        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int),
        )

        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            g: Gating signal from decoder
            x: Feature maps from encoder (skip connection)
        Returns:
            Attended feature maps
        """
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)

        return x * psi


class AttentionUp(nn.Module):
    """Upscaling block with attention gate for Attention U-Net."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        bilinear: bool = True,
        normalization: str = "batch",
        activation: str = "relu",
    ) -> None:
        super().__init__()

        # Attention gate parameters
        F_g = out_channels  # From upsampled features
        F_l = out_channels  # From skip connection
        F_int = out_channels // 2

        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            # For bilinear, we need to match the channel dimensions
            self.conv = nn.Sequential(
                nn.Conv2d(out_channels * 2, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
        else:
            self.up = nn.ConvTranspose2d(
                in_channels // 2, in_channels // 2, kernel_size=2, stride=2
            )
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )

        self.attention = AttentionGate(F_g, F_l, F_int)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)

        # Input is CHW
        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2])

        # Apply attention to skip connection
        x2_attended = self.attention(x1, x2)

        x = torch.cat([x2_attended, x1], dim=1)
        return self.conv(x)


class AttentionUNet(UNet):
    """
    Attention U-Net implementation with attention gates.

    This architecture improves upon the standard U-Net by incorporating attention
    mechanisms that help the model focus on relevant features while suppressing
    irrelevant regions, leading to better segmentation performance.
    """

    def __init__(
        self,
        n_channels: int = 3,
        n_classes: int = 2,
        base_channels: int = 64,
        depth: int = 4,
        bilinear: bool = True,
        normalization: str = "batch",
        activation: str = "relu",
        use_checkpointing: bool = False,
    ) -> None:
        # Initialize with UNet's __init__ but override upsampling
        config = UNetConfig(
            n_channels=n_channels,
            n_classes=n_classes,
            base_channels=base_channels,
            depth=depth,
            bilinear=bilinear,
            normalization=normalization,
            activation=activation,
            use_checkpointing=use_checkpointing,
        )

        # Call parent init without initializing decoder (we'll override it)
        super().__init__(config)

        # Override the decoder with attention-enabled upsampling
        factor = 2 if bilinear else 1
        in_channels = base_channels * (2 ** depth) // factor

        self.ups = nn.ModuleList()
        self.up_convs = nn.ModuleList()

        for i in range(depth):
            up_in_channels = in_channels * 2
            up_out_channels = in_channels // 2

            # Use AttentionUp instead of regular Up
            self.ups.append(
                AttentionUp(up_in_channels, up_out_channels, bilinear, normalization, activation)
            )

            # For attention U-Net, we don't need separate up_convs since attention is built in
            in_channels = up_out_channels

        logger.info(
            f"Initialized Attention U-Net: {n_channels}→{n_classes} channels, "
            f"depth={depth}, base_channels={base_channels}, bilinear={bilinear}"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with attention gates."""
        # Encoder (same as regular U-Net)
        x1 = self._forward_block(self.inc, x)
        skip_connections = [x1]

        for down in self.downs:
            x1 = self._forward_block(down, x1)
            skip_connections.append(x1)

        # Bottleneck
        x_encoded = self._forward_block(self.down4, x1)

        # Decoder with attention
        x = x_encoded
        for up, skip in zip(reversed(self.ups), reversed(skip_connections)):
            x = self._forward_block(up, x, skip)

        # Output
        logits = self.outc(x)
        return logits
