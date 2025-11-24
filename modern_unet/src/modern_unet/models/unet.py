"""
Modern U-Net Implementation with Type Hints and Advanced Features

This module provides a comprehensive U-Net implementation featuring:
- Full type hints for better IDE support and documentation
- Modern PyTorch patterns and best practices
- Configurable architecture parameters
- Memory-efficient design with optional checkpointing
- Support for multiple normalization strategies
"""

import logging
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class ConvBlock(nn.Module):
    """Enhanced convolution block with configurable normalization and activation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        padding: int = 1,
        stride: int = 1,
        bias: bool = False,
        normalization: str = "batch",
        activation: str = "relu",
    ) -> None:
        super().__init__()

        # Configure normalization
        if normalization == "batch":
            norm_layer = nn.BatchNorm2d(out_channels)
        elif normalization == "instance":
            norm_layer = nn.InstanceNorm2d(out_channels)
        elif normalization == "group":
            norm_layer = nn.GroupNorm(8, out_channels)  # 8 groups as default
        elif normalization is None or normalization == "none":
            norm_layer = nn.Identity()
        else:
            raise ValueError(f"Unknown normalization: {normalization}")

        # Configure activation
        if activation == "relu":
            act_layer = nn.ReLU(inplace=True)
        elif activation == "leaky_relu":
            act_layer = nn.LeakyReLU(0.1, inplace=True)
        elif activation == "mish":
            act_layer = nn.Mish()
        elif activation == "silu":
            act_layer = nn.SiLU()
        elif activation is None or activation == "none":
            act_layer = nn.Identity()
        else:
            raise ValueError(f"Unknown activation: {activation}")

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=padding,
            stride=stride,
            bias=bias,
        )
        self.norm = norm_layer
        self.act = act_layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class DoubleConv(nn.Module):
    """Two convolution blocks in sequence - standard U-Net building block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        normalization: str = "batch",
        activation: str = "relu",
    ) -> None:
        super().__init__()
        self.double_conv = nn.Sequential(
            ConvBlock(
                in_channels,
                out_channels,
                normalization=normalization,
                activation=activation,
            ),
            ConvBlock(
                out_channels,
                out_channels,
                normalization=normalization,
                activation=activation,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)


class Down(nn.Module):
    """Downscaling with maxpool then double conv."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        normalization: str = "batch",
        activation: str = "relu",
    ) -> None:
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels, normalization, activation),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upscaling then double conv."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        bilinear: bool = True,
        normalization: str = "batch",
        activation: str = "relu",
    ) -> None:
        super().__init__()

        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, normalization, activation)
        else:
            self.up = nn.ConvTranspose2d(
                in_channels // 2, in_channels // 2, kernel_size=2, stride=2
            )
            self.conv = DoubleConv(in_channels, out_channels, normalization, activation)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        # Input is CHW
        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2])

        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    """Final output convolution."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNetConfig:
    """Configuration class for U-Net architecture parameters."""

    def __init__(
        self,
        n_channels: int = 3,
        n_classes: int = 2,
        base_channels: int = 64,
        depth: int = 4,
        bilinear: bool = True,
        normalization: str = "batch",
        activation: str = "relu",
        dropout: float = 0.0,
        use_checkpointing: bool = False,
    ) -> None:
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.base_channels = base_channels
        self.depth = depth
        self.bilinear = bilinear
        self.normalization = normalization
        self.activation = activation
        self.dropout = dropout
        self.use_checkpointing = use_checkpointing


class UNet(nn.Module):
    """
    Modern U-Net implementation with configurable architecture and advanced features.

    This implementation includes:
    - Configurable depth and channel scaling
    - Multiple normalization and activation options
    - Optional gradient checkpointing for memory efficiency
    - Full type hints and modern PyTorch patterns
    """

    def __init__(self, config: Optional[UNetConfig] = None, **kwargs) -> None:
        super().__init__()

        if config is None:
            config = UNetConfig(**kwargs)

        self.config = config
        self.n_channels = config.n_channels
        self.n_classes = config.n_classes
        self.use_checkpointing = config.use_checkpointing

        # Calculate channel scaling
        factor = 2 if config.bilinear else 1

        # Encoder (Contracting Path)
        self.inc = DoubleConv(
            config.n_channels,
            config.base_channels,
            config.normalization,
            config.activation,
        )

        # Dynamically create encoder layers
        self.downs = nn.ModuleList()
        in_channels = config.base_channels
        for i in range(config.depth):
            out_channels = in_channels * 2
            self.downs.append(
                Down(in_channels, out_channels, config.normalization, config.activation)
            )
            in_channels = out_channels

        # Bottleneck
        self.down4 = Down(
            in_channels,
            in_channels * 2 // factor,
            config.normalization,
            config.activation,
        )

        # Decoder (Expanding Path)
        self.ups = nn.ModuleList()
        self.up_convs = nn.ModuleList()

        for i in range(config.depth):
            up_in_channels = in_channels * 2
            up_out_channels = in_channels // 2

            self.ups.append(
                Up(up_in_channels, up_out_channels, config.bilinear, config.normalization, config.activation)
            )
            self.up_convs.append(
                DoubleConv(up_out_channels * 2, up_out_channels, config.normalization, config.activation)
            )
            in_channels = up_out_channels

        # Output layer
        self.outc = OutConv(in_channels, config.n_classes)

        logger.info(
            f"Initialized U-Net: {config.n_channels}→{config.n_classes} channels, "
            f"depth={config.depth}, base_channels={config.base_channels}, "
            f"bilinear={config.bilinear}, norm={config.normalization}, "
            f"activation={config.activation}, checkpointing={config.use_checkpointing}"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with optional gradient checkpointing."""
        # Encoder
        x1 = self._forward_block(self.inc, x)

        # Store skip connections
        skip_connections = [x1]

        for down in self.downs:
            x1 = self._forward_block(down, x1)
            skip_connections.append(x1)

        # Bottleneck
        x_encoded = self._forward_block(self.down4, x1)

        # Decoder
        x = x_encoded
        for up, up_conv, skip in zip(reversed(self.ups), reversed(self.up_convs), reversed(skip_connections)):
            x = self._forward_block(up, x, skip)
            x = self._forward_block(up_conv, x)

        # Output
        logits = self.outc(x)
        return logits

    def _forward_block(
        self,
        module: nn.Module,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        """Helper method to handle gradient checkpointing."""
        if self.use_checkpointing and self.training:
            return torch.utils.checkpoint.checkpoint(module, *args, **kwargs)
        else:
            return module(*args, **kwargs)

    @property
    def num_parameters(self) -> int:
        """Total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_feature_maps(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """Extract intermediate feature maps for analysis or visualization."""
        features = []

        # Encoder features
        x1 = self.inc(x)
        features.append(x1)

        for down in self.downs:
            x1 = down(x1)
            features.append(x1)

        features.append(self.down4(x1))  # Bottleneck

        return tuple(features)

    def freeze_encoder(self) -> None:
        """Freeze encoder parameters for transfer learning."""
        for param in self.inc.parameters():
            param.requires_grad = False
        for down in self.downs:
            for param in down.parameters():
                param.requires_grad = False
        for param in self.down4.parameters():
            param.requires_grad = False
        logger.info("Encoder parameters frozen for transfer learning")

    def unfreeze_encoder(self) -> None:
        """Unfreeze encoder parameters."""
        for param in self.inc.parameters():
            param.requires_grad = True
        for down in self.downs:
            for param in down.parameters():
                param.requires_grad = True
        for param in self.down4.parameters():
            param.requires_grad = True
        logger.info("Encoder parameters unfrozen")
