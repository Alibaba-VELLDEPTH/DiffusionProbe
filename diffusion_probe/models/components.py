"""Neural network components for DiffusionProbe models."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResnetBlock(nn.Module):
    """Simplified ResNet block with time embedding support.

    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        temb_channels: Number of time embedding channels (optional)
    """

    def __init__(self, in_channels: int, out_channels: int, temb_channels: int = None):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(32, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.act = nn.SiLU()

        # Time embedding projection
        self.temb_proj = nn.Linear(temb_channels, out_channels) if temb_channels is not None else None

        # Residual projection if input/output channels differ
        self.residual_proj = nn.Conv2d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor, temb: torch.Tensor = None) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor [batch, in_channels, height, width]
            temb: Time embedding [batch, temb_channels]

        Returns:
            Output tensor [batch, out_channels, height, width]
        """
        residual = self.residual_proj(x)

        h = self.norm1(x)
        h = self.act(h)
        h = self.conv1(h)

        # Add time embedding
        if temb is not None and self.temb_proj is not None:
            h = h + self.temb_proj(self.act(temb))[:, :, None, None]

        h = self.norm2(h)
        h = self.act(h)
        h = self.conv2(h)

        return h + residual


class SelfAttention(nn.Module):
    """Simplified self-attention block.

    Args:
        channels: Number of channels
    """

    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.GroupNorm(32, channels)
        self.q = nn.Conv2d(channels, channels, kernel_size=1)
        self.k = nn.Conv2d(channels, channels, kernel_size=1)
        self.v = nn.Conv2d(channels, channels, kernel_size=1)
        self.proj_out = nn.Conv2d(channels, channels, kernel_size=1)

        self.scale = channels ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor [batch, channels, height, width]

        Returns:
            Output tensor [batch, channels, height, width]
        """
        residual = x

        # Normalize
        x = self.norm(x)

        # Get spatial dimensions
        b, c, h, w = x.shape

        # Compute query, key, value
        q = self.q(x).view(b, c, -1)
        k = self.k(x).view(b, c, -1)
        v = self.v(x).view(b, c, -1)

        # Compute attention
        attn = torch.bmm(q.permute(0, 2, 1), k) * self.scale
        attn = F.softmax(attn, dim=-1)

        # Apply attention
        out = torch.bmm(v, attn.permute(0, 2, 1))
        out = out.view(b, c, h, w)

        # Output projection
        out = self.proj_out(out)

        return out + residual


class Downsample(nn.Module):
    """Downsampling module using strided convolution.

    Args:
        channels: Number of channels
    """

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor [batch, channels, height, width]

        Returns:
            Downsampled tensor [batch, channels, height//2, width//2]
        """
        return self.conv(x)


class CrossAttnDownBlock(nn.Module):
    """Downsampling block with self-attention.

    Args:
        layers: ModuleList of layers (ResnetBlock, SelfAttention, Downsample)
    """

    def __init__(self, layers: nn.ModuleList):
        super().__init__()
        self.layers = layers

    def forward(self, x: torch.Tensor, temb: torch.Tensor = None) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor
            temb: Time embedding

        Returns:
            Output tensor
        """
        for layer in self.layers:
            if isinstance(layer, ResnetBlock):
                x = layer(x, temb)
            else:
                x = layer(x)
        return x


class DownBlock(nn.Module):
    """Standard downsampling block without attention.

    Args:
        layers: ModuleList of layers (ResnetBlock, Downsample)
    """

    def __init__(self, layers: nn.ModuleList):
        super().__init__()
        self.layers = layers

    def forward(self, x: torch.Tensor, temb: torch.Tensor = None) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor
            temb: Time embedding

        Returns:
            Output tensor
        """
        for layer in self.layers:
            if isinstance(layer, ResnetBlock):
                x = layer(x, temb)
            else:
                x = layer(x)
        return x
