"""Encoder models for attention map to quality score prediction."""

import torch
import torch.nn as nn
from typing import List, Dict

from .components import ResnetBlock, SelfAttention, Downsample, CrossAttnDownBlock, DownBlock


class DynamicEncoder(nn.Module):
    """Dynamic encoder with self-attention, inspired by UNet2DConditionModel.

    Processes variable-length dictionaries of attention maps, where each sample
    may have different keys corresponding to different attention maps.

    Args:
        num_channels: Fixed number of input channels (attention maps padded to this)
        hidden_dim: Hidden dimension for time embedding
        output_dim: Output dimension (1 for scalar prediction)
    """

    def __init__(self, num_channels: int = 32, hidden_dim: int = 64, output_dim: int = 1):
        super().__init__()

        self.num_channels = num_channels
        self.block_out_channels = (64, 128, 256, 512)

        # Input layer
        self.conv_in = nn.Conv2d(num_channels, self.block_out_channels[0], kernel_size=3, padding=1)

        # Time embedding
        self.time_embedding = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU()
        )

        # Downsampling blocks
        self.down_blocks = nn.ModuleList()
        # First three blocks with self-attention
        for i in range(3):
            input_channel = self.block_out_channels[i] if i == 0 else self.block_out_channels[i - 1]
            output_channel = self.block_out_channels[i]

            down_block = self._create_cross_attn_down_block(
                in_channels=input_channel,
                out_channels=output_channel,
                temb_channels=hidden_dim,
                num_layers=2
            )
            self.down_blocks.append(down_block)

        # Last block without attention
        down_block = self._create_down_block(
            in_channels=self.block_out_channels[2],
            out_channels=self.block_out_channels[3],
            temb_channels=hidden_dim,
            num_layers=2
        )
        self.down_blocks.append(down_block)

        # Final output layer
        self.final_block = nn.Sequential(
            nn.GroupNorm(32, self.block_out_channels[3]),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(self.block_out_channels[3], output_dim, kernel_size=1),
            nn.Flatten()
        )

    def _create_cross_attn_down_block(self, in_channels: int, out_channels: int,
                                       temb_channels: int, num_layers: int) -> CrossAttnDownBlock:
        """Create downsampling block with self-attention."""
        layers = nn.ModuleList()

        # First ResnetBlock + Attention
        layers.append(ResnetBlock(in_channels, out_channels, temb_channels))
        layers.append(SelfAttention(out_channels))

        # Second ResnetBlock + Attention
        layers.append(ResnetBlock(out_channels, out_channels, temb_channels))
        layers.append(SelfAttention(out_channels))

        # Downsample
        layers.append(Downsample(out_channels))

        return CrossAttnDownBlock(layers)

    def _create_down_block(self, in_channels: int, out_channels: int,
                           temb_channels: int, num_layers: int) -> DownBlock:
        """Create downsampling block without attention."""
        layers = nn.ModuleList()

        # First ResnetBlock
        layers.append(ResnetBlock(in_channels, out_channels, temb_channels))

        # Second ResnetBlock
        layers.append(ResnetBlock(out_channels, out_channels, temb_channels))

        # Downsample
        layers.append(Downsample(out_channels))

        return DownBlock(layers)
    def unify_tensor_dims(self, tensors: list, out_channels: int = 16) -> list:
        """
        Args:
            tensors: 列表，每个元素形状为 [n_tokens_i, 64, 64]
        Returns:
            unified_tensors: 列表，每个元素形状为 [out_channels, 64, 64]
        """
        unified_tensors = []
        # 获取当前模型所在设备
        device = next(self.parameters()).device
        
        for x in tensors:
            # 1. 基础处理：转为 float 并移动到设备
            x = x.to(device).float()
            
            # 2. 形状适配：[C, H, W] -> [1, C, H, W] (Conv2d 必须 4D)
            # 即使只有 1 个 batch，第 0 维也必须存在
            x = x.unsqueeze(0) 
            
            in_channels = x.shape[1]  # 获取当前的 n_tokens
    
            # 3. 现场定义卷积块 (每次调用都会初始化随机权重)
            conv_block = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                nn.ReLU()
            ).to(device)
            
            # 4. 执行卷积并还原形状
            # [1, C_in, 64, 64] -> [1, C_out, 64, 64] -> [C_out, 64, 64]
            y = conv_block(x).squeeze(0)
            
            unified_tensors.append(y)
            
        return unified_tensors
    def _process_dict_to_tensor(self, attn_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Convert attention map dictionary to fixed-channel tensor with zero padding.

        Args:
            attn_dict: Dictionary of attention maps

        Returns:
            Tensor of shape [num_channels, height, width]
        """
        attn_maps = list(attn_dict)

        if not attn_maps:
            # Return zero tensor if dictionary is empty
            return torch.zeros(self.num_channels, 16, 16, device=next(self.parameters()).device)

        # Get spatial dimensions
        _, h, w = attn_maps[0].shape

        # Pad with zeros if fewer than num_channels
        while len(attn_maps) < self.num_channels:
            zero_map = torch.zeros(1, h, w, device=next(self.parameters()).device)
            attn_maps.append(zero_map)

        # Truncate if more than num_channels
        if len(attn_maps) > self.num_channels:
            attn_maps = attn_maps[:self.num_channels]

        # Stack all attention maps
        return torch.cat(attn_maps, dim=0)

    def forward(self, batch_attn_maps: List[Dict[str, torch.Tensor]],
                timesteps: torch.Tensor) -> torch.Tensor:
        """Forward pass with per-sample conv before stacking.
    
        Args:
            batch_attn_maps: List of attention map dictionaries, one per sample
            timesteps: Time step tensor [batch_size]
    
        Returns:
            Predicted quality scores [batch_size, 1]
        """
        processed_inputs = []
    
        for attn_dict in batch_attn_maps:
            # Convert dict to single tensor (assume only one key now)
            attn_tensor = list(attn_dict)[0]  # shape: [C, H, W] or [1, n_tokens, 64, 64]
        
            # Pass through initial conv to unify channels/spatial size
            processed_inputs.append(attn_tensor)
        processed_inputs = self.unify_tensor_dims(processed_inputs,out_channels=32)
        # Stack after conv
        x = torch.stack(processed_inputs, dim=0)  # [batch_size, C', H', W']
    
        # Time embedding
        temb = self.time_embedding(timesteps.view(-1, 1).float())
    
        # Initial conv (可选，如果 conv_before_stack 已经做了可以省略)
        x = self.conv_in(x)
    
        # Downsampling blocks
        for down_block in self.down_blocks:
            x = down_block(x, temb)
    
        # Final output
        x = self.final_block(x)
    
        return x


class DynamicEncoderNoAttention(nn.Module):
    """Dynamic encoder without attention modules.

    Similar to DynamicEncoder but replaces attention with additional ResNet blocks
    for regularization. Processes variable-length dictionaries with zero padding.

    Args:
        num_channels: Fixed number of input channels
        hidden_dim: Hidden dimension for time embedding
        output_dim: Output dimension (1 for scalar prediction)
    """

    def __init__(self, num_channels: int = 10, hidden_dim: int = 64, output_dim: int = 1):
        super().__init__()

        self.num_channels = num_channels
        self.block_out_channels = (64, 128, 256, 512)

        # Input layer
        self.conv_in = nn.Conv2d(num_channels, self.block_out_channels[0], kernel_size=3, padding=1)

        # Time embedding
        self.time_embedding = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU()
        )

        # Downsampling blocks (all without attention)
        self.down_blocks = nn.ModuleList()

        for i in range(4):
            input_channel = self.block_out_channels[i] if i == 0 else self.block_out_channels[i - 1]
            output_channel = self.block_out_channels[i]

            down_block = self._create_enhanced_down_block(
                in_channels=input_channel,
                out_channels=output_channel,
                temb_channels=hidden_dim,
                num_layers=3  # More layers to compensate for no attention
            )
            self.down_blocks.append(down_block)

        # Final output layer
        self.final_block = nn.Sequential(
            nn.GroupNorm(32, self.block_out_channels[3]),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(self.block_out_channels[3], output_dim, kernel_size=1),
            nn.Flatten()
        )

    def _create_enhanced_down_block(self, in_channels: int, out_channels: int,
                                     temb_channels: int, num_layers: int) -> DownBlock:
        """Create enhanced downsampling block with extra conv layers instead of attention."""
        layers = nn.ModuleList()

        # First ResnetBlock
        layers.append(ResnetBlock(in_channels, out_channels, temb_channels))

        # Additional ResnetBlocks to replace attention
        for _ in range(num_layers - 1):
            layers.append(ResnetBlock(out_channels, out_channels, temb_channels))

        # Downsample
        layers.append(Downsample(out_channels))

        return DownBlock(layers)

    def _process_dict_to_tensor(self, feature_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Convert feature map dictionary to fixed-channel tensor with zero padding.

        Args:
            feature_dict: Dictionary of feature maps

        Returns:
            Tensor of shape [num_channels, height, width]
        """
        feature_maps = list(feature_dict.values())

        if not feature_maps:
            # Return zero tensor if dictionary is empty
            return torch.zeros(self.num_channels, 16, 16, device=next(self.parameters()).device)

        # Get spatial dimensions
        _, h, w = feature_maps[0].shape

        # Pad with zeros if fewer than num_channels
        while len(feature_maps) < self.num_channels:
            zero_map = torch.zeros(1, h, w, device=next(self.parameters()).device)
            feature_maps.append(zero_map)

        # Truncate if more than num_channels
        if len(feature_maps) > self.num_channels:
            feature_maps = feature_maps[:self.num_channels]

        # Stack all feature maps
        return torch.cat(feature_maps, dim=0)

    def forward(self, batch_feature_maps: List[Dict[str, torch.Tensor]],
                timesteps: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            batch_feature_maps: List of feature map dictionaries, one per sample
            timesteps: Time step tensor [batch_size]

        Returns:
            Predicted quality scores [batch_size, 1]
        """
        # Process each sample's feature map dictionary
        processed_inputs = []
        for feature_dict in batch_feature_maps:
            processed_input = self._process_dict_to_tensor(feature_dict)
            processed_inputs.append(processed_input)

        # Stack all processed inputs
        x = torch.stack(processed_inputs)

        # Create time embedding
        temb = self.time_embedding(timesteps.view(-1, 1))

        # Initial convolution
        x = self.conv_in(x)

        # Through downsampling blocks
        for down_block in self.down_blocks:
            x = down_block(x, temb)

        # Final output
        x = self.final_block(x)

        return x
