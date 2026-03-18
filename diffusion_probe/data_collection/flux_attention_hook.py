"""Advanced attention hook system for FLUX transformer.

This module provides fine-grained control over attention map extraction,
including layer selection, attention type filtering, and memory optimization.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Callable, Any
from dataclasses import dataclass, field
from collections import defaultdict
import weakref


@dataclass
class AttentionHookConfig:
    """Configuration for attention hooks."""

    # Layer filtering
    layer_names: Optional[List[str]] = None  # Specific layers to hook
    layer_pattern: Optional[str] = None  # Regex pattern for layer names
    layer_indices: Optional[List[int]] = None  # Specific layer indices

    # Attention type filtering
    capture_self_attention: bool = True
    capture_cross_attention: bool = True

    # Memory optimization
    store_on_cpu: bool = True  # Move to CPU immediately
    store_fp16: bool = True  # Convert to fp16 to save memory
    max_maps_in_memory: int = 100  # Max maps before forcing save

    # Processing options
    aggregate_heads: bool = False  # Average across attention heads
    downsample_factor: Optional[int] = None  # Downsample attention maps

    # FLUX-specific: sequence length split for image/text
    img_seq_len: Optional[int] = None  # Image sequence length (e.g., 4096 for 1024x1024)
    txt_seq_len: Optional[int] = None  # Text sequence length (e.g., 512)

    # Aggregation options
    aggregate_layers: bool = False  # Average attention maps across layers
    only_last_n_layers: Optional[int] = None  # Only capture last N layers (e.g., 10)


class FluxAttentionHook:
    """Hook manager for FLUX transformer attention layers."""

    def __init__(self, config: AttentionHookConfig = None):
        self.config = config or AttentionHookConfig()
        self.hooks = []
        self.attention_store = defaultdict(list)
        self.current_timestep = 0
        self.layer_counter = 0
        self.qk_buffer = defaultdict(lambda: defaultdict(dict))  # {timestep: {layer_name: {'q': tensor, 'k': tensor}}}
        self.total_layers = 0  # Total number of layers to determine last N
        self.layer_attention_buffer = defaultdict(list)  # {timestep: [attn_maps]} for aggregation

    def _should_capture_layer(self, layer_name: str, layer_idx: int) -> bool:
        if self.config.layer_names and layer_name not in self.config.layer_names:
            return False
        if self.config.layer_pattern:
            import re
            if not re.search(self.config.layer_pattern, layer_name):
                return False
        if self.config.layer_indices and layer_idx not in self.config.layer_indices:
            return False
        return True

    def _process_attention_weights(self, attention_weights: torch.Tensor) -> torch.Tensor:
        if self.config.aggregate_heads and attention_weights.dim() >= 3:
            attention_weights = attention_weights.mean(dim=1, keepdim=True)
        if self.config.downsample_factor and attention_weights.dim() == 4:
            b, h, s1, s2 = attention_weights.shape
            factor = self.config.downsample_factor
            if s1 % factor == 0 and s2 % factor == 0:
                attention_weights = attention_weights.reshape(
                    b, h, s1 // factor, factor, s2 // factor, factor
                ).mean(dim=(3, 5))
        if self.config.store_fp16:
            attention_weights = attention_weights.half()
        if self.config.store_on_cpu:
            attention_weights = attention_weights.cpu()
        return attention_weights

    def _is_cross_attention(self, module: nn.Module, input_tuple: tuple, layer_name: str = None) -> bool:
        if layer_name:
            lname = layer_name.lower()
            if "cross" in lname or "context" in lname:
                return True
        if hasattr(module, 'is_cross_attention'):
            return module.is_cross_attention
        return False

    def _attention_forward_hook(self, module, input, output, layer_name, layer_idx):
        """Hook to capture Q and K tensors, then compute cross-attention map."""
        # Check if we should capture this layer (for only_last_n_layers)
        if self.config.only_last_n_layers is not None:
            if layer_idx < self.total_layers - self.config.only_last_n_layers:
                return  # Skip this layer

        tensor = output
        if self.config.store_fp16:
            tensor = tensor.half()
        if self.config.store_on_cpu:
            tensor = tensor.cpu()

        # Determine if this is Q or K based on layer name
        lname = layer_name.lower()
        base_name = layer_name.replace('.norm_q', '').replace('.norm_k', '')

        if 'norm_q' in lname:
            self.qk_buffer[self.current_timestep][base_name]['q'] = tensor
        elif 'norm_k' in lname:
            self.qk_buffer[self.current_timestep][base_name]['k'] = tensor

        # Check if we have both Q and K for this layer
        if 'q' in self.qk_buffer[self.current_timestep][base_name] and \
           'k' in self.qk_buffer[self.current_timestep][base_name]:

            q = self.qk_buffer[self.current_timestep][base_name]['q']
            k = self.qk_buffer[self.current_timestep][base_name]['k']

            # Compute cross-attention map
            attn_map = self._compute_cross_attention(q, k, base_name)

            if attn_map is not None:
                if self.config.aggregate_layers:
                    # Store in buffer for later aggregation
                    self.layer_attention_buffer[self.current_timestep].append(attn_map)
                else:
                    # Store individual layer attention
                    self.attention_store[self.current_timestep].append({
                        'layer_name': base_name,
                        'layer_idx': layer_idx,
                        'timestep': self.current_timestep,
                        'weights': attn_map,
                        'is_cross_attention': True
                    })

            # Clear buffer for this layer to save memory
            del self.qk_buffer[self.current_timestep][base_name]

    def _compute_cross_attention(self, q: torch.Tensor, k: torch.Tensor, layer_name: str) -> Optional[torch.Tensor]:
        """Compute cross-attention map from Q and K tensors.

        In FLUX, Q and K can have two possible shapes:
        1. [B, Seq, Heads, Head_dim] - need to permute to [B, Heads, Seq, Head_dim]
        2. [B, Heads, Seq, Head_dim] - already in correct format

        The concatenation order is: [txt(0:txt_len), img(txt_len:txt_len+img_len)]
        We compute cross-attention: img_query @ txt_key

        Args:
            q: Query tensor
            k: Key tensor
            layer_name: Name of the layer

        Returns:
            Cross-attention map [B, img_seq, txt_seq] (heads already aggregated) or None if config not set
        """
        if self.config.img_seq_len is None or self.config.txt_seq_len is None:
            print(f"Warning: img_seq_len and txt_seq_len must be set in config to compute cross-attention")
            return None

        img_len = self.config.img_seq_len
        txt_len = self.config.txt_seq_len

        # Detect shape and permute if needed
        # Expected: [B, Heads, Seq, Head_dim]
        if q.dim() == 4:
            b, dim1, dim2, dim3 = q.shape
            # If dim1 is large (like 4608), it's [B, Seq, Heads, Head_dim]
            if dim1 > 100:  # Seq is usually > 100, Heads is usually < 100
                q = q.permute(0, 2, 1, 3)  # [B, Seq, Heads, Head_dim] -> [B, Heads, Seq, Head_dim]
                k = k.permute(0, 2, 1, 3)

        # Now Q and K shape: [B, Heads, Seq, Head_dim]
        # Concatenation order: [txt(0:txt_len), img(txt_len:txt_len+img_len)]

        # Extract image queries and text keys
        q_img = q[:, :, txt_len:txt_len+img_len, :]  # [B, Heads, img_seq, Head_dim]
        k_txt = k[:, :, :txt_len, :]  # [B, Heads, txt_seq, Head_dim]

        # Transpose k for matmul: [B, Heads, Head_dim, txt_seq]
        k_txt = k_txt.transpose(-2, -1)

        # Compute attention: Q @ K^T / sqrt(d_k)
        scale = q_img.shape[-1] ** -0.5
        attn_scores = torch.matmul(q_img, k_txt) * scale  # [B, Heads, img_seq, txt_seq]
        attn_weights = torch.softmax(attn_scores, dim=-1)

        # Aggregate heads (always do this to save memory)
        attn_weights = attn_weights.mean(dim=1)  # [B, img_seq, txt_seq]

        # Apply downsampling if needed
        if self.config.downsample_factor:
            factor = self.config.downsample_factor
            b, s1, s2 = attn_weights.shape
            if s1 % factor == 0:
                attn_weights = attn_weights.reshape(
                    b, s1 // factor, factor, s2
                ).mean(dim=2)

        return attn_weights
    def _is_attention_module(self, name: str, module: nn.Module) -> bool:
        attention_keywords = ['norm_q', 'norm_k']  # 只抓 Q/K
        return any(k in name.lower() for k in attention_keywords)

    def register_hooks(self, transformer: nn.Module) -> int:
        self.remove_hooks()
        self.layer_counter = 0

        # First pass: count total layers
        all_attention_modules = []
        for name, module in transformer.named_modules():
            if self._is_attention_module(name, module):
                all_attention_modules.append((name, module))

        self.total_layers = len(all_attention_modules) // 2  # Divide by 2 because we have both norm_q and norm_k

        # Second pass: register hooks
        for idx, (name, module) in enumerate(all_attention_modules):
            layer_idx = idx // 2  # Each layer has both norm_q and norm_k
            hook = module.register_forward_hook(
                lambda m, i, o, n=name, idx=layer_idx: self._attention_forward_hook(m, i, o, n, idx)
            )
            self.hooks.append(hook)
            self.layer_counter += 1

        print(f"Registered {len(self.hooks)} attention hooks on {self.total_layers} layers")
        if self.config.only_last_n_layers:
            print(f"Will only capture last {self.config.only_last_n_layers} layers")
        return len(self.hooks)

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

    def clear_store(self):
        self.attention_store.clear()
        self.qk_buffer.clear()
        self.layer_attention_buffer.clear()
        torch.cuda.empty_cache()

    def aggregate_and_store(self):
        """Aggregate attention maps across layers for each timestep."""
        if not self.config.aggregate_layers:
            return

        for timestep, attn_list in self.layer_attention_buffer.items():
            if 3 < timestep < 6:
                if len(attn_list) > 0:
                    # Stack and average across layers
                    # Each attn in list has shape [B, img_seq, txt_seq] (heads already aggregated)
                    stacked = torch.stack(attn_list, dim=0)  # [num_layers, B, img_seq, txt_seq]
                    averaged = stacked.mean(dim=0)  # [B, img_seq, txt_seq]

                    self.attention_store[timestep].append({
                        'layer_name': 'aggregated',
                        'layer_idx': -1,
                        'timestep': timestep,
                        'weights': averaged,
                        'is_cross_attention': True,
                        'num_layers_aggregated': len(attn_list)
                    })

        # Clear buffer after aggregation
        self.layer_attention_buffer.clear()

    def get_attention_maps(self, timestep: Optional[int] = None) -> Dict[int, List[Dict]]:
        if timestep is not None:
            return {timestep: self.attention_store[timestep]}
        return dict(self.attention_store)

    def set_timestep(self, timestep: int):
        self.current_timestep = timestep


def create_flux_hook(
    transformer: nn.Module,
    config: Optional[AttentionHookConfig] = None,
    auto_detect_seq_len: bool = True,
    height: int = 1024,
    width: int = 1024,
    txt_seq_len: int = 512
) -> FluxAttentionHook:
    """Convenience function to create and register hooks.

    Args:
        transformer: FLUX transformer module
        config: Hook configuration
        auto_detect_seq_len: If True, automatically calculate img_seq_len from height/width
        height: Image height (used if auto_detect_seq_len=True)
        width: Image width (used if auto_detect_seq_len=True)
        txt_seq_len: Text sequence length (default 512)

    Returns:
        Configured FluxAttentionHook instance
    """
    if config is None:
        config = AttentionHookConfig()

    # Auto-detect image sequence length if not set
    if auto_detect_seq_len and config.img_seq_len is None:
        # FLUX uses 8x compression in VAE
        latent_h = height // 8
        latent_w = width // 8
        config.img_seq_len = latent_h * latent_w
        print(f"Auto-detected img_seq_len: {config.img_seq_len} (from {height}x{width} image)")

    if config.txt_seq_len is None:
        config.txt_seq_len = txt_seq_len
        print(f"Using txt_seq_len: {config.txt_seq_len}")

    # Print concatenation info
    total_seq = config.txt_seq_len + config.img_seq_len
    print(f"Total sequence length: {total_seq} = txt({config.txt_seq_len}) + img({config.img_seq_len})")
    print(f"Concatenation order: [txt(0:{config.txt_seq_len}), img({config.txt_seq_len}:{total_seq})]")

    hook = FluxAttentionHook(config)
    hook.register_hooks(transformer)
    return hook
