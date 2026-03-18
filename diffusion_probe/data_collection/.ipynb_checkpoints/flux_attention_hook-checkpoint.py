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


class FluxAttentionHook:
    """Hook manager for FLUX transformer attention layers."""

    def __init__(self, config: AttentionHookConfig = None):
        self.config = config or AttentionHookConfig()
        self.hooks = []
        self.attention_store = defaultdict(list)
        self.current_timestep = 0
        self.layer_counter = 0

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
        # output 就是 Q 或 K
        tensor = output
        if self.config.store_fp16:
            tensor = tensor.half()
        if self.config.store_on_cpu:
            tensor = tensor.cpu()
    
        # 先存起来，等 hook 收到 norm_q 和 norm_k 两个 tensor 再算 attention
        self.attention_store[self.current_timestep].append({
            'layer_name': layer_name,
            'layer_idx': layer_idx,
            'timestep': self.current_timestep,
            'tensor': tensor
        })
    def _is_attention_module(self, name: str, module: nn.Module) -> bool:
        attention_keywords = ['norm_q', 'norm_k']  # 只抓 Q/K
        return any(k in name.lower() for k in attention_keywords)

    def register_hooks(self, transformer: nn.Module) -> int:
        self.remove_hooks()
        self.layer_counter = 0

        for name, module in transformer.named_modules():
            if self._is_attention_module(name, module):
                idx = self.layer_counter
                hook = module.register_forward_hook(
                    lambda m, i, o, n=name, idx=idx: self._attention_forward_hook(m, i, o, n, idx)
                )
                self.hooks.append(hook)
                self.layer_counter += 1

        print(f"Registered {len(self.hooks)} attention hooks")
        return len(self.hooks)

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

    def clear_store(self):
        self.attention_store.clear()
        torch.cuda.empty_cache()

    def get_attention_maps(self, timestep: Optional[int] = None) -> Dict[int, List[Dict]]:
        if timestep is not None:
            return {timestep: self.attention_store[timestep]}
        return dict(self.attention_store)

    def set_timestep(self, timestep: int):
        self.current_timestep = timestep


def create_flux_hook(
    transformer: nn.Module,
    config: Optional[AttentionHookConfig] = None
) -> FluxAttentionHook:
    """Convenience function to create and register hooks.

    Args:
        transformer: FLUX transformer module
        config: Hook configuration

    Returns:
        Configured FluxAttentionHook instance
    """
    hook = FluxAttentionHook(config)
    hook.register_hooks(transformer)
    return hook
