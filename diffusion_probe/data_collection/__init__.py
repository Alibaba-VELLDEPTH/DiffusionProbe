"""Data collection module for DiffusionProbe.

This module provides tools for collecting attention maps from diffusion models,
particularly FLUX models using the diffusers library.
"""

from .flux_attention_hook import (
    FluxAttentionHook,
    AttentionHookConfig,
    create_flux_hook
)

__all__ = [
    'FluxAttentionHook',
    'AttentionHookConfig',
    'create_flux_hook',
]
