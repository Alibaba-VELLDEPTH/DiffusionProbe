# FLUX Cross-Attention Extraction Guide

## Overview

This guide explains how to extract cross-attention maps from FLUX models. In FLUX, image and text latents are concatenated together before being processed through the transformer, so we need to:

1. Capture Query (Q) and Key (K) tensors separately
2. Split them into image and text components
3. Compute cross-attention between image queries and text keys

## Key Concepts

### FLUX Attention Architecture

In FLUX:
- Image latents and text latents are **concatenated** into a single sequence
- Both Q and K have shape: `[Batch, img_seq + txt_seq, Heads, Head_dim]`
- To get cross-attention, we need to:
  - Extract image queries: `Q_img = Q[:, :img_seq, :, :]`
  - Extract text keys: `K_txt = K[:, img_seq:img_seq+txt_seq, :, :]`
  - Compute: `Attention = softmax(Q_img @ K_txt^T / sqrt(d_k))`

### Sequence Length Calculation

For an image of size `H x W`:
- FLUX uses 8x compression in VAE
- Latent size: `(H/8) x (W/8)`
- Image sequence length: `img_seq_len = (H/8) * (W/8)`

Examples:
- 1024x1024 image → img_seq_len = 16384
- 512x512 image → img_seq_len = 4096
- 768x768 image → img_seq_len = 9216

Text sequence length depends on the text encoder output, typically 256-512 tokens.

## Usage

### Basic Usage with Auto-Detection

```python
from diffusers import FluxPipeline
from diffusion_probe.data_collection.flux_attention_hook import (
    create_flux_hook,
    AttentionHookConfig
)

# Load model
pipeline = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-dev",
    torch_dtype=torch.float16
).to("cuda")

# Create hook with auto-detection
config = AttentionHookConfig(
    capture_cross_attention=True,
    capture_self_attention=False,
    store_fp16=True,
    store_on_cpu=True,
)

hook = create_flux_hook(
    pipeline.transformer,
    config=config,
    auto_detect_seq_len=True,
    height=1024,  # Your image height
    width=1024,   # Your image width
    txt_seq_len=512  # Text sequence length
)

# Generate with callback
def callback(pipeline, step, timestep, callback_kwargs):
    hook.set_timestep(step)
    return {}

image = pipeline(
    prompt="A cat wearing a hat",
    height=1024,
    width=1024,
    callback_on_step_end=callback,
    callback_on_step_end_tensor_inputs=["latents"],
).images[0]

# Get attention maps
attention_maps = hook.get_attention_maps()

# Each entry has:
# - 'layer_name': str
# - 'layer_idx': int
# - 'timestep': int
# - 'weights': torch.Tensor [B, Heads, img_seq, txt_seq]
# - 'is_cross_attention': bool
```

### Manual Configuration

```python
config = AttentionHookConfig(
    capture_cross_attention=True,
    capture_self_attention=False,
    store_fp16=True,
    store_on_cpu=True,
    img_seq_len=16384,  # Manually set for 1024x1024
    txt_seq_len=512,
    aggregate_heads=False,  # Set True to average across heads
    downsample_factor=None  # Set to int to downsample spatial dimension
)

hook = FluxAttentionHook(config)
hook.register_hooks(pipeline.transformer)
```

### Memory Optimization

For large-scale extraction:

```python
config = AttentionHookConfig(
    capture_cross_attention=True,
    capture_self_attention=False,
    store_fp16=True,  # Use FP16 to save memory
    store_on_cpu=True,  # Move to CPU immediately
    aggregate_heads=True,  # Average across heads
    downsample_factor=2,  # Downsample by 2x
    img_seq_len=16384,
    txt_seq_len=512
)
```

## Output Format

The attention maps are stored in a nested dictionary:

```python
{
    timestep_0: [
        {
            'layer_name': 'transformer.blocks.0.attn',
            'layer_idx': 0,
            'timestep': 0,
            'weights': torch.Tensor,  # [B, Heads, img_seq, txt_seq]
            'is_cross_attention': True
        },
        ...
    ],
    timestep_1: [...],
    ...
}
```

## Visualization Example

```python
import matplotlib.pyplot as plt

# Get attention for a specific timestep and layer
timestep = 10
layer_idx = 0
attn = attention_maps[timestep][layer_idx]['weights']

# attn shape: [1, Heads, img_seq, txt_seq]
# Average across heads
attn_avg = attn[0].mean(dim=0)  # [img_seq, txt_seq]

# Reshape to spatial dimensions
H, W = 128, 128  # 1024/8
attn_spatial = attn_avg.reshape(H, W, -1)

# Visualize attention to first text token
plt.imshow(attn_spatial[:, :, 0].cpu().numpy())
plt.colorbar()
plt.title(f"Attention to token 0 at timestep {timestep}")
plt.show()
```

## Important Notes

1. **Sequence Length Must Match**: Ensure `img_seq_len + txt_seq_len` equals the total sequence length in Q/K tensors
2. **Memory Usage**: Cross-attention maps can be large. Use `store_fp16=True` and `store_on_cpu=True` for memory efficiency
3. **Hook Cleanup**: Always call `hook.remove_hooks()` when done to prevent memory leaks
4. **Batch Processing**: Call `hook.clear_store()` between different prompts to free memory

## Troubleshooting

### "img_seq_len and txt_seq_len must be set"
- Set these values in `AttentionHookConfig` or use `auto_detect_seq_len=True` in `create_flux_hook()`

### Out of Memory
- Enable `store_fp16=True` and `store_on_cpu=True`
- Use `aggregate_heads=True` to reduce head dimension
- Use `downsample_factor` to reduce spatial resolution
- Process fewer timesteps or layers

### Wrong Attention Map Shape
- Verify your `img_seq_len` matches `(height/8) * (width/8)`
- Check that `txt_seq_len` matches your text encoder output length
