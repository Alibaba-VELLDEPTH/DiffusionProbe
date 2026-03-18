# FLUX Cross-Attention Quick Start

## Minimal Example

```python
import torch
from diffusers import FluxPipeline
from diffusion_probe.data_collection.flux_attention_hook import (
    create_flux_hook,
    AttentionHookConfig
)

# 1. Load model
pipeline = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-dev",
    torch_dtype=torch.float16
).to("cuda")

# 2. Create hook
config = AttentionHookConfig(
    capture_cross_attention=True,
    capture_self_attention=False,
)

hook = create_flux_hook(
    pipeline.transformer,
    config=config,
    height=1024,
    width=1024,
    txt_seq_len=512
)

# 3. Generate with callback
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

# 4. Get attention maps
attention_maps = hook.get_attention_maps()

# 5. Access attention
for timestep, layers in attention_maps.items():
    for layer in layers:
        attn = layer['weights']  # [B, Heads, img_seq, txt_seq]
        print(f"Timestep {timestep}, Layer {layer['layer_name']}: {attn.shape}")

# 6. Cleanup
hook.remove_hooks()
```

## Key Parameters

### Image Sequence Length
- 512x512: `img_seq_len = 4096`
- 768x768: `img_seq_len = 9216`
- 1024x1024: `img_seq_len = 16384`

Formula: `(height // 8) * (width // 8)`

### Text Sequence Length
- Typical: `txt_seq_len = 512`
- Depends on text encoder output

## Output Format

```python
{
    timestep: [
        {
            'layer_name': str,
            'layer_idx': int,
            'timestep': int,
            'weights': torch.Tensor,  # [B, Heads, img_seq, txt_seq]
            'is_cross_attention': bool
        },
        ...
    ],
    ...
}
```

## Memory Optimization

```python
config = AttentionHookConfig(
    store_fp16=True,        # Use FP16
    store_on_cpu=True,      # Move to CPU
    aggregate_heads=True,   # Average heads
    downsample_factor=2,    # Downsample 2x
)
```

## Common Issues

**"img_seq_len and txt_seq_len must be set"**
→ Set in config or use `auto_detect_seq_len=True`

**Out of Memory**
→ Enable `store_fp16=True`, `store_on_cpu=True`, `aggregate_heads=True`

**Wrong shape**
→ Verify `img_seq_len = (height//8) * (width//8)`
