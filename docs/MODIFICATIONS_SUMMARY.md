# FLUX Cross-Attention Hook Modifications - Summary

## Changes Made

### 1. Updated `AttentionHookConfig` (flux_attention_hook.py:15-38)

Added two new configuration parameters:
- `img_seq_len: Optional[int]` - Image sequence length (e.g., 16384 for 1024x1024)
- `txt_seq_len: Optional[int]` - Text sequence length (e.g., 512)

These are required to split the concatenated Q/K tensors into image and text components.

### 2. Added Q/K Buffer (flux_attention_hook.py:44)

Added `self.qk_buffer` to temporarily store Q and K tensors:
```python
self.qk_buffer = defaultdict(lambda: defaultdict(dict))
# Structure: {timestep: {layer_name: {'q': tensor, 'k': tensor}}}
```

### 3. Rewrote `_attention_forward_hook()` (flux_attention_hook.py:84-115)

The hook now:
1. Captures Q or K tensor based on layer name (norm_q or norm_k)
2. Stores in buffer until both Q and K are available
3. Automatically computes cross-attention when both are present
4. Clears buffer to save memory

### 4. Added `_compute_cross_attention()` Method (flux_attention_hook.py:117-171)

New method that:
1. Splits Q into image queries: `Q[:, :img_seq_len, :, :]`
2. Splits K into text keys: `K[:, img_seq_len:img_seq_len+txt_seq_len, :, :]`
3. Computes attention: `softmax(Q_img @ K_txt^T / sqrt(d_k))`
4. Returns cross-attention map: `[B, Heads, img_seq, txt_seq]`

### 5. Enhanced `create_flux_hook()` (flux_attention_hook.py:137-171)

Added parameters:
- `auto_detect_seq_len: bool = True` - Auto-calculate img_seq_len from image dimensions
- `height: int = 1024` - Image height
- `width: int = 1024` - Image width
- `txt_seq_len: int = 512` - Text sequence length

Auto-detection formula: `img_seq_len = (height // 8) * (width // 8)`

### 6. Updated `clear_store()` (flux_attention_hook.py:124-127)

Now also clears the Q/K buffer:
```python
self.qk_buffer.clear()
```

## Key Improvements

### Before
- Manually captured Q and K tensors separately
- Required post-processing to compute attention
- No automatic splitting of concatenated sequences
- User had to write custom code to compute cross-attention

### After
- Automatically computes cross-attention maps
- Handles Q/K splitting internally
- Auto-detects sequence lengths from image dimensions
- Returns ready-to-use cross-attention maps
- Cleaner API and less user code required

## Usage Comparison

### Old Way (Manual)
```python
# Capture Q and K
hook = FluxAttentionHook(config)
hook.register_hooks(pipeline.transformer)

# Generate image
image = pipeline(prompt, callback=callback).images[0]

# Manual post-processing required
for timestep, layer_data in hook.attention_store.items():
    layers = defaultdict(dict)
    for entry in layer_data:
        base_name = entry['layer_name'].replace('.norm_q', '').replace('.norm_k', '')
        if 'norm_q' in entry['layer_name']:
            layers[base_name]['q'] = entry['tensor']
        elif 'norm_k' in entry['layer_name']:
            layers[base_name]['k'] = entry['tensor']

    for base_name, tensors in layers.items():
        q = tensors['q']
        k = tensors['k']
        # Split and compute attention manually...
        q_img = q[:, :img_len, :, :]
        k_txt = k[:, img_len:, :, :]
        # ... more manual computation
```

### New Way (Automatic)
```python
# Create hook with auto-detection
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

# Generate image
image = pipeline(prompt, callback=callback).images[0]

# Get ready-to-use cross-attention maps
attention_maps = hook.get_attention_maps()
# Each map is already computed: [B, Heads, img_seq, txt_seq]
```

## Files Modified

1. `diffusion_probe/data_collection/flux_attention_hook.py` - Core hook implementation
2. `examples/flux_attention_examples.py` - Updated example 2 to use new API

## Files Created

1. `examples/test_flux_cross_attention.py` - Simple test script
2. `docs/FLUX_CROSS_ATTENTION_GUIDE.md` - Comprehensive usage guide

## Testing

Run the test script:
```bash
python examples/test_flux_cross_attention.py
```

Or run example 2:
```bash
python examples/flux_attention_examples.py --example 2
```

## Notes

- The hook automatically handles memory management by clearing the Q/K buffer after computing attention
- All existing functionality is preserved (backward compatible)
- The new features are opt-in via configuration parameters
