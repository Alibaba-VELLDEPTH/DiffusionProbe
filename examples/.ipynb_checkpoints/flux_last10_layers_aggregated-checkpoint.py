"""Extract and aggregate cross-attention from last 10 layers of FLUX single_transformer_blocks.

This script demonstrates memory-efficient attention extraction by:
1. Only capturing the last 10 layers
2. Computing cross-attention on-the-fly
3. Aggregating (averaging) across layers
4. Saving only the aggregated result
"""
import sys
sys.path.append("/root/autodl-tmp/DiffusionProbe-update-new")
import torch
from pathlib import Path
from diffusers import FluxPipeline
from diffusion_probe.data_collection.flux_attention_hook import (
    FluxAttentionHook,
    AttentionHookConfig,
    create_flux_hook
)
import pickle


def extract_aggregated_attention():
    """Extract aggregated cross-attention from last 10 layers."""
    print("=" * 60)
    print("FLUX Last 10 Layers Aggregated Cross-Attention")
    print("=" * 60)

    # Load FLUX model
    model_path = "/root/autodl-tmp/FLUX"
    pipeline = FluxPipeline.from_pretrained(
        model_path,
        torch_dtype=torch.float16
    ).to("cuda")

    # Configure hook for memory efficiency
    config = AttentionHookConfig(
        capture_cross_attention=True,
        capture_self_attention=False,
        store_fp16=True,
        store_on_cpu=True,
        aggregate_layers=True,  # Average across layers
        only_last_n_layers=10,  # Only capture last 10 layers
        # Note: img_seq_len and txt_seq_len will be auto-detected
    )

    # Create hook with auto-detection
    # For 1024x1024: img_seq_len = 16384, txt_seq_len = 512
    # Concatenation order: [txt(0:512), img(512:16896)]
    hook = create_flux_hook(
        pipeline.transformer,
        config=config,
        auto_detect_seq_len=True,
        height=1024,
        width=1024,
        txt_seq_len=512
    )

    prompt = "A beautiful cat wearing a wizard hat, digital art, highly detailed"

    def callback(pipeline, step, timestep, callback_kwargs):
        hook.set_timestep(step)
        print(f"Step {step}/20")
        return {}

    # Generate image
    print("\nGenerating image...")
    with torch.no_grad():
        image = pipeline(
            prompt=prompt,
            num_inference_steps=20,
            height=1024,
            width=1024,
            callback_on_step_end=callback,
            callback_on_step_end_tensor_inputs=["latents"],
        ).images[0]

    # Aggregate attention maps across layers
    print("\nAggregating attention maps...")
    hook.aggregate_and_store()

    # Get aggregated attention maps
    attention_maps = hook.get_attention_maps()

    print("\n" + "=" * 60)
    print("Results Summary")
    print("=" * 60)

    for timestep, maps in attention_maps.items():
        for entry in maps:
            attn = entry['weights']
            num_layers = entry.get('num_layers_aggregated', 0)
            print(f"Timestep {timestep}:")
            print(f"  Aggregated from {num_layers} layers")
            print(f"  Shape: {attn.shape}")  # [B, img_seq, txt_seq]
            print(f"  Mean: {attn.mean():.4f}, Std: {attn.std():.4f}")
            print(f"  Min: {attn.min():.4f}, Max: {attn.max():.4f}")

    # Save results
    save_dir = Path("./data/flux_attention_maps/last10_aggregated")
    save_dir.mkdir(parents=True, exist_ok=True)

    with open(save_dir / "aggregated_attention_maps.pkl", 'wb') as f:
        pickle.dump(attention_maps, f)

    with open(save_dir / "prompt.txt", 'w') as f:
        f.write(prompt)

    image.save(save_dir / "generated_image.png")

    hook.remove_hooks()
    print(f"\nResults saved to {save_dir}")
    print("=" * 60)


if __name__ == "__main__":
    extract_aggregated_attention()
