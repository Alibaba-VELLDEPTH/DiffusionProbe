"""Extract cross-attention maps from FLUX model in diffusers.

This script hooks into the FLUX transformer to capture cross-attention maps
during the generation process and saves them as training data.
"""

import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pickle
from tqdm import tqdm
from diffusers import FluxPipeline
import gc


class AttentionMapExtractor:
    """Extract and save cross-attention maps from FLUX transformer."""

    def __init__(self, save_dir: str = "./data/flux_attention_maps"):
        """Initialize the extractor.

        Args:
            save_dir: Directory to save extracted attention maps
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.attention_maps = []
        self.hooks = []
        self.current_step = 0

    def _attention_hook(self, module, input, output, layer_name: str):
        """Hook function to capture attention maps.

        Args:
            module: The attention module
            input: Input to the module
            output: Output from the module
            layer_name: Name of the layer
        """
        # FLUX transformer typically outputs (hidden_states, attention_weights)
        # or just hidden_states depending on output_attentions flag
        if isinstance(output, tuple) and len(output) > 1:
            attention_weights = output[1]
        elif hasattr(module, 'attn_output_weights'):
            attention_weights = module.attn_output_weights
        else:
            # If attention weights not directly available, skip
            return

        # Store attention map with metadata
        attention_data = {
            'layer_name': layer_name,
            'timestep': self.current_step,
            'attention_weights': attention_weights.detach().cpu(),
            'shape': attention_weights.shape
        }

        self.attention_maps.append(attention_data)

    def register_hooks(self, transformer):
        """Register forward hooks on transformer attention layers.

        Args:
            transformer: FLUX transformer model
        """
        self.hooks = []

        # Find all attention layers in the transformer
        for name, module in transformer.named_modules():
            # FLUX uses different attention module names
            # Common patterns: 'attn', 'attention', 'cross_attention'
            if any(keyword in name.lower() for keyword in ['attn', 'attention']):
                # Create a closure to capture the layer name
                hook = module.register_forward_hook(
                    lambda m, i, o, n=name: self._attention_hook(m, i, o, n)
                )
                self.hooks.append(hook)

        print(f"Registered {len(self.hooks)} attention hooks")

    def remove_hooks(self):
        """Remove all registered hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

    def clear_maps(self):
        """Clear stored attention maps."""
        self.attention_maps = []
        gc.collect()
        torch.cuda.empty_cache()

    def save_maps(self, prompt: str, sample_id: int):
        """Save collected attention maps to disk.

        Args:
            prompt: The text prompt used for generation
            sample_id: Unique identifier for this sample
        """
        if not self.attention_maps:
            print("No attention maps to save")
            return

        # Create sample directory
        sample_dir = self.save_dir / f"sample_{sample_id:06d}"
        sample_dir.mkdir(parents=True, exist_ok=True)

        # Save metadata
        metadata = {
            'prompt': prompt,
            'sample_id': sample_id,
            'num_timesteps': self.current_step + 1,
            'num_layers': len(set(m['layer_name'] for m in self.attention_maps))
        }

        with open(sample_dir / "metadata.pkl", 'wb') as f:
            pickle.dump(metadata, f)

        # Group attention maps by timestep
        timestep_maps = {}
        for attn_map in self.attention_maps:
            timestep = attn_map['timestep']
            if timestep not in timestep_maps:
                timestep_maps[timestep] = []
            timestep_maps[timestep].append(attn_map)

        # Save each timestep's attention maps
        for timestep, maps in timestep_maps.items():
            timestep_file = sample_dir / f"timestep_{timestep:03d}.pkl"
            with open(timestep_file, 'wb') as f:
                pickle.dump(maps, f)

        print(f"Saved {len(self.attention_maps)} attention maps to {sample_dir}")


def extract_attention_maps(
    model_path: str,
    prompts: List[str],
    save_dir: str = "./data/flux_attention_maps",
    num_inference_steps: int = 50,
    guidance_scale: float = 7.5,
    height: int = 512,
    width: int = 512,
    device: str = "cuda",
    dtype: torch.dtype = torch.float16
):
    """Extract attention maps from FLUX model for given prompts.

    Args:
        model_path: Path to FLUX model or model identifier
        prompts: List of text prompts to generate images from
        save_dir: Directory to save attention maps
        num_inference_steps: Number of denoising steps
        guidance_scale: Guidance scale for generation
        height: Image height
        width: Image width
        device: Device to run on
        dtype: Data type for model
    """
    print(f"Loading FLUX model from {model_path}...")

    # Load FLUX pipeline
    pipeline = FluxPipeline.from_pretrained(
        model_path,
        torch_dtype=dtype
    ).to(device)

    # Initialize extractor
    extractor = AttentionMapExtractor(save_dir=save_dir)

    # Register hooks on transformer
    extractor.register_hooks(pipeline.transformer)

    # Process each prompt
    for sample_id, prompt in enumerate(tqdm(prompts, desc="Generating samples")):
        print(f"\nProcessing prompt {sample_id + 1}/{len(prompts)}: {prompt}")

        # Clear previous maps
        extractor.clear_maps()
        extractor.current_step = 0

        # Custom callback to track timesteps
        def callback(step, timestep, latents):
            extractor.current_step = step

        # Generate image (this will trigger the hooks)
        with torch.no_grad():
            image = pipeline(
                prompt=prompt,
                height=height,
                width=width,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                callback=callback,
                callback_steps=1
            ).images[0]

        # Save the generated image
        image_path = Path(save_dir) / f"sample_{sample_id:06d}" / "generated_image.png"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(image_path)

        # Save attention maps
        extractor.save_maps(prompt, sample_id)

        # Clean up
        gc.collect()
        torch.cuda.empty_cache()

    # Remove hooks
    extractor.remove_hooks()

    print(f"\nExtraction complete! Data saved to {save_dir}")


def main():
    """Main function for command-line usage."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Extract cross-attention maps from FLUX model"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to FLUX model or HuggingFace model ID"
    )
    parser.add_argument(
        "--prompts_file",
        type=str,
        help="Path to text file with prompts (one per line)"
    )
    parser.add_argument(
        "--prompt",
        type=str,
        help="Single prompt to use"
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="./data/flux_attention_maps",
        help="Directory to save attention maps"
    )
    parser.add_argument(
        "--num_inference_steps",
        type=int,
        default=50,
        help="Number of denoising steps"
    )
    parser.add_argument(
        "--guidance_scale",
        type=float,
        default=7.5,
        help="Guidance scale"
    )
    parser.add_argument(
        "--height",
        type=int,
        default=512,
        help="Image height"
    )
    parser.add_argument(
        "--width",
        type=int,
        default=512,
        help="Image width"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run on"
    )

    args = parser.parse_args()

    # Load prompts
    if args.prompts_file:
        with open(args.prompts_file, 'r') as f:
            prompts = [line.strip() for line in f if line.strip()]
    elif args.prompt:
        prompts = [args.prompt]
    else:
        # Default prompts for testing
        prompts = [
            "A beautiful sunset over the ocean",
            "A cat sitting on a windowsill",
            "A futuristic city with flying cars"
        ]
        print("No prompts provided, using default test prompts")

    # Extract attention maps
    extract_attention_maps(
        model_path=args.model_path,
        prompts=prompts,
        save_dir=args.save_dir,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        height=args.height,
        width=args.width,
        device=args.device
    )


if __name__ == "__main__":
    main()
