#!/usr/bin/env python3
"""
Gradio demo for DiffusionProbe: predict image quality score from FLUX attention maps.

Usage:
    python app.py --flux_model_path /path/to/flux-model --encoder_weights /path/to/checkpoint.pth
"""
import argparse
import sys
import tempfile
from pathlib import Path

import torch
import gradio as gr

from diffusion_probe.models.encoder import DynamicEncoder
from diffusion_probe.data_collection.flux_attention_hook import AttentionHookConfig, create_flux_hook


# ── globals set at startup ────────────────────────────────────────────────────
PIPELINE = None
ENCODER = None
DEVICE = "cuda"
TOKENIZER = None


def load_models(flux_model_path: str, encoder_weights: str, device: str):
    """Load FLUX pipeline and trained DynamicEncoder once at startup."""
    global PIPELINE, ENCODER, DEVICE, TOKENIZER

    DEVICE = device
    print(f"Loading FLUX pipeline from {flux_model_path} ...")
    from diffusers import FluxPipeline
    PIPELINE = FluxPipeline.from_pretrained(flux_model_path, torch_dtype=torch.float16).to(device)
    TOKENIZER = PIPELINE.tokenizer
    print("FLUX pipeline loaded.")

    print(f"Loading DynamicEncoder from {encoder_weights} ...")
    checkpoint = torch.load(encoder_weights, map_location=device, weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    ENCODER = DynamicEncoder()
    ENCODER.load_state_dict(state_dict)
    ENCODER.to(device)
    ENCODER.eval()
    print("DynamicEncoder loaded.")


def process_attention_map(attention_maps, token_length: int) -> torch.Tensor:
    """Convert attention_maps dict (timestep -> list of dicts) to [1, n_tokens, 64, 64]."""
    tensors = []
    for _timestep, t_list in attention_maps.items():
        for entry in t_list:
            t = entry.get("weights") or entry.get("tensor")
            if t is not None:
                tensors.append(t)

    if not tensors:
        raise ValueError("No valid tensors found in attention_maps.")

    avg = torch.mean(torch.stack(tensors), dim=0)   # [1, 4096, 512]
    avg = avg[:, :, :token_length]                   # [1, 4096, n_tokens]
    B, H, N = avg.shape
    avg = avg.view(B, 64, 64, N).permute(0, 3, 1, 2)  # [1, n_tokens, 64, 64]
    return avg


def run_inference(
    prompt: str,
    score_mean: float,
    score_std: float,
    num_steps: int,
    txt_seq_len: int,
):
    """Core inference: generate image, extract attention, predict score."""
    if PIPELINE is None or ENCODER is None:
        raise gr.Error("Models are not loaded. Please restart the app with valid model paths.")

    if not prompt.strip():
        raise gr.Error("Please enter a prompt.")

    # ── attention hook ────────────────────────────────────────────────────────
    hook_config = AttentionHookConfig(
        capture_cross_attention=True,
        capture_self_attention=False,
        store_fp16=True,
        store_on_cpu=True,
        aggregate_layers=True,
        only_last_n_layers=10,
    )
    hook = create_flux_hook(
        PIPELINE.transformer,
        config=hook_config,
        auto_detect_seq_len=True,
        height=1024,
        width=1024,
        txt_seq_len=txt_seq_len,
    )

    def callback(pipeline, step, timestep, callback_kwargs):
        hook.set_timestep(step)
        return {}

    # ── generate image ────────────────────────────────────────────────────────
    with torch.no_grad():
        image = PIPELINE(
            prompt=prompt,
            num_inference_steps=num_steps,
            height=1024,
            width=1024,
            callback_on_step_end=callback,
            callback_on_step_end_tensor_inputs=["latents"],
        ).images[0]

    hook.aggregate_and_store()
    attention_maps = hook.get_attention_maps()
    hook.remove_hooks()

    # ── process attention map ─────────────────────────────────────────────────
    token_ids = TOKENIZER(prompt)["input_ids"]
    n_tokens = len(token_ids)
    processed = process_attention_map(attention_maps, n_tokens).to(DEVICE).float()

    # ── predict score ─────────────────────────────────────────────────────────
    with torch.no_grad():
        score_norm = ENCODER([processed], torch.tensor([0], device=DEVICE)).item()

    raw_score = score_norm * score_std + score_mean

    return image, f"{raw_score:.4f}"


# ── Gradio UI ─────────────────────────────────────────────────────────────────
def build_ui() -> gr.Blocks:
    with gr.Blocks(title="DiffusionProbe") as demo:
        gr.Markdown("# DiffusionProbe\nGenerate an image with FLUX and predict its quality score.")

        with gr.Row():
            with gr.Column(scale=2):
                prompt_box = gr.Textbox(
                    label="Prompt",
                    placeholder="A photo of an astronaut riding a horse on Mars",
                    lines=3,
                )
                with gr.Accordion("Advanced settings", open=False):
                    score_mean = gr.Number(
                        label="Score mean (denormalization)",
                        value=5.8445,
                        info="Aesthetic default: 5.8445",
                    )
                    score_std = gr.Number(
                        label="Score std (denormalization)",
                        value=0.4164,
                        info="Aesthetic default: 0.4164",
                    )
                    num_steps = gr.Slider(
                        label="Inference steps",
                        minimum=10,
                        maximum=50,
                        step=1,
                        value=20,
                    )
                    txt_seq_len = gr.Slider(
                        label="Text sequence length",
                        minimum=64,
                        maximum=512,
                        step=64,
                        value=512,
                    )
                run_btn = gr.Button("Generate & Score", variant="primary")

            with gr.Column(scale=3):
                output_image = gr.Image(label="Generated Image", type="pil")
                output_score = gr.Textbox(label="Predicted Score", interactive=False)

        run_btn.click(
            fn=run_inference,
            inputs=[prompt_box, score_mean, score_std, num_steps, txt_seq_len],
            outputs=[output_image, output_score],
        )

    return demo


# ── entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DiffusionProbe Gradio demo")
    parser.add_argument("--flux_model_path", type=str, required=True,
                        help="Path to FLUX model directory")
    parser.add_argument("--encoder_weights", type=str, required=True,
                        help="Path to trained DynamicEncoder checkpoint (.pth)")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device: cuda or cpu")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true",
                        help="Create a public Gradio share link")
    args = parser.parse_args()

    load_models(args.flux_model_path, args.encoder_weights, args.device)

    demo = build_ui()
    demo.launch(server_port=args.port, share=args.share)
