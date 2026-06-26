#!/usr/bin/env python3
"""
inference.py - end-to-end attention-to-score inference using FLUX + trained DynamicEncoder
"""
import sys
sys.path.append("/root/autodl-tmp/DiffusionProbe-Github")
import torch
from pathlib import Path
import pickle
import json
from PIL import Image
from diffusers import FluxPipeline
import argparse

# 你的训练模型类
from diffusion_probe.models.encoder import DynamicEncoder  

# -----------------------------
def process_attention_map(attention_maps, token_length):
    """
    将 attention_maps dict (timestep -> list of tensors) 转为 [1, n_tokens, 64, 64] tensor
    """
    tensors = []
    for timestep, t_list in attention_maps.items():
        for t_entry in t_list:
            t = t_entry.get("weights")
            if t is None:
                t = t_entry.get("tensor")
            if t is not None:
                tensors.append(t)

    if not tensors:
        raise ValueError("No valid tensors found in attention_maps")

    # 平均所有 timestep
    avg_tensor = torch.mean(torch.stack(tensors), dim=0)  # [1, 4096, 512]
    avg_tensor = avg_tensor[:, :, :token_length]          # 截取 n_tokens
    B, H, N = avg_tensor.shape
    avg_tensor = avg_tensor.view(B, 64, 64, N)           # reshape 4096->64x64
    avg_tensor = avg_tensor.permute(0, 3, 1, 2)          # [1, n_tokens, 64, 64]
    return avg_tensor

# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=str, required=True, help="Input text prompt")
    parser.add_argument("--flux_model_path", type=str, required=True, help="Path to FLUX model")
    parser.add_argument("--encoder_weights", type=str, required=True, help="Trained DynamicEncoder weights")
    parser.add_argument("--image_path", type=str, required=True, help="Path to dave image")
    parser.add_argument("--device", type=str, default="cuda", help="Device to run inference")
    parser.add_argument("--txt_seq_len", type=int, default=512)
    args = parser.parse_args()

    device = args.device

    # -----------------------------
    # 1️⃣ 加载 FLUX pipeline
    print("Loading FLUX pipeline...")
    pipeline = FluxPipeline.from_pretrained(args.flux_model_path, torch_dtype=torch.float16).to(device)
    tokenizer = pipeline.tokenizer
    print("Pipeline loaded.")

    # -----------------------------
    # 2️⃣ 配置 attention hook
    from diffusion_probe.data_collection.flux_attention_hook import AttentionHookConfig, create_flux_hook
    hook_config = AttentionHookConfig(
        capture_cross_attention=True,
        capture_self_attention=False,
        store_fp16=True,
        store_on_cpu=True,
        aggregate_layers=True,
        only_last_n_layers=10
    )
    hook = create_flux_hook(
        pipeline.transformer,
        config=hook_config,
        auto_detect_seq_len=True,
        height=1024,
        width=1024,
        txt_seq_len=args.txt_seq_len
    )

    # -----------------------------
    # 3️⃣ 生成图像并提取 attention map
    print(f"Generating image and extracting attention map for prompt: {args.prompt[:80]}...")
    def callback(pipeline, step, timestep, callback_kwargs):
        hook.set_timestep(step)
        return {}

    with torch.no_grad():
        image = pipeline(
            prompt=args.prompt,
            num_inference_steps=20,
            height=1024,
            width=1024,
            callback_on_step_end=callback,
            callback_on_step_end_tensor_inputs=["latents"]
        ).images[0]

    hook.aggregate_and_store()
    attention_maps = hook.get_attention_maps()
    hook.remove_hooks()
    
    # 保存图片
    image_save_path = Path(args.image_path)
    image_save_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(image_save_path)
    print(f"Image saved to {image_save_path}")
    # -----------------------------
    # 4️⃣ 处理 attention map
    token_ids = tokenizer(args.prompt)["input_ids"]
    n_tokens = len(token_ids)
    processed_tensor = process_attention_map(attention_maps, n_tokens).to(device).float()  # [1, n_tokens, 64, 64]

    # -----------------------------
    # 5️⃣ 加载训练好的 DynamicEncoder
    print("Loading trained DynamicEncoder model...")
    # encoder_model = DynamicEncoder()
    # encoder_model.load_state_dict(torch.load(args.encoder_weights, map_location=device,weights_only=False))
    # encoder_model.to(device)
    # encoder_model.eval()
    checkpoint = torch.load(args.encoder_weights, map_location=device,weights_only=False)
    
    # 确认里面有 model_state_dict
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        # 如果不是训练快照，而是直接保存的 state_dict
        state_dict = checkpoint
    encoder_model = DynamicEncoder()
    # 加载模型
    encoder_model.load_state_dict(state_dict)
    encoder_model.to(device)
    encoder_model.eval()
    # -----------------------------
    # 6️⃣ 预测分数
    with torch.no_grad():
        # 只输入一个样本，timestep=0
        score_tensor = encoder_model([processed_tensor], torch.tensor([0], device=device))
        score_val = score_tensor.item()

    # 根据训练数据反归一化
    mean = 5.8445
    std = 0.5164
    raw_score = score_val * std + mean
    
    print(f"原始分数: {raw_score}")


if __name__ == "__main__":
    main()
