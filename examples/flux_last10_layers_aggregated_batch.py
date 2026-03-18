"""Extract and aggregate cross-attention from last 10 layers of FLUX single_transformer_blocks for multiple prompts."""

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
import json
json_path = "/root/autodl-tmp/DiffusionProbe-update-new/data/flux_attention_maps/prompt-1000.json"
# -------------------------------
# 生成 200 条示例 prompt（可以换成你的实际 prompt）
with open(json_path, 'r', encoding='utf-8') as f:
    prompts_dict = json.load(f)

def extract_aggregated_attention_batch():
    """Extract aggregated cross-attention from last 10 layers for multiple prompts."""
    print("=" * 60)
    print("FLUX Last 10 Layers Aggregated Cross-Attention - Batch Mode")
    print("=" * 60)

    # Load FLUX model
    model_path = "/root/autodl-tmp/FLUX"
    pipeline = FluxPipeline.from_pretrained(
        model_path,
        torch_dtype=torch.float16
    ).to("cuda")
    tokenizer = pipeline.tokenizer
    # Configure hook for memory efficiency
    config = AttentionHookConfig(
        capture_cross_attention=True,
        capture_self_attention=False,
        store_fp16=True,
        store_on_cpu=True,
        aggregate_layers=True,
        only_last_n_layers=10,
    )

    # Create hook with auto-detection
    hook = create_flux_hook(
        pipeline.transformer,
        config=config,
        auto_detect_seq_len=True,
        height=1024,
        width=1024,
        txt_seq_len=512
    )

    save_dir = Path("./data/flux_attention_maps/batch_1000")
    save_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------
    # 循环处理每个 prompt
    all_attention_maps = []
    prompts = [prompts_dict[str(i)] for i in range(0, 1000) if str(i) in prompts_dict]
    for idx, prompt in enumerate(prompts):
        current_id = idx + 1  # 对应 JSON 中的原始序号
        print(f"\n[Processing {current_id}/1000]: {prompt[:70]}...")

        def callback(pipeline, step, timestep, callback_kwargs):
            hook.set_timestep(step)
            print(f"  Step {step}/20")
            return {}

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
        hook.aggregate_and_store()
        attention_maps = hook.get_attention_maps()

        # 保存每条 prompt 的结果
        all_attention_maps.append({
            "prompt": prompt,
            "attention_maps": attention_maps
        })

        # 保存生成图片
        image.save(save_dir / f"image_{current_id:03d}.png")

        # 清理 hook 内存
        hook.clear_store()

    # -------------------------------
    # 保存所有 prompt 的 attention map 到 PKL
    with open(save_dir / "batch_1000_attention_maps_last.pkl", 'wb') as f:
        pickle.dump(all_attention_maps, f)

    print(f"\nFinished processing 200 prompts. Results saved to {save_dir}")
    hook.remove_hooks()

if __name__ == "__main__":
    extract_aggregated_attention_batch()
