import pickle
from pathlib import Path
import torch
from diffusers import FluxPipeline
import json

def process_and_split_attention(
    pkl_file: str,
    prompt_json: str,
    model_path: str,
    save_dir: str,
    device="cuda"
):
    """
    处理 attention 并拆分为单条 prompt 的 pkl：
    1. 平均 timestep tensor
    2. 按 prompt token 数截取
    3. reshape 4096 -> 64x64
    4. 保存单条 pkl
    返回 samples_list，每条包含 attention_path
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # 1️⃣ 加载 FLUX pipeline
    print("Loading FLUX pipeline...")
    pipeline = FluxPipeline.from_pretrained(model_path, torch_dtype=torch.bfloat16).to(device)
    tokenizer = pipeline.tokenizer
    print("Pipeline and tokenizer loaded.")

    # 2️⃣ 加载 prompts
    prompt_json = Path(prompt_json)
    if not prompt_json.exists():
        raise FileNotFoundError(f"{prompt_json} not found")
    with open(prompt_json, "r", encoding="utf-8") as f:
        prompts = json.load(f)

    # 3️⃣ 获取每条 prompt token 数
    token_lengths = {}
    for idx, prompt in prompts.items():
        tokens = tokenizer(prompt)["input_ids"]
        token_lengths[int(idx)] = len(tokens)

    # 4️⃣ 加载 attention pkl
    pkl_file = Path(pkl_file)
    if not pkl_file.exists():
        raise FileNotFoundError(f"{pkl_file} not found")
    with open(pkl_file, "rb") as f:
        data_list = pickle.load(f)

    samples_list = []

    for idx, entry in enumerate(data_list):
        # entry 是 dict: {timestep: [tensor_dicts]}
        attention_maps = entry.get("attention_maps", {})
        if not attention_maps:
            print(f"Prompt {idx}: missing attention_maps, skipping")
            continue

        tensors = []
        for timestep, tensor_list in attention_maps.items():
            for t_data in tensor_list:
                t = t_data.get("weights")
                if t is None:
                    t = t_data.get("tensor")
                if t is not None:
                    tensors.append(t)

        if not tensors:
            print(f"Prompt {idx}: no valid tensors across timesteps, skipping")
            continue

        # 平均所有 timestep tensor
        avg_tensor = torch.mean(torch.stack(tensors), dim=0)  # [1, 4096, 512]

        # 截取 token 数
        n_tokens = token_lengths.get(idx + 1, avg_tensor.shape[-1])
        avg_tensor = avg_tensor[:, :, :n_tokens]

        # reshape 4096 -> 64x64
        B, H, N = avg_tensor.shape
        avg_tensor = avg_tensor.view(B, 64, 64, N)       # [1, 64, 64, n_tokens]
        avg_tensor = avg_tensor.permute(0, 3, 1, 2)      # [1, n_tokens, 64, 64]

        # 保存单条 pkl
        attention_path = save_dir / f"attention_{idx+1:03d}.pkl"
        with open(attention_path, "wb") as f_out:
            pickle.dump(avg_tensor, f_out)

        samples_list.append({
            "attention_path": str(attention_path)
        })

        print(f"Prompt {idx+1}: processed tensor shape = {avg_tensor.shape}, saved to {attention_path}")

    # 保存更新后的 samples_list
    with open(save_dir / "all_samples_final.pkl", "wb") as f:
        pickle.dump(samples_list, f)

    print(f"\nTotal {len(samples_list)} attention files created in {save_dir}")
    return samples_list


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Process and split FLUX attention pkl")
    parser.add_argument("--pkl_file", type=str, required=True)
    parser.add_argument("--prompt_json", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    process_and_split_attention(
        args.pkl_file,
        args.prompt_json,
        args.model_path,
        args.save_dir,
        args.device
    )
