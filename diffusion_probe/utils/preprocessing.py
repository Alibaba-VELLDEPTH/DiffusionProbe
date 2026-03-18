"""Data preprocessing utilities."""

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import json
from .clip_scorer import CLIPScorer
from .iqa_evaluator import ImageQualityEvaluator


def load_data(config, mode: str = 'clip') -> Tuple[List[Tuple[str, int]], List[float], List[int], List[Dict]]:
    """
    Load and prepare dataset metadata with score computation.
    This version assumes prompts and images are explicitly defined in config:
        config.data.prompt_json: JSON 文件，key为样本编号，value为提示词
        config.data.image_folder: 图片文件夹路径，文件名如 image_001.png
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    samples_list = []
    scores_dict = {}
    timesteps_dict = {}
    sample_ids = []
    round_dir = Path(config.data.round_dir_template.format(round_num=1))
    # 1️⃣ 加载 scorer
    if mode == 'clip':
        scorer = CLIPScorer(model_path=config.data.clip_model_path, device=device)
    else:
        scorer = ImageQualityEvaluator(device=device)

    # 2️⃣ 读取 prompt JSON
    prompt_json_path = Path(config.data.prompt_json)
    image_folder = Path(config.data.image_folder)
    if not prompt_json_path.exists():
        raise FileNotFoundError(f"Prompt JSON not found: {prompt_json_path}")
    if not image_folder.exists():
        raise FileNotFoundError(f"Image folder not found: {image_folder}")
    with open(prompt_json_path, "r", encoding="utf-8") as f:
        prompts = json.load(f)

    # 3️⃣ 遍历所有样本
    for idx, prompt in enumerate(prompts.values()):
        sample_id = str(idx + 1)  # 这里用 idx + 1 作为 sample_id，如果你想从 0 开始可以直接 str(idx)

        # 构建 image 路径
        img_filename = f"image_{int(idx)+1:03d}.png"
        img_path = image_folder / img_filename
        if not img_path.exists():
            print(f"Warning: image not found for prompt {sample_id}: {img_path}")
    
        # 构建 attention 路径
        attention_filename = f"attention_{int(idx)+1:03d}.pkl"
        attention_path = round_dir / attention_filename
        if not attention_path.exists():
            print(f"Warning: attention file not found for prompt {sample_id}: {attention_path}")
    
        # 构建 sample dict
        sample = {
            "sample_id": sample_id,
            "prompt": prompt,
            "image_path": img_path,
            "attention_path": attention_path
        }
        samples_list.append(sample)
        sample_ids.append(sample_id)
    
        # 计算 score
        image = Image.open(img_path).convert("RGB")
        if mode == "clip":
            score = scorer.compute_score(image, prompt)
        else:
            score = scorer.evaluate(image)
        scores_dict[sample_id] = score
    # # 4️⃣ 生成 timestep 信息
    # timesteps_dict = {}
    # for sample_id in sample_ids:
    #     for t in range(config.data.num_timesteps):
    #         timestep_id = (sample_id, t)
    #         timesteps_dict[timestep_id] = t
    timesteps_dict = {(sample_id, 4): 4 for sample_id in sample_ids}
    # 5️⃣ 整合返回
    combined_indices = []
    scores = []
    timesteps = []

    for sample_id in tqdm(sample_ids, desc="Integrating samples"):
        for timestep_id, t in timesteps_dict.items():
            if timestep_id[0] == sample_id:
                combined_indices.append(timestep_id)
                scores.append(scores_dict[sample_id])
                timesteps.append(t)

    # 6️⃣ 归一化 scores
    scores = np.array(scores)
    score_mean = np.mean(scores)
    score_std = np.std(scores)
    scores = (scores - score_mean) / score_std

    print(f"Total samples: {len(samples_list)}")
    print(f"Score statistics: mean={score_mean:.4f}, std={score_std:.4f}")

    return combined_indices, scores.tolist(), list(timesteps), samples_list


def plot_score_distribution(
    scores: List[float],
    mode: str,
    base_path: str,
    results_path: str,
    normalized: bool = False
):
    """Plot score distribution histogram.

    Args:
        scores: List of scores
        mode: 'clip' or 'aesthetics'
        base_path: Base directory path
        results_path: Results subdirectory
        normalized: Whether scores are normalized
    """
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    plt.figure(figsize=(12, 6))
    label = f"{'Normalized' if normalized else 'Original'} {'CLIP' if mode == 'clip' else 'Aesthetics'} Score"
    color = 'green' if normalized else 'blue'

    plt.hist(scores, bins=50, alpha=0.7, color=color, label=label)
    plt.title(f"{label} Distribution")
    plt.xlabel(label)
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Save plot
    output_dir = Path(base_path) / results_path
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{'normalized' if normalized else 'original'}_{mode}_distribution.png"
    plt.savefig(output_dir / filename)
    plt.close()


# Import torch here to avoid circular dependency
import torch
