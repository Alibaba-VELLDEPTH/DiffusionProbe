#!/bin/bash
# run_flux_full_pipeline.sh
# -------------------------
# 一键运行完整流程：
# 1️⃣ 提取 FLUX 注意力 map
# 2️⃣ 处理 attention map (reshape、token 截取、平均)
# 3️⃣ 使用处理后的 attention map 训练 aesthetics 模型

# ----------------------------------
# Step 1: 提取 FLUX attention map
# 输出原始 attention map 到 batch_1000_attention_maps_last.pkl
echo "Step 1: Extracting FLUX attention maps..."
python /root/autodl-tmp/DiffusionProbe-update-new/examples/flux_last10_layers_aggregated_batch.py

# ----------------------------------
# Step 2: 处理 attention map
# - 平均每个 timestep 的 tensor
# - 按 prompt token 数截取
# - 将 4096 序列 reshape 为 64x64
# - 保存为 batch_1000_processed_attention.pkl
echo "Step 2: Processing attention maps..."
python /root/autodl-tmp/DiffusionProbe-update-new/get_trainingdata.py \
    --pkl_file /root/autodl-tmp/DiffusionProbe-update-new/data/flux_attention_maps/batch_1000_attention_maps_last.pkl \
    --prompt_json /root/autodl-tmp/DiffusionProbe-update-new/data/flux_attention_maps/prompt-1000.json \
    --model_path /root/autodl-tmp/FLUX \
    --save_dir /root/autodl-tmp/DiffusionProbe-update-new/data/flux_attention_maps

# ----------------------------------
# Step 3: 训练 aesthetics 模型
# 使用上一步生成的 processed attention map
# 训练结果和模型保存在 config 里指定的路径
echo "Step 3: Training aesthetics model..."
python /root/autodl-tmp/DiffusionProbe-update-new/diffusion_probe/training/train_aesthetics.py \
    --config /root/autodl-tmp/DiffusionProbe-update-new/diffusion_probe/configs/train_aesthetics.yaml

# ----------------------------------
# ✅ 全流程完成
echo "All steps finished. Processed attention maps and trained model are ready."
