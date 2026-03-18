#!/bin/bash

# Train CLIP score prediction model

export HF_ENDPOINT=https://hf-mirror.com

# Set GPU device
CUDA_VISIBLE_DEVICES=6 python -m diffusion_probe.training.train_clip \
    --config config.yaml \
    --batch_size 128 \
    --num_epochs 100 \
    --device cuda
