#!/bin/bash

# Train aesthetic quality score prediction model

export HF_ENDPOINT=https://hf-mirror.com

# Set GPU device
CUDA_VISIBLE_DEVICES=2 python -m diffusion_probe.training.train_aesthetics \
    --config config.yaml \
    --batch_size 128 \
    --num_epochs 100 \
    --device cuda
