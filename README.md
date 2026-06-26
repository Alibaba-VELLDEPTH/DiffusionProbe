<p align="center">
  <img src="logoshow.png" width="700">
</p>

<h1 align="center">
Diffusion Probe: Generated Image Result Prediction Using CNN Probes
</h1>


<p align="center">

<a href="https://arxiv.org/abs/2602.23783">
<img src="https://img.shields.io/badge/ArXiv-2602.23783-b31b1b.svg">

</p>

## 📖 Introduction

This repository contains the official implementation of **Diffusion Probe: Generated Image Result Prediction Using CNN Probes**, which has been accepted as a **poster at CVPR 2026**.

DiffusionProbe studies the relationship between **cross-attention maps in diffusion models** and the **quality of generated images**.  
We introduce a probing framework that leverages **CNN-based probes** to predict the quality of generated images directly from internal attention representations of diffusion models.

---

## 📰 Latest News

- **[2026.06]** 🚀 We have released the inference weights, training set, and test set on [ModelScope](https://www.modelscope.cn/models/iBooker/DiffusionProbe).
- **[2026.02]** 🎉 Our paper *Diffusion Probe: Generated Image Result Prediction Using CNN Probes* is accepted as a **poster at CVPR 2026**.  
- **[2026.02]** 📄 ArXiv version released: https://arxiv.org/abs/2602.23783  
- More updates will be released soon.

---

## 🤖 Supported Models

Currently supported diffusion models:

- FLUX.1

More models will be supported in future updates.

---

## Features

- 🔍 **Attention Map Analysis**: Extract and analyze attention maps from Stable Diffusion models
- 📊 **Quality Prediction**: Train models to predict CLIP scores and aesthetic quality from attention patterns
- 🎯 **Modular Architecture**: Clean, extensible codebase with separate modules for data collection, training, and evaluation
- ⚡ **Efficient Training**: Supports checkpoint recovery, TensorBoard logging, and distributed training
- 📈 **Comprehensive Metrics**: MSE, Pearson correlation, and visualization tools

## Installation

### Requirements

- Python 3.10+
- CUDA-capable GPU (recommended)
- 16GB+ RAM

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/DiffusionProbe.git
cd DiffusionProbe

# Create conda environment
conda create -n diffusion_probe python=3.10
conda activate diffusion_probe

# Install PyTorch (adjust for your CUDA version)
conda install pytorch torchvision pytorch-cuda=12.2 -c pytorch -c nvidia

# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .
```

## Quick Start

### 1. Prepare Configuration

Edit `config.yaml` to set your data paths and training parameters:

```yaml
data:
  base_path: "./data"
  round_numbers: [1, 6]
  num_timesteps: 51

training:
  mode: "clip"  # or "aesthetics"
  batch_size: 128
  num_epochs: 100
```

### 2. Collect Attention Maps

If you need to collect attention maps from Stable Diffusion:

```bash
python -m flux_last10_layers_aggregated_batch.py 

python /root/autodl-tmp/DiffusionProbe-update-new/get_trainingdata.py \
    --pkl_file /root/autodl-tmp/DiffusionProbe-update-new/data/flux_attention_maps/batch_1000_attention_maps_last.pkl \
    --prompt_json /root/autodl-tmp/DiffusionProbe-update-new/data/flux_attention_maps/prompt-1000.json \
    --model_path /root/autodl-tmp/FLUX \
    --save_dir /root/autodl-tmp/DiffusionProbe-update-new/data/flux_attention_maps
```

### 3. Train CLIP Score Predictor

```bash
python -m diffusion_probe.training.train_clip \
    --config config.yaml \
    --batch_size 128 \
    --num_epochs 100
```

### 4. Train Aesthetic Score Predictor

```bash
python -m diffusion_probe.training.train_aesthetics \
    --config config.yaml \
    --batch_size 128 \
    --num_epochs 100
```

### 5. Monitor Training

```bash
tensorboard --logdir checkpoints/clip_training/runs
```

## Project Structure

```
DiffusionProbe/
├── diffusion_probe/           # Main package
│   ├── config.py              # Configuration management
│   ├── data_collection/       # Data collection modules
│   ├── models/                # Neural network models
│   ├── training/              # Training scripts and utilities
│   ├── evaluation/            # Evaluation and metrics
│   └── utils/                 # Utility functions
├── scripts/                   # Shell scripts for training
├── examples/                  # Usage examples
├── tests/                     # Unit tests
├── docs/                      # Documentation
├── config.yaml                # Configuration file
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Model Architecture

DiffusionProbe uses a **Dynamic Encoder** architecture inspired by UNet2D:

- **Input**: Variable-length dictionaries of attention maps (zero-padded to fixed size)
- **Encoder**: 4 downsampling blocks with ResNet layers
- **Time Embedding**: Incorporates diffusion timestep information
- **Output**: Scalar quality score prediction

Two variants are available:
- `DynamicEncoder`: With self-attention layers
- `DynamicEncoderNoAttention`: Without attention

## Configuration

Key configuration options in `config.yaml`:

```yaml
# Data settings
data:
  base_path: "./data"
  round_numbers: [1] # Currently unified to round 1
  num_timesteps: 51 # Currently set to 1/5 of the total diffusion steps (can be modified in utils/preprocessing.py line 85)
  train_val_split: 0.8

# Training settings
training:
  mode: "clip"  # or "aesthetics"
  batch_size: 64
  num_epochs: 50
  optimizer:
    lr: 0.0003
    weight_decay: 0.00001
  scheduler:
    patience: 2
    factor: 0.5
```

## 🙏 Acknowledgement

This work is supported in part by the **Summit Advancement Disciplines of Zhejiang Province through Zhejiang Gongshang University – Statistics**. We gratefully acknowledge the support that made this research possible.

---

## 📜 License

This project is released under the **MIT License**.  
See the `LICENSE` file for more details.

---

## 📚 Citation

If you find this work useful for your research, please consider citing:

```bibtex
@misc{cui2026diffusionprobegeneratedimage,
      title={Diffusion Probe: Generated Image Result Prediction Using CNN Probes}, 
      author={Benlei Cui and Bukun Huang and Zhizeng Ye and Xuemei Dong and Tuo Chen and Hui Xue and Dingkang Yang and Longtao Huang and Jingqun Tang and Haiwen Hong},
      year={2026},
      eprint={2602.23783},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2602.23783}, 
}
