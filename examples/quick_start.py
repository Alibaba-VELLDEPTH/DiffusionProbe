"""Quick start example for DiffusionProbe.

This script demonstrates the complete workflow:
1. Load configuration
2. Prepare data
3. Train model
4. Evaluate results
"""

import torch
from pathlib import Path

from diffusion_probe.config import load_config
from diffusion_probe.models import DynamicEncoderNoAttention
from diffusion_probe.training.dataset import AttentionDataset, collate_attention_dicts
from diffusion_probe.training.trainer import Trainer
from diffusion_probe.utils.preprocessing import load_data
from torch.utils.data import DataLoader
import random


def main():
    """Run quick start example."""
    print("=" * 60)
    print("DiffusionProbe Quick Start Example")
    print("=" * 60)

    # 1. Load configuration
    print("\n[1/5] Loading configuration...")
    config = load_config('config.yaml')
    config.training.mode = 'clip'
    config.training.num_epochs = 10  # Reduced for quick demo
    print(f"✓ Configuration loaded")
    print(f"  - Mode: {config.training.mode}")
    print(f"  - Batch size: {config.training.batch_size}")
    print(f"  - Epochs: {config.training.num_epochs}")

    # 2. Prepare data
    print("\n[2/5] Preparing data...")
    combined_indices, scores, timesteps, samples_list = load_data(config, mode='clip')
    print(f"✓ Data loaded")
    print(f"  - Total samples: {len(combined_indices)}")
    print(f"  - Score range: {min(scores):.2f} to {max(scores):.2f}")

    # 3. Create datasets
    print("\n[3/5] Creating datasets...")
    indices = list(range(len(combined_indices)))
    random.shuffle(indices)
    train_split = int(0.8 * len(indices))

    train_dataset = AttentionDataset(
        [combined_indices[i] for i in indices[:train_split]],
        [scores[i] for i in indices[:train_split]],
        [timesteps[i] for i in indices[:train_split]],
        samples_list,
        mode='clip'
    )

    val_dataset = AttentionDataset(
        [combined_indices[i] for i in indices[train_split:]],
        [scores[i] for i in indices[train_split:]],
        [timesteps[i] for i in indices[train_split:]],
        samples_list,
        mode='clip'
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=4,
        collate_fn=collate_attention_dicts
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_attention_dicts
    )

    print(f"✓ Datasets created")
    print(f"  - Training: {len(train_dataset)} samples")
    print(f"  - Validation: {len(val_dataset)} samples")

    # 4. Create model and trainer
    print("\n[4/5] Creating model...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DynamicEncoderNoAttention().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.training.optimizer.lr,
        weight_decay=config.training.optimizer.weight_decay
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        patience=config.training.scheduler.patience,
        factor=config.training.scheduler.factor
    )

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        checkpoint_path='./checkpoints/quick_start'
    )

    print(f"✓ Model created")
    print(f"  - Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"  - Device: {device}")

    # 5. Train
    print("\n[5/5] Training model...")
    print("-" * 60)
    trainer.train(num_epochs=config.training.num_epochs)
    print("-" * 60)

    print("\n" + "=" * 60)
    print("✓ Quick start complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Check tensorboard: tensorboard --logdir checkpoints/quick_start/runs")
    print("  2. View loss curve: checkpoints/quick_start/loss_curve.png")
    print("  3. Load best model: checkpoints/quick_start/best_model.pth")
    print("\nFor full training, edit config.yaml and run:")
    print("  python -m diffusion_probe.training.train_clip")


if __name__ == '__main__':
    main()
