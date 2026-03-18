"""Training script for aesthetic quality score prediction."""

import os
import sys
import torch
import random
import argparse
import multiprocessing
from pathlib import Path
from torch.utils.data import DataLoader
from pytorch_lightning import seed_everything

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from diffusion_probe.config import load_config
from diffusion_probe.models import DynamicEncoder
from diffusion_probe.training.dataset import AttentionDataset, collate_attention_dicts
from diffusion_probe.training.trainer import Trainer
from diffusion_probe.utils.preprocessing import load_data


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train aesthetic quality score prediction model')
    parser.add_argument('--config', type=str, default=None, help='Path to config file')
    parser.add_argument('--batch_size', type=int, default=None, help='Batch size')
    parser.add_argument('--num_epochs', type=int, default=None, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=None, help='Learning rate')
    parser.add_argument('--device', type=str, default=None, help='Device (cuda/cpu)')
    return parser.parse_args()


def main():
    """Main training function."""
    # Parse arguments
    args = parse_args()

    # Set random seed
    seed_everything(42)

    # Load configuration
    config = load_config(args.config)
    config.training.mode = 'aesthetics'

    # Override config with command line arguments
    if args.batch_size is not None:
        config.training.batch_size = args.batch_size
    if args.num_epochs is not None:
        config.training.num_epochs = args.num_epochs
    if args.lr is not None:
        config.training.optimizer.lr = args.lr

    # Set device
    device = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load data
    print("Loading data...")
    combined_indices, scores, timesteps, samples_list = load_data(config, mode='aesthetics')
    print(f"Loaded {len(combined_indices)} samples")
    print(f"Aesthetic score range: {min(scores):.2f} - {max(scores):.2f}")
    print(f"Timestep range: {min(timesteps):.2f} - {max(timesteps):.2f}")
    # Split train/val
    indices = list(range(len(combined_indices)))
    random.shuffle(indices)

    train_split = int(config.data.train_val_split * len(indices))
    train_indices = indices[:train_split]
    val_indices = indices[train_split:]

    # Create datasets
    train_dataset = AttentionDataset(
        [combined_indices[i] for i in train_indices],
        [scores[i] for i in train_indices],
        [timesteps[i] for i in train_indices],
        samples_list,
        mode='aesthetics'
    )

    val_dataset = AttentionDataset(
        [combined_indices[i] for i in val_indices],
        [scores[i] for i in val_indices],
        [timesteps[i] for i in val_indices],
        samples_list,
        mode='aesthetics'
    )

    print(f"Training set: {len(train_dataset)} samples")
    print(f"Validation set: {len(val_dataset)} samples")

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
        collate_fn=collate_attention_dicts
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
        collate_fn=collate_attention_dicts
    )

    # Create model (use DynamicEncoder with attention for aesthetics)
    model = DynamicEncoder().to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # Create optimizer and scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.training.optimizer.lr,
        weight_decay=config.training.optimizer.weight_decay,
        betas=config.training.optimizer.betas
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        patience=config.training.scheduler.patience,
        factor=config.training.scheduler.factor,
        min_lr=config.training.scheduler.min_lr
    )

    # Create trainer
    checkpoint_path = config.training.get_checkpoint_dir()
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        checkpoint_path=str(checkpoint_path)
    )

    # Train
    print("Starting training...")
    trainer.train(num_epochs=config.training.num_epochs)

    print("Training complete!")


if __name__ == '__main__':
    multiprocessing.set_start_method('spawn', force=True)
    main()
