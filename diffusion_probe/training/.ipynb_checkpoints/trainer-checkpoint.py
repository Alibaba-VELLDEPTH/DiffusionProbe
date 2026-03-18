"""Training utilities for DiffusionProbe models."""

import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
from tqdm import tqdm
from pathlib import Path
from typing import Tuple, List, Optional


class Trainer:
    """Trainer class for attention-to-score prediction models.

    Args:
        model: PyTorch model
        train_loader: Training data loader
        val_loader: Validation data loader
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        device: Training device
        checkpoint_path: Path to save checkpoints
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler._LRScheduler,
        device: str = "cuda",
        checkpoint_path: str = "checkpoints"
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.checkpoint_path = Path(checkpoint_path)
        self.criterion = nn.MSELoss()

        # Create checkpoint directory
        self.checkpoint_path.mkdir(parents=True, exist_ok=True)

        # Initialize tensorboard
        current_time = datetime.now().strftime('%b%d_%H-%M-%S')
        log_dir = self.checkpoint_path / 'runs' / current_time
        try:
            self.writer = SummaryWriter(log_dir=str(log_dir))
        except Exception as e:
            print(f"Warning: Could not create tensorboard writer: {e}")
            self.writer = None

        # Training state
        self.best_val_loss = float('inf')
        self.train_losses = []
        self.val_losses = []
        self.start_epoch = 0

    def load_checkpoint(self) -> bool:
        """Load latest checkpoint if exists.

        Returns:
            True if checkpoint was loaded, False otherwise
        """
        latest_checkpoint = self.checkpoint_path / "latest_checkpoint.pth"
        if latest_checkpoint.exists():
            print(f"Loading checkpoint from {latest_checkpoint}")
            checkpoint = torch.load(latest_checkpoint, weights_only=False)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            self.start_epoch = checkpoint['epoch'] + 1
            self.train_losses = checkpoint['train_losses']
            self.val_losses = checkpoint['val_losses']
            self.best_val_loss = checkpoint['best_val_loss']
            print(f"Resuming from epoch {self.start_epoch}")
            return True
        return False

    def save_checkpoint(self, epoch: int, correlation: float):
        """Save training checkpoint.

        Args:
            epoch: Current epoch
            correlation: Current correlation metric
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': self.best_val_loss,
            'correlation': correlation
        }

        # Save latest checkpoint
        latest_path = self.checkpoint_path / "latest_checkpoint.pth"
        torch.save(checkpoint, latest_path)

        # Save best model
        if self.val_losses[-1] < self.best_val_loss:
            self.best_val_loss = self.val_losses[-1]
            best_path = self.checkpoint_path / "best_model.pth"
            torch.save(checkpoint, best_path)
            print(f"Saved best model with validation loss: {self.best_val_loss:.4f}")

    def train_epoch(self, epoch: int) -> float:
        """Train for one epoch.

        Args:
            epoch: Current epoch number

        Returns:
            Average training loss
        """
        self.model.train()
        train_loss = 0
        batch_losses = []

        for batch_idx, (batch_attn_maps, batch_scores, batch_t) in enumerate(tqdm(self.train_loader, desc=f"Training epoch {epoch + 1}")):
            # Move data to device
            batch_scores = batch_scores.to(self.device).to(torch.float32)
            batch_t = batch_t.to(self.device).to(torch.float32)

            # Move attention maps to device
            device_batch_attn_maps = []
            for attn_tensor in batch_attn_maps:
                device_batch_attn_maps.append(attn_tensor.to(self.device).to(torch.float32))

            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(device_batch_attn_maps, batch_t)

            # Compute loss
            loss = self.criterion(outputs, batch_scores.unsqueeze(1))
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()
            batch_loss = loss.item()
            batch_losses.append(batch_loss)
            train_loss += batch_loss

            # Log to tensorboard
            global_step = epoch * len(self.train_loader) + batch_idx
            if self.writer is not None:
                try:
                    self.writer.add_scalar('Loss/train_batch', batch_loss, global_step)
                    self.writer.add_scalar('Learning_rate', self.optimizer.param_groups[0]['lr'], global_step)
                    self.writer.flush()
                except Exception as e:
                    pass  # Silently ignore tensorboard errors

        return train_loss / len(self.train_loader)

    def validate(self, epoch: int) -> Tuple[float, float]:
        """Validate the model.

        Args:
            epoch: Current epoch number

        Returns:
            Tuple of (validation_loss, correlation)
        """
        self.model.eval()
        val_loss = 0
        predictions = []
        ground_truths = []

        with torch.no_grad():
            for batch_attn_maps, batch_scores, batch_t in tqdm(self.val_loader, desc=f"Validating epoch {epoch + 1}"):
                # Move data to device
                batch_scores = batch_scores.to(self.device).to(torch.float32)
                batch_t = batch_t.to(self.device).to(torch.float32)
                
                # # Move attention maps to device
                # device_batch_attn_maps = []
                # for attn_map_dict in batch_attn_maps:
                #     device_attn_dict = {}
                #     for key, tensor in attn_map_dict.items():
                #         device_attn_dict[key] = tensor.to(self.device).to(torch.float32)
                #     device_batch_attn_maps.append(device_attn_dict)
                # Move attention maps to device
                device_batch_attn_maps = []
                for attn_tensor in batch_attn_maps:
                    device_batch_attn_maps.append(attn_tensor.to(self.device).to(torch.float32))
                # Forward pass
                outputs = self.model(device_batch_attn_maps, batch_t)
                import pdb;pdb.set_trace()
                loss = self.criterion(outputs, batch_scores.unsqueeze(1))
                val_loss += loss.item()

                # Collect predictions
                predictions.extend(outputs.cpu().numpy().flatten())
                ground_truths.extend(batch_scores.cpu().numpy().flatten())

        val_loss /= len(self.val_loader)

        # Compute correlation
        predictions = np.array(predictions)
        ground_truths = np.array(ground_truths)
        correlation = np.corrcoef(predictions, ground_truths)[0, 1]

        return val_loss, correlation

    def train(self, num_epochs: int):
        """Train the model for multiple epochs.

        Args:
            num_epochs: Number of epochs to train
        """
        # Try to load checkpoint
        self.load_checkpoint()

        for epoch in range(self.start_epoch, num_epochs):
            # Train
            train_loss = self.train_epoch(epoch)
            self.train_losses.append(train_loss)

            # Validate
            val_loss, correlation = self.validate(epoch)
            self.val_losses.append(val_loss)

            # Update learning rate
            self.scheduler.step(val_loss)

            # Log to tensorboard
            if self.writer is not None:
                try:
                    self.writer.add_scalar('Loss/train_epoch', train_loss, epoch)
                    self.writer.add_scalar('Loss/val_epoch', val_loss, epoch)
                    self.writer.add_scalar('Metrics/correlation', correlation, epoch)
                    self.writer.flush()
                except Exception as e:
                    pass

            # Print metrics
            print(f"Epoch {epoch + 1}/{num_epochs}")
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f}")
            print(f"Correlation: {correlation:.4f}")
            print(f"Learning Rate: {self.optimizer.param_groups[0]['lr']:.6f}")

            # Save checkpoint
            self.save_checkpoint(epoch, correlation)

        # Close tensorboard
        if self.writer is not None:
            try:
                self.writer.close()
            except Exception as e:
                pass

        # Plot loss curves
        self.plot_losses()

    def plot_losses(self):
        """Plot and save training/validation loss curves."""
        plt.figure(figsize=(10, 5))
        plt.plot(self.train_losses, label='Training Loss')
        plt.plot(self.val_losses, label='Validation Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        plt.title('Training and Validation Loss')
        plt.savefig(self.checkpoint_path / 'loss_curve.png')
        plt.close()
