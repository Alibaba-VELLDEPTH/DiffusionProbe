"""Dataset classes for attention map training."""

import torch
import pickle
import numpy as np
from torch.utils.data import Dataset
from typing import List, Dict, Tuple
from pathlib import Path


def normalize_attention(attention_map: np.ndarray) -> torch.Tensor:
    """Normalize attention map to [0,1] range and ensure single channel.

    Args:
        attention_map: Attention map array

    Returns:
        Normalized tensor of shape [1, height, width]
    """
    assert len(attention_map.squeeze().shape) == 2, "Attention map must be 2D"

    if len(attention_map.shape) > 2:
        # If multi-channel, take mean
        attention_map = attention_map.mean(axis=0) if isinstance(attention_map, np.ndarray) else attention_map.mean(dim=0)

    # Normalize to [0,1]
    min_val = attention_map.min()
    max_val = attention_map.max()
    if max_val > min_val:
        attention_map = (attention_map - min_val) / (max_val - min_val)

    # Ensure single channel
    if isinstance(attention_map, np.ndarray):
        attention_map = attention_map[np.newaxis, ...]
        attention_map = torch.from_numpy(attention_map).float()
    else:
        attention_map = attention_map.unsqueeze(0)

    # Ensure float32
    return attention_map.to(torch.float32)


class AttentionDataset(Dataset):
    """Dataset for loading attention maps and corresponding scores.

    Supports both CLIP scores and aesthetic quality scores.

    Args:
        combined_indices: List of (sample_id, timestep) tuples
        scores: Corresponding scores (CLIP or aesthetic)
        timesteps: Corresponding timesteps
        samples_list: List of sample information dictionaries
        mode: 'clip' or 'aesthetics'
    """

    def __init__(
        self,
        combined_indices: List[Tuple[str, int]],
        scores: List[float],
        timesteps: List[int],
        samples_list: List[Dict],
        mode: str = 'clip'
    ):
        self.combined_indices = combined_indices
        self.scores = torch.tensor(scores, dtype=torch.float32)
        self.timesteps = torch.tensor(timesteps, dtype=torch.float32)
        self.mode = mode

        # Create mapping from sample_id to sample info
        self.samples_dict = {sample['sample_id']: sample for sample in samples_list}

    def __len__(self) -> int:
        return len(self.combined_indices)

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        """Get a single sample.

        Args:
            idx: Sample index

        Returns:
            Tuple of (attention_maps_dict, score, timestep)
        """
        sample_id, t = self.combined_indices[idx]
        # Load attention map from disk
        sample = self.samples_dict[sample_id]
        with open(sample['attention_path'], 'rb') as f:
            attention_data = pickle.load(f)
            attn_map = attention_data
        # Normalize each object's attention map
        # object_attn_maps = {}
        # for obj_name, obj_attn in attn_map.items():
        #     object_attn_maps[obj_name] = normalize_attention(obj_attn)
        attention_tensor = attn_map
        return attention_tensor, self.scores[idx], self.timesteps[idx]


def collate_attention_dicts(batch: List[Tuple]) -> Tuple[List[Dict], torch.Tensor, torch.Tensor]:
    """Custom collate function for variable-length attention map dictionaries.

    Maintains sample integrity without changing data attribution.

    Args:
        batch: List of (object_attn_maps, score, timestep) tuples

    Returns:
        Tuple of (attn_maps_list, scores, timesteps)
    """
    # Separate batch components
    attn_maps_list, scores, timesteps = zip(*batch)

    # Convert scores and timesteps to tensors
    scores = torch.stack(scores)
    timesteps = torch.stack(timesteps)

    # Return attention map list directly (model handles variable-length dicts)
    return attn_maps_list, scores, timesteps
