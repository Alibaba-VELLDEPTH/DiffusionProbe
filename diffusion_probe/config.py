"""Configuration management for DiffusionProbe."""

import os
import yaml
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Any, Optional


@dataclass
class DataConfig:
    """Data configuration."""
    prompt_json: "/root/autodl-tmp/DiffusionProbe-update-new/data/flux_attention_maps/prompt.json"
    image_folder: "/root/autodl-tmp/data/flux_attention_maps/batch_200"
    base_path: str = "./data"
    results_path: str = "results"
    round_dir_template: str = "{base_path}/{results_path}/round_{round_num}"
    round_numbers: List[int] = field(default_factory=lambda: [1, 6])
    num_timesteps: int = 51
    train_val_split: float = 0.8

    # Model paths
    clip_model_path: str = "./models/clip-vit-large-patch14"
    aesthetic_predictor_path: str = "./external/improved-aesthetic-predictor"
    # Cache paths
    compressed_clip_scores_path: str = "{base_path}/{results_path}/compressed_clip_scores.pkl"
    compressed_quality_scores_path: str = "{base_path}/{results_path}/compressed_quality_scores.pkl"
    def get_round_dir(self, round_num: int) -> Path:
        """Get directory path for a specific round."""
        template = self.round_dir_template.format(
            base_path=self.base_path,
            results_path=self.results_path,
            round_num=round_num
        )
        return Path(template)

    def get_clip_scores_path(self) -> Path:
        """Get path for compressed CLIP scores."""
        path = self.compressed_clip_scores_path.format(
            base_path=self.base_path,
            results_path=self.results_path
        )
        return Path(path)

    def get_quality_scores_path(self) -> Path:
        """Get path for compressed quality scores."""
        path = self.compressed_quality_scores_path.format(
            base_path=self.base_path,
            results_path=self.results_path
        )
        return Path(path)


@dataclass
class OptimizerConfig:
    """Optimizer configuration."""
    lr: float = 0.0003
    weight_decay: float = 0.00001
    betas: List[float] = field(default_factory=lambda: [0.9, 0.999])


@dataclass
class SchedulerConfig:
    """Learning rate scheduler configuration."""
    patience: int = 2
    factor: float = 0.5
    min_lr: float = 0.000001


@dataclass
class TrainingConfig:
    """Training configuration."""
    mode: str = "clip"  # "clip" or "aesthetics"
    batch_size: int = 128
    num_workers: int = 4
    num_epochs: int = 100

    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)

    checkpoint_path: str = "./checkpoints"
    save_frequency: int = 1

    def get_checkpoint_dir(self) -> Path:
        """Get checkpoint directory path."""
        return Path(self.checkpoint_path) / f"{self.mode}_training"


@dataclass
class ModelConfig:
    """Model configuration."""
    type: str = "DynamicEncoderNoAttention"
    input_channels: int = 1
    hidden_dim: int = 128


@dataclass
class EvaluationConfig:
    """Evaluation configuration."""
    metrics: List[str] = field(default_factory=lambda: ["mse", "pearson", "spearman"])
    visualization: bool = True
    save_predictions: bool = True


@dataclass
class Config:
    """Main configuration class."""
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    @classmethod
    def from_yaml(cls, config_path: str) -> 'Config':
        """Load configuration from YAML file.

        Args:
            config_path: Path to YAML configuration file

        Returns:
            Config object
        """
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)

        # Parse nested configurations
        data_config = DataConfig(**config_dict.get('data', {}))

        training_dict = config_dict.get('training', {})
        optimizer_config = OptimizerConfig(**training_dict.get('optimizer', {}))
        scheduler_config = SchedulerConfig(**training_dict.get('scheduler', {}))
        training_config = TrainingConfig(
            **{k: v for k, v in training_dict.items() if k not in ['optimizer', 'scheduler']},
            optimizer=optimizer_config,
            scheduler=scheduler_config
        )

        model_config = ModelConfig(**config_dict.get('model', {}))
        evaluation_config = EvaluationConfig(**config_dict.get('evaluation', {}))

        return cls(
            data=data_config,
            training=training_config,
            model=model_config,
            evaluation=evaluation_config
        )

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'Config':
        """Create configuration from dictionary.

        Args:
            config_dict: Configuration dictionary

        Returns:
            Config object
        """
        data_config = DataConfig(**config_dict.get('data', {}))

        training_dict = config_dict.get('training', {})
        optimizer_config = OptimizerConfig(**training_dict.get('optimizer', {}))
        scheduler_config = SchedulerConfig(**training_dict.get('scheduler', {}))
        training_config = TrainingConfig(
            **{k: v for k, v in training_dict.items() if k not in ['optimizer', 'scheduler']},
            optimizer=optimizer_config,
            scheduler=scheduler_config
        )

        model_config = ModelConfig(**config_dict.get('model', {}))
        evaluation_config = EvaluationConfig(**config_dict.get('evaluation', {}))

        return cls(
            data=data_config,
            training=training_config,
            model=model_config,
            evaluation=evaluation_config
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary.

        Returns:
            Configuration dictionary
        """
        return {
            'data': self.data.__dict__,
            'training': {
                **{k: v for k, v in self.training.__dict__.items()
                   if k not in ['optimizer', 'scheduler']},
                'optimizer': self.optimizer.__dict__,
                'scheduler': self.scheduler.__dict__
            },
            'model': self.model.__dict__,
            'evaluation': self.evaluation.__dict__
        }


def load_config(config_path: Optional[str] = None) -> Config:
    """Load configuration from file or use defaults.

    Args:
        config_path: Path to configuration file. If None, uses default config.yaml

    Returns:
        Config object
    """
    if config_path is None:
        # Try to find config.yaml in current directory or parent directories
        current_dir = Path.cwd()
        for parent in [current_dir] + list(current_dir.parents):
            potential_config = parent / "config.yaml"
            if potential_config.exists():
                config_path = str(potential_config)
                break

    if config_path and Path(config_path).exists():
        return Config.from_yaml(config_path)
    else:
        # Return default configuration
        return Config()
