"""
Training configuration for modern U-Net experiments.

This module provides comprehensive configuration options for training U-Net models
with support for advanced schedulers, mixed precision, and various optimization techniques.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union

logger = logging.getLogger(__name__)


@dataclass
class OptimizerConfig:
    """Configuration for optimizer settings."""

    name: str = "adam"  # adam, sgd, adamw, rmsprop
    lr: float = 1e-4
    weight_decay: float = 1e-4
    momentum: Optional[float] = None  # For SGD
    betas: Tuple[float, float] = (0.9, 0.999)  # For Adam/AdamW
    eps: float = 1e-8


@dataclass
class SchedulerConfig:
    """Configuration for learning rate scheduling."""

    name: str = "cosine"  # cosine, step, plateau, onecycle, cosine_warmup
    warmup_steps: Optional[int] = None
    warmup_ratio: float = 0.1
    step_size: Optional[int] = None  # For step scheduler
    gamma: float = 0.1  # For step scheduler
    patience: int = 10  # For plateau scheduler
    min_lr: float = 1e-6
    cycle_momentum: bool = False  # For OneCycle
    max_lr: Optional[float] = None  # For OneCycle (defaults to optimizer lr)


@dataclass
class LossConfig:
    """Configuration for loss functions."""

    name: str = "dice_bce"  # dice, bce, dice_bce, focal, tversky, combined
    dice_weight: float = 1.0
    bce_weight: float = 1.0
    focal_alpha: float = 0.25  # For focal loss
    focal_gamma: float = 2.0  # For focal loss
    tversky_alpha: float = 0.5  # For Tversky loss
    tversky_beta: float = 0.5  # For Tversky loss
    smooth: float = 1e-6


@dataclass
class DataConfig:
    """Configuration for data loading and augmentation."""

    batch_size: int = 8
    val_batch_size: int = 8
    num_workers: int = 4
    pin_memory: bool = True
    persistent_workers: bool = True
    prefetch_factor: int = 2

    # Augmentation
    use_augmentation: bool = True
    rotation_degrees: float = 10.0
    scale_range: Tuple[float, float] = (0.8, 1.2)
    brightness_contrast: float = 0.1
    gaussian_noise: float = 0.05
    elastic_deform_alpha: float = 20.0
    elastic_deform_sigma: float = 5.0

    # Dataset specific
    image_size: Tuple[int, int] = (224, 224)
    image_scale: float = 1.0
    mask_suffix: str = ""


@dataclass
class TrainingConfig:
    """Comprehensive training configuration for U-Net models."""

    # Experiment settings
    experiment_name: str = "unet_experiment"
    seed: int = 42
    save_dir: str = "./checkpoints"
    log_dir: str = "./logs"
    resume_from: Optional[str] = None

    # Model configuration
    model_name: str = "UNet"  # UNet, AttentionUNet, ResUNet, DenseUNet
    model_kwargs: Dict = field(default_factory=lambda: {
        "n_channels": 3,
        "n_classes": 2,
        "base_channels": 64,
        "depth": 4,
        "bilinear": True,
        "normalization": "batch",
        "activation": "relu"
    })

    # Training settings
    epochs: int = 100
    gradient_clip_norm: float = 1.0
    gradient_clip_value: Optional[float] = None
    accumulate_grad_steps: int = 1

    # Precision and device
    use_mixed_precision: bool = True
    device: str = "auto"  # auto, cuda, cpu, mps

    # Early stopping
    early_stopping_patience: Optional[int] = 20
    early_stopping_metric: str = "val_dice"
    early_stopping_mode: str = "max"  # max for dice, min for loss

    # Checkpointing
    save_checkpoint_every: int = 10
    save_best_only: bool = False
    keep_checkpoints: int = 5

    # Logging and monitoring
    log_every: int = 10
    use_wandb: bool = False
    wandb_project: str = "modern-unet"
    wandb_entity: Optional[str] = None

    # Validation
    validate_every: int = 1
    calculate_classwise_metrics: bool = True

    # Nested configurations
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    data: DataConfig = field(default_factory=DataConfig)

    def __post_init__(self):
        """Validation and initialization after dataclass creation."""
        if self.device == "auto":
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        if self.scheduler.max_lr is None:
            self.scheduler.max_lr = self.optimizer.lr

        # Validate model kwargs
        valid_models = ["UNet", "AttentionUNet", "ResUNet", "DenseUNet"]
        if self.model_name not in valid_models:
            raise ValueError(f"model_name must be one of {valid_models}, got {self.model_name}")

    @classmethod
    def from_dict(cls, config_dict: Dict) -> "TrainingConfig":
        """Create configuration from dictionary."""
        # Handle nested configurations
        nested_configs = ["optimizer", "scheduler", "loss", "data"]
        kwargs = {}

        for key, value in config_dict.items():
            if key in nested_configs:
                config_class = {
                    "optimizer": OptimizerConfig,
                    "scheduler": SchedulerConfig,
                    "loss": LossConfig,
                    "data": DataConfig
                }[key]
                kwargs[key] = config_class(**value)
            else:
                kwargs[key] = value

        return cls(**kwargs)

    def to_dict(self) -> Dict:
        """Convert configuration to dictionary for serialization."""
        config_dict = {}

        for field_name, field_info in self.__dataclass_fields__.items():
            value = getattr(self, field_name)

            if hasattr(value, "to_dict"):
                config_dict[field_name] = value.to_dict()
            elif isinstance(value, tuple):
                config_dict[field_name] = list(value)
            else:
                config_dict[field_name] = value

        return config_dict

    def save_config(self, filepath: str) -> None:
        """Save configuration to YAML file."""
        import yaml
        config_dict = self.to_dict()
        with open(filepath, 'w') as f:
            yaml.safe_dump(config_dict, f, default_flow_style=False, sort_keys=False)
        logger.info(f"Configuration saved to {filepath}")

    @classmethod
    def load_config(cls, filepath: str) -> "TrainingConfig":
        """Load configuration from YAML file."""
        import yaml
        with open(filepath, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls.from_dict(config_dict)


# Preset configurations for common use cases
def get_carvana_config() -> TrainingConfig:
    """Get configuration optimized for Carvana dataset."""
    return TrainingConfig(
        experiment_name="carvana_unet",
        model_kwargs={
            "n_channels": 3,
            "n_classes": 2,
            "base_channels": 32,  # Smaller for Carvana images
            "depth": 5,
            "bilinear": True,
        },
        data=DataConfig(
            batch_size=4,  # Smaller batch size for large images
            image_scale=0.5,
            mask_suffix="_mask"
        ),
        optimizer=OptimizerConfig(
            name="adam",
            lr=1e-5,
            weight_decay=1e-8,
        ),
        epochs=100,
        early_stopping_patience=15,
    )


def get_medical_config() -> TrainingConfig:
    """Get configuration optimized for medical imaging datasets."""
    return TrainingConfig(
        experiment_name="medical_unet",
        model_name="AttentionUNet",  # Attention helps with medical images
        model_kwargs={
            "n_channels": 1,  # Often grayscale
            "n_classes": 2,
            "base_channels": 64,
            "depth": 4,
            "normalization": "instance",  # Better for medical images
        },
        data=DataConfig(
            batch_size=8,
            use_augmentation=True,
            rotation_degrees=15.0,
            scale_range=(0.9, 1.1),
        ),
        loss=LossConfig(
            name="dice_bce",
            dice_weight=1.0,
            bce_weight=0.5,
        ),
        epochs=200,
        early_stopping_patience=30,
    )
