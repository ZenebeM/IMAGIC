"""
Configuration module for DIME-Net
"""

from .base_config import BaseConfig
from .model_config import ModelConfig
from .train_config import TrainingConfig

__all__ = ["BaseConfig", "ModelConfig", "TrainingConfig"]