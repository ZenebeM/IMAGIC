"""
Training configuration for IMAGIC
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Any


@dataclass
class TrainingConfig:
    """Training configuration for DIME-Net"""
    
    # Data parameters
    batch_size: int = 16
    image_size: Tuple[int, int] = (224, 224)
    train_split: float = 0.7
    val_split: float = 0.15
    test_split: float = 0.15
    
    # Training parameters
    num_epochs: int = 100
    min_epochs: int = 20
    patience: int = 15
    
    # Optimization parameters
    optimizer: str = "AdamW"
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    gradient_clip: float = 1.0
    label_smoothing: float = 0.1
    
    # Learning rate scheduler
    scheduler: str = "CosineAnnealingWarmRestarts"
    scheduler_params: Dict[str, Any] = field(default_factory=lambda: {
        "T_0": 10,
        "T_mult": 2,
        "eta_min": 1e-6
    })
    
    # Data augmentation
    augmentation: Dict[str, Any] = field(default_factory=lambda: {
        "random_rotation": 30,
        "random_flip": True,
        "color_jitter": {
            "brightness": 0.2,
            "contrast": 0.2,
            "saturation": 0.2,
            "hue": 0.1
        },
        "random_affine": {
            "degrees": 0,
            "translate": (0.1, 0.1),
            "scale": (0.9, 1.1)
        }
    })
    
    # Modality dropout for robustness
    modality_dropout: Dict[str, Any] = field(default_factory=lambda: {
        "enable": True,
        "dropout_rate": 0.2,
        "mode": "random"  # random or scheduled
    })
    
    # Checkpointing and logging
    checkpoint_frequency: int = 10
    log_frequency: int = 10
    save_best_only: bool = True
    early_stopping: bool = True
    
    # Evaluation metrics
    primary_metric: str = "auc_roc"
    evaluation_metrics: List[str] = field(default_factory=lambda: [
        "accuracy", "precision", "recall", "f1_score", 
        "auc_roc", "auc_pr", "kappa", "mcc"
    ])