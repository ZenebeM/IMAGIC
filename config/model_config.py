"""
Model configuration for DIME-Net
Specifies architecture parameters as per paper
"""

from dataclasses import dataclass, field
from typing import Dict, Any


@dataclass
class ModelConfig:
    """Model architecture configuration for DIME-Net"""
    
    # Encoder configurations
    encoders: Dict[str, Dict[str, Any]] = field(default_factory=lambda: {
        "endoscopy": {
            "type": "resnet50",
            "pretrained": True,
            "freeze_backbone": False,
            "output_dim": 2048,
            "spatial_size": 7
        },
        "ct": {
            "type": "efficientnet_b3",
            "pretrained": True,
            "freeze_backbone": False,
            "output_dim": 1536,
            "spatial_size": 7
        },
        "histopathology": {
            "type": "swin_tiny",
            "pretrained": True,
            "freeze_backbone": False,
            "output_dim": 768,
            "spatial_size": 7
        }
    })
    
    # Dynamic Routing Module (DRM) parameters
    drm_config: Dict[str, Any] = field(default_factory=lambda: {
        "hidden_dim": 512,
        "entropy_weight": 0.01,
        "dropout": 0.2
    })
    
    # Cross-Attention Fusion Module (CAFM) parameters
    cafm_config: Dict[str, Any] = field(default_factory=lambda: {
        "d_model": 256,
        "num_heads": 8,
        "dropout": 0.1,
        "num_layers": 2
    })
    
    # Classification head parameters
    classifier_config: Dict[str, Any] = field(default_factory=lambda: {
        "hidden_dims": [128],
        "dropout": 0.3,
        "activation": "relu"
    })
    
    # Loss function weights (Equation 11)
    loss_weights: Dict[str, float] = field(default_factory=lambda: {
        "cross_entropy": 1.0,
        "modality_consistency": 0.1,  # λ1
        "entropy_regularization": 0.01  # λ2
    })
    
    # Interpretability configurations
    interpretability_config: Dict[str, Any] = field(default_factory=lambda: {
        "gradcam": True,
        "attention_visualization": True,
        "modality_attribution": True,
        "save_visualizations": True
    })
    
    # Uncertainty estimation
    uncertainty_config: Dict[str, Any] = field(default_factory=lambda: {
        "enable": False,
        "temperature": 1.0,
        "mc_dropout_samples": 20
    })