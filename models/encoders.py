"""
Modality-specific encoders for DIME-Net
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import timm
from typing import Optional, Dict, Any
import warnings


class BaseEncoder(nn.Module):
    """Base encoder class"""
    
    def __init__(self, modality_type: str, config: Dict[str, Any]):
        super().__init__()
        self.modality_type = modality_type
        self.config = config
        self.feature_dim = config.get("output_dim", 512)
        self.spatial_size = config.get("spatial_size", 7)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class ResNetEncoder(BaseEncoder):
    """ResNet-based encoder for endoscopy images"""
    
    def __init__(self, modality_type: str, config: Dict[str, Any]):
        super().__init__(modality_type, config)
        
        # Load pretrained ResNet
        backbone = getattr(models, config["type"])(pretrained=config.get("pretrained", True))
        
        # Remove classification layers
        layers = list(backbone.children())[:-2]
        self.encoder = nn.Sequential(*layers)
        
        # Adaptive pooling for consistent spatial size
        self.adaptive_pool = nn.AdaptiveAvgPool2d((self.spatial_size, self.spatial_size))
        
        # Freeze backbone if specified
        if config.get("freeze_backbone", False):
            for param in self.encoder.parameters():
                param.requires_grad = False
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        features = self.adaptive_pool(features)
        return features


class EfficientNetEncoder(BaseEncoder):
    """EfficientNet encoder for CT images"""
    
    def __init__(self, modality_type: str, config: Dict[str, Any]):
        super().__init__(modality_type, config)
        
        try:
            # Load timm EfficientNet
            backbone = timm.create_model(
                config["type"],
                pretrained=config.get("pretrained", True),
                features_only=True
            )
            self.encoder = backbone
            self.use_timm = True
        except:
            # Fallback to ResNet
            warnings.warn(f"{config['type']} not available, using ResNet-34 as fallback")
            backbone = models.resnet34(pretrained=config.get("pretrained", True))
            layers = list(backbone.children())[:-2]
            self.encoder = nn.Sequential(*layers)
            self.use_timm = False
        
        self.adaptive_pool = nn.AdaptiveAvgPool2d((self.spatial_size, self.spatial_size))
        
        if config.get("freeze_backbone", False):
            for param in self.encoder.parameters():
                param.requires_grad = False
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_timm:
            features = self.encoder(x)[-1]  # Last feature map
        else:
            features = self.encoder(x)
        
        features = self.adaptive_pool(features)
        return features


class SwinTransformerEncoder(BaseEncoder):
    """Swin Transformer encoder for histopathology images"""
    
    def __init__(self, modality_type: str, config: Dict[str, Any]):
        super().__init__(modality_type, config)
        
        try:
            # Load timm Swin Transformer
            backbone = timm.create_model(
                config["type"],
                pretrained=config.get("pretrained", True),
                features_only=True
            )
            self.encoder = backbone
            self.use_timm = True
        except:
            # Fallback to ResNet
            warnings.warn(f"{config['type']} not available, using ResNet-18 as fallback")
            backbone = models.resnet18(pretrained=config.get("pretrained", True))
            layers = list(backbone.children())[:-2]
            self.encoder = nn.Sequential(*layers)
            self.use_timm = False
        
        self.adaptive_pool = nn.AdaptiveAvgPool2d((self.spatial_size, self.spatial_size))
        
        if config.get("freeze_backbone", False):
            for param in self.encoder.parameters():
                param.requires_grad = False
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_timm:
            features = self.encoder(x)[-1]
        else:
            features = self.encoder(x)
        
        features = self.adaptive_pool(features)
        return features


class EncoderFactory:
    """Factory for creating modality-specific encoders"""
    
    @staticmethod
    def create_encoder(modality_type: str, config: Dict[str, Any]) -> BaseEncoder:
        """Create encoder based on modality type and configuration"""
        
        encoder_type = config.get("type", "resnet50").lower()
        
        if "resnet" in encoder_type:
            return ResNetEncoder(modality_type, config)
        elif "efficientnet" in encoder_type:
            return EfficientNetEncoder(modality_type, config)
        elif "swin" in encoder_type:
            return SwinTransformerEncoder(modality_type, config)
        else:
            raise ValueError(f"Unknown encoder type: {encoder_type}")