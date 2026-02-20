"""
Base model class for DIME-Net
"""

import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional, Any
import numpy as np


class BaseMultimodalModel(nn.Module):
    """Base class for multimodal models"""
    
    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.num_classes = num_classes
        
    def forward(self, *inputs) -> Dict[str, torch.Tensor]:
        """Forward pass - to be implemented by subclasses"""
        raise NotImplementedError
    
    def compute_loss(self, output: Dict[str, torch.Tensor], 
                    target: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute loss - to be implemented by subclasses"""
        raise NotImplementedError
    
    def count_parameters(self) -> Dict[str, int]:
        """Count model parameters"""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            "total_parameters": total,
            "trainable_parameters": trainable
        }
    
    def get_modality_importance(self) -> Dict[str, float]:
        """Get modality importance scores"""
        raise NotImplementedError
    
    def reset_history(self):
        """Reset stored history for evaluation"""
        pass