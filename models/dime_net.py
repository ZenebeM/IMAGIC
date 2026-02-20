"""
Main DIME-Net model architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Any
import numpy as np

from .base_model import BaseMultimodalModel
from .encoders import EncoderFactory
from .fusion_modules import DynamicRoutingModule, CrossAttentionFusionModule


class DIMENet(BaseMultimodalModel):
    """
    DIME-Net: Dynamic Interpretable Multimodal Fusion Framework
    
    Architecture as per paper:
    1. Modality-specific encoders (ResNet-50, EfficientNet-B3, Swin-T)
    2. Dynamic Routing Module (DRM) with entropy regularization
    3. Cross-Attention Fusion Module (CAFM)
    4. Classification head with modality consistency constraint
    """
    
    def __init__(
        self,
        num_classes: int = 5,
        model_config: Optional[Dict[str, Any]] = None,
        loss_weights: Optional[Dict[str, float]] = None
    ):
        super().__init__(num_classes)
        
        # Default configuration
        if model_config is None:
            model_config = {}
        
        if loss_weights is None:
            loss_weights = {
                "cross_entropy": 1.0,
                "modality_consistency": 0.1,
                "entropy_regularization": 0.01
            }
        
        self.loss_weights = loss_weights
        
        # Initialize modality-specific encoders
        self.encoders = nn.ModuleDict()
        self.feature_dims = []
        
        encoder_configs = model_config.get("encoders", {
            "endoscopy": {"type": "resnet50", "output_dim": 2048},
            "ct": {"type": "efficientnet_b3", "output_dim": 1536},
            "histopathology": {"type": "swin_tiny", "output_dim": 768}
        })
        
        for modality_name, config in encoder_configs.items():
            encoder = EncoderFactory.create_encoder(modality_name, config)
            self.encoders[modality_name] = encoder
            self.feature_dims.append(encoder.feature_dim)
        
        # Dynamic Routing Module (DRM)
        drm_config = model_config.get("drm_config", {})
        self.drm = DynamicRoutingModule(
            feature_dims=self.feature_dims,
            hidden_dim=drm_config.get("hidden_dim", 512),
            entropy_weight=drm_config.get("entropy_weight", 0.01)
        )
        
        # Cross-Attention Fusion Module (CAFM)
        cafm_config = model_config.get("cafm_config", {})
        self.cafm = CrossAttentionFusionModule(
            feature_dims=self.feature_dims,
            d_model=cafm_config.get("d_model", 256),
            num_heads=cafm_config.get("num_heads", 8),
            dropout=cafm_config.get("dropout", 0.1),
            num_layers=cafm_config.get("num_layers", 2)
        )
        
        # Classification head
        classifier_config = model_config.get("classifier_config", {})
        hidden_dims = classifier_config.get("hidden_dims", [128])
        
        classifier_layers = []
        input_dim = cafm_config.get("d_model", 256)
        
        for hidden_dim in hidden_dims:
            classifier_layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(classifier_config.get("dropout", 0.3))
            ])
            input_dim = hidden_dim
        
        classifier_layers.append(nn.Linear(input_dim, num_classes))
        
        self.classifier = nn.Sequential(*classifier_layers)
        
        # For interpretability and analysis
        self.feature_maps = {}
        self.attention_maps = {}
        self.modality_weights_history = []
        
        # Initialize weights
        self._initialize_weights()
        
        print(f"Initialized DIME-Net with {self.count_parameters()['total_parameters']:,} parameters")
    
    def _initialize_weights(self):
        """Initialize model weights"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(
        self,
        endoscopy_img: torch.Tensor,
        ct_img: torch.Tensor,
        histopathology_img: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass of DIME-Net (Algorithm 3)
        
        Returns:
            Dictionary containing:
            - logits: Raw classifier outputs
            - probabilities: Softmax probabilities
            - modality_weights: Learned modality importance
            - attention_weights: Cross-attention weights
            - fused_features: Final fused representation
            - loss_components: Individual loss terms
        """
        # Clear previous feature maps
        self.feature_maps.clear()
        self.attention_maps.clear()
        
        # Extract features from each modality (Algorithm 3, lines 2-4)
        endoscopy_features = self.encoders["endoscopy"](endoscopy_img)
        ct_features = self.encoders["ct"](ct_img)
        histo_features = self.encoders["histopathology"](histopathology_img)
        
        # Store feature maps for interpretability
        self.feature_maps["endoscopy"] = endoscopy_features
        self.feature_maps["ct"] = ct_features
        self.feature_maps["histopathology"] = histo_features
        
        feature_list = [endoscopy_features, ct_features, histo_features]
        
        # Dynamic Routing Module (Algorithm 3, line 7)
        modality_weights, entropy_loss = self.drm(feature_list)
        
        # Store weights for analysis
        if self.training:
            self.modality_weights_history.append(modality_weights.detach().cpu().numpy())
        
        # Cross-Attention Fusion Module (Algorithm 3, line 10)
        fused_features, attention_weights = self.cafm(feature_list, modality_weights)
        
        # Store attention weights
        self.attention_maps["weights"] = attention_weights
        self.attention_maps["modality_weights"] = modality_weights
        
        # Classification (Algorithm 3, line 13)
        logits = self.classifier(fused_features)
        probabilities = F.softmax(logits, dim=1)
        
        # Modality consistency constraint (Equation in paper)
        modality_consistency_loss = self._compute_modality_consistency(feature_list)
        
        # Loss components (Equation 11)
        loss_components = {
            "entropy_regularization": entropy_loss,
            "modality_consistency": modality_consistency_loss
        }
        
        return {
            "logits": logits,
            "probabilities": probabilities,
            "modality_weights": modality_weights,
            "attention_weights": attention_weights,
            "fused_features": fused_features,
            "feature_maps": self.feature_maps,
            "loss_components": loss_components
        }
    
    def _compute_modality_consistency(self, features: List[torch.Tensor]) -> torch.Tensor:
        """
        Compute modality consistency constraint L_MC
        
        Encourages complementary representations across modalities
        by minimizing feature similarity
        """
        consistency_loss = 0.0
        num_pairs = 0
        
        for i in range(len(features)):
            for j in range(i + 1, len(features)):
                # Compute cosine similarity
                feat_i = F.normalize(features[i].flatten(1), dim=1)
                feat_j = F.normalize(features[j].flatten(1), dim=1)
                similarity = (feat_i * feat_j).sum(dim=1)
                
                # Penalize high similarity (want complementary features)
                consistency_loss += (1.0 - similarity).mean()
                num_pairs += 1
        
        return consistency_loss / max(num_pairs, 1)
    
    def compute_total_loss(
        self,
        output: Dict[str, torch.Tensor],
        target: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute total loss (Equation 11)
        L_total = L_CE + λ1*L_MC + λ2*L_ER
        """
        # Cross-entropy loss
        ce_loss = F.cross_entropy(output["logits"], target, label_smoothing=0.1)
        
        # Weighted combination
        total_loss = (
            ce_loss * self.loss_weights["cross_entropy"] +
            output["loss_components"]["modality_consistency"] * self.loss_weights["modality_consistency"] +
            output["loss_components"]["entropy_regularization"] * self.loss_weights["entropy_regularization"]
        )
        
        # Individual loss terms for logging
        loss_terms = {
            "ce_loss": ce_loss,
            "mc_loss": output["loss_components"]["modality_consistency"],
            "er_loss": output["loss_components"]["entropy_regularization"],
            "total_loss": total_loss
        }
        
        return total_loss, loss_terms
    
    def get_modality_importance(self) -> Dict[str, float]:
        """Get average modality importance across batches"""
        if self.modality_weights_history:
            all_weights = np.concatenate(self.modality_weights_history, axis=0)
            avg_weights = all_weights.mean(axis=0)
            return {
                "endoscopy": float(avg_weights[0]),
                "ct": float(avg_weights[1]),
                "histopathology": float(avg_weights[2])
            }
        return {"endoscopy": 0.33, "ct": 0.33, "histopathology": 0.33}
    
    def reset_history(self):
        """Reset stored history for new evaluation"""
        self.modality_weights_history = []