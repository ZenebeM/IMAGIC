"""
Fusion modules for DIME-Net: DRM and CAFM
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Optional, Dict, Any


class DynamicRoutingModule(nn.Module):
    """
    Dynamic Routing Module (DRM) with entropy regularization
    Implements Algorithm 1 from the paper
    """
    
    def __init__(
        self,
        feature_dims: List[int],
        hidden_dim: int = 512,
        entropy_weight: float = 0.01
    ):
        super().__init__()
        
        self.feature_dims = feature_dims
        self.hidden_dim = hidden_dim
        self.entropy_weight = entropy_weight
        self.num_modalities = len(feature_dims)
        
        # Gating networks for each modality
        self.gating_nets = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(hidden_dim, 1)
            ) for dim in feature_dims
        ])
        
        print(f"Initialized DRM with {self.num_modalities} modalities")
    
    def forward(self, features: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with entropy regularization (Equation 5-7)
        
        Args:
            features: List of modality features [B, C, H, W]
            
        Returns:
            alpha: Modality weights [B, M]
            entropy_loss: Entropy regularization loss
        """
        batch_size = features[0].shape[0]
        
        # Global context extraction (Algorithm 1, lines 1-3)
        pooled_features = []
        for feat in features:
            if feat.dim() == 4:
                feat_pooled = F.adaptive_avg_pool2d(feat, (1, 1)).flatten(1)
            else:
                feat_pooled = feat
            pooled_features.append(feat_pooled)
        
        # Modality gating scores (Equation 5, Algorithm 1 lines 5-7)
        gating_scores = []
        for gate_net, feat in zip(self.gating_nets, pooled_features):
            # Ensure dimension compatibility
            if feat.shape[1] > self.feature_dims[0]:
                feat = feat[:, :self.feature_dims[0]]
            score = gate_net(feat)  # [B, 1]
            gating_scores.append(score)
        
        # Normalized weights (Equation 6, Algorithm 1 line 10)
        gating_scores = torch.cat(gating_scores, dim=1)  # [B, M]
        alpha = F.softmax(gating_scores, dim=1)
        
        # Entropy regularization (Equation 7, Algorithm 1 line 12)
        entropy = -torch.sum(alpha * torch.log(alpha + 1e-10), dim=1)
        entropy_loss = self.entropy_weight * (entropy.mean() / np.log(self.num_modalities))
        
        return alpha, entropy_loss


class CrossAttentionFusionModule(nn.Module):
    """
    Cross-Attention Fusion Module (CAFM)
    Implements Algorithm 2 from the paper
    """
    
    def __init__(
        self,
        feature_dims: List[int],
        d_model: int = 256,
        num_heads: int = 8,
        dropout: float = 0.1,
        num_layers: int = 2
    ):
        super().__init__()
        
        self.feature_dims = feature_dims
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_modalities = len(feature_dims)
        
        # Projection layers for each modality
        self.query_projs = nn.ModuleList([
            nn.Linear(dim, d_model) for dim in feature_dims
        ])
        
        self.key_projs = nn.ModuleList([
            nn.Linear(dim, d_model) for dim in feature_dims
        ])
        
        self.value_projs = nn.ModuleList([
            nn.Linear(dim, d_model) for dim in feature_dims
        ])
        
        # Multi-head attention layers
        self.attention_layers = nn.ModuleList([
            nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True
            ) for _ in range(num_layers)
        ])
        
        # Layer normalization and dropout
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(d_model) for _ in range(num_layers)
        ])
        
        self.dropout = nn.Dropout(dropout)
        
        # Output projection
        self.output_proj = nn.Linear(d_model, d_model)
        
        # For attention visualization
        self.attention_weights = []
    
    def forward(
        self,
        features: List[torch.Tensor],
        modality_weights: torch.Tensor
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Forward pass with bidirectional cross-attention (Equation 8-9)
        
        Args:
            features: List of modality features
            modality_weights: Dynamic routing weights [B, M]
            
        Returns:
            fused_features: Fused representation [B, D]
            attention_weights: Attention weights for visualization
        """
        batch_size = features[0].shape[0]
        self.attention_weights = []
        
        # Reshape features to token sequences (Algorithm 2, lines 1-2)
        tokens_list = []
        for feat in features:
            if feat.dim() == 4:  # [B, C, H, W]
                B, C, H, W = feat.shape
                tokens = feat.view(B, C, H * W).transpose(1, 2)  # [B, L, C]
            elif feat.dim() == 3:  # [B, C, L]
                tokens = feat.transpose(1, 2)
            else:  # [B, C]
                tokens = feat.unsqueeze(1)  # [B, 1, C]
            tokens_list.append(tokens)
        
        # Initialize attended features
        attended_features_list = []
        
        # Bidirectional cross-attention (Algorithm 2, lines 5-14)
        for i in range(self.num_modalities):
            query = self.query_projs[i](tokens_list[i])
            
            # Collect keys and values from other modalities
            other_keys, other_values = [], []
            for j in range(self.num_modalities):
                if i != j:
                    other_keys.append(self.key_projs[j](tokens_list[j]))
                    other_values.append(self.value_projs[j](tokens_list[j]))
            
            if other_keys:  # Cross-attention
                key = torch.cat(other_keys, dim=1)
                value = torch.cat(other_values, dim=1)
            else:  # Self-attention (single modality case)
                key = self.key_projs[i](tokens_list[i])
                value = self.value_projs[i](tokens_list[i])
            
            # Multi-head attention (Equation 8)
            attn_output = query
            for layer_idx, (attn_layer, norm_layer) in enumerate(
                zip(self.attention_layers, self.layer_norms)
            ):
                # Self-attention
                attn_output, attn_weights = attn_layer(
                    attn_output, key, value,
                    need_weights=True
                )
                
                if layer_idx == 0:  # Store first layer attention for visualization
                    self.attention_weights.append(attn_weights)
                
                # Residual connection and layer norm
                attn_output = norm_layer(attn_output + query)
                query = attn_output
            
            # Aggregate attended features
            attended_features_list.append(attn_output.mean(dim=1))
        
        # Weighted fusion using DRM weights (Equation 9, Algorithm 2 line 17)
        attended_features = torch.stack(attended_features_list, dim=1)  # [B, M, D]
        fused_features = torch.sum(
            attended_features * modality_weights.unsqueeze(-1),
            dim=1
        )
        
        # Final projection and dropout
        fused_features = self.output_proj(fused_features)
        fused_features = self.dropout(fused_features)
        
        return fused_features, self.attention_weights