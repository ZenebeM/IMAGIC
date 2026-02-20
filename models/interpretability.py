"""
Interpretability modules for DIME-Net
Grad-CAM, attention visualization, etc.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
from pathlib import Path


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for DIME-Net
    """
    
    def __init__(self, model: nn.Module):
        self.model = model
        self.feature_maps = []
        self.gradients = []
        
        # Register hooks
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward and backward hooks"""
        def forward_hook(module, input, output):
            self.feature_maps.append(output)
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients.append(grad_output[0])
        
        # Register hooks on encoder outputs
        for name, encoder in self.model.encoders.items():
            encoder.register_forward_hook(forward_hook)
            encoder.register_backward_hook(backward_hook)
    
    def generate_heatmap(
        self,
        input_images: Tuple[torch.Tensor, ...],
        target_class: int,
        modality: str = "endoscopy"
    ) -> torch.Tensor:
        """
        Generate Grad-CAM heatmap for specific class and modality
        
        Args:
            input_images: Tuple of (endo, ct, histo) images
            target_class: Target class index
            modality: Modality to generate heatmap for
        
        Returns:
            Heatmap tensor
        """
        self.feature_maps = []
        self.gradients = []
        
        # Forward pass
        output = self.model(*input_images)
        
        # Backward pass for target class
        self.model.zero_grad()
        output["logits"][:, target_class].sum().backward()
        
        # Get modality index
        modality_idx = {"endoscopy": 0, "ct": 1, "histopathology": 2}[modality]
        
        # Extract feature map and gradient
        feature_map = self.feature_maps[modality_idx]
        gradient = self.gradients[modality_idx]
        
        # Compute Grad-CAM weights
        weights = gradient.mean(dim=(2, 3), keepdim=True)  # Global average pooling
        
        # Weighted combination
        cam = (weights * feature_map).sum(dim=1, keepdim=True)
        cam = F.relu(cam)  # Apply ReLU
        
        # Normalize
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-10)
        
        # Resize to input size
        cam = F.interpolate(
            cam,
            size=input_images[0].shape[2:],
            mode="bilinear",
            align_corners=False
        )
        
        return cam.squeeze(1)
    
    def visualize(
        self,
        input_images: Tuple[torch.Tensor, ...],
        target_class: int,
        class_names: List[str],
        save_path: Optional[Path] = None
    ):
        """Generate and visualize Grad-CAM heatmaps for all modalities"""
        fig, axes = plt.subplots(3, 2, figsize=(12, 15))
        
        modalities = ["endoscopy", "ct", "histopathology"]
        
        for idx, modality in enumerate(modalities):
            # Original image
            img = input_images[idx].cpu().numpy().transpose(1, 2, 0)
            img = (img - img.min()) / (img.max() - img.min())
            
            # Generate heatmap
            heatmap = self.generate_heatmap(input_images, target_class, modality)
            heatmap = heatmap.cpu().numpy()
            
            # Plot original image
            axes[idx, 0].imshow(img)
            axes[idx, 0].set_title(f"{modality.capitalize()} - Original")
            axes[idx, 0].axis("off")
            
            # Plot heatmap overlay
            axes[idx, 1].imshow(img, alpha=0.5)
            axes[idx, 1].imshow(heatmap, cmap="jet", alpha=0.5)
            axes[idx, 1].set_title(f"{modality.capitalize()} - Grad-CAM")
            axes[idx, 1].axis("off")
        
        plt.suptitle(f"Grad-CAM Visualization for Class: {class_names[target_class]}", 
                    fontsize=16, fontweight="bold")
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            plt.close()
        else:
            plt.show()


class AttentionVisualizer:
    """
    Visualize cross-attention weights from CAFM
    """
    
    @staticmethod
    def visualize_attention(
        attention_weights: List[torch.Tensor],
        modality_names: List[str],
        save_path: Optional[Path] = None
    ):
        """
        Visualize cross-attention weights
        
        Args:
            attention_weights: List of attention weights from CAFM
            modality_names: Names of modalities
            save_path: Path to save visualization
        """
        n_modalities = len(modality_names)
        
        fig, axes = plt.subplots(n_modalities, n_modalities, figsize=(12, 10))
        
        # Average attention weights across batch and heads
        avg_weights = []
        for weight in attention_weights:
            avg_weights.append(weight.mean(dim=0).mean(dim=0).cpu().numpy())
        
        # Create attention matrix
        attention_matrix = np.zeros((n_modalities, n_modalities))
        
        # Fill attention matrix (this depends on your attention structure)
        # For simplicity, assuming symmetric attention
        for i in range(n_modalities):
            for j in range(n_modalities):
                if i != j:
                    attention_matrix[i, j] = avg_weights[i][j].mean()
        
        # Plot heatmap
        im = axes[0, 0].imshow(attention_matrix, cmap="YlOrRd", vmin=0, vmax=1)
        
        # Add annotations
        for i in range(n_modalities):
            for j in range(n_modalities):
                if i != j:
                    text = axes[0, 0].text(j, i, f"{attention_matrix[i, j]:.3f}",
                                         ha="center", va="center", color="black")
        
        axes[0, 0].set_xticks(range(n_modalities))
        axes[0, 0].set_yticks(range(n_modalities))
        axes[0, 0].set_xticklabels(modality_names)
        axes[0, 0].set_yticklabels(modality_names)
        axes[0, 0].set_title("Cross-Modality Attention Weights", fontsize=12)
        
        plt.colorbar(im, ax=axes[0, 0])
        
        # Plot modality weights
        axes[0, 1].axis("off")  # Placeholder
        
        plt.suptitle("DIME-Net Attention Visualization", fontsize=16, fontweight="bold")
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            plt.close()
        else:
            plt.show()