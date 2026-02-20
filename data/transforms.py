"""
Data transformations for multimodal medical images
"""

import torch
import torchvision.transforms as transforms
from torchvision.transforms import functional as F
from typing import Dict, Any, Optional, Tuple
import random


class RandomRotationWithRespectToCT:
    """
    Apply same random rotation to all modalities
    Important for spatial alignment of CT images
    """
    
    def __init__(self, degrees: float = 30):
        self.degrees = degrees
    
    def __call__(self, images: Tuple[torch.Tensor, ...]) -> Tuple[torch.Tensor, ...]:
        angle = random.uniform(-self.degrees, self.degrees)
        rotated = []
        for img in images:
            rotated.append(F.rotate(img, angle))
        return tuple(rotated)


class MedicalImageNormalize:
    """
    Medical image normalization with modality-specific parameters
    """
    
    def __init__(self):
        # CT-specific: Hounsfield Unit normalization
        self.ct_min = -150
        self.ct_max = 250
        
        # Endoscopy/Histopathology: ImageNet stats
        self.rgb_mean = [0.485, 0.456, 0.406]
        self.rgb_std = [0.229, 0.224, 0.225]
    
    def __call__(self, images: Tuple[torch.Tensor, ...]) -> Tuple[torch.Tensor, ...]:
        normalized = []
        
        for i, img in enumerate(images):
            if i == 1:  # CT image
                # Clip to HU window and normalize to [0, 1]
                img = torch.clamp(img, self.ct_min, self.ct_max)
                img = (img - self.ct_min) / (self.ct_max - self.ct_min)
            else:  # Endoscopy or Histopathology
                # Normalize with ImageNet stats
                for channel in range(3):
                    img[channel] = (img[channel] - self.rgb_mean[channel]) / self.rgb_std[channel]
            
            normalized.append(img)
        
        return tuple(normalized)


def get_transforms(
    image_size: Tuple[int, int] = (224, 224),
    augmentation: Optional[Dict[str, Any]] = None
) -> Dict[str, transforms.Compose]:
    """
    Get transforms for train, validation, and test sets
    
    Args:
        image_size: Target image size
        augmentation: Augmentation parameters
    
    Returns:
        Dictionary with transforms for each split
    """
    if augmentation is None:
        augmentation = {
            "random_rotation": 30,
            "random_flip": True,
            "color_jitter": {
                "brightness": 0.2,
                "contrast": 0.2,
                "saturation": 0.2,
                "hue": 0.1
            }
        }
    
    # Base transforms (applied to all splits)
    base_transforms = [
        transforms.Resize(image_size),
        transforms.ToTensor()
    ]
    
    # Training augmentations
    train_transforms = base_transforms.copy()
    
    if augmentation.get("random_flip", True):
        train_transforms.append(transforms.RandomHorizontalFlip(p=0.5))
        train_transforms.append(transforms.RandomVerticalFlip(p=0.3))
    
    if augmentation.get("random_rotation", 0) > 0:
        train_transforms.append(
            transforms.RandomRotation(augmentation["random_rotation"])
        )
    
    if "color_jitter" in augmentation:
        color_jitter = augmentation["color_jitter"]
        train_transforms.append(
            transforms.ColorJitter(
                brightness=color_jitter.get("brightness", 0),
                contrast=color_jitter.get("contrast", 0),
                saturation=color_jitter.get("saturation", 0),
                hue=color_jitter.get("hue", 0)
            )
        )
    
    # Validation and test transforms (no augmentation)
    eval_transforms = base_transforms.copy()
    
    # Add normalization
    normalize = MedicalImageNormalize()
    
    return {
        "train": transforms.Compose([*train_transforms, normalize]),
        "val": transforms.Compose([*eval_transforms, normalize]),
        "test": transforms.Compose([*eval_transforms, normalize])
    }